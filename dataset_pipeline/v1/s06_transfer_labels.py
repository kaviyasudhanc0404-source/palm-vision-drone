"""Stage 06 - Recover classes that exist only in dropped duplicate copies.

When one photo appears several times with *different partial* label sets, the
kept copy may lack a class another copy labels. For each such class we take the
donor copy with the most boxes of that class, register it onto the kept image
(SIFT + RANSAC similarity, flip-aware) and transfer only the missing-class boxes.
Transfers are accepted only for well-constrained registrations.

It also REPAIRS kept copies whose labels were not rotated together with the
image (a source export error: some Unified-Palm-Dataset copies are rotated 90/180
degrees but still carry the boxes of the unrotated photo). A copy is flagged when
>=2 other copies of the same photo (same source) agree with each other (IoU >= 0.9)
while this copy, related to them by a 90/180-degree rotation, does not (IoU < 0.6
after undoing the rotation). Flagged kept copies get the boxes of an agreeing copy (registered
onto the kept image); flagged copies are never used as label donors.

Updates work/v1/units.csv in place (boxes_json, n_* columns, transferred_labels,
label_repair).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pandas as pd

from dataset_pipeline.config import CLASS_MAP, UNIFIED_NAMES, WORK_DIR
from dataset_pipeline.core.common import get_logger, read_image
from dataset_pipeline.core.rendering import render_unit
from dataset_pipeline.v1.label_agreement import LabelAgreement
from dataset_pipeline.v1.s04_recover_labels import map_boxes, register

log = get_logger("transfer", WORK_DIR / "pipeline.log")
MIN_INLIERS, MAX_RMSE = 40, 2.5
AGREE_OK, AGREE_BAD = 0.9, 0.6
ROTATIONS = (1, 2, 3, 5, 7)


def unrotated_label_copies(M):
    """{uid: donor_uid} for copies whose labels were not rotated with the image."""
    agreement = LabelAgreement()
    P = pd.read_csv(WORK_DIR / "fine_pairs.csv")
    P["ui"], P["uj"] = agreement.uids[P.i], agreement.uids[P.j]
    cl = dict(zip(M.uid, M.dup_cluster))
    # same cluster AND same source: copies from different sources are re-cropped, so their
    # coordinates are not comparable through a pure rotation/flip
    P = P[[cl.get(a) is not None and cl.get(a) == cl.get(b) and a[:3] == b[:3] for a, b in zip(P.ui, P.uj)]].copy()
    P["agree"] = [agreement(a, b, t)[0] for a, b, t in zip(P.ui, P.uj, P.t)]
    bad = {}
    for _, g in P.groupby(P.ui.map(cl)):
        ok = g[g.agree >= AGREE_OK]
        for x in set(g.ui) | set(g.uj):
            for _, o in ok[(ok.ui != x) & (ok.uj != x)].iterrows():
                rel = g[((g.ui == x) & g.uj.isin([o.ui, o.uj])) | ((g.uj == x) & g.ui.isin([o.ui, o.uj]))]
                # only 90/180-degree rotations: flips (t=4/6) are exported correctly; their
                # disagreements are different partial label sets, not misplaced boxes
                if len(rel) == 2 and rel.t.isin(ROTATIONS).all() and (rel.agree < AGREE_BAD).all():
                    bad[x] = o.ui
                    break
    return bad


def main():
    U = pd.read_csv(WORK_DIR / "units.csv")
    M = pd.read_csv(WORK_DIR / "unit_members.csv")
    inv = pd.read_csv(WORK_DIR / "inventory.csv").set_index("uid")
    an = pd.read_csv(WORK_DIR / "annotations.csv")
    an = an[an.valid].copy()
    an["ucls"] = [CLASS_MAP[s].get(int(c)) for s, c in zip(an.source, an.orig_cls)]
    an = an[an.ucls.notna()]
    name2id = {v: k for k, v in UNIFIED_NAMES.items()}
    sift = cv2.SIFT_create(nfeatures=5000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    U["transferred_labels"] = ""
    U["label_repair"] = ""

    # --- 1. repair kept copies whose boxes were not rotated with the image
    bad = unrotated_label_copies(M)
    log.info("copies with un-rotated labels: %d (%s)", len(bad), ", ".join(sorted(bad)))
    for i, r in U[U.rep_uid.isin(bad)].iterrows():
        donor = bad[r.rep_uid]
        target = render_unit(r)
        k = min(1.0, 1280 / max(target.shape[:2]))
        tsmall = cv2.resize(target, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else target
        img = read_image(Path(inv.image_path[donor]))
        reg = register(img, tsmall, sift, matcher)
        if reg is None or reg[2] < MIN_INLIERS or reg[3] > MAX_RMSE:
            U.at[i, "label_repair"] = f"UNREPAIRED: labels not rotated with image; registration to {donor} failed"
            log.warning("unit %d: could not repair labels from %s", r.unit_idx, donor)
            continue
        Mx, flipped, ninl, rmse = reg
        drows = an[an.uid == donor]
        dcls = set(drows.ucls.astype(int))
        rows = [(int(c), x, y, w, h) for c, x, y, w, h in drows[["ucls", "xc", "yc", "w", "h"]].itertuples(index=False)]
        mapped, _, _ = map_boxes(
            rows, Mx, flipped, (img.shape[1], img.shape[0]), (tsmall.shape[1], tsmall.shape[0]), 1 / k
        )
        boxes = [tuple(b) for b in json.loads(r.boxes_json) if int(b[0]) not in dcls] + [tuple(b) for b in mapped]
        U.at[i, "boxes_json"] = json.dumps(
            [[int(b[0]), round(b[1], 6), round(b[2], 6), round(b[3], 6), round(b[4], 6)] for b in boxes]
        )
        U.at[i, "label_repair"] = (
            f"boxes replaced: source copy's labels were not rotated with the image; "
            f"{len(mapped)} boxes taken from {donor} (inliers={ninl}, rmse={rmse:.2f}px)"
        )
        log.info("unit %d: repaired %d boxes from %s", r.unit_idx, len(mapped), donor)
        for cid, n in UNIFIED_NAMES.items():
            U.at[i, f"n_{n}"] = sum(1 for b in boxes if int(b[0]) == cid)
        U.at[i, "n_boxes"] = len(boxes)

    # --- 2. recover classes that only exist on dropped copies
    for i, r in U[U.dropped_classes_from_dups.fillna("") != ""].iterrows():
        target = render_unit(r)
        k = min(1.0, 1280 / max(target.shape[:2]))
        tsmall = cv2.resize(target, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else target
        boxes = [tuple(b) for b in json.loads(r.boxes_json)]
        notes = []
        donors = M[(M.dup_cluster == r.dup_cluster) & (M.uid != r.rep_uid) & ~M.uid.isin(bad)].uid
        for cname in r.dropped_classes_from_dups.split(","):
            c = name2id[cname]
            cand = [(int((an[(an.uid == u) & (an.ucls == c)]).shape[0]), u) for u in donors]
            cand = sorted([x for x in cand if x[0] > 0], reverse=True)
            done = False
            for _, u in cand:
                img = read_image(Path(inv.image_path[u]))
                reg = register(img, tsmall, sift, matcher)
                if reg is None or reg[2] < MIN_INLIERS or reg[3] > MAX_RMSE:
                    continue
                Mx, flipped, ninl, rmse = reg
                rows = [
                    (c, x, y, w, h)
                    for x, y, w, h in an[(an.uid == u) & (an.ucls == c)][["xc", "yc", "w", "h"]].itertuples(index=False)
                ]
                mapped, ang, _ = map_boxes(
                    rows, Mx, flipped, (img.shape[1], img.shape[0]), (tsmall.shape[1], tsmall.shape[0]), 1 / k
                )
                boxes += [tuple(b) for b in mapped]
                notes.append(f"{len(mapped)}x {cname} from {u} (inliers={ninl}, rmse={rmse:.2f}px, rot={ang:.2f}deg)")
                log.info(
                    "unit %d: +%d %s from %s (inliers=%d rmse=%.2f)", r.unit_idx, len(mapped), cname, u, ninl, rmse
                )
                done = True
                break
            if not done:
                notes.append(f"{cname}: no reliable registration - not transferred")
                log.warning("unit %d: could not transfer %s", r.unit_idx, cname)
        U.at[i, "boxes_json"] = json.dumps(
            [[int(b[0]), round(b[1], 6), round(b[2], 6), round(b[3], 6), round(b[4], 6)] for b in boxes]
        )
        U.at[i, "transferred_labels"] = " | ".join(notes)
        for cid, n in UNIFIED_NAMES.items():
            U.at[i, f"n_{n}"] = sum(1 for b in boxes if int(b[0]) == cid)
        U.at[i, "n_boxes"] = len(boxes)
    U.to_csv(WORK_DIR / "units.csv", index=False)


if __name__ == "__main__":
    main()
