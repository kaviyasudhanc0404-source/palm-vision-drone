"""Stage 02 (v2) - De-duplicate, choose the best copy, group, and split the new images.

1. Duplicate candidates over ALL images (new + v1): orientation-invariant pHash,
   48px NCC, then 256px intensity + edge NCC (same rules as v1).
2. Same photo = same Roboflow source stem, same md5, or strict pixel match.
   * a photo that is already in v1 is not added again;
   * otherwise one copy is kept: not rotated > not stretched > least salt&pepper > sharpest.
3. Kept images: black padding cropped (boxes remapped), only valid palm_tree boxes.
4. Leakage groups: near-duplicates, capture sessions (timestamps), numbered
   sequences, frames of the same video. A group that is a near-duplicate of a v1
   image goes to that image's split.
5. Group-aware 80/10/10 split of the new groups (iterative stratification over
   palm_tree boxes, images and source); v1 keeps its split unchanged.

Outputs (work/v2/): pairs.csv, units_new.csv, members_new.csv
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from dataset_pipeline.config_v2 import (
    COUNTER_GAP,
    DUP_STRICT,
    MAX_CHAIN,
    MIN_BOX_PIXELS,
    MIN_CONTENT_SIDE,
    MIN_ROTATION_DEG,
    NEAR_DUP,
    NEW_SOURCES,
    PALM_TREE_ID,
    SEED,
    SESSION_GAP_S,
    SPLIT_RATIOS,
    V2_WORK,
)
from dataset_pipeline.core.common import DIHEDRAL, get_logger, read_image
from dataset_pipeline.core.derotate import apply_boxes, plan
from dataset_pipeline.core.duplicates import UnionFind, candidate_pairs, hash_matrix, score_pairs

log = get_logger("v2_curate", V2_WORK / "pipeline_v2.log")
SPLITS = ["train", "val", "test"]
N_RESTARTS = 300
LARGE_GROUP_FRAC = 0.25


# --- fine similarity ---
def prep256(job):
    uid, path, cbox = job
    img = read_image(path)
    x0, y0, x1, y1 = cbox
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
    return uid, cv2.medianBlur(g, 3)


def _ncc(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def _edges(a):
    g = cv2.GaussianBlur(a, (3, 3), 0)
    return np.sqrt(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2)


def fine(a, b, t):
    a = a.astype(np.float32)
    b = np.ascontiguousarray(DIHEDRAL[int(t)][0](b)).astype(np.float32)
    return _ncc(a, b), _ncc(_edges(a), _edges(b))


# --- sequences ---
TS_RES = [
    re.compile(r"(?:^|[^0-9])(20\d{2})(\d{2})(\d{2})[_-]?(\d{2})(\d{2})(\d{2})"),  # 20220310_101521
    re.compile(r"(?:^|[^0-9])(20\d{2})-(\d{2})-(\d{2})-(\d{2})(\d{2})(\d{2})"),
]  # 2026-03-09-115145
WA_RE = re.compile(r"IMG-(20\d{6})-WA(\d+)")
VIDEO_RE = re.compile(r"^(.*?(?:mp4|MOV|mov|avi))-\d+_(?:jpg|JPG)$")
COUNTER_RES = [
    ("IMG_n_JPG", re.compile(r"^IMG_(\d{3,5})_JPG$")),
    ("n_JPG", re.compile(r"^(\d{1,5})_JPG$")),
    ("n_jpg", re.compile(r"^(\d{1,5})_jpg$")),
    ("IMG_n_jpg", re.compile(r"^IMG_(\d{3,5})_jpg$")),
]


def parse_ts(stem):
    for rx in TS_RES:
        m = rx.search(stem)
        if m:
            try:
                dt = datetime(*map(int, m.groups()))
                if 2005 <= dt.year <= 2027:
                    return dt
            except ValueError:
                return None
    return None


def chain(items, gap, maxlen=MAX_CHAIN):
    """items sorted (value, unit): chain neighbours closer than gap, split over-long chains."""
    chains, cur = [], []
    for k, (v, u) in enumerate(items):
        if cur and v - items[k - 1][0] > gap:
            chains.append(cur)
            cur = []
        cur.append((v, u))
    if cur:
        chains.append(cur)
    out, stack = [], chains
    while stack:
        c = stack.pop()
        if len(c) <= maxlen:
            out.append([u for _, u in c])
            continue
        gaps = [c[i + 1][0] - c[i][0] for i in range(len(c) - 1)]
        lo, hi = len(c) // 4, 3 * len(c) // 4
        cut = lo + int(np.argmax(gaps[lo:hi])) + 1
        stack += [c[:cut], c[cut:]]
    return out


# --- split ---
def assign_splits(G: pd.DataFrame, w, fixed: dict, rng):
    """Greedy iterative stratification (as s04_split.run) with pre-assigned groups."""
    M = G.to_numpy()
    tot = M.sum(0)
    target = np.array([SPLIT_RATIOS[s] for s in SPLITS])[:, None] * tot[None, :]
    alloc = np.zeros_like(target)
    assign = {}
    for gi, g in enumerate(G.index):
        if g in fixed:
            s = SPLITS.index(fixed[g])
            alloc[s] += M[gi]
            assign[g] = fixed[g]
    rarity = (M / np.maximum(tot, 1)[None, :] * w[None, :]).max(1)
    order = np.lexsort((rng.random(len(M)), -M[:, -1], -np.round(rarity, 3)))
    for gi in order:
        g = G.index[gi]
        if g in assign:
            continue
        row = M[gi]
        need = ((target - alloc) / np.maximum(target, 1e-9)) * (row > 0)[None, :] * w[None, :]
        score = need.sum(1) / max(1e-9, ((row > 0) * w).sum())
        for k in (1, 2):
            if alloc[k, -1] + row[-1] > target[k, -1] * 1.04:
                score[k] = -np.inf
        s = int(np.argmax(score + rng.random(3) * 1e-6))
        alloc[s] += row
        assign[g] = SPLITS[s]
    dev = float(((np.abs(alloc - target) / np.maximum(target, 1)) * w[None, :]).sum())
    return assign, dev, alloc, target


# --- main ---
def main():
    inv = pd.read_csv(V2_WORK / "inventory.csv")
    thumbs = np.load(V2_WORK / "thumbs48.npy")
    ann = pd.read_csv(V2_WORK / "new_annotations.csv")
    inv["is_base"] = inv.is_base.astype(bool)
    n_all = len(inv)

    # ---- 1. candidate pairs
    P = candidate_pairs(hash_matrix(inv), max_dist=14)
    P = score_pairs(P, thumbs)
    P = P[(P.ncc >= 0.75)].copy()
    need = P[(P.dist <= DUP_STRICT["dist"]) & (P.ncc >= 0.80)]
    uids = sorted(set(need.i) | set(need.j))
    jobs = [
        (int(k), inv.image_path[k], (int(inv.cx0[k]), int(inv.cy0[k]), int(inv.cx1[k]), int(inv.cy1[k]))) for k in uids
    ]
    log.info("%d candidate pairs; fine check of %d pairs over %d images", len(P), len(need), len(uids))
    with ProcessPoolExecutor() as ex:
        cache = dict(ex.map(prep256, jobs, chunksize=16))
    P["fncc"], P["encc"] = np.nan, np.nan
    for idx, r in need.iterrows():
        P.loc[idx, ["fncc", "encc"]] = fine(cache[r.i], cache[r.j], r.t)
    P["ui"], P["uj"] = inv.uid.values[P.i], inv.uid.values[P.j]
    P.to_csv(V2_WORK / "pairs.csv", index=False)

    # ---- 2. same-photo clusters
    uf = UnionFind(n_all)
    why = {}

    def link(a, b, reason):
        uf.union(a, b)
        why.setdefault((min(a, b), max(a, b)), reason)

    new_idx = inv.index[~inv.is_base]
    for (src, _stem), g in inv.loc[new_idx].groupby(["source", "stem"]):
        ids = list(g.index)
        for k in ids[1:]:
            if NEW_SOURCES[src]["roboflow_augmented"]:
                link(ids[0], k, "Roboflow augmented copy of the same source image")
            else:
                link(ids[0], k, "same source image exported twice")
    for _, g in inv[inv.md5.notna()].groupby("md5"):
        for k in list(g.index)[1:]:
            link(g.index[0], k, "byte-identical file")
    strict = P[(P.dist <= DUP_STRICT["dist"]) & (P.ncc >= DUP_STRICT["ncc"]) & (P.encc >= DUP_STRICT["encc"])]
    for r in strict.itertuples():
        link(int(r.i), int(r.j), f"same photo (pixel match, transform {int(r.t)})")
    inv["cluster"] = [uf.find(i) for i in range(n_all)]

    a_by_uid = {u: g for u, g in ann[ann.valid.astype(bool)].groupby("uid")}
    members, units = [], []
    for cl, g in inv.groupby("cluster"):
        new = g[~g.is_base]
        if new.empty:
            continue
        base = g[g.is_base]
        if not base.empty:
            b = base.iloc[0]
            for r in new.itertuples():
                members.append(
                    dict(
                        uid=r.uid,
                        source=r.source,
                        file=r.file,
                        orig_split=r.orig_split,
                        status="excluded",
                        category="duplicate of v1",
                        reason=f"same photo already in UNIFIED_PALM_YOLO26 ({b.file}, {b.orig_split}; "
                        f"v1 palm_tree boxes={int(b.v1_n_palm_tree)})",
                    )
                )
            continue
        cand = new[new.readable.astype(bool) & (new.n_palm_valid > 0)]
        if cand.empty:
            for r in new.itertuples():
                if not bool(r.readable):
                    reason, cat = "unreadable image", "invalid"
                elif r.n_palm_rows == 0:
                    other = json.loads(r.other_class_rows) if isinstance(r.other_class_rows, str) else {}
                    reason = "no palm-tree annotation" + (
                        f" (only other classes: {other})" if other else " (empty label file)"
                    )
                    cat = "no palm_tree label"
                else:
                    reason, cat = "all palm-tree boxes invalid", "invalid"
                members.append(
                    dict(
                        uid=r.uid,
                        source=r.source,
                        file=r.file,
                        orig_split=r.orig_split,
                        status="excluded",
                        category=cat,
                        reason=reason,
                    )
                )
            continue
        measured = cand.rot_angle.abs() >= MIN_ROTATION_DEG
        unknown = cand.corner_fill.astype(bool) & ~measured  # rotated, angle not measurable
        cand = cand.assign(
            rot=(measured | unknown).astype(int),
            abs_angle=np.where(unknown, 99.0, cand.rot_angle.abs().round(2)),
            stretched=cand.source.map(lambda s: int(NEW_SOURCES[s]["stretched"])),
            sp=cand.sp_level.round(4),
        )
        rep = cand.sort_values(
            ["rot", "abs_angle", "stretched", "sp", "blur_var"], ascending=[True, True, True, True, False]
        ).iloc[0]
        W, H = rep.width, rep.height
        x0, y0, x1, y1 = rep.cx0, rep.cy0, rep.cx1, rep.cy1
        cw, ch = x1 - x0, y1 - y0
        boxes, dropped = [], 0
        src_boxes = [[PALM_TREE_ID, b.xc, b.yc, b.w, b.h] for b in a_by_uid[rep.uid].itertuples()]
        derot = None
        if rep.rot and rep.abs_angle < 99:  # every copy of this photo is rotated -> rotate it back
            derot = plan(read_image(rep.image_path), angle=rep.rot_angle)
            boxes, dropped = apply_boxes(src_boxes, W, H, derot)
            cw, ch = derot["crop"][2] - derot["crop"][0], derot["crop"][3] - derot["crop"][1]
        for b in [] if derot else a_by_uid[rep.uid].itertuples():  # boxes remapped into the content box
            bx1, by1 = (b.xc - b.w / 2) * W, (b.yc - b.h / 2) * H
            bx2, by2 = (b.xc + b.w / 2) * W, (b.yc + b.h / 2) * H
            area = (bx2 - bx1) * (by2 - by1)
            cx1_, cy1_ = max(bx1, x0), max(by1, y0)
            cx2_, cy2_ = min(bx2, x1), min(by2, y1)
            if (
                cx2_ - cx1_ < MIN_BOX_PIXELS
                or cy2_ - cy1_ < MIN_BOX_PIXELS
                or (cx2_ - cx1_) * (cy2_ - cy1_) < 0.5 * area
            ):
                dropped += 1
                continue
            boxes.append(
                [
                    PALM_TREE_ID,
                    ((cx1_ + cx2_) / 2 - x0) / cw,
                    ((cy1_ + cy2_) / 2 - y0) / ch,
                    (cx2_ - cx1_) / cw,
                    (cy2_ - cy1_) / ch,
                ]
            )
        flags = []
        if min(cw, ch) < MIN_CONTENT_SIDE:
            flags.append("low resolution")
        if rep.rot and not derot:
            flags.append("rotated copy, angle not measurable (no unrotated copy exists)")
        if derot:
            flags.append(f"rotation augmentation undone ({rep.rot_angle:+.2f} deg, boxes shrunk back)")
        if NEW_SOURCES[rep.source]["stretched"]:
            flags.append("source stretched to 512x512 (aspect not original)")
        excl = ""
        if not boxes:
            excl = "no palm-tree box left after removing black padding"
        elif min(cw, ch) < MIN_CONTENT_SIDE:
            excl = f"content smaller than {MIN_CONTENT_SIDE}px"
        units.append(
            dict(
                uid=rep.uid,
                source=rep.source,
                stem=rep.stem,
                file=rep.file,
                orig_split=rep.orig_split,
                image_path=rep.image_path,
                width=W,
                height=H,
                crop="" if (derot or (cw, ch) == (W, H)) else f"({x0},{y0},{x1},{y1})",
                derotate_deg=float(rep.rot_angle) if derot else 0.0,
                sp_clean=bool(NEW_SOURCES[rep.source]["salt_pepper"]),
                n_palm_tree=len(boxes),
                boxes_dropped_by_crop=dropped,
                boxes_json=json.dumps([[round(v, 6) for v in bb] for bb in boxes]),
                flags="; ".join(flags),
                excluded_reason=excl,
                cluster=int(cl),
                n_copies=len(new),
                duplicate_files=";".join(new.file),
            )
        )
        for r in new.itertuples():
            if r.uid == rep.uid:
                members.append(
                    dict(
                        uid=r.uid,
                        source=r.source,
                        file=r.file,
                        orig_split=r.orig_split,
                        status="excluded" if excl else "kept",
                        category="invalid" if excl else "kept",
                        reason=excl or "representative",
                    )
                )
            else:
                pair = why.get((min(r.Index, rep.name), max(r.Index, rep.name)), "same photo (via another copy)")
                members.append(
                    dict(
                        uid=r.uid,
                        source=r.source,
                        file=r.file,
                        orig_split=r.orig_split,
                        status="excluded",
                        category="duplicate",
                        reason=f"duplicate of {rep.file}: {pair}",
                    )
                )
    U = pd.DataFrame(units)
    Mb = pd.DataFrame(members)
    U = U[U.excluded_reason == ""].reset_index(drop=True)

    # ---- 3. leakage groups among kept new units (+ pins to v1 splits)
    cl_of_unit = {int(c): k for k, c in enumerate(U.cluster)}
    gu = UnionFind(len(U))
    reasons = {}

    def glink(a, b, r):
        if a is None or b is None:
            return
        reasons.setdefault(a, set()).add(r)
        reasons.setdefault(b, set()).add(r)
        gu.union(a, b)

    near = P[[any(d <= c["dist"] and n >= c["ncc"] for c in NEAR_DUP) for d, n in zip(P.dist, P.ncc)]]
    pins = {}
    for r in near.itertuples():
        ci, cj = inv.cluster[int(r.i)], inv.cluster[int(r.j)]
        ui, uj = cl_of_unit.get(ci), cl_of_unit.get(cj)
        bi, bj = bool(inv.is_base[int(r.i)]), bool(inv.is_base[int(r.j)])
        if ui is not None and uj is not None and ui != uj:
            glink(ui, uj, "near-duplicate")
        elif ui is not None and bj:
            pins.setdefault(ui, set()).add(inv.orig_split[int(r.j)])
        elif uj is not None and bi:
            pins.setdefault(uj, set()).add(inv.orig_split[int(r.i)])
    seq_ts, seq_ctr, seq_vid = {}, {}, {}
    for k, r in U.iterrows():
        stem = r.stem
        m = WA_RE.search(stem)
        if m:
            seq_ctr.setdefault((r.source, "WA", m.group(1)), []).append((int(m.group(2)), k))
            continue
        m = VIDEO_RE.match(stem)
        if m:
            seq_vid.setdefault((r.source, m.group(1)), []).append(k)
            continue
        dt = parse_ts(stem)
        if dt is not None:
            seq_ts.setdefault((r.source, dt.date().isoformat()), []).append((dt.timestamp(), k))
            continue
        for name, rx in COUNTER_RES:
            m = rx.match(stem)
            if m:
                seq_ctr.setdefault((r.source, name), []).append((int(m.group(1)), k))
                break
    for items in seq_ts.values():
        for c in chain(sorted(items), SESSION_GAP_S):
            for u in c[1:]:
                glink(c[0], u, "capture session (timestamp)")
    for key, items in seq_ctr.items():
        for c in chain(sorted(items), COUNTER_GAP):
            for u in c[1:]:
                glink(c[0], u, f"numbered sequence ({key[1]})")
    for key, items in seq_vid.items():
        for u in items[1:]:
            glink(items[0], u, f"same video ({key[1][:40]})")
    U["group_id"] = [f"N{gu.find(k):05d}" for k in range(len(U))]
    U["group_reasons"] = [";".join(sorted(reasons.get(k, []))) for k in range(len(U))]

    # pins to v1 splits (a group touching v1 images of two different splits cannot be placed -> excluded)
    gpins = {}
    for k, s in pins.items():
        gpins.setdefault(U.group_id[k], set()).update(s)
    bad_groups = {g for g, s in gpins.items() if len(s) > 1}
    if bad_groups:
        drop = U.group_id.isin(bad_groups)
        for r in U[drop].itertuples():
            Mb.loc[Mb.uid == r.uid, ["status", "category", "reason"]] = [
                "excluded",
                "leakage",
                "near-duplicate of v1 images that are in different splits",
            ]
        U = U[~drop].reset_index(drop=True)
    fixed = {g: next(iter(s)) for g, s in gpins.items() if g not in bad_groups}
    U["pinned_to_v1_split"] = U.group_id.map(fixed).fillna("")

    # ---- 4. split
    cols = {"box_palm_tree": U.n_palm_tree.astype(float)}
    for s in NEW_SOURCES:
        cols[f"src_{s}"] = (U.source == s).astype(float)
    cols["images"] = pd.Series(1.0, index=U.index)
    D = pd.DataFrame(cols)
    D["group_id"] = U.group_id
    G = D.groupby("group_id").sum()
    w = np.array([1.0] + [1.5] * len(NEW_SOURCES) + [2.0])
    val_target = SPLIT_RATIOS["val"] * len(U)
    for g in G.index[G["images"] > LARGE_GROUP_FRAC * val_target]:
        fixed.setdefault(g, "train")
    best = None
    for k in range(N_RESTARTS):
        a, dev, alloc, target = assign_splits(G, w, fixed, np.random.default_rng(SEED + k))
        if best is None or dev < best[1]:
            best = (a, dev, alloc, target)
    assign, dev, alloc, target = best
    U["split"] = U.group_id.map(assign)
    assert U.groupby("group_id").split.nunique().max() == 1
    log.info(
        "new units: %d in %d groups (%d pinned to a v1 split, %d large groups pinned to train); split deviation %.3f",
        len(U),
        U.group_id.nunique(),
        len([g for g in fixed if g in gpins]),
        int((G["images"] > LARGE_GROUP_FRAC * val_target).sum()),
        dev,
    )
    Mb = Mb.merge(U[["uid", "split", "group_id"]], on="uid", how="left")
    U.to_csv(V2_WORK / "units_new.csv", index=False)
    Mb.to_csv(V2_WORK / "members_new.csv", index=False)
    S = pd.DataFrame(alloc, index=SPLITS, columns=G.columns).T
    S["total"] = S.sum(1)
    for s in SPLITS:
        S[f"{s}_%"] = (100 * S[s] / S.total).round(1)
    print(S.to_string())
    print(Mb.groupby(["source", "category"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
