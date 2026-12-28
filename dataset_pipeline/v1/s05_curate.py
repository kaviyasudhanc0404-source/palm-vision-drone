"""Stage 05 - Class mapping, cleaning, de-duplication, orientation repair and
leakage-group construction.

Input : work/inventory.csv, work/annotations.csv, work/cand_pairs.csv,
        work/fine_pairs.csv, work/own_dataset_recovered.csv
Output: work/units.csv           one row per final (pre-split) image
        work/unit_members.csv    inventory image -> unit / exclusion
        reports/class_mapping.csv, duplicate_report.csv,
        invalid_annotations.csv, excluded_samples.csv (pre-split part)
"""

from __future__ import annotations

import json
import pickle
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dataset_pipeline.config import (
    BLUR_VAR_THRESHOLD,
    CLASS_MAP,
    EXCLUDED_CLASS_REASON,
    MANUAL_EXCLUDE,
    MIN_IMAGE_SIDE,
    ORIENTATION_OVERRIDE,
    OWN_PHOTOS_DIR,
    REPORTS_DIR,
    SOURCES,
    UNIFIED_NAMES,
    WORK_DIR,
)
from dataset_pipeline.core.common import DIHEDRAL, DIHEDRAL_NAMES, dihedral_box, get_logger, iou_xywh, read_image
from dataset_pipeline.core.duplicates import UnionFind, hash_matrix
from dataset_pipeline.core.orientation import p_upright

log = get_logger("curate", WORK_DIR / "pipeline.log")
OMODEL = pickle.load(open(WORK_DIR / "orientation_model.pkl", "rb"))
ORIENT_MARGIN = 0.25
SOURCE_PREF = {"ptd": 3, "upd": 2, "opp": 1, "otc": 0}

# --- thresholds ---
DUP_STRICT = dict(dist=10, ncc=0.85, encc=0.93)  # pixel-aligned same photo
DUP_SAMESTEM = dict(dist=8, ncc=0.85)  # same file name, re-cropped copy
DUP_OWN = dict(dist=4, ncc=0.80)  # own (CLAHE) copy vs other source
NEAR_DUP = [dict(dist=10, ncc=0.85), dict(dist=6, ncc=0.75), dict(dist=14, ncc=0.92)]
SESSION_GAP_S = 180
COUNTER_GAP = 3
MAX_CHAIN = 30


# --- labels ---
def unified_labels(an: pd.DataFrame):
    """uid -> list[(cls, xc, yc, w, h)] in unified ids; plus invalid rows."""
    invalid = []
    labels = {}
    for r in an.itertuples(index=False):
        if not r.valid:
            invalid.append(
                {
                    "source": r.source,
                    "uid": r.uid,
                    "file": r.file,
                    "line": r.line,
                    "orig_class_id": r.orig_cls,
                    "reason": r.reason,
                    "action": "removed (box not usable)",
                }
            )
            continue
        u = CLASS_MAP[r.source].get(int(r.orig_cls))
        if u is None:
            continue
        labels.setdefault(r.uid, []).append((u, r.xc, r.yc, r.w, r.h))
    # remove exact duplicate boxes inside one image
    for uid, boxes in labels.items():
        keep = []
        for b in boxes:
            dup = next((k for k in keep if k[0] == b[0] and iou_xywh(k[1:], b[1:]) > 0.95), None)
            if dup is None:
                keep.append(b)
            else:
                invalid.append(
                    {
                        "source": uid.split("__")[0],
                        "uid": uid,
                        "file": uid.split("__", 1)[1],
                        "line": None,
                        "orig_class_id": None,
                        "reason": f"duplicate box (same class, IoU>0.95) class={UNIFIED_NAMES[b[0]]}",
                        "action": "removed duplicate",
                    }
                )
        labels[uid] = keep
    return labels, invalid


# --- orientation ---
def transform_boxes(boxes, t):
    return [(c, *dihedral_box(t, x, y, w, h)) for c, x, y, w, h in boxes]


def compose(t_second, t_first):
    """Dihedral index equal to applying t_first then t_second."""
    from dataset_pipeline.core.common import DIHEDRAL

    a = np.arange(16).reshape(4, 4)
    r = DIHEDRAL[t_second][0](DIHEDRAL[t_first][0](a))
    for t in range(8):
        if np.array_equal(DIHEDRAL[t][0](a), r):
            return t
    raise ValueError


def inverse(t):
    return next(k for k in range(8) if compose(k, t) == 0)


# --- crops ---
def crop_boxes(boxes, img_w, img_h, cbox):
    """Re-normalise boxes to a crop. Returns (boxes, max_area_loss)."""
    x0, y0, x1, y1 = cbox
    cw, ch = x1 - x0, y1 - y0
    out, worst = [], 0.0
    for c, xc, yc, w, h in boxes:
        bx1, by1 = (xc - w / 2) * img_w, (yc - h / 2) * img_h
        bx2, by2 = (xc + w / 2) * img_w, (yc + h / 2) * img_h
        nx1, ny1, nx2, ny2 = max(bx1, x0), max(by1, y0), min(bx2, x1), min(by2, y1)
        area = max(0, bx2 - bx1) * max(0, by2 - by1)
        narea = max(0, nx2 - nx1) * max(0, ny2 - ny1)
        worst = max(worst, 1 - narea / area if area > 0 else 1)
        if nx2 - nx1 < 1 or ny2 - ny1 < 1:
            continue
        out.append((c, ((nx1 + nx2) / 2 - x0) / cw, ((ny1 + ny2) / 2 - y0) / ch, (nx2 - nx1) / cw, (ny2 - ny1) / ch))
    return out, worst


# --- sequences ---
TS_RE = re.compile(r"(?:^|[^0-9])(20\d{2})(\d{2})(\d{2})[_-]?(\d{2})(\d{2})(\d{2})")
WA_RE = re.compile(r"IMG-(20\d{6})-WA(\d+)")
WAPP_RE = re.compile(r"WhatsApp-Image-(\d{4})-(\d{2})-(\d{2})-at-(\d{1,2})-(\d{2})-(\d{2})")
COUNTER_RES = [
    ("felda_jelai", re.compile(r"^Felda_Jelai_(\d+)_jpg$")),
    ("telegram_photo", re.compile(r"^photo_(\d+)_y(?:-\d+-)?_jpg$")),
    ("camera_IMG_JPG", re.compile(r"^IMG_(\d{3,5})_JPG_jpg$")),
    ("unripe", re.compile(r"^Unripe(\d+)_jpg$")),
    ("oilpalm_t", re.compile(r"^oilpalm_t-(\d+)-_(?:jpg|png)$")),
]
VIDEO_RES = [
    ("video_frame_series", re.compile(r"^frame(\d+)_jpg$")),
    ("video_main_sawit", re.compile(r"^(Main-sawit_\d+)_mp4-(\d+)_jpg$")),
]


def parse_ts(stem):
    m = WAPP_RE.search(stem)
    if m:
        try:
            return datetime(*map(int, m.groups()))
        except ValueError:
            return None
    m = TS_RE.search(stem)
    if m:
        try:
            dt = datetime(*map(int, m.groups()))
            if 2005 <= dt.year <= 2027:
                return dt
        except ValueError:
            return None
    return None


def chain(items, gap, maxlen=MAX_CHAIN):
    """items: sorted list of (value, unit). Chain by gap, then cut long chains at
    their largest internal gaps. Returns list of lists of units."""
    chains, cur = [], []
    for k, (v, u) in enumerate(items):
        if cur and v - items[k - 1][0] > gap:
            chains.append(cur)
            cur = []
        cur.append((v, u))
    if cur:
        chains.append(cur)
    out = []
    stack = chains
    while stack:
        c = stack.pop()
        if len(c) <= maxlen:
            out.append([u for _, u in c])
            continue
        gaps = [c[i + 1][0] - c[i][0] for i in range(len(c) - 1)]
        # cut near the middle at the largest gap
        lo, hi = len(c) // 4, 3 * len(c) // 4
        cut = lo + int(np.argmax(gaps[lo:hi])) + 1
        stack += [c[:cut], c[cut:]]
    return out


def own_capture_time(stem):
    """Capture time for Dataset 4 images: video frames (video start + offset)
    or EXIF time of phone photos. Stock images -> None."""
    n = int(re.search(r"\d+", stem).group())
    frames = OWN_VIDEO_FRAMES.get(n)
    if frames:
        vid, offset = frames
        return datetime.strptime(vid, "%Y%m%d_%H%M%S") + timedelta(seconds=offset), f"video {vid}.mp4 t={offset}s"
    for ext in ("jpeg", "jpg"):
        p = OWN_PHOTOS_DIR / f"palm ({n}).{ext}"
        if p.exists():
            dt = Image.open(p).getexif().get(306)
            if dt:
                return datetime.strptime(dt, "%Y:%m:%d %H:%M:%S"), "phone photo (EXIF)"
    return None, "web/stock image"


# palm (N).jpg -> (video, seconds) established by frame matching
# (frames extracted every 2 s by Palm_Video_Extraction.ipynb; see final report)
OWN_VIDEO_FRAMES = {
    **{n: ("20261112_140815", 2 * (n - 9)) for n in range(9, 17)},
    **{
        1: ("20261112_140815", 2),
        2: ("20261112_140815", 4),
        3: ("20261112_140815", 6),
        4: ("20261112_140815", 8),
        5: ("20261112_140815", 10),
        6: ("20261112_140815", 12),
        7: ("20261112_140815", 14),
        8: ("20261112_140815", 0),
    },
    **{n: ("20261112_140318", 16 + 2 * (n - 17)) for n in range(17, 26)},
}


# --- main ---
def main():
    inv = pd.read_csv(WORK_DIR / "inventory.csv")
    an = pd.read_csv(WORK_DIR / "annotations.csv")
    C = pd.read_csv(WORK_DIR / "cand_pairs.csv")
    F = pd.read_csv(WORK_DIR / "fine_pairs.csv")
    own = pd.read_csv(WORK_DIR / "own_dataset_recovered.csv")
    C = C.merge(F[["i", "j", "fncc", "encc"]], on=["i", "j"], how="left")
    n = len(inv)
    H = hash_matrix(inv)

    labels, invalid = unified_labels(an)
    log.info("images with >=1 unified label: %d / %d", len(labels), n)

    # --- class mapping report ---
    cm = []
    for key, s in SOURCES.items():
        a = an[(an.source == key) & an.valid]
        for oid, oname in enumerate(s["names"]):
            u = CLASS_MAP[key].get(oid)
            sub = a[a.orig_cls == oid]
            cm.append(
                {
                    "original_dataset": s["folder"],
                    "original_class": oname,
                    "original_id": oid,
                    "unified_class": UNIFIED_NAMES[u] if u is not None else "EXCLUDED",
                    "unified_id": u if u is not None else "",
                    "source_boxes": len(sub),
                    "source_images": sub.uid.nunique(),
                    "note": EXCLUDED_CLASS_REASON.get((key, oid), SEMANTIC_NOTES.get((key, oid), "")),
                }
            )
    pd.DataFrame(cm).to_csv(REPORTS_DIR / "class_mapping.csv", index=False)

    # --- duplicate clustering ---
    uf = UnionFind(n)
    reason = {}

    def link(i, j, why):
        if uf.find(i) != uf.find(j):
            reason[(min(i, j), max(i, j))] = why
        uf.union(i, j)

    for g in inv.groupby("md5").groups.values():
        g = list(g)
        for k in g[1:]:
            link(g[0], k, "identical file (md5)")
    for _, g in inv[inv.source.isin(["otc", "ptd"])].groupby(["source", "stem"]):
        g = list(g.index)
        for k in g[1:]:
            link(g[0], k, "Roboflow augmented copy of same source image")
    stems = inv.stem.values
    srcs = inv.source.values
    for p in C.itertuples(index=False):
        i, j = int(p.i), int(p.j)
        if (
            p.dist <= DUP_STRICT["dist"]
            and p.ncc >= DUP_STRICT["ncc"]
            and (p.encc if p.encc == p.encc else 0) >= DUP_STRICT["encc"]
        ):
            link(i, j, f"pixel-aligned duplicate ({DIHEDRAL_NAMES[int(p.t)]}, pHash d={p.dist}, edgeNCC={p.encc:.3f})")
        elif stems[i] == stems[j] and p.dist <= DUP_SAMESTEM["dist"] and p.ncc >= DUP_SAMESTEM["ncc"]:
            link(i, j, f"same source file re-cropped/re-exported (pHash d={p.dist}, NCC={p.ncc:.3f})")
        elif (
            ("ptd" in (srcs[i], srcs[j]))
            and srcs[i] != srcs[j]
            and p.dist <= DUP_OWN["dist"]
            and p.ncc >= DUP_OWN["ncc"]
        ):
            link(i, j, f"own-dataset image also present in another source (pHash d={p.dist})")
    dc = uf.labels()
    inv["dup_cluster"] = dc

    # --- units ---
    own_by_stem = {s: g for s, g in own.groupby("stem")}
    units, members, dup_rows = [], [], []
    for cid, g in inv.groupby("dup_cluster"):
        idx = list(g.index)
        rel = {}
        has_own = (g.source == "ptd").any()
        cand = [k for k in idx if inv.uid[k] in labels and not inv.label_empty[k]]
        unit = None
        if has_own:
            stem = g[g.source == "ptd"].stem.iloc[0]
            ob = own_by_stem[stem]
            unit = dict(
                source="ptd",
                rep_uid=f"ptd__{stem}",
                image_path=ob.original_path.iloc[0],
                label_path="",
                width=int(ob.orig_w.iloc[0]),
                height=int(ob.orig_h.iloc[0]),
                crop=None,
                t=0,
                sp_clean=False,
                stem=stem,
                orig_split="train",
                boxes=[tuple(r) for r in ob[["cls", "xc", "yc", "w", "h"]].itertuples(index=False)],
                orientation_note="original image (palm_images); labels recovered by registration",
            )
            if (g.source != "ptd").sum():
                ns = g[g.source != "ptd"]
                lost = set()
                for u in ns.uid:
                    lost |= {b[0] for b in labels.get(u, [])}
                lost -= {b[0] for b in unit["boxes"]}
                unit["dropped_classes_from_dups"] = ",".join(UNIFIED_NAMES[c] for c in sorted(lost))
        elif cand:
            # reference = best-labelled copy; determine upright orientation
            def lscore(k):
                b = labels[inv.uid[k]]
                return (
                    len({x[0] for x in b}),
                    min(len(b), 60),
                    SOURCE_PREF[inv.source[k]],
                    inv.content_w[k] * inv.content_h[k],
                )

            rep = max(cand, key=lscore)
            r = inv.loc[rep]
            cbox = (int(r.cx0), int(r.cy0), int(r.cx1), int(r.cy1))
            # orientation of every member relative to rep: member ~= t(rep)
            rel = {}
            for k in idx:
                d = [int(np.bitwise_count(H[k, 0] ^ H[rep, t])) for t in range(8)]
                rel[k] = int(np.argmin(d))
            options = set(rel.values())
            if srcs[rep] == "otc":
                options |= {0, 6}  # v-flip augmentation possible
            # up-direction classifier (see core/orientation.py; ~97% held-out accuracy
            # on upright-vs-flipped decisions)
            img = read_image(Path(r.image_path))[cbox[1] : cbox[3], cbox[0] : cbox[2]]
            pu = {t: p_upright(OMODEL, np.ascontiguousarray(DIHEDRAL[t][0](img))) for t in range(8)}
            if srcs[rep] == "otc":
                # Roboflow applied v-flip with p=0.5 to every copy: no prior, decide by classifier
                best_t = 0 if pu[0] >= pu[6] else 6
            else:
                best_t = max(options, key=lambda t: (pu[t], t == 0))
                if best_t != 0 and pu[best_t] - pu[0] < ORIENT_MARGIN:
                    best_t = 0  # ambiguous (e.g. FFB on a table): leave as is
            scores = {t: round(pu[t], 3) for t in sorted(options | {0, 1, 2, 3})}
            orient_flag = False
            if srcs[rep] != "otc" and best_t == 0:
                alt = max((1, 2, 3), key=pu.get)
                orient_flag = pu[alt] > 0.75 and pu[0] < 0.25
            if inv.uid[rep] in ORIENTATION_OVERRIDE:
                best_t = ORIENTATION_OVERRIDE[inv.uid[rep]]
                orient_flag = False
            boxes = labels[inv.uid[rep]]
            crop = None
            if SOURCES[srcs[rep]].get("letterboxed") and (cbox != (0, 0, int(r.width), int(r.height))):
                cb, loss = crop_boxes(boxes, r.width, r.height, cbox)
                if loss <= 0.10:
                    boxes, crop = cb, cbox
            boxes = transform_boxes(boxes, best_t)
            unit = dict(
                source=srcs[rep],
                rep_uid=inv.uid[rep],
                image_path=r.image_path,
                label_path=r.label_path,
                width=int(r.width),
                height=int(r.height),
                crop=crop,
                t=best_t,
                sp_clean=srcs[rep] == "otc",
                stem=r.stem,
                orig_split=r.orig_split,
                boxes=boxes,
                orientation_scores=json.dumps(scores),
                flag_orientation=orient_flag,
                p_upright_final=round(pu[best_t], 3),
                orientation_note=("" if best_t == 0 else f"{DIHEDRAL_NAMES[best_t]} applied to restore upright"),
            )
            lost = set()
            for k in idx:
                if k != rep:
                    lost |= {b[0] for b in labels.get(inv.uid[k], [])}
            lost -= {b[0] for b in boxes}
            unit["dropped_classes_from_dups"] = ",".join(UNIFIED_NAMES[c] for c in sorted(lost))
        if unit is not None:
            unit["unit_idx"] = len(units)
            unit["dup_cluster"] = int(cid)
            unit["n_copies"] = len(idx)
            units.append(unit)
        for k in idx:
            u = inv.uid[k]
            if unit is not None and u == unit["rep_uid"]:
                status, why = "kept (representative)", ""
            elif unit is not None and unit["source"] == "ptd" and srcs[k] == "ptd":
                status, why = (
                    "excluded",
                    "Roboflow augmented copy (CLAHE/rotation/flip); replaced by recovered original",
                )
            elif unit is not None:
                pair = next((v for (a_, b_), v in reason.items() if k in (a_, b_)), "duplicate cluster member")
                status, why = "excluded", f"duplicate of {unit['rep_uid']}: {pair}"
            elif inv.label_empty[k]:
                status, why = (
                    "excluded",
                    (
                        "empty label file: image visibly contains un-annotated trunks/palm trees "
                        "(verified visually) - unusable as negative sample"
                    ),
                )
            else:
                status, why = "excluded", "no target-class annotations after mapping"
            members.append(
                {
                    "uid": u,
                    "source": srcs[k],
                    "orig_split": inv.orig_split[k],
                    "file": inv.file[k],
                    "dup_cluster": int(cid),
                    "unit_idx": unit["unit_idx"] if unit is not None else None,
                    "status": status,
                    "reason": why,
                }
            )
            if len(idx) > 1:
                dup_rows.append(
                    {
                        "dup_cluster": int(cid),
                        "uid": u,
                        "source": srcs[k],
                        "orig_split": inv.orig_split[k],
                        "file": inv.file[k],
                        "md5": inv.md5[k],
                        "phash": inv.ph0[k],
                        "orientation_vs_rep": DIHEDRAL_NAMES[rel[k]] if k in rel else "",
                        "kept": unit is not None and u == unit["rep_uid"],
                        "representative": unit["rep_uid"] if unit else "",
                        "link_reason": next((v for (a_, b_), v in reason.items() if k in (a_, b_)), ""),
                        "classes_only_in_dropped_copies": unit.get("dropped_classes_from_dups", "") if unit else "",
                    }
                )
    U = pd.DataFrame(units)
    M = pd.DataFrame(members)
    log.info("units: %d  (from %d inventory images)", len(U), n)

    # --- quality flags ---
    q = inv.set_index("uid")
    U["blur_var"] = [q.blur_var.get(u, np.nan) for u in U.rep_uid]
    U["content_min_side"] = [
        min(q.content_w.get(u, 9999), q.content_h.get(u, 9999)) if s != "ptd" else min(w, h)
        for u, s, w, h in zip(U.rep_uid, U.source, U.width, U.height)
    ]
    U["flag_blur"] = U.blur_var < BLUR_VAR_THRESHOLD
    U["flag_lowres"] = U.content_min_side < MIN_IMAGE_SIDE

    # sideways check for single-copy units: trunks/palm trees mostly horizontal
    def sideways(row):
        v = sum(
            1 if b[4] * row.height > 1.3 * b[3] * row.width else -1 if b[3] * row.width > 1.3 * b[4] * row.height else 0
            for b in row.boxes
            if b[0] in (0, 4)
        )
        return v <= -2

    U["flag_sideways"] = U.apply(sideways, axis=1)

    # --- manual exclusions ---
    U["excluded_reason"] = U.rep_uid.map(MANUAL_EXCLUDE).fillna("")
    for u, why in MANUAL_EXCLUDE.items():
        M.loc[M.uid == u, ["status", "reason"]] = ["excluded", why]

    # --- leakage groups ---
    gu = UnionFind(len(U))
    gwhy = {}
    unit_of = dict(zip(M.uid, M.unit_idx))

    def glink(a, b, why):
        if a is None or b is None or a != a or b != b:
            return
        a, b = int(a), int(b)
        if gu.find(a) != gu.find(b):
            gwhy.setdefault(a, set()).add(why)
            gwhy.setdefault(b, set()).add(why)
        gu.union(a, b)

    for p in C.itertuples(index=False):
        if any(p.dist <= c["dist"] and p.ncc >= c["ncc"] for c in NEAR_DUP):
            glink(unit_of.get(inv.uid[int(p.i)]), unit_of.get(inv.uid[int(p.j)]), "near-duplicate")
    # timestamp sessions / counters / videos per source
    seq_ts, seq_ctr, seq_vid = {}, {}, {}
    for urow in U.itertuples():
        stem = urow.stem
        if urow.source == "ptd":
            dt, how = own_capture_time(stem)
            U.at[urow.Index, "capture_info"] = how
            if dt is not None:
                seq_ts.setdefault(("ptd", "field"), []).append((dt.timestamp(), urow.Index))
            continue
        m = WA_RE.search(stem)
        if m:
            seq_ctr.setdefault((urow.source, "wa", m.group(1)), []).append((int(m.group(2)), urow.Index))
            continue
        dt = parse_ts(stem)
        if dt is not None:
            seq_ts.setdefault((urow.source, dt.date().isoformat()), []).append((dt.timestamp(), urow.Index))
            continue
        hit = False
        for name, rx in VIDEO_RES:
            m = rx.match(stem)
            if m:
                key = name if name == "video_frame_series" else m.group(1)
                seq_vid.setdefault(key, []).append(urow.Index)
                hit = True
                break
        if hit:
            continue
        for name, rx in COUNTER_RES:
            m = rx.match(stem)
            if m:
                seq_ctr.setdefault((urow.source, name), []).append((int(m.group(1)), urow.Index))
                break
    for key, items in seq_ts.items():
        for c in chain(sorted(items), SESSION_GAP_S, maxlen=40 if key[0] != "ptd" else 999):
            for u in c[1:]:
                glink(c[0], u, "capture session (timestamp)")
    for key, items in seq_ctr.items():
        for c in chain(sorted(items), COUNTER_GAP):
            for u in c[1:]:
                glink(c[0], u, f"numbered sequence ({key[1]})")
    for key, items in seq_vid.items():
        for u in items[1:]:
            glink(items[0], u, f"same video ({key})")
    U["group_raw"] = gu.labels()
    gid = {g: f"G{k:05d}" for k, g in enumerate(pd.unique(U.group_raw))}
    U["group_id"] = U.group_raw.map(gid)
    U["group_reasons"] = [";".join(sorted(gwhy.get(i, []))) for i in range(len(U))]
    U["n_boxes"] = U.boxes.map(len)
    for c, name in UNIFIED_NAMES.items():
        U[f"n_{name}"] = U.boxes.map(lambda b, c=c: sum(1 for x in b if x[0] == c))
    U["boxes_json"] = U.boxes.map(
        lambda b: json.dumps([[int(c), round(x, 6), round(y, 6), round(w, 6), round(h, 6)] for c, x, y, w, h in b])
    )
    U.drop(columns=["boxes"]).to_csv(WORK_DIR / "units.csv", index=False)
    M.to_csv(WORK_DIR / "unit_members.csv", index=False)
    pd.DataFrame(dup_rows).to_csv(REPORTS_DIR / "duplicate_report.csv", index=False)
    pd.DataFrame(invalid).to_csv(REPORTS_DIR / "invalid_annotations.csv", index=False)

    gs = U.groupby("group_id").size()
    log.info("leakage groups: %d  (largest %s)", len(gs), gs.sort_values().tail(5).to_dict())
    log.info("orientation flags (review): %d", U.flag_orientation.fillna(False).sum())
    log.info(
        "flags: blur=%d lowres=%d sideways=%d reoriented=%d manual_excluded=%d",
        U.flag_blur.sum(),
        U.flag_lowres.sum(),
        U.flag_sideways.sum(),
        (U.t != 0).sum(),
        (U.excluded_reason != "").sum(),
    )
    log.info("member status: %s", M.status.value_counts().to_dict())


SEMANTIC_NOTES = {
    ("otc", 0): "verified: trunk stem below crown (polygons -> tight bbox); dataset contains no crown class",
    ("opp", 0): "verified: complete fresh fruit bunches",
    ("opp", 1): "verified: male inflorescence (flower)",
    ("opp", 2): "verified: individual frond petiole/rachis (not crown); polygons -> bbox",
    ("opp", 3): "verified: trunk",
    ("upd", 2): "verified: male inflorescence, consistent with Dataset 2",
    ("upd", 3): "verified: individual fronds (not whole crown)",
    ("upd", 4): "verified visually: complete FFB bunches (on-tree and harvested), NOT loose fruitlets -> ffb",
    ("upd", 5): "verified: single palm tree (mostly young/immature, ground level); labelled in a subset of images only",
    ("upd", 6): "verified: trunk",
    ("ptd", 0): "verified: FFB bunches",
    ("ptd", 1): "verified: whole tree (crown centre + trunk); labelled in 7/37 source images only",
    ("ptd", 2): "verified: trunk",
}

if __name__ == "__main__":
    main()
