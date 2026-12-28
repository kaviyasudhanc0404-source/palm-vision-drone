"""Stage 01 (v2) - Inventory of the new palm-tree sources and of the v1 dataset.

For every image of the three new palm-tree sources:
  readability, size, md5, black-padding box, rotation-copy indicator (pure-black
  pixels), salt&pepper level, sharpness, 8 dihedral pHashes + dHash + 48px thumb,
  and the label file (polygons -> boxes). Only rows of the source's palm class are
  kept (as class 4 palm_tree); all other classes are counted and dropped.
For every original (non-augmented) image of v1: hashes + thumb, for de-duplication
against the new images.

Outputs (work/v2/): inventory.csv, thumbs48.npy, new_annotations.csv
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from dataset_pipeline.config import IMAGE_EXTS
from dataset_pipeline.config_v2 import (
    BLACK_PAD_LEVEL,
    MIN_BOX_PIXELS,
    MIN_PAD_CROP_FRAC,
    NEW_DATA_ROOT,
    NEW_SOURCES,
    PALM_TREE_ID,
    V1_ROOT,
    V2_WORK,
)
from dataset_pipeline.core.common import (
    file_md5,
    get_logger,
    parse_label_file,
    perceptual_hashes,
    quality_metrics,
    read_image,
    source_stem,
    validate_box,
)
from dataset_pipeline.core.derotate import estimate_angle, fill_value

log = get_logger("v2_ingest", V2_WORK / "pipeline_v2.log")


def black_pad_box(img):
    """Content box after removing edge rows/columns that are (almost) pure black
    (letterboxed video frames, screenshots). Not symmetric: real bars can be one-sided."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    rows = np.percentile(g, 98, axis=1) < BLACK_PAD_LEVEL
    cols = np.percentile(g, 98, axis=0) < BLACK_PAD_LEVEL
    y0 = int(np.argmin(rows)) if not rows.all() else 0
    y1 = h - int(np.argmin(rows[::-1])) if not rows.all() else h
    x0 = int(np.argmin(cols)) if not cols.all() else 0
    x1 = w - int(np.argmin(cols[::-1])) if not cols.all() else w
    removed = 1 - ((x1 - x0) * (y1 - y0)) / float(w * h)
    if removed < MIN_PAD_CROP_FRAC:
        return 0, 0, w, h
    return x0, y0, x1, y1


def salt_pepper_level(img):
    med = cv2.medianBlur(img, 3)
    diff = np.abs(img.astype(np.int16) - med.astype(np.int16)).max(2)
    extreme = (img.max(2) < 60) | (img.min(2) > 200)
    return float(((diff > 60) & extreme).mean())


def hashes_record(img, cbox):
    phs, dh, thumb, cb = perceptual_hashes(img, cbox)
    rec = {f"ph{t}": f"{phs[t]:016x}" for t in range(8)}
    rec["dhash"] = f"{dh:016x}"
    return rec, thumb


def scan_new(job):
    key, split, img_path, lbl_path = job
    rec = {
        "uid": f"{key}__{img_path.stem}",
        "source": key,
        "orig_split": split,
        "file": img_path.name,
        "image_path": str(img_path),
        "label_path": str(lbl_path),
        "stem": source_stem(img_path.name),
        "is_base": False,
    }
    img = read_image(img_path)
    rec["readable"] = img is not None
    pl = parse_label_file(lbl_path)
    rec["label_exists"], rec["label_empty"] = pl.exists, pl.empty
    rec["label_errors"] = json.dumps([e[:2] for e in pl.errors])
    if img is None:
        return rec, None, []
    h, w = img.shape[:2]
    # rotation baked in by a Roboflow augmentation (fill wedges); such a copy is not padding-cropped
    aug = NEW_SOURCES[key]["roboflow_augmented"]
    angle = estimate_angle(img) if aug else 0.0
    # all four corners one flat dark value = rotation fill, even when the angle could not be measured
    corner_fill = aug and fill_value(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) is not None
    x0, y0, x1, y1 = black_pad_box(img) if abs(angle) < 1 and not corner_fill else (0, 0, w, h)
    content = img[y0:y1, x0:x1]
    rec.update(
        width=w,
        height=h,
        md5=file_md5(img_path),
        cx0=x0,
        cy0=y0,
        cx1=x1,
        cy1=y1,
        content_w=x1 - x0,
        content_h=y1 - y0,
        pad_cropped=(x1 - x0, y1 - y0) != (w, h),
        rot_angle=angle,
        corner_fill=bool(corner_fill),
        sp_level=salt_pepper_level(content),
    )
    rec["blur_var"], rec["brightness"], rec["contrast"] = quality_metrics(img, (x0, y0, x1, y1))
    hrec, thumb = hashes_record(img, (x0, y0, x1, y1))
    rec.update(hrec)
    palm_cls = NEW_SOURCES[key]["palm_class"]
    ann, other = [], {}
    for r in pl.rows:
        if r.cls != palm_cls:
            other[r.cls] = other.get(r.cls, 0) + 1
            continue
        ok, reason, fixed = validate_box(r, w, h, MIN_BOX_PIXELS)
        ann.append(
            {
                "uid": rec["uid"],
                "line": r.line_no,
                "orig_cls": r.cls,
                "cls": PALM_TREE_ID,
                "kind": r.kind,
                "valid": ok,
                "reason": reason,
                "xc": fixed.xc if ok else r.xc,
                "yc": fixed.yc if ok else r.yc,
                "w": fixed.w if ok else r.w,
                "h": fixed.h if ok else r.h,
            }
        )
    rec["n_palm_rows"] = len(ann)
    rec["n_palm_valid"] = sum(a["valid"] for a in ann)
    rec["other_class_rows"] = json.dumps(
        {NEW_SOURCES[key]["names"][c] if c < len(NEW_SOURCES[key]["names"]) else str(c): n for c, n in other.items()}
    )
    rec["n_polygons"] = sum(a["kind"] == "polygon" for a in ann)
    return rec, thumb, ann


def scan_base(job):
    split, img_path, row = job
    img = read_image(img_path)
    h, w = img.shape[:2]
    rec = {
        "uid": f"v1__{img_path.stem}",
        "source": "v1",
        "orig_split": split,
        "file": img_path.name,
        "image_path": str(img_path),
        "stem": img_path.stem,
        "is_base": True,
        "readable": True,
        "width": w,
        "height": h,
        "cx0": 0,
        "cy0": 0,
        "cx1": w,
        "cy1": h,
        "content_w": w,
        "content_h": h,
        "v1_n_palm_tree": int(row["n_palm_tree"]),
        "v1_source": row["source_dataset"],
    }
    hrec, thumb = hashes_record(img, (0, 0, w, h))
    rec.update(hrec)
    return rec, thumb, []


def main():
    V2_WORK.mkdir(parents=True, exist_ok=True)
    jobs_new = []
    for key, s in NEW_SOURCES.items():
        root = NEW_DATA_ROOT / s["folder"]
        for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for img in sorted((split_dir / "images").iterdir()):
                if img.suffix.lower() in IMAGE_EXTS:
                    jobs_new.append((key, split_dir.name, img, split_dir / "labels" / f"{img.stem}.txt"))
    man = pd.read_csv(V1_ROOT / "reports" / "manifest.csv")
    orig = man[man.augmented_from.isna()]
    jobs_base = [(r["split"], V1_ROOT / r["image"], r) for _, r in orig.iterrows()]
    log.info("scanning %d new-source images and %d v1 originals", len(jobs_new), len(jobs_base))

    recs, thumbs, anns = [], [], []
    with ProcessPoolExecutor() as ex:
        for rec, th, ann in ex.map(scan_new, jobs_new, chunksize=16):
            recs.append(rec)
            thumbs.append(th if th is not None else np.zeros((48, 48), np.uint8))
            anns += ann
        for rec, th, _ in ex.map(scan_base, jobs_base, chunksize=16):
            recs.append(rec)
            thumbs.append(th)
    inv = pd.DataFrame(recs)
    inv.to_csv(V2_WORK / "inventory.csv", index=False)
    np.save(V2_WORK / "thumbs48.npy", np.stack(thumbs))
    pd.DataFrame(anns).to_csv(V2_WORK / "new_annotations.csv", index=False)
    new = inv[~inv.is_base.astype(bool)]
    for key in NEW_SOURCES:
        q = new[new.source == key]
        log.info(
            "%-5s files=%d unreadable=%d with palm rows=%d palm rows=%d (valid %d) polygons=%d "
            "pad-cropped=%d unique stems=%d",
            key,
            len(q),
            int((~q.readable).sum()),
            int((q.n_palm_rows > 0).sum()),
            int(q.n_palm_rows.sum()),
            int(q.n_palm_valid.sum()),
            int(q.n_polygons.sum()),
            int(q.pad_cropped.eq(True).sum()),
            q.stem.nunique(),
        )


if __name__ == "__main__":
    main()
