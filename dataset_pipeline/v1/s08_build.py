"""Stage 08 - Write the unified YOLO dataset, training-only augmentation,
data.yaml and the traceability manifest.

Images that need no pixel change are copied byte-for-byte; images that were
letterbox-cropped, de-noised, re-oriented or recovered from palm_images are
re-encoded (JPEG q=95). Nothing is resized: Ultralytics letterboxes to the
training size at load time.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil

import numpy as np
import pandas as pd
import yaml

from dataset_pipeline.config import OUTPUT_ROOT, REPORTS_DIR, SEED, SOURCES, UNIFIED_NAMES, WORK_DIR
from dataset_pipeline.core.augment import augment, write_label
from dataset_pipeline.core.common import get_logger, lp, write_image
from dataset_pipeline.core.rendering import render_unit, unit_boxes, unit_needs_reencode

log = get_logger("build", WORK_DIR / "pipeline.log")
SPLITS = ["train", "val", "test"]

# Training-only augmentation policy: class -> extra variants per train image
# containing that class. Only 'flower' is severely under-represented
# (~69 train boxes vs >2000 for every other class).
AUG_POLICY = {"flower": 4}


def safe_name(source, stem, rep_uid):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", stem)[:60].strip("_")
    h = hashlib.md5(rep_uid.encode()).hexdigest()[:8]
    return f"{source}__{s}__{h}"


def main():
    U = pd.read_csv(WORK_DIR / "units.csv")
    S = pd.read_csv(WORK_DIR / "split.csv")
    U = U.merge(S[["unit_idx", "split"]], on="unit_idx", how="inner")
    M = pd.read_csv(WORK_DIR / "unit_members.csv")
    for sub in ("images", "labels"):
        d = OUTPUT_ROOT / sub
        if d.exists():
            shutil.rmtree(lp(d))
        for s in SPLITS:
            (d / s).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    manifest, dropped_rows = [], []
    for r in U.itertuples():
        base = safe_name(r.source, r.stem, r.rep_uid)
        img_out = OUTPUT_ROOT / "images" / r.split / f"{base}.jpg"
        lbl_out = OUTPUT_ROOT / "labels" / r.split / f"{base}.txt"
        if unit_needs_reencode(r):
            img = render_unit(r)
            write_image(img_out, img, 95)
            h, w = img.shape[:2]
        else:
            shutil.copyfile(lp(r.image_path), lp(img_out))
            w, h = int(r.width), int(r.height)
        boxes = unit_boxes(r)
        n, dropped = write_label(lbl_out, boxes, w, h)
        if dropped:
            dropped_rows.append({"file": img_out.name, "boxes_dropped": dropped, "reason": "box < 2px after crop/clip"})
        members = M[M.unit_idx == r.unit_idx]
        manifest.append(
            {
                "split": r.split,
                "image": f"images/{r.split}/{img_out.name}",
                "label": f"labels/{r.split}/{lbl_out.name}",
                "width": w,
                "height": h,
                "n_boxes": n,
                **{f"n_{v}": sum(1 for b in boxes if int(b[0]) == k) for k, v in UNIFIED_NAMES.items()},
                "source_dataset": SOURCES[r.source]["folder"],
                "source_key": r.source,
                "representative_uid": r.rep_uid,
                "original_image_path": r.image_path,
                "original_split": r.orig_split,
                "group_id": r.group_id,
                "duplicate_copies_merged": int(r.n_copies),
                "duplicate_member_files": ";".join(members.file.astype(str)),
                "letterbox_crop": r.crop if isinstance(r.crop, str) else "",
                "orientation_fix": r.orientation_note if isinstance(r.orientation_note, str) else "",
                "salt_pepper_cleaned": bool(r.sp_clean),
                "labels_transferred_from_duplicates": r.transferred_labels
                if isinstance(r.transferred_labels, str)
                else "",
                "label_repair": r.label_repair if isinstance(getattr(r, "label_repair", None), str) else "",
                "augmented_from": "",
                "augmentation": "",
            }
        )
        # ---------------- training-only augmentation
        if r.split == "train":
            k_aug = max([AUG_POLICY.get(UNIFIED_NAMES[int(b[0])], 0) for b in boxes] + [0])
            if k_aug:
                src = render_unit(r) if not unit_needs_reencode(r) else img
                for k in range(k_aug):
                    a_img, a_boxes, params = augment(src, boxes, rng)
                    an_ = f"{base}__aug{k + 1}"
                    write_image(OUTPUT_ROOT / "images" / "train" / f"{an_}.jpg", a_img, 95)
                    ah, aw = a_img.shape[:2]
                    na, _ = write_label(OUTPUT_ROOT / "labels" / "train" / f"{an_}.txt", a_boxes, aw, ah)
                    row = dict(manifest[-1])
                    row.update(
                        image=f"images/train/{an_}.jpg",
                        label=f"labels/train/{an_}.txt",
                        width=aw,
                        height=ah,
                        n_boxes=na,
                        augmented_from=img_out.name,
                        augmentation=json.dumps(params),
                        **{f"n_{v}": sum(1 for b in a_boxes if int(b[0]) == kk) for kk, v in UNIFIED_NAMES.items()},
                    )
                    manifest.append(row)
    man = pd.DataFrame(manifest)
    man.to_csv(REPORTS_DIR / "manifest.csv", index=False)
    if dropped_rows:
        pd.DataFrame(dropped_rows).to_csv(WORK_DIR / "build_dropped_boxes.csv", index=False)

    data = {
        "path": OUTPUT_ROOT.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {k: v for k, v in UNIFIED_NAMES.items()},
    }
    with open(OUTPUT_ROOT / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    log.info(
        "written %d images (%d augmented); split sizes %s",
        len(man),
        (man.augmented_from != "").sum(),
        man.split.value_counts().to_dict(),
    )


if __name__ == "__main__":
    main()
