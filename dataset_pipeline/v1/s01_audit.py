"""Stage 01 - Inventory & audit of the four source datasets (read-only).

Outputs
  work/v1/inventory.csv      one row per source image file
  work/v1/annotations.csv    one row per source label row (after polygon->bbox)
  reports/dataset_audit.csv per dataset x split summary
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_pipeline.config import CLASS_MAP, MIN_BOX_PIXELS, REPORTS_DIR, SOURCES, WORK_DIR
from dataset_pipeline.core.common import (
    content_box,
    file_md5,
    get_logger,
    iter_source_images,
    lp,
    orphan_labels,
    parse_label_file,
    perceptual_hashes,
    quality_metrics,
    read_image,
    source_stem,
    validate_box,
)

log = get_logger("audit", WORK_DIR / "pipeline.log")


def audit_one(args):
    key, split, img_path, lbl_path = args
    rec = {
        "source": key,
        "orig_split": split,
        "file": img_path.name,
        "image_path": str(img_path),
        "label_path": str(lbl_path),
        "stem": source_stem(img_path.name),
        "readable": False,
    }
    ann = []
    try:
        rec["bytes"] = Path(lp(img_path)).stat().st_size
        rec["md5"] = file_md5(img_path)
    except OSError as e:
        rec["error"] = str(e)
        return rec, ann, None
    img = read_image(img_path)
    thumb = None
    if img is None:
        rec["error"] = "unreadable/corrupted image"
    else:
        h, w = img.shape[:2]
        # Only the Roboflow "Fit" exports are letterboxed; stretched exports
        # use the full frame (avoids treating white sky as padding).
        cb = content_box(img) if SOURCES[key].get("letterboxed") else (0, 0, w, h)
        phs, dh, thumb, cb = perceptual_hashes(img, cb)
        blur, mean, std = quality_metrics(img, cb)
        rec.update(
            readable=True,
            width=w,
            height=h,
            **{f"ph{t}": f"{v:016x}" for t, v in enumerate(phs)},
            dhash=f"{dh:016x}",
            cx0=cb[0],
            cy0=cb[1],
            cx1=cb[2],
            cy1=cb[3],
            content_w=cb[2] - cb[0],
            content_h=cb[3] - cb[1],
            blur_var=round(blur, 2),
            brightness=round(mean, 2),
            contrast=round(std, 2),
        )
    pl = parse_label_file(lbl_path)
    rec["label_exists"] = pl.exists
    rec["label_empty"] = pl.empty
    rec["n_rows"] = len(pl.rows) + len(pl.errors)
    rec["n_malformed"] = len(pl.errors)
    for ln, reason, raw in pl.errors:
        ann.append(
            {
                "source": key,
                "file": img_path.name,
                "line": ln,
                "orig_cls": None,
                "kind": "malformed",
                "valid": False,
                "reason": reason,
                "raw": raw[:200],
            }
        )
    W, H = (rec.get("width") or 640), (rec.get("height") or 640)
    for r in pl.rows:
        if r.cls not in CLASS_MAP[key]:
            ann.append(
                {
                    "source": key,
                    "file": img_path.name,
                    "line": r.line_no,
                    "orig_cls": r.cls,
                    "kind": r.kind,
                    "valid": False,
                    "reason": "class id not in data.yaml",
                    "xc": r.xc,
                    "yc": r.yc,
                    "w": r.w,
                    "h": r.h,
                }
            )
            continue
        ok, reason, fr = validate_box(r, W, H, MIN_BOX_PIXELS)
        row = {
            "source": key,
            "file": img_path.name,
            "line": r.line_no,
            "orig_cls": r.cls,
            "kind": r.kind,
            "valid": ok,
            "reason": reason,
        }
        b = fr if ok else r
        row.update(xc=b.xc, yc=b.yc, w=b.w, h=b.h)
        ann.append(row)
    return rec, ann, thumb


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    orphans = []
    for key in SOURCES:
        items = list(iter_source_images(key))
        log.info("%s: %d image files", SOURCES[key]["folder"], len(items))
        jobs += [(key, s, i, l) for s, i, l in items]
        orphans += [(key, s, p) for s, p in orphan_labels(key)]
    recs, anns, thumbs = [], [], []
    with ProcessPoolExecutor() as ex:
        for k, (rec, ann, th) in enumerate(ex.map(audit_one, jobs, chunksize=32)):
            recs.append(rec)
            anns += ann
            thumbs.append(th if th is not None else np.zeros((48, 48), np.uint8))
            if (k + 1) % 1000 == 0:
                log.info("  audited %d / %d", k + 1, len(jobs))
    inv = pd.DataFrame(recs)
    for c in ("readable", "label_exists", "label_empty"):
        inv[c] = inv[c].astype("boolean").fillna(False).astype(bool)
    if "error" in inv:
        log.warning("images with errors: %d", inv.error.notna().sum())
    inv.insert(0, "uid", inv["source"] + "__" + inv["file"].str.replace(r"\.[^.]+$", "", regex=True))
    an = pd.DataFrame(anns)
    an.insert(0, "uid", an["source"] + "__" + an["file"].str.replace(r"\.[^.]+$", "", regex=True))
    inv.to_csv(WORK_DIR / "inventory.csv", index=False)
    np.save(WORK_DIR / "thumbs48.npy", np.stack(thumbs))  # row-aligned with inventory.csv
    an.to_csv(WORK_DIR / "annotations.csv", index=False)
    pd.DataFrame(orphans, columns=["source", "split", "label_path"]).to_csv(WORK_DIR / "orphan_labels.csv", index=False)

    # ---------------- summary per dataset/split
    rows = []
    for (key, split), g in list(inv.groupby(["source", "orig_split"])) + [
        ((k, "ALL"), inv[inv.source == k]) for k in SOURCES
    ]:
        a = an[an.uid.isin(g.uid)]
        dims = g.dropna(subset=["width"]).apply(lambda r: f"{int(r.width)}x{int(r.height)}", axis=1)
        row = {
            "dataset": SOURCES[key]["folder"],
            "key": key,
            "split": split,
            "images": len(g),
            "unique_source_stems": g.stem.nunique(),
            "unreadable_images": int((~g.readable).sum()),
            "missing_label_files": int((~g.label_exists).sum()),
            "empty_label_files": int(g.label_empty.sum()),
            "label_rows": int(len(a)),
            "bbox_rows": int((a.kind == "bbox").sum()),
            "polygon_rows": int((a.kind == "polygon").sum()),
            "malformed_rows": int((a.kind == "malformed").sum()),
            "invalid_rows": int((~a.valid).sum()),
            "image_dims": "; ".join(f"{d}:{n}" for d, n in dims.value_counts().head(5).items()),
            "letterboxed_images": int(((g.content_w < g.width - 2) | (g.content_h < g.height - 2)).sum()),
            "orphan_label_files": sum(1 for o in orphans if o[0] == key and (split == "ALL" or o[1] == split)),
            "roboflow_augmented_export": SOURCES[key]["roboflow_augmented"],
        }
        names = SOURCES[key]["names"]
        for cid, n in a[a.valid].orig_cls.value_counts().sort_index().items():
            row[f"cls{int(cid)}:{names[int(cid)]}_boxes"] = int(n)
            row[f"cls{int(cid)}:{names[int(cid)]}_images"] = int(a[a.valid & (a.orig_cls == cid)].uid.nunique())
        rows.append(row)
    summ = pd.DataFrame(rows).sort_values(["key", "split"])
    summ.to_csv(REPORTS_DIR / "dataset_audit.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(summ.T.to_string())


if __name__ == "__main__":
    main()
