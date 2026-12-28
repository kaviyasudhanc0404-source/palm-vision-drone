"""Stage 10 - Final dataset quality report (reports/final_validation_report.txt)."""

from __future__ import annotations

import pandas as pd

from dataset_pipeline.config import OUTPUT_ROOT, REPORTS_DIR, SOURCES, UNIFIED_NAMES, WORK_DIR

NAMES = [UNIFIED_NAMES[i] for i in range(5)]


def main():
    A = pd.read_csv(REPORTS_DIR / "dataset_audit.csv")
    CD = pd.read_csv(REPORTS_DIR / "class_distribution.csv")
    SD = pd.read_csv(REPORTS_DIR / "source_distribution.csv")
    EX = pd.read_csv(REPORTS_DIR / "excluded_samples.csv")
    INV = pd.read_csv(REPORTS_DIR / "invalid_annotations.csv")
    U = pd.read_csv(WORK_DIR / "units.csv")
    checks = (REPORTS_DIR / "validation_checks.txt").read_text(encoding="utf-8")
    L = []
    w = L.append
    w("=" * 92)
    w("UNIFIED_PALM_YOLO26 - FINAL DATASET QUALITY REPORT")
    w("=" * 92)
    w(f"Location : {OUTPUT_ROOT}")
    w(f"Config   : {OUTPUT_ROOT / 'data.yaml'}")
    w("Classes  : " + ", ".join(f"{k}={v}" for k, v in UNIFIED_NAMES.items()))
    w("Pipeline : python -m dataset_pipeline v1 (seeded, reproducible; originals never modified)")
    w("")
    w("1-2. ORIGINAL SOURCE DATASETS")
    w(f"{'dataset':32s}{'images':>8s}{'unique src':>11s}{'label rows':>11s}{'polygons':>9s}{'empty lbl':>10s}  notes")
    for key, s in SOURCES.items():
        r = A[(A.key == key) & (A.split == "ALL")].iloc[0]
        note = "Roboflow 3x augmented export" if s["roboflow_augmented"] else ""
        w(
            f"{s['folder']:32s}{r.images:8d}{r.unique_source_stems:11d}{r.label_rows:11d}{r.polygon_rows:9d}"
            f"{r.empty_label_files:10d}  {note}"
        )
    w(f"{'TOTAL':32s}{A[A.split == 'ALL'].images.sum():8d}{'':11s}{A[A.split == 'ALL'].label_rows.sum():11d}")
    w("  (polygon rows were converted to tight axis-aligned boxes; no coordinates altered otherwise)")
    w("")
    tot = CD[CD.subset == "total"].set_index("split")
    org = CD[CD.subset == "original"].set_index("split")
    w("3-6. FINAL DATASET")
    w(f"  Usable unique images (before augmentation): {int(org.loc['ALL', 'images'])}")
    w(f"  Training-only augmented images            : {int(tot.loc['ALL', 'images'] - org.loc['ALL', 'images'])}")
    for s in ("train", "val", "test"):
        w(
            f"  {s:5s}: {int(tot.loc[s, 'images']):5d} images ({int(org.loc[s, 'images'])} original"
            f"{', ' + str(int(tot.loc[s, 'images'] - org.loc[s, 'images'])) + ' augmented' if s == 'train' else ''})"
            f"  {100 * org.loc[s, 'images'] / org.loc['ALL', 'images']:.1f}% of originals"
        )
    w("")
    w("7-8. CLASS STATISTICS (boxes = object instances; images = images containing the class)")
    w(
        f"  {'class':10s}"
        + "".join(f"{s + ' box':>11s}{s + ' img':>10s}" for s in ("train", "val", "test"))
        + f"{'orig box':>10s}{'orig img':>10s}"
    )
    for n in NAMES:
        w(
            f"  {n:10s}"
            + "".join(
                f"{int(tot.loc[s, n + '_boxes']):11d}{int(tot.loc[s, n + '_images']):10d}"
                for s in ("train", "val", "test")
            )
            + f"{int(org.loc['ALL', n + '_boxes']):10d}{int(org.loc['ALL', n + '_images']):10d}"
        )
    w(f"  images containing >=2 classes (originals): {int(org.loc['ALL', 'multi_class_images'])}")
    w("")
    w("9. SOURCE CONTRIBUTION PER CLASS (original images kept; boxes / images)")
    sall = SD[SD.split == "ALL"].set_index("source_dataset")
    for src, r in sall.iterrows():
        w(
            f"  {src:30s} images={int(r.images):5d}  "
            + "  ".join(f"{n}={int(r[n + '_boxes'])}/{int(r[n + '_images'])}" for n in NAMES)
        )
    w("  Note: all 590 oil-palm-plantation source images also exist (re-exported, letterboxed) in")
    w("  Unified-Palm-Dataset; the aspect-correct Unified copy was kept, so that content appears under it.")
    w("")
    cat = EX.category.value_counts()
    w("10. DUPLICATES")
    w(
        f"  Duplicate files removed (same photo, incl. flipped/rotated/re-cropped/re-encoded copies): "
        f"{int(cat.get('duplicate', 0))}"
    )
    w(f"  Roboflow augmented export copies collapsed to one source image: {int(cat.get('augmented export copy', 0))}")
    w(
        f"  Duplicate clusters: {int((U.n_copies > 1).sum())}; clusters spanning >1 source dataset: see duplicate_report.csv"
    )
    w(
        f"  Classes recovered from dropped copies by registration: "
        f"{int((U.transferred_labels.fillna('') != '').sum())} images (see manifest.labels_transferred_from_duplicates)"
    )
    nrep = int(U.label_repair.fillna("").str.startswith("boxes replaced").sum()) if "label_repair" in U else 0
    w(f"  Labels repaired: {nrep} kept images were source copies rotated 90/180 deg whose boxes had NOT been")
    w("  rotated with the image (Unified-Palm-Dataset export error, found after the first training run); their")
    w("  boxes were replaced by registered boxes from a correctly labelled copy (see manifest.label_repair).")
    w("")
    w("11. INVALID ANNOTATIONS")
    w(f"  Total invalid/removed rows: {len(INV)}")
    for k, v in INV.reason.str.replace(r" class=.*", "", regex=True).value_counts().items():
        w(f"    {v:4d}  {k}")
    w("  Annotations of classes car/human (Unified-Palm-Dataset) were dropped as out-of-scope (not errors).")
    w("")
    w("12. EXCLUDED SOURCE FILES")
    for k, v in cat.items():
        w(f"  {v:5d}  {k}")
    w(f"  {len(EX):5d}  TOTAL  (every file listed with reason in excluded_samples.csv)")
    ne = int(EX.source_label_file_empty.sum())
    w(f"  {ne} source files had EMPTY label files although they visibly contain trunks/palm trees. Every one")
    w("  is a second copy of a photo whose other Unified-Palm-Dataset copy IS labelled; the labelled copy was")
    w("  kept, so no unlabelled positive entered the dataset as a false negative sample.")
    w("  The dataset intentionally contains no negative (background-only) images: no source provided verified")
    w("  object-free images.")
    w("  No image was excluded for blur/resolution: the 24 blurriest and 12 lowest-resolution images")
    w("  were inspected and all remain recognisable.")
    w("")
    w("13. UNRESOLVED SEMANTIC / ANNOTATION ISSUES (require human attention)")
    for t in ISSUES:
        w("  - " + t)
    w("")
    w("14. LOCATION")
    w(f"  {OUTPUT_ROOT}")
    w("")
    w("15. AUTOMATED VALIDATION")
    w("  " + checks.replace("\n", "\n  "))
    w("")
    w("16. TRAINING (not started - dataset preparation only)")
    w(TRAINING)
    (REPORTS_DIR / "final_validation_report.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


ISSUES = [
    "PARTIAL LABEL SCHEMAS: each source labelled only its own classes. Oilpalm-Trunk-Crown images show fronds/"
    "palm trees but only trunks are labelled; Palm_Tree_Detection has no frond/flower class; many Unified images "
    "show palm trees without a palm_tree box. Unlabelled visible objects act as background and will depress "
    "recall, most strongly for palm_tree and frond. No labels were invented; re-annotation (or model-assisted "
    "pre-labelling + human review) of missing classes is the recommended next step.",
    "palm_tree DEFINITION VARIES: Unified-Palm-Dataset boxes are mostly young/immature palms at ground level and "
    "cover trunk + central crown but not the full frond spread; own-dataset boxes cover a mature tree from crown to "
    "base. Agree one definition (e.g. full visible tree incl. fronds) and harmonise.",
    "OWN DATASET (Palm_Tree_Detection) completeness: palm_tree labelled in 7/37 source images; palm-14 has a "
    "visible trunk without a trunk box (palm-13, a near-identical frame, has one); palm-41 trunk box covers only "
    "part of the trunk. Labels were recovered exactly onto the original palm_images files.",
    "frond boxes come largely from polygons of diagonal fronds; axis-aligned boxes of diagonal objects overlap "
    "heavily and are loose by nature. Consider oriented boxes (YOLO-OBB) if frond localisation matters.",
    "flower is severely under-represented: 66 unique images / 95 boxes in total (val 8, test 18 boxes), so its "
    "val/test metrics will be noisy. Collect more male-inflorescence images (target >= 500 instances).",
    "Training-only flower augmentation (4 variants per train flower image) also duplicates the other objects in those "
    "images (+652 frond, +632 ffb boxes in train). Classes remain within ~2.5x of each other except flower.",
    "DOMAIN GAP: no source contains drone/aerial imagery. Every image is ground-level, hand-held, web/stock or "
    "close-up. A model trained on this set should not be expected to work on drone views; collect and annotate "
    "drone imagery (nadir and oblique, several altitudes) before deployment. Our own field footage "
    "(2 videos + phone photos, 2026-11-12) is the closest domain: session 140318 is in train, session 140815 in test.",
    "Oilpalm-Trunk-Crown originals are not available: kept copies carry Roboflow brightness/blur augmentation "
    "(salt&pepper noise was removed, vertical flips undone after visual verification of all 262 images).",
    "palm_images/ contains 8 unannotated files (palm 2-7, 9, 10); all are byte-identical duplicates of annotated "
    "frames (palm 1, 8, 11-16), so no unique field data is left unused.",
]

TRAINING = """  from ultralytics import YOLO
  model = YOLO("yolo26s.pt")            # or yolo26n/m/l/x.pt
  model.train(
      data="DATASETS/UNIFIED_PALM_YOLO26/data.yaml",
      imgsz=640,          # aspect ratio preserved by Ultralytics letterboxing; images were NOT pre-resized
      epochs=150, batch=16, seed=0, deterministic=True,
      fliplr=0.5, flipud=0.0,          # palms are never upside-down
      degrees=5.0, scale=0.5, mosaic=1.0, hsv_h=0.01, hsv_s=0.5, hsv_v=0.3,
      cls=0.5,
  )
  model.val(data=".../data.yaml", split="test")   # final, untouched test split

  CLI: yolo detect train data=DATASETS/UNIFIED_PALM_YOLO26/data.yaml model=yolo26s.pt imgsz=640 epochs=150 flipud=0.0
  Tips: try imgsz=960/1024 if small FFB/flowers are missed (originals up to 4000 px are kept);
        report per-class mAP and per-source results (reports/manifest.csv maps every file to its source)."""

if __name__ == "__main__":
    main()
