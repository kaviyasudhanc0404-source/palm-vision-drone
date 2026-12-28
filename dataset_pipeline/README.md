# dataset_pipeline

This package builds the palm-part detection datasets reproducibly from the raw source exports. Source
folders are only read and never modified.

```bash
python -m dataset_pipeline v1            # DATASETS/UNIFIED_PALM_YOLO26     (~8 min)
python -m dataset_pipeline v2            # DATASETS/UNIFIED_PALM_YOLO26_V2  (~15 min)
python -m dataset_pipeline v1 --from s05 # resume from a stage
python -m dataset_pipeline v2 --list     # list the stages
```

Each stage runs in its own process and stores its intermediate tables in `work/<build>/`
(git-ignored), so a later stage can be re-run without repeating the earlier ones.

## Layout

```
dataset_pipeline/
├── __main__.py               stage runner
├── config.py                 paths, classes, source class maps, thresholds, review decisions (v1)
├── config_v2.py              new sources and thresholds (v2)
├── verified_orientations.csv visually reviewed orientation decisions
├── core/
│   ├── common.py             label parsing, image I/O, hashing, quality metrics
│   ├── duplicates.py         orientation-invariant duplicate search (pHash + NCC)
│   ├── orientation.py        "which way is up" classifier
│   ├── derotate.py           detects and undoes Roboflow rotation augmentation
│   ├── rendering.py          crop / de-noise / re-orient a curated image
│   ├── augment.py            box-exact augmentation, YOLO label writer
│   ├── charts.py             report charts
│   └── contact_sheet.py      review contact sheets
├── v1/                       s01 … s10
└── v2/                       s01 … s03
```

## v1 stages

| stage | module | what it does |
|---|---|---|
| s01 | `s01_audit` | inventory, label parsing (polygon → bbox), perceptual hashes, audit report |
| s02 | `s02_duplicate_pairs` | duplicate candidates over the 8 rotations/flips, confirmed by 256 px NCC |
| s03 | `s03_orientation_model` | trains the up-direction classifier |
| s04 | `s04_recover_labels` | registers Roboflow copies onto the original photos and recovers their labels |
| s05 | `s05_curate` | class mapping, de-duplication, orientation, letterbox removal, leakage groups |
| s06 | `s06_transfer_labels` | transfers classes labelled only on dropped copies; repairs unrotated labels |
| s07 | `s07_split` | group-aware, stratified 80/10/10 split |
| s08 | `s08_build` | writes images and labels, `data.yaml`, manifest, train-only flower augmentation |
| s09 | `s09_validate` | automated validation, distribution reports, charts, previews |
| s10 | `s10_report` | `reports/final_validation_report.txt` |

## v2 stages

| stage | module | what it does |
|---|---|---|
| s01 | `s01_ingest` | inventory of the new sources (palm class only), rotation angle, hashes of new and v1 images |
| s02 | `s02_curate_split` | duplicates (augmented copies, photos already in v1), best copy, leakage groups, split |
| s03 | `s03_build_validate` | copies v1, writes the new images, train-only oversampling, validation, reports |

## Inputs

All inputs are expected under `DATASETS/`:

| folder | used by |
|---|---|
| `Oilpalm-Trunk-Crown`, `oil-palm-plantation-dataset`, `Unified-Palm-Dataset`, `Palm_Tree_Detection` | v1 |
| `palm_images/` (original photos of our own dataset) | v1 s04 |
| `UNIFIED_PALM_YOLO26`, `Oil palm.v1i.yolo26`, `large-tree-dataset.v2i.yolo26`, `medium-tree-dataset.v2-medium-tree-v2.yolo26` | v2 |

Every manual decision (exclusions, orientation overrides) is recorded in `config.py` and
`verified_orientations.csv`, so a re-run produces the same dataset.
