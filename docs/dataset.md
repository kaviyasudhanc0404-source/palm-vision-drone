# Dataset

Five classes, chosen so that **any visible part** of a palm counts as "palm found" when the drone
flies alongside the trees:

| id | class | what is boxed |
|---|---|---|
| 0 | `trunk` | the stem |
| 1 | `ffb` | fresh fruit bunch |
| 2 | `frond` | leaf |
| 3 | `flower` | inflorescence |
| 4 | `palm_tree` | the whole tree, or the trunk with the crown base |

## v1: `UNIFIED_PALM_YOLO26`

v1 merges four public and in-house sources: Oilpalm-Trunk-Crown, Oil Palm Plantation Dataset,
Unified-Palm-Dataset and our own field photos. The merge handles the following:

* **Class mapping.** Source labels map to the five classes. `car` and `human` are dropped and
  the drop is documented.
* **Duplicates.** Roboflow exports contain 3× augmented copies, and the same photo also appears
  rotated, flipped or re-encoded. Duplicates are found with an orientation-invariant perceptual
  hash plus 256 px intensity and edge correlation. Each photo is kept once, in its best copy.
* **Orientation repair.** Some copies are stored sideways or upside down. A small "which way is
  up" classifier finds them, together with a reviewed list of decisions
  (`verified_orientations.csv`).
* **Label repair.**
  * Some rotated copies carried the boxes of the unrotated photo. They are found by comparing
    duplicate copies and fixed by SIFT registration.
  * Classes labelled only on a dropped copy are transferred onto the kept copy.
* **Letterbox removal and de-noising** of Roboflow "fit" exports.
* **Leakage-free split.**
  * Near-duplicates, video frames, capture sessions (EXIF time) and numbered photo sequences
    form groups.
  * Each group goes to exactly one split.
  * The 80/10/10 split is iteratively stratified by class, box count and source.
* **Train-only augmentation** for the scarce `flower` class.

## v2: `UNIFIED_PALM_YOLO26_V2`

v2 is v1, byte-identical and with the same splits, plus the `palm_tree` class of three more
datasets:

| source | class used | images added | note |
|---|---|---|---|
| Oil palm v1 | `palm-tree` | 0 | all 2,409 palm images are the same photos already in v1 |
| large-tree-dataset v2 | `oil_palm` | 211 | mature plantation palms, side view |
| medium-tree-dataset v2 | `sawit` | 25 | stretched to 512×512 by the exporter |

Processing of the new images:

* **Collapse augmented copies.** Each Roboflow 3× augmented set is reduced to one copy.
* **Avoid rotated copies.** The rotated copies have black corner wedges and enlarged boxes, so the
  unrotated copy is kept. If only a rotated copy exists, it is rotated back and its boxes are
  shrunk exactly.
* **Clean up.** Salt-and-pepper noise is removed and the long side is limited to 1280 px.
* **Oversample.** Each new train image gets one box-exact augmented variant, because mature
  palms are the view v1 lacked.

| split | images | trunk | ffb | frond | flower | palm_tree |
|---|---|---|---|---|---|---|
| train | 4,106 | 4,884 | 2,893 | 3,771 | 345 | 2,976 |
| val | 471 | 481 | 268 | 339 | 8 | 308 |
| test | 463 | 608 | 297 | 441 | 18 | 309 |

`palm_tree` boxes grow from 2,603 to 3,593, about 20 % of the training boxes.

## Ripeness classifier: `Ripeness_Dataset`

The second model grades the bunches the detector finds. It is an image classifier, trained on
whole-bunch images in the Ultralytics folder layout (`<split>/<class>/*.jpg`):

| class | train | val | test |
|---|---|---|---|
| `unripe` | 154 | 33 | 33 |
| `underripe` | 154 | 33 | 33 |
| `ripe` | 154 | 33 | 33 |
| `overripe` | 154 | 33 | 33 |
| `emptybunch` | 154 | 33 | 33 |
| **total** | **770** | **165** | **165** |

The images are Roboflow classification exports, collected and sorted into the five classes by hand
(220 per class), then split at random per class (seed 42). Most are square, 224 to 640 px.

Limitations:

* The split is per image, not per photo. 29 of the 330 val/test images come from a photo that also
  has a copy in train (16 are byte-identical), so the test accuracy is somewhat optimistic.
* The images are close-ups of bunches, mostly harvested. Bunches on the tree, seen from a drone, are
  smaller, often backlit and partly hidden by fronds.

## Automated validation

Each build ends with checks that must all pass. v2 runs 15 of them:

* images and labels pair up;
* every label parses and has valid coordinates;
* no empty files;
* v1 files are byte-identical in v2;
* augmented images appear only in train;
* each leakage group sits in one split;
* Ultralytics `verify_image_label` and `check_det_dataset` pass with no warnings;
* every class is present in every split;
* a perceptual-hash scan finds no near-duplicate across splits.

The reports (`reports/*.csv`, `final_report*.txt`) and the charts and sample sheets
(`visualizations/`) are written next to the dataset.

## Known limitations

* `palm_tree` is drawn two ways: the whole tree in v1, and the trunk plus crown base in the
  large- and medium-tree sources.
* Some sources label only part of each image. Background palms, and trunks inside `palm_tree`
  boxes, are sometimes unlabelled.
* Rotation augmentations under about 2° cannot be detected, so a few images keep a thin dark
  edge.
* There is no drone footage in the training data yet. Fine-tuning on our own drone frames is the
  next step.

Rebuild the detection datasets with `python -m dataset_pipeline v1` or `v2`. See
[`dataset_pipeline/README.md`](../dataset_pipeline/README.md).
