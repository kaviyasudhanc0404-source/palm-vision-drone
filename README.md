# Palm Tree Angle Detection & FFB Ripeness

**Side-view drone video of an oil palm plantation in, annotated video out: every palm part is detected
with YOLO26, the vertical and horizontal angle from the camera to the target palm is measured, and every
fresh fruit bunch (FFB) is graded and counted by ripeness.**

[![CI](https://github.com/kaviyasudhanc0404-source/palm-vision-drone/actions/workflows/ci.yml/badge.svg)](https://github.com/kaviyasudhanc0404-source/palm-vision-drone/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLO26](https://img.shields.io/badge/Ultralytics-YOLO26-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5-5C3EE8?logo=opencv&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

<p align="center">
  <img src="docs/assets/demo_ripeness.jpg" width="820" alt="HUD output: palm parts, target angles and FFB ripeness counts">
</p>

The drone flies **alongside** the plantation rows. Every frame goes through the same steps:

1. **Detect** palm parts (`trunk`, `ffb`, `frond`, `flower`, `palm_tree`) with a YOLO26 detector. Any
   visible part means a palm is in view, even when the whole tree does not fit in the frame.
2. **Track** them across frames (ByteTrack) and lock onto one target palm.
3. **Measure** the angle from the camera to that palm:
   * **vertical**: 0° on the horizon, `+` above, `−` below, up to ±90°;
   * **horizontal**: 0° straight ahead, `+` right, `−` left.

   The camera's own tilt comes from the drone's gimbal telemetry.
4. **Grade every bunch.** Each `ffb` box is cropped and graded by a YOLO26 classifier as
   `unripe`, `underripe`, `ripe`, `overripe` or `empty bunch`. A tracked bunch keeps one grade (the
   average over all frames it was seen in) and is **counted once**.
5. **Estimate its weight.** The bunch is measured against the trunk of its own tree, which is at
   the same distance from the camera. That size gives an estimated weight and a size class
   (Small / Medium / Large), and the weights of all counted bunches are added up.
6. **Render** an on-screen overlay (HUD): X/Y angle scales aligned to the image, the horizon line, the
   target reticle, bunches coloured by ripeness and a live count per grade. The video is exported as
   H.264, ready to share.

---

## Results

### Palm-part detector (YOLO26s)

Trained on the v1 dataset (4,605 images, 640 px). Scores on the held-out **test** split
(444 images, 1,627 boxes):

| class | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| palm_tree | 0.952 | 0.906 | **0.931** | 0.459 |
| ffb | 0.745 | 0.704 | 0.778 | 0.423 |
| trunk | 0.818 | 0.607 | 0.776 | 0.388 |
| frond | 0.765 | 0.771 | 0.775 | 0.461 |
| flower | 0.804 | 0.333 | 0.409 | 0.167 |
| **all** | **0.817** | **0.664** | **0.734** | **0.380** |

Inference takes 8.4 ms per image on a T4 GPU. Curves and confusion matrices:
[`RUNS/palm_yolo26_run/`](RUNS/palm_yolo26_run).

### FFB ripeness classifier (YOLO26s-cls, 224 px)

Trained on 770 bunch images (154 per class). Scores on the **test** split (165 images, 33 per class):

| grade | precision | recall | F1 |
|---|---|---|---|
| unripe | 1.000 | 1.000 | 1.000 |
| underripe | 1.000 | 1.000 | 1.000 |
| ripe | 1.000 | 1.000 | 1.000 |
| overripe | 1.000 | 0.939 | 0.969 |
| empty bunch | 0.943 | 1.000 | 0.971 |
| **top-1 accuracy** | | | **0.988** |

Both mistakes were overripe bunches graded as empty, one stage off. The test images are close-ups of
mostly harvested bunches, and a few share their source photo with a training image, so expect lower
accuracy on bunches still on the tree (see [`docs/dataset.md`](docs/dataset.md)). Curves and
confusion matrix: [`RUNS/ripeness_dataset_run/`](RUNS/ripeness_dataset_run).

<p align="center">
  <img src="RUNS/palm_yolo26_run/results.png" width="49%" alt="detector training curves">
  <img src="RUNS/ripeness_dataset_run/test_confusion_matrix.png" width="36%" alt="ripeness test confusion matrix">
</p>

---

## How it works

```mermaid
flowchart LR
    V[Drone video] --> D[YOLO26 detector<br/>trunk · ffb · frond · flower · palm_tree]
    D --> T[ByteTrack]
    T --> S[Target selection<br/>class priority · size · centre · hold]
    TEL[Gimbal pitch<br/>DJI .SRT / flight-log CSV / fixed] --> G
    S --> G[Pinhole camera model<br/>pixel → vertical / horizontal angle]
    T -->|ffb boxes| C[Square crop → YOLO26-cls<br/>ripeness per frame]
    C --> R[Per-track average grade<br/>count each bunch once]
    T -->|ffb + trunk boxes| W[Bunch ÷ trunk width<br/>→ estimated kg]
    W --> R
    G --> H[HUD renderer]
    R --> H
    H --> O[H.264 video + CSV + JSON + charts]
```

**Angle model.** The focal length comes from the camera's diagonal field of view. The ray through
the target pixel is rotated by the gimbal pitch into a level frame:

```
vertical   = atan2(up, sqrt(forward² + right²))
horizontal = atan2(right, forward)
```

So a level camera with the palm in the image centre reads **0°**, and a camera tilted up 30° reads
**+30°**. The full derivation, assumptions and tests are in
[`docs/angle_geometry.md`](docs/angle_geometry.md).

**Target selection.**
* Parts are ranked by class priority: `palm_tree > trunk > ffb > frond > flower`, then by size and
  distance to the centre.
* The target is kept while its track id lives, and held for 1 s if it briefly disappears, so the
  reading does not jump between trees.
* Boxes are smoothed per track, so the overlay stays steady.

**Ripeness grading and counting.**
* Every `ffb` box at least 24 px wide is cut out as a square crop with 10 % context and classified.
* A bunch's grade is the **mean of the class probabilities** over all frames of its track, so one
  blurry or backlit frame cannot flip it.
* A bunch is **counted once**, after it has been tracked for 3 frames; one-frame false detections
  never reach the totals.
* FFB detector scores flicker from frame to frame. Weak boxes (down to 0.10) are therefore passed to
  ByteTrack, which uses them only to keep an existing track alive. This keeps one bunch on one id
  instead of being counted again after every dip.

**Bunch weight estimate.**
* A camera has no depth. A small bunch near the drone and a large one far away can have the same
  box, so the pixel size alone says little.
* A bunch hangs at the top of its own trunk, at about the same distance from the camera, so the
  **bunch box width divided by the trunk box width** does not change when the drone moves closer or
  farther away. The trunk is the ruler.
* The ratio of a tracked bunch is the **median over its frames**, so a frond that briefly hides
  part of it does not shrink it. Boxes cut by the frame edge are skipped. A trunk that fills the
  whole frame height is skipped too, because the camera sees it from its foot and its width is
  that of the near part.
* The ratio is mapped to kilograms, linearly between these points:

  | bunch ÷ trunk width | ≤ 0.12 | 0.20 | 0.30 | ≥ 0.45 |
  |---|---|---|---|---|
  | estimated weight | 5 kg | 10 kg | 15 kg | 25 kg (cap) |

  This gives **Small 5–9.9 kg, Medium 10–14.9 kg and Large 15–25 kg**. In our test videos the
  typical bunch measures 0.25–0.28, so it lands at 12–14 kg. That is in line with published average
  bunch weights for tenera palms: about 8 kg on young palms and 16.6 kg on mature ones
  ([Thai Agric. Research](https://li01.tci-thaijo.org/index.php/thaiagriculturalresearch/article/view/259686),
  [hybrid trial](https://li01.tci-thaijo.org/index.php/thaiagriculturalresearch/article/view/263575)).
* A bunch with no usable trunk beside it gets 12.5 kg and the size class **Not sized**
  (`size_source = default` in the CSV). Empty bunches are counted but not weighed.
* The ripeness card shows how many bunches fell in each size class (Small / Medium / Large / Not
  sized) under the total weight, so it is clear which part of the total was measured and which
  part is the default weight.
* This is an **estimate**, roughly ±30 % per bunch; totals over many bunches are steadier. To
  calibrate it, weigh some bunches seen in a video (or compare with a weighbridge ticket) and pass
  your own scale with `--weight-scale`.

---

## Quick start

```bash
git clone https://github.com/kaviyasudhanc0404-source/palm-vision-drone.git
cd palm-vision-drone
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Both trained models are included (`RUNS/*/weights/best.pt`).

### Run on a video

```bash
python -m palm_angle videos/my_flight.mp4
```

| option | meaning |
|---|---|
| `--camera-pitch 25` | fixed gimbal tilt in degrees (0 level, + up, − down) |
| `--telemetry flight.SRT` / `.csv` | per-frame gimbal pitch; a DJI `.SRT` next to the video is used automatically |
| `--dfov 82` | diagonal field of view of the camera (spec sheet) |
| `--stride 2` | process every 2nd frame (faster on CPU) |
| `--start 30 --max-frames 300` | process a part of the video |
| `--target-point top` | measure to the crown instead of the box centre |
| `--no-ripeness` | angles only, without ripeness grading |
| `--min-bunch-frames 3` | frames a bunch must be tracked before it is counted |
| `--weight-scale 0.12:5,0.2:10,0.3:15,0.45:25` | bunch/trunk width ratio → kg (calibrate with weighed bunches) |
| `--default-bunch-kg 12.5` | weight of a bunch with no trunk to compare with |
| `--no-weight` | no bunch weight estimate |
| `--max-side 1920 --crf 18` | output resolution and H.264 quality |
| `--show` | live preview window |
| `--model`, `--ripeness-model` | other detector / classifier weights (`.pt` or `.onnx`) |

It also works on a single image (`python -m palm_angle photo.jpg`) or a webcam (`python -m palm_angle 0`).

### Outputs (`outputs/<video>/`)

| file | content |
|---|---|
| `<video>_angles.mp4` | annotated H.264 video |
| `<video>_frames.csv` | one row per frame: camera pitch, target, vertical and horizontal angle |
| `<video>_detections.csv` | one row per detection with its own angles, and the grade of each bunch |
| `<video>_bunches.csv` | one row per counted bunch: time seen, frames, grade, confidence, frame agreement, size ratio, size class, estimated weight |
| `<video>_timeline.png` | angles over time and detections per frame |
| `<video>_ripeness.png` | bunches counted per ripeness grade |
| `<video>_summary.json` | detection rate, angle statistics, ripeness counts, estimated total weight, bunches per size class, settings |

### Sample runs

Three processed videos are included in [`outputs/`](outputs), with every file listed above. The
annotated videos are re-encoded to 1280 px for the repository.

| run | length | frames with a palm | camera tilt | bunches counted |
|---|---|---|---|---|
| [`Recording 6(angle)`](outputs/Recording%206(angle)) | 69.7 s | 96.1 % | +35° (fixed) | 24 |
| [`Recording 7`](outputs/Recording%207) | 30.3 s | 93.0 % | +35° (fixed) | 135 |
| [`20261112_140318`](outputs/20261112_140318) | 33.6 s | 99.3 % | 0° (fixed) | 9 |

`20261112_140318` was processed with an earlier version, before the bunch weight estimate was added, so its
files have no weight columns.

---

## Training

| model | script (local) | notebook (Colab GPU) | dataset |
|---|---|---|---|
| palm-part detector | `python scripts/train.py` | [`NOTEBOOK/train_yolo26_colab.ipynb`](NOTEBOOK/train_yolo26_colab.ipynb) | `UNIFIED_PALM_YOLO26` |
| ripeness classifier | `python scripts/train_ripeness.py` | [`NOTEBOOK/train_ripeness_classifier_colab.ipynb`](NOTEBOOK/train_ripeness_classifier_colab.ipynb) | `Ripeness_Dataset` |

```bash
python scripts/evaluate.py --split test     # detector: per-class precision / recall / mAP
```

For the classifier, colour is the ripeness signal, so hue augmentation and RandAugment are off;
geometry (crops, flips) is augmented freely. [`NOTEBOOK/test_ripeness_video.ipynb`](NOTEBOOK/test_ripeness_video.ipynb)
runs the classifier alone on a video and shows one crop per bunch for checking by eye.

## Datasets

**Detection.** A unified 5-class dataset built reproducibly from seven public and in-house sources
by [`dataset_pipeline/`](dataset_pipeline). The pipeline handles:

* duplicate detection that works across rotations and flips;
* orientation repair;
* label repair by SIFT registration;
* leakage-free, group-aware stratified splits;
* 15 automated validation checks.

```bash
python -m dataset_pipeline v1      # UNIFIED_PALM_YOLO26    – 4,605 images
python -m dataset_pipeline v2      # UNIFIED_PALM_YOLO26_V2 – 5,040 images, +38 % palm_tree boxes
```

**Ripeness.** 1,100 bunch images, 220 per grade, split 154 / 33 / 33 per class.

See [`docs/dataset.md`](docs/dataset.md) for sources, class mapping, statistics and known limitations.

---

## Project structure

```
palm-vision-drone/
├── palm_angle/              video analysis package (python -m palm_angle)
│   ├── analyzer.py          detect → track → grade → target → angles → render → save
│   ├── detector.py          YOLO26 + ByteTrack wrapper
│   ├── ripeness.py          FFB ripeness grading and per-track counting
│   ├── weight.py            bunch size next to its trunk → estimated weight
│   ├── crops.py             square bunch crops for the classifier
│   ├── geometry.py          pinhole camera model (pixel → angles)
│   ├── telemetry.py         gimbal pitch from DJI .SRT / flight-log CSV / fixed value
│   ├── targeting.py         target selection, hold logic, box smoothing
│   ├── hud.py, drawing.py   overlay rendering
│   ├── video_io.py          frame reader, H.264 writer
│   ├── report.py            CSV, JSON summary, timeline and ripeness charts
│   └── cli.py               command line options
├── dataset_pipeline/        reproducible detection dataset builds (v1, v2)
├── scripts/                 train.py, evaluate.py, train_ripeness.py
├── NOTEBOOK/                Colab training notebooks, local ripeness video test
├── RUNS/                    trained models (best.pt) and training metrics
├── outputs/                 sample runs: annotated videos, CSV tables, charts, summaries
├── docs/                    angle geometry, dataset documentation
├── tests/                   unit tests (geometry, telemetry, targeting, HUD, ripeness, crops, weight)
├── .github/workflows/       CI: lint and tests on every push
├── DATASETS/                datasets (not tracked)
└── videos/                  input videos (not tracked)
```

## Tests

```bash
pytest              # unit tests
ruff check .        # lint
ruff format --check .
```

The same checks run on GitHub Actions for every push and pull request.

## Roadmap

- [ ] Fine-tune both models on frames from our own drone flights (no drone footage in the training data yet).
- [ ] Ripeness images of bunches on the tree, split by photo, to measure accuracy in the field.
- [ ] Unify the `palm_tree` box definition across sources and relabel missing boxes with model assistance.
- [ ] More `flower` examples (currently the weakest class, mAP50 0.41).
- [ ] Distance to the palm from the drone altitude (SRT `rel_alt`) and the vertical angle.
- [ ] Calibrate the bunch weight scale against weighed bunches / weighbridge tickets.

## License

The code in this repository is released under the [MIT License](LICENSE). It builds on
[Ultralytics YOLO26](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0;
check those terms before using the trained models commercially. The training datasets are not part
of this repository; the public sources they were built from keep their own licences.
