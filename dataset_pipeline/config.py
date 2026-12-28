"""Central configuration for the unified Oil Palm YOLO26 dataset pipeline.

All paths, class definitions and source-class mappings live here so every
pipeline stage uses exactly the same definitions.
"""

import csv
from pathlib import Path

SEED = 20261121

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = PROJECT_ROOT / "DATASETS"
OUTPUT_ROOT = DATASETS_ROOT / "UNIFIED_PALM_YOLO26"
REPORTS_DIR = OUTPUT_ROOT / "reports"
VIS_DIR = OUTPUT_ROOT / "visualizations"
OWN_PHOTOS_DIR = DATASETS_ROOT / "palm_images"  # untouched originals of our own field photos (stage s04)
WORK_DIR = Path(__file__).resolve().parent / "work" / "v1"  # intermediate artefacts (git-ignored)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# --- final classes ---
UNIFIED_NAMES = {0: "trunk", 1: "ffb", 2: "frond", 3: "flower", 4: "palm_tree"}

# --- sources ---
# key -> folder name, short prefix used in output filenames, original names
SOURCES = {
    "otc": {
        "folder": "Oilpalm-Trunk-Crown",
        "label": "Dataset 1: Oilpalm-Trunk-Crown",
        "names": ["Trunk"],
        # Roboflow export applied 3x augmentation (v-flip, brightness, blur,
        # salt&pepper) -> copies of one source image must stay together.
        "roboflow_augmented": True,
    },
    "opp": {
        "folder": "oil-palm-plantation-dataset",
        "label": "Dataset 2: Oil Palm Plantation Dataset",
        "names": ["ffb", "flower", "frond", "trunk"],
        "roboflow_augmented": False,
    },
    "upd": {
        "folder": "Unified-Palm-Dataset",
        "label": "Dataset 3: Unified-Palm-Dataset",
        "letterboxed": True,  # "Fit (white edges)" to 512x512
        "names": ["car", "human", "palm flower", "palm frond", "palm fruit", "palm tree", "palm trunk"],
        "roboflow_augmented": False,
    },
    "ptd": {
        "folder": "Palm_Tree_Detection",
        "label": "Dataset 4: Palm_Tree_Detection (own dataset)",
        "letterboxed": True,  # "Fit (black edges)" to 640x640
        "names": ["ffb", "palm_tree", "trunk"],
        # Roboflow export applied 3x augmentation (h-flip, rotation +-10,
        # brightness, exposure).
        "roboflow_augmented": True,
    },
}

# Original class id -> unified id.  None = excluded (documented in reports).
# Every mapping was checked visually; the evidence is in reports/class_mapping.csv.
CLASS_MAP = {
    "otc": {0: 0},  # Trunk -> trunk
    "opp": {0: 1, 1: 3, 2: 2, 3: 0},  # ffb, flower, frond, trunk
    "upd": {0: None, 1: None, 2: 3, 3: 2, 4: 1, 5: 4, 6: 0},
    "ptd": {0: 1, 1: 4, 2: 0},  # ffb, palm_tree, trunk
}

EXCLUDED_CLASS_REASON = {
    ("upd", 0): "car: irrelevant to oil-palm detection",
    ("upd", 1): "human: irrelevant to oil-palm detection",
}

# --- quality thresholds ---
MIN_BOX_PIXELS = 2.0  # boxes thinner than this (px, in stored image) are degenerate
MIN_IMAGE_SIDE = 160  # content region smaller than this -> low-resolution flag
BLUR_VAR_THRESHOLD = 15.0  # Laplacian variance (on 512px content) below -> "extremely blurred" flag

SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}

# --- manual review decisions ---
# rep_uid -> reason. Filled in after visual review of flagged images
# (work/review/*.jpg) so that every exclusion is explicit and reproducible.
MANUAL_EXCLUDE: dict[str, str] = {}

# rep_uid -> dihedral index to apply (overrides automatic upright detection)
ORIENTATION_OVERRIDE: dict[str, int] = {
    "otc__oilpalm_t-96-_jpg.rf.2e5654324108c79b5ab573a25c4ad0a0": 6,  # oilpalm_t-96: classifier chose t=0 (p=0.875); visually verified
    "otc__oilpalm_t-97-_jpg.rf.4d2a0e9c6e362ab47d512a900fb3ef45": 6,  # oilpalm_t-97: classifier chose t=0 (p=0.377); visually verified
    "otc__oilpalm_t-141-_jpg.rf.1614fd2e11045d3662b0db7d0752da8f": 0,  # oilpalm_t-141: classifier chose t=6 (p=0.788); visually verified
    "otc__oilpalm_t-144-_jpg.rf.30b17c502485af3ed56917f4c0d304ec": 0,  # oilpalm_t-144: classifier chose t=6 (p=0.577); visually verified
    "otc__oilpalm_t-145-_jpg.rf.16ba49e91236b928d88628cfbbe0f402": 0,  # oilpalm_t-145: classifier chose t=6 (p=0.3); visually verified
}

# Every orientation decision that was visually verified (all Oilpalm-Trunk-Crown
# images + every re-oriented image) is authoritative; the classifier is only a
# fallback for images not in this file.
VERIFIED_ORIENTATIONS = Path(__file__).parent / "verified_orientations.csv"
if VERIFIED_ORIENTATIONS.exists():
    with open(VERIFIED_ORIENTATIONS, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ORIENTATION_OVERRIDE.setdefault(row["rep_uid"], int(row["dihedral_t"]))
