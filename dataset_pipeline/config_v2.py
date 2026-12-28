"""Configuration for UNIFIED_PALM_YOLO26_V2.

V2 = the finished UNIFIED_PALM_YOLO26 (v1, kept byte-identical, same splits)
   + palm_tree images from three extra public datasets (only their palm class).

Inputs are read only: DATASETS/UNIFIED_PALM_YOLO26 and the three source folders are never modified.
"""

from __future__ import annotations

from pathlib import Path

from dataset_pipeline import config

# shared with v1
DATASETS_ROOT = config.DATASETS_ROOT
SEED = config.SEED
SPLIT_RATIOS = config.SPLIT_RATIOS
UNIFIED_NAMES = config.UNIFIED_NAMES
MIN_BOX_PIXELS = config.MIN_BOX_PIXELS
V1_ROOT = config.OUTPUT_ROOT

NEW_DATA_ROOT = DATASETS_ROOT
V2_ROOT = DATASETS_ROOT / "UNIFIED_PALM_YOLO26_V2"
V2_REPORTS = V2_ROOT / "reports"
V2_VIS = V2_ROOT / "visualizations"
V2_WORK = Path(__file__).resolve().parent / "work" / "v2"

PALM_TREE_ID = 4  # unified class id of palm_tree

# Only the listed palm class of each new source is used; every other class is dropped.
NEW_SOURCES = {
    "opv1": {
        "folder": "Oil palm.v1i.yolo26",
        "title": "Oil palm v1",
        "names": ["beath", "death", "health", "nohealth", "palm-tree"],
        "palm_class": 4,
        "roboflow_augmented": False,
        "salt_pepper": False,
        "stretched": False,
        "license": "CC BY 4.0",
        "note": "ground-level photos/video frames of young-mature palms; box = whole visible tree",
    },
    "lrg": {
        "folder": "large-tree-dataset.v2i.yolo26",
        "title": "large-tree-dataset v2",
        "names": ["oil_palm"],
        "palm_class": 0,
        "roboflow_augmented": True,
        "salt_pepper": True,
        "stretched": False,
        "license": "CC BY 4.0",
        "note": "ground-level mature plantation palms; box = trunk + crown base; Roboflow 3x export "
        "(flip, +-15 deg rotation, brightness, blur, 0.04% salt&pepper)",
    },
    "med": {
        "folder": "medium-tree-dataset.v2-medium-tree-v2.yolo26",
        "title": "medium-tree-dataset v2",
        "names": ["sawit"],
        "palm_class": 0,
        "roboflow_augmented": True,
        "salt_pepper": True,
        "stretched": True,
        "license": "MIT",
        "note": "ground-level plantation palms; box = trunk + crown base; Roboflow 3x export, "
        "stretched to 512x512, histogram-equalised, 0.5% salt&pepper",
    },
}

MAX_SIDE = 1280  # new images larger than this are downscaled (aspect kept) - training runs at 640
MIN_CONTENT_SIDE = 160  # smaller content -> excluded (low resolution)
BLACK_PAD_LEVEL = 18  # row/column whose 98th-percentile grey level is below this = black padding
MIN_PAD_CROP_FRAC = 0.03  # crop black padding only if it removes at least this share of the image
MIN_ROTATION_DEG = 1.0  # copies rotated more than this by an augmentation are avoided / rotated back
SESSION_GAP_S = 180  # photos taken within 3 min of each other = one capture session
COUNTER_GAP = 3  # IMG_0123 / WA0021 counters closer than this = one sequence
MAX_CHAIN = 40

# duplicate / near-duplicate rules (same thresholds as v1, see v1/s05_curate.py)
DUP_STRICT = {"dist": 10, "ncc": 0.85, "encc": 0.93}  # same photo (re-encoded / flipped / rotated)
NEAR_DUP = [{"dist": 10, "ncc": 0.85}, {"dist": 6, "ncc": 0.75}, {"dist": 14, "ncc": 0.92}]
