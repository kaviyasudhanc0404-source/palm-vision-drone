"""Render the final image for a curated unit (crop -> denoise -> orientation)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from dataset_pipeline.core.common import DIHEDRAL, read_image


def remove_salt_pepper(img: np.ndarray) -> np.ndarray:
    """Selective median: replace only isolated near-black / near-white outlier
    pixels (Roboflow salt&pepper augmentation); all other pixels untouched."""
    med = cv2.medianBlur(img, 3)
    diff = np.abs(img.astype(np.int16) - med.astype(np.int16)).max(2)
    dark = (img.min(2) < 35) & (img.max(2) < 60)
    bright = (img.max(2) > 225) & (img.min(2) > 200)
    mask = (diff > 60) & (dark | bright)
    out = img.copy()
    out[mask] = med[mask]
    return out


def parse_crop(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
        return None
    if isinstance(v, str):
        return tuple(int(x) for x in v.strip("()[] ").split(","))
    return tuple(int(x) for x in v)


def render_unit(row) -> np.ndarray:
    img = read_image(Path(row.image_path))
    if img is None:
        raise OSError(f"cannot read {row.image_path}")
    crop = parse_crop(row.crop)
    if crop is not None:
        x0, y0, x1, y1 = crop
        img = img[y0:y1, x0:x1]
    if bool(row.sp_clean):
        img = remove_salt_pepper(img)
    t = int(row.t)
    if t:
        img = np.ascontiguousarray(DIHEDRAL[t][0](img))
    return img


def unit_needs_reencode(row) -> bool:
    return parse_crop(row.crop) is not None or bool(row.sp_clean) or int(row.t) != 0 or row.source == "ptd"


def unit_boxes(row):
    return [tuple(b) for b in json.loads(row.boxes_json)]
