"""Square context crops around a detection box - the input of the ripeness classifier."""

from __future__ import annotations

import cv2
import numpy as np


def square_window(box_xyxy, img_w: int, img_h: int, pad: float = 0.10) -> tuple[int, int, int]:
    """Square window (x0, y0, side) around a pixel box.

    The side is the box's long side plus ``pad`` of it on each side, reduced to the image's short
    side when that is smaller (less context, but never less than the box). The window is shifted to
    stay inside the image, so the bunch is never cut and no fill is needed. Only a box longer than
    the image's short side gives a window that overflows; it stays centred and is filled later.
    """
    x1, y1, x2, y2 = map(float, box_xyxy)
    long_side = max(x2 - x1, y2 - y1)
    side = min(long_side * (1 + 2 * pad), max(long_side, min(img_w, img_h)))
    side = max(int(round(side)), 1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

    def place(c, size):
        start = c - side / 2
        if side <= size:
            start = min(max(start, 0), size - side)
        return int(round(start))

    return place(cx, img_w), place(cy, img_h), side


def square_crop(img: np.ndarray, box_xyxy, pad: float = 0.10, fill: int = 114):
    """Return (crop, window, padded). ``padded`` is True when grey fill was needed."""
    h, w = img.shape[:2]
    x0, y0, side = square_window(box_xyxy, w, h, pad)
    x1, y1 = x0 + side, y0 + side
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    crop = img[cy0:cy1, cx0:cx1]
    padded = (cx0, cy0, cx1, cy1) != (x0, y0, x1, y1)
    if padded:
        crop = cv2.copyMakeBorder(
            crop, cy0 - y0, y1 - cy1, cx0 - x0, x1 - cx1, cv2.BORDER_CONSTANT, value=(fill, fill, fill)
        )
    return crop, (x0, y0, side), padded
