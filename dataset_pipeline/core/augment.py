"""Box-exact training augmentation and YOLO label writing (shared by v1 and v2)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from dataset_pipeline.config import MIN_BOX_PIXELS
from dataset_pipeline.core.common import lp


def write_label(path: Path, boxes, w, h):
    lines, dropped = [], 0
    for c, xc, yc, bw, bh in boxes:
        x1, y1 = max(0.0, xc - bw / 2), max(0.0, yc - bh / 2)
        x2, y2 = min(1.0, xc + bw / 2), min(1.0, yc + bh / 2)
        if (x2 - x1) * w < MIN_BOX_PIXELS or (y2 - y1) * h < MIN_BOX_PIXELS:
            dropped += 1
            continue
        lines.append(f"{int(c)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    Path(lp(path)).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines), dropped


def augment(img, boxes, rng):
    """Realistic, label-exact augmentation. Returns (img, boxes, params)."""
    h, w = img.shape[:2]
    p = {}
    out = img
    b = np.array([bx[1:] for bx in boxes], float)
    cls = [bx[0] for bx in boxes]
    # 1) scale variation via crop that keeps every box fully inside
    x1 = (b[:, 0] - b[:, 2] / 2).min() * w
    y1 = (b[:, 1] - b[:, 3] / 2).min() * h
    x2 = (b[:, 0] + b[:, 2] / 2).max() * w
    y2 = (b[:, 1] + b[:, 3] / 2).max() * h
    s = rng.uniform(0.70, 0.95)
    cw, ch = max(int(w * s), int(x2 - x1) + 1), max(int(h * s), int(y2 - y1) + 1)
    cw, ch = min(cw, w), min(ch, h)
    lo_x, hi_x = max(0, int(x2) - cw), min(int(x1), w - cw)
    lo_y, hi_y = max(0, int(y2) - ch), min(int(y1), h - ch)
    if hi_x >= lo_x and hi_y >= lo_y and (cw < w or ch < h):
        ox, oy = int(rng.integers(lo_x, hi_x + 1)), int(rng.integers(lo_y, hi_y + 1))
        out = out[oy : oy + ch, ox : ox + cw]
        b[:, 0] = (b[:, 0] * w - ox) / cw
        b[:, 1] = (b[:, 1] * h - oy) / ch
        b[:, 2] = b[:, 2] * w / cw
        b[:, 3] = b[:, 3] * h / ch
        p["crop"] = [ox, oy, cw, ch]
    # 2) horizontal flip
    if rng.random() < 0.5:
        out = np.ascontiguousarray(out[:, ::-1])
        b[:, 0] = 1 - b[:, 0]
        p["hflip"] = True
    # 3) brightness / contrast
    alpha, beta = rng.uniform(0.85, 1.15), rng.uniform(-20, 20)
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    p["contrast"], p["brightness"] = round(alpha, 3), round(beta, 1)
    # 4) mild saturation change
    sat = rng.uniform(0.85, 1.15)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    p["saturation"] = round(sat, 3)
    return out, [(c, *row) for c, row in zip(cls, b.tolist())], p
