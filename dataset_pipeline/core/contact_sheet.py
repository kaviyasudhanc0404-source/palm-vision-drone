"""Visual review helpers: draw YOLO boxes and tile images into contact sheets."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from dataset_pipeline.core.common import read_image, write_image

PALETTE = [
    (0, 140, 255),
    (0, 0, 230),
    (40, 200, 40),
    (230, 0, 230),
    (230, 160, 0),
    (0, 230, 230),
    (128, 128, 255),
    (255, 255, 255),
]


def draw_boxes(img, boxes, names=None, thick=2):
    """boxes: iterable of (cls, xc, yc, w, h) normalized."""
    out = img.copy()
    H, W = out.shape[:2]
    for b in boxes:
        c, xc, yc, w, h = int(b[0]), *map(float, b[1:5])
        x1, y1 = int((xc - w / 2) * W), int((yc - h / 2) * H)
        x2, y2 = int((xc + w / 2) * W), int((yc + h / 2) * H)
        col = PALETTE[c % len(PALETTE)]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
        if names is not None:
            txt = names[c] if isinstance(names, (list, tuple)) else names.get(c, str(c))
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(out, (x1, max(0, y1 - th - 4)), (x1 + tw + 2, max(th + 4, y1)), col, -1)
            cv2.putText(
                out, txt, (x1 + 1, max(th + 1, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA
            )
    return out


def make_sheet(items, out_path: Path, cols=4, tile=420, names=None):
    """items: list of (image_path_or_array, boxes, caption)."""
    tiles = []
    for src, boxes, cap in items:
        img = read_image(Path(src)) if not isinstance(src, np.ndarray) else src
        if img is None:
            img = np.zeros((tile, tile, 3), np.uint8)
        img = draw_boxes(img, boxes, names)
        s = tile / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        canvas = np.full((tile + 22, tile, 3), 40, np.uint8)
        canvas[: img.shape[0], : img.shape[1]] = img
        cv2.putText(
            canvas, str(cap)[:58], (3, tile + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(canvas)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 40))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_image(out_path, sheet, 88)
    return out_path
