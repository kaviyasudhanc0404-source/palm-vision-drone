"""Undo the rotation augmentation baked into some source copies.

Roboflow rotates an image by theta about its centre on the same canvas and fills
the uncovered corners with black. Every point of the result whose inverse
rotation falls outside the original frame is fill, so for a given theta the four
corner wedges are known exactly. The angle is the largest |theta| whose
predicted wedges are black while the band just inside them is not (a dark scene
cannot satisfy this at all four corners). Boxes were stored as the axis-aligned
box around the rotated box corners (enlarged), so they are moved back and shrunk
by inverting W' = w|cos| + h|sin|, H' = w|sin| + h|cos|. The image is rotated back
and cropped to the largest centred rectangle without fill (same aspect ratio).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

FILL_MAX_LEVEL = 90  # the fill is black, or dark grey when a brightness change followed the rotation
FILL_TOL = 8  # pixels within this of the fill value count as fill
CORNER_RANGE = 6  # the four corner pixels must agree within this to be fill
IN_RATIO = 0.95  # share of predicted wedge pixels that must be fill
OUT_RATIO = 0.80  # share of the next band (theta + 1 deg) that may be fill
MIN_ANGLE_DEG = 1.0  # smaller rotations are left as they are
MAX_ANGLE_DEG = 25.0
STEP = 0.25
WORK_SIDE = 512


def _outside(w, h, theta, margin):
    """Mask of pixels (on a w x h canvas) whose inverse rotation by theta lies more than
    `margin` px outside the original frame."""
    R = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), theta, 1.0)
    Ri = cv2.invertAffineTransform(R)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    ox = Ri[0, 0] * xs + Ri[0, 1] * ys + Ri[0, 2]
    oy = Ri[1, 0] * xs + Ri[1, 1] * ys + Ri[1, 2]
    return (ox < -margin) | (ox > w - 1 + margin) | (oy < -margin) | (oy > h - 1 + margin)


def fill_value(gray_full):
    """A rotated copy has fill in all four extreme corners, with one constant value
    (black, possibly lifted by a later brightness change). None if the corners disagree."""
    k = 3
    v = [np.median(p) for p in (gray_full[:k, :k], gray_full[:k, -k:], gray_full[-k:, :k], gray_full[-k:, -k:])]
    flat = all(
        float(p.std()) <= 2.0 for p in (gray_full[:k, :k], gray_full[:k, -k:], gray_full[-k:, :k], gray_full[-k:, -k:])
    )
    if not flat or max(v) - min(v) > CORNER_RANGE or max(v) > FILL_MAX_LEVEL:
        return None
    return float(np.median(v))


def estimate_angle(img):
    """Rotation (degrees, cv2 convention) baked into the image, or 0.0."""
    gfull = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fv = fill_value(gfull)
    if fv is None:
        return 0.0
    s = WORK_SIDE / max(img.shape[:2])
    g = cv2.resize(gfull, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = g.shape
    fill = np.abs(g.astype(np.int16) - int(round(fv))) <= FILL_TOL
    ys, xs = np.mgrid[0:h, 0:w]
    corners = [
        (ys < h / 2) & (xs < w / 2),
        (ys < h / 2) & (xs >= w / 2),
        (ys >= h / 2) & (xs < w / 2),
        (ys >= h / 2) & (xs >= w / 2),
    ]
    best = 0.0
    for sign in (1, -1):
        for a in np.arange(MIN_ANGLE_DEG, MAX_ANGLE_DEG + 1e-6, STEP):
            inside = _outside(w, h, sign * a, 1.5)
            if inside.sum() < 20:
                break
            # every corner wedge must be fill ...
            if any((inside & q).sum() >= 5 and fill[inside & q].mean() < IN_RATIO for q in corners):
                break  # wedges of this size are not black -> stop growing
            # ... and in at least two corners real content must start right behind it
            band = _outside(w, h, sign * (a + 1.0), 1.5) & ~_outside(w, h, sign * a, -1.5)
            n_edge = sum((band & q).sum() >= 5 and fill[band & q].mean() <= OUT_RATIO for q in corners)
            if n_edge >= 2 and a > abs(best):
                best = sign * a
    return float(best)


def plan(img, angle=None):
    """dict(angle, Rinv, crop, keep_frac) to undo the rotation (angle estimated if not given),
    or None if not rotated."""
    theta = estimate_angle(img) if angle is None else float(angle)
    if abs(theta) < MIN_ANGLE_DEG:
        return None
    h, w = img.shape[:2]
    c = (w / 2.0, h / 2.0)
    R = cv2.getRotationMatrix2D(c, theta, 1.0)
    Ri = cv2.invertAffineTransform(R)
    # valid = inside the original frame AND covered by the (rotated) canvas
    valid = cv2.warpAffine(np.ones((h, w), np.uint8), Ri, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    lo, hi = 0.3, 1.0
    for _ in range(25):
        k = (lo + hi) / 2
        x0, x1 = int(math.floor(c[0] - k * w / 2)), int(math.ceil(c[0] + k * w / 2))
        y0, y1 = int(math.floor(c[1] - k * h / 2)), int(math.ceil(c[1] + k * h / 2))
        if valid[max(0, y0) : y1, max(0, x0) : x1].min() > 0:
            lo = k
        else:
            hi = k
    k = lo
    crop = (
        int(math.ceil(c[0] - k * w / 2)),
        int(math.ceil(c[1] - k * h / 2)),
        int(math.floor(c[0] + k * w / 2)),
        int(math.floor(c[1] + k * h / 2)),
    )
    return {"angle": theta, "Rinv": Ri, "crop": crop, "keep_frac": k * k}


def apply_image(img, p):
    h, w = img.shape[:2]
    out = cv2.warpAffine(img, p["Rinv"], (w, h), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0))
    x0, y0, x1, y1 = p["crop"]
    return out[y0:y1, x0:x1]


def apply_boxes(boxes, w, h, p, min_visible=0.25):
    """boxes [cls, xc, yc, bw, bh] normalised to the rotated image -> normalised to the output image."""
    th = math.radians(abs(p["angle"]))
    cs, sn = math.cos(th), math.sin(th)
    det = cs * cs - sn * sn
    x0, y0, x1, y1 = p["crop"]
    cw, ch = x1 - x0, y1 - y0
    out, dropped = [], 0
    for c, xc, yc, bw, bh in boxes:
        Wp, Hp = bw * w, bh * h
        ow, oh = (Wp * cs - Hp * sn) / det, (Hp * cs - Wp * sn) / det
        if ow <= 2 or oh <= 2:  # not an enlarged box -> keep its size
            ow, oh = Wp, Hp
        nx, ny = cv2.transform(np.array([[[xc * w, yc * h]]], np.float32), p["Rinv"])[0, 0]
        bx1, by1, bx2, by2 = nx - ow / 2, ny - oh / 2, nx + ow / 2, ny + oh / 2
        vx1, vy1, vx2, vy2 = max(bx1, x0), max(by1, y0), min(bx2, x1), min(by2, y1)
        if vx2 - vx1 < 4 or vy2 - vy1 < 4 or (vx2 - vx1) * (vy2 - vy1) < min_visible * ow * oh:
            dropped += 1
            continue
        out.append([c, ((vx1 + vx2) / 2 - x0) / cw, ((vy1 + vy2) / 2 - y0) / ch, (vx2 - vx1) / cw, (vy2 - vy1) / ch])
    return out, dropped
