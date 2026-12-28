"""Stage 04 - Recover clean originals for Dataset 4 (Palm_Tree_Detection).

The Roboflow export of our own field dataset contains only augmented copies
(3 per source image: CLAHE auto-contrast, letterbox to 640, h-flip, +-10 deg
rotation, brightness/exposure). The untouched originals live in OWN_PHOTOS_DIR
(DATASETS/palm_images/).

For each source image we register every augmented copy to the original
(SIFT + RANSAC similarity transform, trying both flip states), choose the copy
with the smallest rotation, and map its labels back to original-image
coordinates. Roboflow stores the axis-aligned box of a *rotated* box, which is
enlarged; for rotated copies we invert that enlargement exactly
(W' = w|cos| + h|sin|, H' = w|sin| + h|cos|).

Cross-copy agreement (IoU of the boxes recovered independently from each copy)
is recorded as verification evidence.

Outputs: work/v1/own_dataset_recovered.csv (boxes) and
         work/v1/own_dataset_registration.csv (per-copy registration QA)
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dataset_pipeline.config import CLASS_MAP, OWN_PHOTOS_DIR, WORK_DIR
from dataset_pipeline.core.common import get_logger, iou_xywh, read_image

log = get_logger("own", WORK_DIR / "pipeline.log")
ORIG_DIR = OWN_PHOTOS_DIR
REG_MAX_SIDE = 1280


def original_for_stem(stem: str) -> Path | None:
    m = re.match(r"palm-(\d+)-_(jpe?g)$", stem)
    if not m:
        return None
    p = ORIG_DIR / f"palm ({m.group(1)}).{m.group(2)}"
    return p if p.exists() else None


def register(copy_img, orig_small, sift, matcher):
    """Return best (M 2x3 copy->orig_small px, flipped, inliers, rmse)."""
    g1 = cv2.cvtColor(copy_img, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g1, None)
    best = None
    for flipped in (False, True):
        o = orig_small[:, ::-1] if flipped else orig_small
        g2 = cv2.cvtColor(np.ascontiguousarray(o), cv2.COLOR_BGR2GRAY)
        k2, d2 = sift.detectAndCompute(g2, None)
        if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
            continue
        raw = matcher.knnMatch(d1, d2, k=2)
        good = [m for m, n in (p for p in raw if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 12:
            continue
        src = np.float32([k1[m.queryIdx].pt for m in good])
        dst = np.float32([k2[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=5000)
        if M is None:
            continue
        inl = inl.ravel().astype(bool)
        proj = (src[inl] @ M[:, :2].T) + M[:, 2]
        rmse = float(np.sqrt(((proj - dst[inl]) ** 2).sum(1).mean()))
        cand = (M, flipped, int(inl.sum()), rmse)
        if best is None or cand[2] > best[2]:
            best = cand
    return best


def map_boxes(rows, M, flipped, copy_wh, orig_small_wh, scale_to_orig):
    """Map normalised copy boxes to normalised original boxes."""
    cw, ch = copy_wh
    ow, oh = orig_small_wh
    theta = math.atan2(M[1, 0], M[0, 0])
    s = math.sqrt(abs(np.linalg.det(M[:, :2])))
    c_, s_ = abs(math.cos(theta)), abs(math.sin(theta))
    out = []
    for cls, xc, yc, w, h in rows:
        cx, cy = xc * cw, yc * ch
        W, H = w * cw, h * ch
        if abs(theta) > math.radians(0.5):
            det = c_ * c_ - s_ * s_
            bw = (W * c_ - H * s_) / det
            bh = (H * c_ - W * s_) / det
            # guard against noise for very thin boxes
            bw = max(bw, 0.35 * W)
            bh = max(bh, 0.35 * H)
        else:
            bw, bh = W, H
        px, py = M[:, :2] @ np.array([cx, cy]) + M[:, 2]
        bw, bh = bw * s, bh * s
        if flipped:
            px = ow - px
        x1, y1 = max(0, px - bw / 2), max(0, py - bh / 2)
        x2, y2 = min(ow, px + bw / 2), min(oh, py + bh / 2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        out.append((cls, (x1 + x2) / 2 / ow, (y1 + y2) / 2 / oh, (x2 - x1) / ow, (y2 - y1) / oh))
    return out, math.degrees(theta), s


def agreement(a, b):
    """Mean best-IoU of boxes in a matched (same class) against b."""
    if not a:
        return float("nan")
    ious = []
    for box in a:
        cands = [iou_xywh(box[1:], o[1:]) for o in b if o[0] == box[0]]
        ious.append(max(cands) if cands else 0.0)
    return float(np.mean(ious))


def main():
    inv = pd.read_csv(WORK_DIR / "inventory.csv")
    an = pd.read_csv(WORK_DIR / "annotations.csv")
    own = inv[inv.source == "ptd"]
    sift = cv2.SIFT_create(nfeatures=5000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reg_rows, box_rows = [], []
    for stem, g in own.groupby("stem"):
        orig_path = original_for_stem(stem)
        if orig_path is None:
            log.warning("no original for %s", stem)
            continue
        orig = read_image(orig_path)
        oh, ow = orig.shape[:2]
        k = REG_MAX_SIDE / max(oh, ow)
        small = cv2.resize(orig, (int(ow * k), int(oh * k)), interpolation=cv2.INTER_AREA)
        results = []
        for _, r in g.iterrows():
            cimg = read_image(Path(r.image_path))
            reg = register(cimg, small, sift, matcher)
            a = an[(an.uid == r.uid) & an.valid]
            rows = [
                (CLASS_MAP["ptd"][int(c)], x, y, w, h)
                for c, x, y, w, h in a[["orig_cls", "xc", "yc", "w", "h"]].itertuples(index=False)
            ]
            if reg is None:
                reg_rows.append({"stem": stem, "uid": r.uid, "ok": False})
                continue
            M, flipped, ninl, rmse = reg
            boxes, ang, sc = map_boxes(
                rows, M, flipped, (cimg.shape[1], cimg.shape[0]), (small.shape[1], small.shape[0]), 1 / k
            )
            results.append(
                dict(uid=r.uid, boxes=boxes, angle=ang, flipped=flipped, inliers=ninl, rmse=rmse, n_in=len(rows))
            )
            reg_rows.append(
                {
                    "stem": stem,
                    "uid": r.uid,
                    "ok": ninl >= 25 and rmse < 3.0,
                    "inliers": ninl,
                    "rmse_px": round(rmse, 3),
                    "angle_deg": round(ang, 3),
                    "hflip": flipped,
                    "scale": round(sc, 4),
                }
            )
        good = [x for x in results if x["inliers"] >= 25 and x["rmse"] < 3.0]
        if not good:
            log.error("registration failed for %s", stem)
            continue
        best = min(good, key=lambda x: (abs(x["angle"]), -x["inliers"]))
        others = [x for x in good if x is not best]
        agree = [agreement(best["boxes"], o["boxes"]) for o in others]
        for c, x, y, w, h in best["boxes"]:
            box_rows.append(
                {
                    "stem": stem,
                    "original_path": str(orig_path),
                    "orig_w": ow,
                    "orig_h": oh,
                    "chosen_copy": best["uid"],
                    "copy_angle_deg": round(best["angle"], 3),
                    "copy_hflip": best["flipped"],
                    "cls": c,
                    "xc": x,
                    "yc": y,
                    "w": w,
                    "h": h,
                    "cross_copy_mean_iou": round(float(np.nanmean(agree)), 4) if agree else None,
                    "n_label_rows_in_copy": best["n_in"],
                }
            )
        log.info(
            "%-14s best copy angle=%+.2f flip=%s inliers=%d  cross-copy IoU=%s  boxes=%d",
            stem,
            best["angle"],
            best["flipped"],
            best["inliers"],
            [round(v, 3) for v in agree],
            len(best["boxes"]),
        )
    pd.DataFrame(reg_rows).to_csv(WORK_DIR / "own_dataset_registration.csv", index=False)
    b = pd.DataFrame(box_rows)
    b.to_csv(WORK_DIR / "own_dataset_recovered.csv", index=False)
    log.info(
        "recovered %d images, %d boxes; median cross-copy IoU %.3f",
        b.stem.nunique(),
        len(b),
        b.drop_duplicates("stem").cross_copy_mean_iou.median(),
    )


if __name__ == "__main__":
    main()
