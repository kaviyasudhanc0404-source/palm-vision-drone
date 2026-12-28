"""'Which way is up' classifier from colour-layout features.

Trained on the (overwhelmingly upright) Unified/opp images with synthetic
rotations, it predicts the up-direction of an image: 0 = upright, 1 = image is
rotated 90 deg CCW, 2 = upside-down, 3 = rotated 90 deg CW.
Used to resolve orientation of Roboflow v-flip augmented copies and of mixed-
orientation duplicate clusters, where label/brightness heuristics are
unreliable.
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GRID = 12


def layout_features(img_bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(img_bgr, (GRID, GRID), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue = hsv[..., 0] * (np.pi / 90.0)
    sat = hsv[..., 1] / 255.0
    f = [lab.reshape(-1), (np.cos(hue) * sat).reshape(-1), (np.sin(hue) * sat).reshape(-1)]
    g = cv2.cvtColor(cv2.resize(img_bgr, (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gy = np.abs(cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1)).reshape(GRID, 4, GRID, 4).mean((1, 3))
    gx = np.abs(cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0)).reshape(GRID, 4, GRID, 4).mean((1, 3))
    f += [gy.reshape(-1) / 255.0, gx.reshape(-1) / 255.0]
    return np.concatenate(f)


ROT = {0: lambda a: a, 1: lambda a: np.rot90(a, 1), 2: lambda a: np.rot90(a, 2), 3: lambda a: np.rot90(a, 3)}


def augmented_set(imgs):
    X, y = [], []
    for img in imgs:
        for flip in (False, True):
            base = img[:, ::-1] if flip else img
            for k in range(4):
                X.append(layout_features(np.ascontiguousarray(ROT[k](base))))
                y.append(k)
    return np.array(X), np.array(y)


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def p_upright(model, img_bgr) -> float:
    return float(model.predict_proba(layout_features(img_bgr)[None])[0][0])
