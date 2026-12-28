"""Orientation-invariant duplicate candidate search (pHash + thumbnail NCC)."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from dataset_pipeline.core.common import DIHEDRAL


def hash_matrix(inv: pd.DataFrame) -> np.ndarray:
    """(N, 8) uint64 matrix of dihedral pHashes."""
    return np.stack([inv[f"ph{t}"].map(lambda s: int(s, 16)).to_numpy(np.uint64) for t in range(8)], axis=1)


def candidate_pairs(H: np.ndarray, max_dist: int, chunk: int = 512):
    """Pairs (i<j) whose min over t of hamming(ph0[i], ph_t[j]) <= max_dist.

    Returns DataFrame i, j, dist, t  where image i ~= transform t applied to j."""
    n = H.shape[0]
    out = []
    h0 = H[:, 0]
    for s in range(0, n, chunk):
        a = h0[s : s + chunk, None]
        best = np.full((a.shape[0], n), 99, np.uint8)
        arg = np.zeros((a.shape[0], n), np.uint8)
        for t in range(8):
            d = np.bitwise_count(a ^ H[None, :, t]).astype(np.uint8)
            m = d < best
            best[m] = d[m]
            arg[m] = t
        ii, jj = np.nonzero(best <= max_dist)
        ii = ii + s
        keep = jj > ii
        out.append(
            pd.DataFrame(
                {"i": ii[keep], "j": jj[keep], "dist": best[ii[keep] - s, jj[keep]], "t": arg[ii[keep] - s, jj[keep]]}
            )
        )
    return pd.concat(out, ignore_index=True)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = cv2.GaussianBlur(a.astype(np.float32), (3, 3), 0).ravel()
    b = cv2.GaussianBlur(b.astype(np.float32), (3, 3), 0).ravel()
    a -= a.mean()
    b -= b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def score_pairs(pairs: pd.DataFrame, thumbs: np.ndarray) -> pd.DataFrame:
    pairs = pairs.copy()
    pairs["ncc"] = [
        ncc(thumbs[i], np.ascontiguousarray(DIHEDRAL[int(t)][0](thumbs[j])))
        for i, j, t in zip(pairs.i, pairs.j, pairs.t)
    ]
    return pairs


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def labels(self):
        return np.array([self.find(i) for i in range(len(self.p))])


def _prep(img, cbox, t, size=256):
    x0, y0, x1, y1 = cbox
    c = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    c = np.ascontiguousarray(DIHEDRAL[t][0](c))
    c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    c = cv2.medianBlur(c.astype(np.uint8), 3).astype(np.float32)  # suppress salt&pepper
    return c


def _ncc_flat(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def fine_similarity(img_a, cbox_a, img_b, cbox_b, t):
    """Aligned 256px comparison of A vs transform t of B.
    Returns (intensity NCC, edge NCC). Edge NCC drops quickly with small camera
    motion, so it separates 'same photo' from 'consecutive frame'."""
    a = _prep(img_a, cbox_a, 0)
    b = _prep(img_b, cbox_b, t)
    ea = (
        cv2.Sobel(cv2.GaussianBlur(a, (3, 3), 0), cv2.CV_32F, 1, 0) ** 2
        + cv2.Sobel(cv2.GaussianBlur(a, (3, 3), 0), cv2.CV_32F, 0, 1) ** 2
    )
    eb = (
        cv2.Sobel(cv2.GaussianBlur(b, (3, 3), 0), cv2.CV_32F, 1, 0) ** 2
        + cv2.Sobel(cv2.GaussianBlur(b, (3, 3), 0), cv2.CV_32F, 0, 1) ** 2
    )
    return _ncc_flat(a, b), _ncc_flat(np.sqrt(ea), np.sqrt(eb))
