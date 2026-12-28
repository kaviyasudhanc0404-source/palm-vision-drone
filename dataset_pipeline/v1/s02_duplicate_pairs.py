"""Stage 02 - Orientation-invariant duplicate candidate search.

All-pairs pHash over the 8 dihedral orientations (rotations/flips), confirmed
with 48px thumbnail NCC; candidates are re-checked at 256px (intensity NCC and
edge NCC) to separate 'same photo' from 'consecutive frame / similar scene'.
Output: work/v1/cand_pairs.csv, work/v1/fine_pairs.csv
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_pipeline.config import WORK_DIR
from dataset_pipeline.core.common import get_logger, read_image
from dataset_pipeline.core.duplicates import candidate_pairs, fine_similarity, hash_matrix, score_pairs

log = get_logger("pairs", WORK_DIR / "pipeline.log")


def main():
    inv = pd.read_csv(WORK_DIR / "inventory.csv")
    th = np.load(WORK_DIR / "thumbs48.npy")
    P = score_pairs(candidate_pairs(hash_matrix(inv), 16), th)
    P.to_csv(WORK_DIR / "cand_pairs.csv", index=False)
    log.info("candidate pairs (pHash d<=16): %d", len(P))
    C = P[(P.dist <= 10) & (P.ncc >= 0.80)].copy()

    @lru_cache(maxsize=3000)
    def load(i):
        return read_image(Path(inv.image_path[i]))

    def cb(i):
        r = inv.iloc[i]
        return int(r.cx0), int(r.cy0), int(r.cx1), int(r.cy1)

    def f(a):
        i, j, t = a
        return fine_similarity(load(i), cb(i), load(j), cb(j), int(t))

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(f, zip(C.i, C.j, C.t)))
    C["fncc"] = [r[0] for r in res]
    C["encc"] = [r[1] for r in res]
    C.to_csv(WORK_DIR / "fine_pairs.csv", index=False)
    log.info("fine-checked pairs: %d", len(C))


if __name__ == "__main__":
    main()
