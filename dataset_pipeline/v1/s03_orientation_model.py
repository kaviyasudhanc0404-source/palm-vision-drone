"""Stage 03 - Train the up-direction classifier (core/orientation.py).

Training images: one copy per pHash from Unified-Palm-Dataset and Oil Palm
Plantation (letterbox removed), augmented with 4 rotations x 2 mirrors.
Visually verified orientations (verified_orientations.csv) override the model,
so the model only decides for images that were not reviewed.
Measured during development with 4-fold grouped CV: 92% 4-way accuracy,
96-98% upright-vs-upside-down pairwise accuracy.
"""

from __future__ import annotations

import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from dataset_pipeline.config import WORK_DIR
from dataset_pipeline.core.common import get_logger, read_image
from dataset_pipeline.core.orientation import augmented_set, make_model

log = get_logger("orient", WORK_DIR / "pipeline.log")


def main():
    out = WORK_DIR / "orientation_model.pkl"
    if out.exists() and "--retrain" not in sys.argv:
        log.info("orientation model exists (%s); use --retrain to rebuild", out.name)
        return
    inv = pd.read_csv(WORK_DIR / "inventory.csv")
    tr = inv[inv.source.isin(["upd", "opp"]) & inv.readable].drop_duplicates("ph0")

    def load(r):
        img = read_image(Path(r.image_path))
        return img[int(r.cy0) : int(r.cy1), int(r.cx0) : int(r.cx1)]

    with ThreadPoolExecutor(8) as ex:
        imgs = list(ex.map(load, [r for r in tr.itertuples()]))
    X, y = augmented_set(imgs)
    model = make_model().fit(X, y)
    pickle.dump(model, open(out, "wb"))
    log.info("orientation model trained on %d images (%d samples)", len(imgs), len(y))


if __name__ == "__main__":
    main()
