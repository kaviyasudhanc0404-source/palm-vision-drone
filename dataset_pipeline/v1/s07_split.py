"""Stage 07 - Group-aware, class- and source-stratified 80/10/10 split.

Every leakage group (duplicates, near-duplicates, video, capture session,
numbered sequence) is assigned to exactly one split. Assignment is a greedy
iterative stratification over: images-per-class, boxes-per-class,
images-per-source and total images, repeated over many seeded restarts; the
restart with the lowest relative deviation from the 80/10/10 targets wins.
Groups larger than LARGE_GROUP_FRAC of a val/test target are pinned to train.

Output: work/v1/split.csv, reports/split_summary.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dataset_pipeline.config import REPORTS_DIR, SEED, SPLIT_RATIOS, UNIFIED_NAMES, WORK_DIR
from dataset_pipeline.core.common import get_logger

log = get_logger("split", WORK_DIR / "pipeline.log")
SPLITS = ["train", "val", "test"]
LARGE_GROUP_FRAC = 0.25
N_RESTARTS = 300


def group_matrix(U: pd.DataFrame):
    cls_names = list(UNIFIED_NAMES.values())
    srcs = sorted(U.source.unique())
    cols = {}
    for n in cls_names:
        cols[f"img_{n}"] = (U[f"n_{n}"] > 0).astype(float)
        cols[f"box_{n}"] = U[f"n_{n}"].astype(float)
    for s in srcs:
        cols[f"src_{s}"] = (U.source == s).astype(float)
    cols["images"] = pd.Series(1.0, index=U.index)
    D = pd.DataFrame(cols)
    D["group_id"] = U.group_id.values
    G = D.groupby("group_id").sum()
    w = np.array(
        [
            2.0 if c.startswith("img_") else 1.0 if c.startswith("box_") else 1.5 if c.startswith("src_") else 2.0
            for c in G.columns
        ]
    )
    return G, w


def run(G: pd.DataFrame, w, rng, pinned):
    M = G.to_numpy()
    tot = M.sum(0)
    ratios = np.array([SPLIT_RATIOS[s] for s in SPLITS])
    target = ratios[:, None] * tot[None, :]
    alloc = np.zeros_like(target)
    assign = {}
    # rare-content groups first, then by size; random jitter breaks ties
    rarity = (M / np.maximum(tot, 1)[None, :] * w[None, :]).max(1)
    order = np.lexsort((rng.random(len(M)), -M[:, -1], -np.round(rarity, 3)))
    for gi in order:
        g = M[gi]
        if G.index[gi] in pinned:
            s = 0
        else:
            # relative remaining need of each split (iterative stratification):
            # 1 = untouched, 0 = target reached, <0 = overfilled
            need = ((target - alloc) / np.maximum(target, 1e-9)) * (g > 0)[None, :] * w[None, :]
            score = need.sum(1) / max(1e-9, ((g > 0) * w).sum())
            # never overfill val/test in total images by more than one small group
            for k in (1, 2):
                if alloc[k, -1] + g[-1] > target[k, -1] * 1.04:
                    score[k] = -np.inf
            s = int(np.argmax(score + rng.random(3) * 1e-6))
        alloc[s] += g
        assign[G.index[gi]] = SPLITS[s]
    dev = (np.abs(alloc - target) / np.maximum(target, 1)) * w[None, :]
    return assign, float(dev.sum()), alloc, target


def main():
    U = pd.read_csv(WORK_DIR / "units.csv")
    U = U[U.excluded_reason.fillna("") == ""].copy()
    G, w = group_matrix(U)
    val_target = SPLIT_RATIOS["val"] * len(U)
    pinned = set(G.index[G["images"] > LARGE_GROUP_FRAC * val_target])
    log.info(
        "%d units in %d groups; %d large groups pinned to train (%s images)",
        len(U),
        len(G),
        len(pinned),
        int(G.loc[list(pinned), "images"].sum()),
    )
    best = None
    for k in range(N_RESTARTS):
        rng = np.random.default_rng(SEED + k)
        a, d, alloc, target = run(G, w, rng, pinned)
        if best is None or d < best[1]:
            best = (a, d, alloc, target)
    assign, dev, alloc, target = best
    log.info("best restart deviation %.3f", dev)
    U["split"] = U.group_id.map(assign)
    U[["unit_idx", "rep_uid", "group_id", "split"]].to_csv(WORK_DIR / "split.csv", index=False)

    rows = []
    for c_i, c in enumerate(G.columns):
        r = {"metric": c, "total": G[c].sum()}
        for s_i, s in enumerate(SPLITS):
            r[s] = alloc[s_i, c_i]
            r[f"{s}_%"] = round(100 * alloc[s_i, c_i] / max(1, G[c].sum()), 1)
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(REPORTS_DIR / "split_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False))
    # leakage self-check
    assert U.groupby("group_id").split.nunique().max() == 1


if __name__ == "__main__":
    main()
