"""FFB weight estimate: how big a bunch is next to its own trunk -> estimated weight in kg.

A camera has no depth, so the pixel size of a bunch says little on its own: a small bunch close to
the drone and a large one far away can have the same box. A bunch grows at the top of its own trunk,
at the same distance from the camera, so the width of the bunch box divided by the width of the
trunk box does not change with distance. That ratio is the size measure.

The ratio is turned into kilograms by a weight scale (linear between anchor points, clamped at
both ends):

    ratio   0.12   0.20   0.30   0.45
    kg      5      10     15     25

which gives the size classes Small 5-9.9 kg, Medium 10-14.9 kg and Large 15-25 kg. The anchors put
the typical bunch of our test videos (ratio ~0.25-0.28) at the published average bunch weight of
mature tenera palms (~8-17 kg); 25 kg caps rare very large bunches and merged boxes. Calibrate the
scale with weighed bunches (``--weight-scale``) before using the totals for yield figures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NO_WEIGHT_GRADES = frozenset({"emptybunch"})  # fruit already gone: not part of the harvestable weight
SIZE_CLASSES = (("Small", 10.0), ("Medium", 15.0), ("Large", float("inf")))  # (name, upper limit in kg)
NOT_SIZED = "Not sized"  # no trunk next to the bunch: weighed with the default weight


@dataclass(frozen=True)
class WeightScale:
    """Bunch-to-trunk width ratio -> estimated bunch weight (kg)."""

    ratios: tuple[float, ...] = (0.12, 0.20, 0.30, 0.45)
    weights: tuple[float, ...] = (5.0, 10.0, 15.0, 25.0)
    default_kg: float = 12.5  # a bunch that never had a trunk next to it (middle of Medium)

    def __post_init__(self):
        if len(self.ratios) < 2 or len(self.ratios) != len(self.weights):
            raise ValueError("the weight scale needs at least two (ratio, kg) points")
        if any(b <= a for a, b in zip(self.ratios, self.ratios[1:])):
            raise ValueError("weight scale ratios must increase")
        if any(b < a for a, b in zip(self.weights, self.weights[1:])) or min(self.weights) <= 0:
            raise ValueError("weight scale weights must be positive and must not decrease")
        if self.default_kg <= 0:
            raise ValueError("the default bunch weight must be positive")

    @classmethod
    def parse(cls, text: str, default_kg: float | None = None) -> WeightScale:
        """From ``"0.12:5,0.20:10,0.30:15,0.45:25"`` (ratio:kg pairs)."""
        try:
            pairs = [tuple(float(v) for v in item.split(":")) for item in text.split(",") if item.strip()]
            ratios, weights = zip(*pairs)
        except ValueError as err:
            raise ValueError(f"cannot read the weight scale '{text}': use ratio:kg pairs like 0.2:10,0.3:15") from err
        kwargs = {} if default_kg is None else {"default_kg": default_kg}
        return cls(tuple(ratios), tuple(weights), **kwargs)

    def kg(self, ratio: float | None) -> float:
        """Estimated weight of a bunch with this size ratio (``None``: no trunk to compare with)."""
        if ratio is None:
            return self.default_kg
        return float(np.interp(ratio, self.ratios, self.weights))

    def describe(self) -> str:
        points = ", ".join(f"{r:g}->{w:g} kg" for r, w in zip(self.ratios, self.weights))
        return f"{points}; no trunk -> {self.default_kg:g} kg"

    def size_ranges(self) -> dict[str, str]:
        """Weight range of each size class on this scale, e.g. ``{"Small": "5–10 kg", ...}``."""
        lows = [min(self.weights)] + [upper for _, upper in SIZE_CLASSES[:-1]]
        highs = [upper for _, upper in SIZE_CLASSES[:-1]] + [max(self.weights)]
        ranges = {name: f"{lo:g}–{hi:g} kg" for (name, _), lo, hi in zip(SIZE_CLASSES, lows, highs)}
        ranges[NOT_SIZED] = f"{self.default_kg:g} kg each"
        return ranges


def size_class(kg: float) -> str:
    return next(name for name, upper in SIZE_CLASSES if kg < upper)


def size_names() -> tuple[str, ...]:
    """Size classes in display order, the unmeasured bunches last."""
    return (*(name for name, _ in SIZE_CLASSES), NOT_SIZED)


def counts_weight(grade: str) -> bool:
    return grade.lower() not in NO_WEIGHT_GRADES


def size_ratio(
    bunch_box,
    trunk_boxes,
    frame_size: tuple[int, int],
    edge_px: float = 2.0,
    max_gap: float = 1.0,
    max_trunk_height: float = 0.9,
) -> float | None:
    """Width of the bunch box divided by the width of the trunk next to it, or None.

    * The bunch must lie fully inside the frame (a box cut by the frame edge is too small).
    * Trunk boxes cut by the left or right frame edge are skipped (their width is too small).
    * Trunk boxes taller than ``max_trunk_height`` of the frame are skipped: the trunk is seen
      from near its foot, so its box width is that of the near part, not of the part next to
      the bunches at the crown.
    * The trunk is the one horizontally closest to the bunch centre; it must be within
      ``max_gap`` trunk widths, otherwise the bunch is taken to belong to a tree whose trunk is
      not visible.
    """
    w, h = frame_size
    x1, y1, x2, y2 = bunch_box
    if x1 <= edge_px or y1 <= edge_px or x2 >= w - edge_px or y2 >= h - edge_px:
        return None
    cx = (x1 + x2) / 2
    best, best_key = None, None
    for tx1, ty1, tx2, ty2 in trunk_boxes:
        tw = tx2 - tx1
        if tw <= 0 or tx1 <= edge_px or tx2 >= w - edge_px or ty2 - ty1 > max_trunk_height * h:
            continue
        gap = max(0.0, tx1 - cx, cx - tx2)
        if gap > max_gap * tw:
            continue
        key = (gap, abs(cx - (tx1 + tx2) / 2))
        if best_key is None or key < best_key:
            best, best_key = tw, key
    return None if best is None else (x2 - x1) / best
