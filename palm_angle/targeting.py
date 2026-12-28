"""Choosing the palm to measure and keeping the measurement steady.

Any detected part (trunk, frond, FFB, flower, whole tree) means "palm found". The target is
the most informative part - by class priority, then size and closeness to the image centre -
and it is kept while its track id is alive so the angle does not jump between trees.
"""

from __future__ import annotations

import math
from collections import deque

from .detector import Detection

DEFAULT_PRIORITY = ("palm_tree", "trunk", "ffb", "frond", "flower")


class TargetSelector:
    def __init__(self, frame_size: tuple[int, int], priority=DEFAULT_PRIORITY, hold_seconds: float = 1.0):
        self.w, self.h = frame_size
        self.rank = {c: i for i, c in enumerate(priority)}
        self.hold_seconds = hold_seconds
        self.target_id: int | None = None
        self.last: Detection | None = None
        self.last_seen_t = -math.inf

    def _score(self, d: Detection):
        x, y = d.point()
        dist = math.hypot(x - self.w / 2, y - self.h / 2) / math.hypot(self.w / 2, self.h / 2)
        size = d.area / (self.w * self.h)
        return -self.rank.get(d.label, len(self.rank)), size / (0.2 + dist)

    def update(self, detections: list[Detection], t: float) -> tuple[Detection | None, str]:
        """Return (target, state) with state 'locked', 'holding' or 'searching'."""
        if self.target_id is not None:
            same = next((d for d in detections if d.track_id == self.target_id), None)
            if same is not None:
                self.last, self.last_seen_t = same, t
                return same, "locked"
            if t - self.last_seen_t <= self.hold_seconds:
                return self.last, "holding"
        if not detections:
            self.target_id, self.last = None, None
            return None, "searching"
        best = max(detections, key=self._score)
        self.target_id, self.last, self.last_seen_t = best.track_id, best, t
        return best, "locked"


class BoxSmoother:
    """Exponential smoothing of box corners per track id - removes frame-to-frame jitter in the video."""

    def __init__(self, alpha: float = 0.55, max_age: int = 30):
        self.alpha, self.max_age = alpha, max_age
        self.state: dict[int, tuple[tuple[float, ...], int]] = {}
        self.frame = 0

    def __call__(self, detections: list[Detection]) -> list[Detection]:
        self.frame += 1
        out = []
        for d in detections:
            if d.track_id is None:
                out.append(d)
                continue
            prev = self.state.get(d.track_id)
            box = (
                d.box if prev is None else tuple(self.alpha * n + (1 - self.alpha) * o for n, o in zip(d.box, prev[0]))
            )
            self.state[d.track_id] = (box, self.frame)
            out.append(Detection(d.cls_id, d.label, d.conf, box, d.track_id))
        self.state = {k: v for k, v in self.state.items() if self.frame - v[1] <= self.max_age}
        return out


class AngleHistory:
    """Rolling window of (time, vertical, horizontal) angles shown as the HUD sparkline."""

    def __init__(self, seconds: float = 10.0):
        self.seconds = seconds
        self.points: deque[tuple[float, float | None, float | None]] = deque()

    def add(self, t: float, v: float | None, h: float | None) -> None:
        self.points.append((t, v, h))
        while self.points and t - self.points[0][0] > self.seconds:
            self.points.popleft()
