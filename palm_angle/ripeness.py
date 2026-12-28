"""FFB ripeness: grade every fresh fruit bunch with a YOLO26 classifier and count the bunches.

The detector finds the bunches (``ffb``); a square crop of each one goes to the classifier. A tracked
bunch keeps one grade for its whole track - the mean of the class probabilities over every frame it
was seen in - so a single blurry frame cannot flip it. A bunch is counted once it has been seen in
``min_frames`` frames, which keeps one-frame false detections out of the totals.

With a :class:`~palm_angle.weight.WeightScale`, every bunch also gets an estimated weight: its
size next to its own trunk (median over the frames of its track) mapped to kilograms.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .crops import square_crop
from .detector import Detection
from .weight import NOT_SIZED, WeightScale, counts_weight, size_class, size_names, size_ratio

GRADE_ORDER = ("unripe", "underripe", "ripe", "overripe", "emptybunch")  # least to most ripe
GRADE_NAMES = {"emptybunch": "Empty bunch"}


def grade_name(grade: str) -> str:
    return GRADE_NAMES.get(grade.lower(), grade.replace("_", " ").capitalize())


@dataclass
class Grade:
    name: str  # class name from the classifier
    conf: float  # (mean) probability of that class
    frames: int = 1  # frames the bunch was graded in
    kg: float | None = None  # estimated weight; None = not weighed (no scale, or an empty bunch)
    size: str | None = None  # Small / Medium / Large, or Not sized (no trunk to compare with)


@dataclass
class _Bunch:
    prob_sum: np.ndarray
    first_t: float
    last_t: float = 0.0
    frames: int = 0
    votes: Counter = field(default_factory=Counter)
    ratios: list[float] = field(default_factory=list)  # size next to its trunk, one per measured frame

    def add(self, probs: np.ndarray, t: float, ratio: float | None) -> None:
        self.prob_sum += probs
        self.frames += 1
        self.votes[int(probs.argmax())] += 1
        self.last_t = t
        if ratio is not None:
            self.ratios.append(ratio)

    @property
    def ratio(self) -> float | None:
        """Median size ratio over the track: robust to frames where a frond hides part of the bunch."""
        return float(np.median(self.ratios)) if self.ratios else None

    def grade(self, names: list[str], scale: WeightScale | None = None) -> Grade:
        mean = self.prob_sum / self.frames
        k = int(mean.argmax())
        return Grade(names[k], float(mean[k]), self.frames, *_weigh(scale, names[k], self.ratio))


def _weigh(scale: WeightScale | None, grade: str, ratio: float | None) -> tuple[float | None, str | None]:
    """(estimated kg, size class) of a bunch; (None, None) when it is not weighed."""
    if scale is None or not counts_weight(grade):
        return None, None
    kg = scale.kg(ratio)
    return kg, NOT_SIZED if ratio is None else size_class(kg)


class RipenessGrader:
    def __init__(
        self,
        weights,
        imgsz: int = 224,
        device: str | None = None,
        pad: float = 0.10,
        min_box_px: int = 24,
        min_frames: int = 3,
        bunch_label: str = "ffb",
        weight_scale: WeightScale | None = None,
        trunk_label: str = "trunk",
    ):
        """``weights``: path of the YOLO26-cls weights, or an already loaded classification model.

        ``weight_scale``: estimate bunch weights with this scale (None = no weights).
        """
        if isinstance(weights, (str, Path)):
            from ultralytics import YOLO

            weights = YOLO(str(weights))
        self.model = weights
        if self.model.task != "classify":
            raise ValueError(f"the ripeness model is a '{self.model.task}' model, not a classifier")
        self.names = [self.model.names[i] for i in range(len(self.model.names))]
        rank = {g: i for i, g in enumerate(GRADE_ORDER)}
        self.order = sorted(self.names, key=lambda n: rank.get(n.lower(), len(rank)))
        self.kwargs = dict(imgsz=imgsz, verbose=False)
        if device:
            self.kwargs["device"] = device
        self.pad, self.min_box_px, self.min_frames, self.bunch_label = pad, min_box_px, min_frames, bunch_label
        self.scale, self.trunk_label = weight_scale, trunk_label
        self.bunches: dict[int, _Bunch] = {}

    def _gradable(self, d: Detection) -> bool:
        x1, y1, x2, y2 = d.box
        return d.label == self.bunch_label and min(x2 - x1, y2 - y1) >= self.min_box_px

    def classify(self, crops: list[np.ndarray]) -> np.ndarray:
        """Class probabilities, shape (n_crops, n_classes), in the order of ``self.names``."""
        if not crops:
            return np.zeros((0, len(self.names)))
        return np.stack([r.probs.data.cpu().numpy() for r in self.model.predict(crops, **self.kwargs)])

    def update(self, frame: np.ndarray, detections: list[Detection], t: float = 0.0) -> list[Grade | None]:
        """Grade the bunches among ``detections`` (full-resolution boxes). One entry per detection."""
        grades: list[Grade | None] = [None] * len(detections)
        idx = [i for i, d in enumerate(detections) if self._gradable(d)]
        probs = self.classify([square_crop(frame, detections[i].box, self.pad)[0] for i in idx])
        trunks = [d.box for d in detections if d.label == self.trunk_label] if self.scale else []
        frame_size = (frame.shape[1], frame.shape[0])
        for i, p in zip(idx, probs):
            ratio = size_ratio(detections[i].box, trunks, frame_size) if self.scale else None
            tid = detections[i].track_id
            if tid is None:  # not tracked: this frame's own prediction
                k = int(p.argmax())
                grades[i] = Grade(self.names[k], float(p[k]), 1, *_weigh(self.scale, self.names[k], ratio))
                continue
            bunch = self.bunches.setdefault(tid, _Bunch(np.zeros(len(self.names)), first_t=t))
            bunch.add(p, t, ratio)
            grades[i] = bunch.grade(self.names, self.scale)
        return grades

    def _counted(self) -> list[tuple[int, _Bunch, Grade]]:
        """Bunches tracked for at least ``min_frames`` frames, in the order they were first seen."""
        return [
            (tid, b, b.grade(self.names, self.scale))
            for tid, b in sorted(self.bunches.items(), key=lambda kv: kv[1].first_t)
            if b.frames >= self.min_frames
        ]

    def counts(self) -> dict[str, int]:
        """Bunches counted so far, per grade."""
        counted = Counter(g.name for _, _, g in self._counted())
        return {g: counted.get(g, 0) for g in self.order}

    def weights(self) -> dict[str, float] | None:
        """Estimated weight (kg) of the counted bunches, per grade; None without a weight scale."""
        if self.scale is None:
            return None
        return _per_grade_kg([g for _, _, g in self._counted()], self.order)

    def tally(self, grades: list[Grade | None]) -> dict[str, int]:
        """Per-grade count of the given grades (e.g. the bunches in a single image)."""
        counted = Counter(g.name for g in grades if g is not None)
        return {g: counted.get(g, 0) for g in self.order}

    def tally_weights(self, grades: list[Grade | None]) -> dict[str, float] | None:
        """Per-grade weight of the given grades (e.g. the bunches in a single image)."""
        if self.scale is None:
            return None
        return _per_grade_kg([g for g in grades if g is not None], self.order)

    def size_counts(self) -> dict[str, int] | None:
        """Counted bunches per size class (Small / Medium / Large / Not sized); None without a weight scale."""
        if self.scale is None:
            return None
        return _per_size([g for _, _, g in self._counted()])

    def tally_sizes(self, grades: list[Grade | None]) -> dict[str, int] | None:
        """Per-size-class count of the given grades (e.g. the bunches in a single image)."""
        if self.scale is None:
            return None
        return _per_size([g for g in grades if g is not None])

    def bunch_rows(self) -> list[dict]:
        """One row per counted bunch, for the CSV report."""
        rows = []
        for tid, b, g in self._counted():
            row = {
                "track_id": tid,
                "first_s": round(b.first_t, 2),
                "last_s": round(b.last_t, 2),
                "frames": b.frames,
                "grade": g.name,
                "grade_conf": round(g.conf, 3),
                # share of frames whose own prediction is the final grade
                "agreement": round(b.votes[self.names.index(g.name)] / b.frames, 3),
            }
            if self.scale is not None:
                ratio = b.ratio
                row.update(
                    size_ratio=None if ratio is None else round(ratio, 3),
                    size_frames=len(b.ratios),  # frames with a trunk to compare with
                    size_source="trunk" if ratio is not None else "default (no trunk)",
                    size_class=g.size,
                    est_weight_kg=None if g.kg is None else round(g.kg, 1),
                )
            rows.append(row)
        return rows


def _per_size(grades: list[Grade]) -> dict[str, int]:
    counted = Counter(g.size for g in grades if g.size is not None)
    return {name: counted.get(name, 0) for name in size_names()}


def _per_grade_kg(grades: list[Grade], order: list[str]) -> dict[str, float]:
    kg = dict.fromkeys(order, 0.0)
    for g in grades:
        if g.kg is not None:
            kg[g.name] = kg.get(g.name, 0.0) + g.kg
    return {k: round(v, 1) for k, v in kg.items()}
