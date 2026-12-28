"""YOLO26 palm-part detector with multi-object tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Detection:
    cls_id: int
    label: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    track_id: int | None = None

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def point(self, where: str = "center") -> tuple[float, float]:
        """Reference point of the box used for the angle: centre, top or bottom middle."""
        x1, y1, x2, y2 = self.box
        xc = (x1 + x2) / 2
        if where == "top":
            return xc, y1
        if where == "bottom":
            return xc, y2
        return xc, (y1 + y2) / 2

    def scaled(self, s: float) -> Detection:
        return Detection(self.cls_id, self.label, self.conf, tuple(v * s for v in self.box), self.track_id)


class PalmDetector:
    """Thin wrapper around an Ultralytics model that returns plain ``Detection`` objects.

    When tracking, boxes down to ``track_conf`` are passed to ByteTrack. Its second association step
    uses them to keep an existing track alive when the score dips for a few frames (FFB scores
    flicker a lot); new tracks still need a confident box, and untracked boxes below ``conf`` are dropped.
    """

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.3,
        iou: float = 0.6,
        imgsz: int = 640,
        device: str | None = None,
        tracker: str = "bytetrack.yaml",
        track_conf: float = 0.10,
    ):
        from ultralytics import YOLO  # imported lazily: keeps the geometry/HUD modules importable without torch

        self.model = YOLO(str(weights))
        self.names: dict[int, str] = self.model.names
        self.conf, self.track_conf = conf, min(track_conf, conf)
        self.kwargs = dict(iou=iou, imgsz=imgsz, verbose=False)
        if device:
            self.kwargs["device"] = device
        self.tracker = tracker

    def __call__(self, frame: np.ndarray, track: bool = True) -> list[Detection]:
        if track:
            result = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.track_conf, **self.kwargs)
        else:
            result = self.model.predict(frame, conf=self.conf, **self.kwargs)
        boxes = result[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        dets = [
            Detection(c, self.names[c], float(s), tuple(map(float, b)), tid)
            for b, c, s, tid in zip(boxes.xyxy.tolist(), boxes.cls.int().tolist(), boxes.conf.tolist(), ids)
        ]
        return [d for d in dets if d.track_id is not None or d.conf >= self.conf]
