"""Camera tilt (pitch) sources.

The tilt of the camera cannot be measured reliably from the pixels of a single frame, so it
comes from the drone itself:

* DJI ``.SRT`` subtitle file recorded next to the video (``gb_pitch`` / ``gimbal pitch``),
* a flight log exported to CSV (e.g. Airdata / DJI flight-log viewer),
* or a fixed value when the gimbal angle was constant during the flight.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TIME_RE = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->")
_PITCH_RES = (
    re.compile(r"gb_pitch\s*[:=]?\s*(-?\d+(?:\.\d+)?)", re.I),
    re.compile(r"gimbal[ _]?pitch\s*[:=]?\s*(-?\d+(?:\.\d+)?)", re.I),
)


@dataclass
class PitchSource:
    """Camera pitch as a function of video time (seconds)."""

    times: np.ndarray
    pitches: np.ndarray
    label: str

    @classmethod
    def fixed(cls, pitch_deg: float = 0.0, label: str = "fixed") -> PitchSource:
        return cls(np.array([0.0]), np.array([float(pitch_deg)]), label)

    @classmethod
    def unknown(cls) -> PitchSource:
        """No tilt information: angles are measured from the camera axis, not from the horizon."""
        return cls.fixed(0.0, "not set")

    @property
    def is_fixed(self) -> bool:
        return len(self.times) == 1

    @property
    def is_known(self) -> bool:
        return self.label != "not set"

    def at(self, t: float) -> float:
        if self.is_fixed:
            return float(self.pitches[0])
        return float(np.interp(t, self.times, self.pitches))

    def describe(self) -> str:
        if not self.is_known:
            return "not set - vertical angles are relative to the camera axis, not the horizon"
        if self.is_fixed:
            return f"fixed {self.pitches[0]:+.1f} deg"
        return (
            f"{self.label}: {len(self.times)} samples, {self.times[0]:.1f}-{self.times[-1]:.1f} s, "
            f"{self.pitches.min():+.1f} to {self.pitches.max():+.1f} deg"
        )


def _to_float(value: str) -> float:
    return float(re.sub(r"[^0-9eE+\-.]", "", str(value)))


def _sorted(times, pitches, label) -> PitchSource:
    t, p = np.asarray(times, float), np.asarray(pitches, float)
    order = np.argsort(t)
    return PitchSource(t[order], p[order], label)


def read_srt(path: str | Path) -> PitchSource:
    """Gimbal pitch from a DJI subtitle file (one block per video frame)."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    times, pitches = [], []
    for block in re.split(r"\n\s*\n", text):
        tm = _TIME_RE.search(block)
        pm = next((m for m in (r.search(block) for r in _PITCH_RES) if m), None)
        if tm and pm:
            h, m, s, ms = map(int, tm.groups())
            times.append(h * 3600 + m * 60 + s + ms / 1000)
            pitches.append(float(pm.group(1)))
    if not times:
        raise ValueError(f"No gimbal pitch found in {path}. Use a flight-log CSV or --camera-pitch instead.")
    return _sorted(times, pitches, "SRT")


def read_csv(
    path: str | Path, time_col: str | None = None, pitch_col: str | None = None, time_offset_s: float = 0.0
) -> PitchSource:
    """Gimbal pitch from a flight-log CSV.

    Columns are detected automatically (first column containing 'time'; a column containing
    'gimbal' and 'pitch', else 'pitch') unless given explicitly. Millisecond time columns are
    converted to seconds. ``time_offset_s`` is the log time at the first video frame.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} is empty")
    cols = {c.lower(): c for c in rows[0]}
    tcol = time_col or next((cols[c] for c in cols if "time" in c), None)
    pcol = pitch_col or next(
        (cols[c] for c in cols if "gimbal" in c and "pitch" in c), next((cols[c] for c in cols if "pitch" in c), None)
    )
    if tcol is None or pcol is None:
        raise ValueError(f"Cannot find time/pitch columns in {path}; columns are {list(rows[0])}")
    times = np.array([_to_float(r[tcol]) for r in rows])
    if "ms" in tcol.lower() or "milli" in tcol.lower():
        times = times / 1000.0
    pitches = [_to_float(r[pcol]) for r in rows]
    return _sorted(times - time_offset_s, pitches, "CSV")


def find_sidecar_srt(video_path: str | Path) -> Path | None:
    """DJI drones write <video>.SRT next to the video."""
    video_path = Path(video_path)
    for ext in (".SRT", ".srt"):
        p = video_path.with_suffix(ext)
        if p.exists():
            return p
    return None


def load_pitch_source(
    video_path: str | Path | None, telemetry: str | Path | None = None, fixed_pitch: float | None = None, **csv_kwargs
) -> PitchSource:
    """Pick the pitch source: explicit telemetry file > fixed value > sidecar SRT > unknown."""
    if telemetry:
        telemetry = Path(telemetry)
        if telemetry.suffix.lower() == ".srt":
            return read_srt(telemetry)
        return read_csv(telemetry, **csv_kwargs)
    if fixed_pitch is not None:
        return PitchSource.fixed(fixed_pitch)
    if video_path is not None:
        srt = find_sidecar_srt(video_path)
        if srt is not None:
            return read_srt(srt)
    return PitchSource.unknown()
