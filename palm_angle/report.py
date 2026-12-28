"""Per-run outputs: CSV tables, a run summary, an angle timeline and a ripeness chart."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

# chart palette (colour-blind safe on white)
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6b7280"


def save_csv(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return path


def save_tables(out_dir: Path, stem: str, frame_rows: list[dict], det_rows: list[dict]) -> tuple[Path, Path]:
    return (
        save_csv(out_dir / f"{stem}_frames.csv", frame_rows),
        save_csv(out_dir / f"{stem}_detections.csv", det_rows),
    )


def _stats(values) -> dict | None:
    v = np.array([x for x in values if x is not None], float)
    if v.size == 0:
        return None
    return {"min": round(float(v.min()), 2), "median": round(float(np.median(v)), 2), "max": round(float(v.max()), 2)}


def summarize(frame_rows: list[dict], det_rows: list[dict]) -> dict:
    n = len(frame_rows)
    found = sum(r["palm_detected"] for r in frame_rows)
    locked = [r for r in frame_rows if r["vertical_deg"] is not None]
    per_class = Counter(r["class"] for r in det_rows)
    tracks = {
        c: len({r["track_id"] for r in det_rows if r["class"] == c and r["track_id"] is not None}) for c in per_class
    }
    return {
        "frames_processed": n,
        "duration_s": round(frame_rows[-1]["time_s"] - frame_rows[0]["time_s"], 2) if n else 0,
        "palm_detected_frames": found,
        "palm_detected_pct": round(100 * found / n, 1) if n else 0.0,
        "frames_with_target_angle": len(locked),
        "detections_per_class": dict(per_class.most_common()),
        "tracked_objects_per_class": tracks,
        "target_vertical_deg": _stats(r["vertical_deg"] for r in locked),
        "target_horizontal_deg": _stats(r["horizontal_deg"] for r in locked),
        "camera_pitch_deg": _stats(r["camera_pitch_deg"] for r in frame_rows),
    }


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_timeline(path: Path, frame_rows: list[dict], title: str) -> Path | None:
    """Angles over time (one shared degree axis) above a detections-per-frame strip."""
    if not frame_rows:
        return None
    plt = _pyplot()

    t = np.array([r["time_s"] for r in frame_rows])
    nan = float("nan")
    v = np.array([nan if r["vertical_deg"] is None else r["vertical_deg"] for r in frame_rows])
    h = np.array([nan if r["horizontal_deg"] is None else r["horizontal_deg"] for r in frame_rows])
    p = np.array([r["camera_pitch_deg"] for r in frame_rows])
    k = np.array([r["n_detections"] for r in frame_rows])

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e5e7eb", lw=0.8)
        a.set_axisbelow(True)
    ax.axhline(0, color=GREY, lw=1, ls="--")
    ax.plot(t, p, color=GREEN, lw=2, label="camera tilt")
    ax.plot(t, v, color=BLUE, lw=2, label="target vertical angle")
    ax.plot(t, h, color=ORANGE, lw=2, label="target horizontal angle")
    ax.set_ylabel("angle (deg)\n+ up / right,  - down / left")
    ax.set_title(f"{title}: target angles over time", loc="left", fontsize=12, pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=3, fontsize=9, borderaxespad=0.2)
    bx.fill_between(t, k, step="mid", color=BLUE, alpha=0.35, lw=0)
    bx.set_ylabel("detections")
    bx.set_xlabel("video time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def save_ripeness_chart(path: Path, counts: dict[str, int], title: str) -> Path:
    """Horizontal bars: bunches counted per ripeness grade, least to most ripe from the top."""
    from .hud import Theme
    from .ripeness import grade_name

    plt = _pyplot()
    theme = Theme()
    grades = list(counts)
    colors = ["#{:02x}{:02x}{:02x}".format(*theme.grade_color(g)[::-1]) for g in grades]  # BGR -> hex RGB
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(grades) + 1.4))
    bars = ax.barh([grade_name(g) for g in grades], [counts[g] for g in grades], color=colors, height=0.6)
    ax.bar_label(bars, padding=4)
    ax.invert_yaxis()
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("bunches")
    ax.set_title(f"{title}: {sum(counts.values())} FFB counted by ripeness", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
