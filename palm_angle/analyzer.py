"""End-to-end processing: detect -> track -> grade bunches -> choose target -> measure angles -> render -> save."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .detector import Detection, PalmDetector
from .geometry import CameraModel
from .hud import Hud, HudState
from .report import save_csv, save_ripeness_chart, save_tables, save_timeline, summarize
from .ripeness import RipenessGrader
from .targeting import AngleHistory, BoxSmoother, TargetSelector
from .telemetry import load_pitch_source
from .video_io import VideoReader, VideoWriter, is_image, output_size
from .weight import WeightScale

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "RUNS" / "palm_yolo26_run" / "weights" / "best.pt"
DEFAULT_RIPENESS_MODEL = PROJECT_ROOT / "RUNS" / "ripeness_dataset_run" / "weights" / "best.pt"
DEFAULT_BRAND = "Palm Tree Angle Detection  ·  FFB Ripeness  ·  YOLO26"


@dataclass
class RunConfig:
    source: str
    model: str = str(DEFAULT_MODEL)
    out_dir: str = str(PROJECT_ROOT / "outputs")
    ripeness_model: str | None = str(DEFAULT_RIPENESS_MODEL) if DEFAULT_RIPENESS_MODEL.exists() else None
    conf: float = 0.30
    track_conf: float = 0.10
    iou: float = 0.60
    min_bunch_frames: int = 3
    estimate_weight: bool = True
    weight_scale: str | None = None  # "ratio:kg,..." pairs; None = the built-in scale (see weight.py)
    default_bunch_kg: float | None = None  # weight of a bunch with no trunk to compare with
    imgsz: int = 640
    device: str | None = None
    stride: int = 1
    start_s: float = 0.0
    max_frames: int | None = None
    max_side: int = 1920
    dfov_deg: float = 82.0
    camera_pitch: float | None = None
    telemetry: str | None = None
    telemetry_offset_s: float = 0.0
    target_point: str = "center"
    hold_seconds: float = 1.0
    brand: str | None = DEFAULT_BRAND
    font: str | None = None
    show: bool = False
    crf: int = 18


class AngleAnalyzer:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.detector = PalmDetector(cfg.model, cfg.conf, cfg.iou, cfg.imgsz, cfg.device, track_conf=cfg.track_conf)
        self.scale = _weight_scale(cfg) if cfg.ripeness_model and cfg.estimate_weight else None
        self.grader = (
            RipenessGrader(
                cfg.ripeness_model, device=cfg.device, min_frames=cfg.min_bunch_frames, weight_scale=self.scale
            )
            if cfg.ripeness_model
            else None
        )
        log.info("ripeness: %s", f"{cfg.ripeness_model} {self.grader.order}" if self.grader else "off")
        log.info("bunch weight: %s", self.scale.describe() if self.scale else "off")

    # --- video ---
    def run(self) -> dict:
        cfg = self.cfg
        if is_image(cfg.source):
            return self.run_image()
        reader = VideoReader(cfg.source, cfg.stride, cfg.start_s, cfg.max_frames)
        live = isinstance(reader.source, int)
        pitch_src = load_pitch_source(
            None if live else cfg.source, cfg.telemetry, cfg.camera_pitch, time_offset_s=cfg.telemetry_offset_s
        )
        log.info("camera tilt: %s", pitch_src.describe())
        if not pitch_src.is_known:
            log.warning("no camera tilt given: pass --camera-pitch N (degrees, + up) or --telemetry FILE")
        stem = f"camera{reader.source}" if live else Path(cfg.source).stem
        out_dir = Path(cfg.out_dir) / stem
        out_dir.mkdir(parents=True, exist_ok=True)

        cam = CameraModel(reader.width, reader.height, cfg.dfov_deg)
        ow, oh = output_size(reader.width, reader.height, cfg.max_side)
        scale = ow / reader.width
        cam_out = cam.resized(ow, oh)
        hud = Hud(cam_out, brand=cfg.brand, font=cfg.font)
        selector = TargetSelector((reader.width, reader.height), hold_seconds=cfg.hold_seconds)
        smoother = BoxSmoother()
        history = AngleHistory(10.0)
        log.info(
            "video %dx%d @ %.1f fps -> output %dx%d @ %.1f fps | focal %.0f px, HFOV %.1f, VFOV %.1f deg",
            reader.width,
            reader.height,
            reader.fps,
            ow,
            oh,
            reader.fps / cfg.stride,
            cam.focal_px,
            cam.hfov_deg,
            cam.vfov_deg,
        )

        video_path = out_dir / f"{stem}_angles.mp4"
        det_rows, frame_rows = [], []
        last_v = last_h = None
        t0, n = time.perf_counter(), 0
        total = reader.total
        with VideoWriter(video_path, reader.fps / cfg.stride, (ow, oh), cfg.crf) as writer:
            for idx, t, frame in reader:
                dets = self.detector(frame, track=True)
                grades = self.grader.update(frame, dets, t) if self.grader else [None] * len(dets)
                pitch = pitch_src.at(t)
                target, state = selector.update(dets, t)

                canvas = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
                shown = smoother([d.scaled(scale) for d in dets])
                shown_target = _match(target, shown, scale) if target is not None else None

                v = h = v_raw = h_raw = None
                point = None
                if shown_target is not None:
                    point = shown_target.point(cfg.target_point)
                    if state == "locked":
                        v_raw, h_raw = cam.angles(*target.point(cfg.target_point), pitch)
                        v, h = cam_out.angles(*point, pitch)
                        last_v, last_h = v, h
                    else:  # holding: keep the last measurement on screen
                        v, h = last_v, last_h
                history.add(t, v if state == "locked" else None, h if state == "locked" else None)

                hud.render(
                    canvas,
                    HudState(
                        t, idx, pitch, pitch_src.label.upper(), shown, shown_target, state, point, v, h, history,
                        grades, self.grader.counts() if self.grader else None, self._total_kg(),
                        _size_tiles(self.grader.size_counts() if self.grader else None, self.scale),
                    ),
                )  # fmt: skip
                writer.write(canvas)

                for d, g in zip(dets, grades):
                    dv, dh = cam.angles(*d.point(cfg.target_point), pitch)
                    det_rows.append(
                        {
                            "frame": idx,
                            "time_s": round(t, 3),
                            "track_id": d.track_id,
                            "class": d.label,
                            "conf": round(d.conf, 3),
                            "x1": round(d.box[0], 1),
                            "y1": round(d.box[1], 1),
                            "x2": round(d.box[2], 1),
                            "y2": round(d.box[3], 1),
                            "vertical_deg": round(dv, 2),
                            "horizontal_deg": round(dh, 2),
                            "camera_pitch_deg": round(pitch, 2),
                            "is_target": target is not None and state == "locked" and d is target,
                            "ripeness": g.name if g else None,
                            "ripeness_conf": round(g.conf, 3) if g else None,
                            "est_weight_kg": round(g.kg, 1) if g and g.kg is not None else None,
                        }
                    )
                frame_rows.append(
                    {
                        "frame": idx,
                        "time_s": round(t, 3),
                        "camera_pitch_deg": round(pitch, 2),
                        "n_detections": len(dets),
                        "palm_detected": bool(dets),
                        "target_state": state,
                        "target_class": target.label if target is not None else None,
                        "target_id": target.track_id if target is not None else None,
                        "vertical_deg": _r(v if state == "locked" else None),
                        "horizontal_deg": _r(h if state == "locked" else None),
                        "vertical_raw_deg": _r(v_raw),
                        "horizontal_raw_deg": _r(h_raw),
                    }
                )
                n += 1
                if cfg.show:
                    cv2.imshow("Palm Tree Angle Detection  (q = quit)", canvas)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if n % 25 == 0 or n == total:
                    _progress(n, total, time.perf_counter() - t0)
        if cfg.show:
            cv2.destroyAllWindows()

        elapsed = time.perf_counter() - t0
        frames_csv, dets_csv = save_tables(out_dir, stem, frame_rows, det_rows)
        plot = save_timeline(out_dir / f"{stem}_timeline.png", frame_rows, stem)
        summary = summarize(frame_rows, det_rows)
        ripeness_outputs = {}
        if self.grader:
            counts = self.grader.counts()
            summary["ffb_ripeness"] = {
                "model": str(cfg.ripeness_model),
                "bunches_counted": sum(counts.values()),
                "per_grade": counts,
                "counted_after_frames": cfg.min_bunch_frames,
            }
            if self.scale is not None:
                summary["ffb_weight"] = _weight_summary(self.grader, self.scale)
            ripeness_outputs = {
                "bunches_csv": str(save_csv(out_dir / f"{stem}_bunches.csv", self.grader.bunch_rows())),
                "ripeness_chart": str(save_ripeness_chart(out_dir / f"{stem}_ripeness.png", counts, stem)),
            }
        summary.update(
            source=str(cfg.source),
            model=str(cfg.model),
            camera_tilt_source=pitch_src.describe(),
            video_codec=writer.codec,
            processing_fps=round(n / max(elapsed, 1e-6), 2),
            outputs={
                "video": str(video_path),
                "frames_csv": str(frames_csv),
                "detections_csv": str(dets_csv),
                "timeline": str(plot) if plot else None,
                **ripeness_outputs,
            },
            settings=asdict(cfg),
        )
        summary = _portable_paths(summary)
        (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    # --- image ---
    def run_image(self) -> dict:
        cfg = self.cfg
        frame = cv2.imread(cfg.source)
        if frame is None:
            raise FileNotFoundError(cfg.source)
        H, W = frame.shape[:2]
        pitch_src = load_pitch_source(None, cfg.telemetry, cfg.camera_pitch)
        pitch = pitch_src.at(0.0)
        cam = CameraModel(W, H, cfg.dfov_deg)
        ow, oh = output_size(W, H, cfg.max_side)
        scale = ow / W
        cam_out = cam.resized(ow, oh)
        dets = self.detector(frame, track=False)
        grades = self.grader.update(frame, dets) if self.grader else [None] * len(dets)
        counts = self.grader.tally(grades) if self.grader else None
        weights = self.grader.tally_weights(grades) if self.grader else None
        total_kg = round(sum(weights.values()), 1) if weights is not None else None
        sizes = self.grader.tally_sizes(grades) if self.grader else None
        target, state = TargetSelector((W, H)).update(dets, 0.0)
        shown = [d.scaled(scale) for d in dets]
        shown_target = _match(target, shown, scale) if target is not None else None
        v = h = point = None
        if shown_target is not None:
            point = shown_target.point(cfg.target_point)
            v, h = cam_out.angles(*point, pitch)
        history = AngleHistory(10.0)
        canvas = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        Hud(cam_out, brand=cfg.brand, font=cfg.font).render(
            canvas,
            HudState(
                0.0, 0, pitch, pitch_src.label.upper(), shown, shown_target, state, point, v, h, history,
                grades, counts, total_kg, _size_tiles(sizes, self.scale),
            ),
        )  # fmt: skip
        out = Path(cfg.out_dir) / f"{Path(cfg.source).stem}_angles.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return {
            "source": cfg.source,
            "output": str(out),
            "detections": len(dets),
            "vertical_deg": _r(v),
            "horizontal_deg": _r(h),
            "camera_pitch_deg": pitch,
            "ffb_ripeness": counts,
            "ffb_weight_kg": weights,
            "ffb_total_weight_kg": total_kg,
            "ffb_size_classes": sizes,
        }

    def _total_kg(self) -> float | None:
        weights = self.grader.weights() if self.grader else None
        return None if weights is None else sum(weights.values())


def _weight_scale(cfg: RunConfig) -> WeightScale:
    if cfg.weight_scale:
        return WeightScale.parse(cfg.weight_scale, cfg.default_bunch_kg)
    return WeightScale() if cfg.default_bunch_kg is None else WeightScale(default_kg=cfg.default_bunch_kg)


def _weight_summary(grader: RipenessGrader, scale: WeightScale) -> dict:
    rows = [r for r in grader.bunch_rows() if r["est_weight_kg"] is not None]
    per_grade = grader.weights()
    return {
        "estimated_total_kg": round(sum(per_grade.values()), 1),
        "per_grade_kg": per_grade,
        "bunches_weighed": len(rows),
        "sized_against_trunk": sum(r["size_source"] == "trunk" for r in rows),
        "default_weight_no_trunk": sum(r["size_source"] != "trunk" for r in rows),
        "per_size_class": grader.size_counts(),
        "size_class_ranges": scale.size_ranges(),
        "scale": scale.describe(),
        "note": "estimate from bunch size next to its trunk; empty bunches are not weighed",
    }


def _size_tiles(sizes: dict[str, int] | None, scale: WeightScale | None) -> list[tuple[str, int, str]] | None:
    """(size class, bunches, weight range) for the HUD tiles."""
    if sizes is None or scale is None:
        return None
    ranges = scale.size_ranges()
    return [(name, n, ranges[name]) for name, n in sizes.items()]


def _match(target: Detection, shown: list[Detection], scale: float) -> Detection:
    """The display (smoothed) version of the target; a held target is no longer detected."""
    if target.track_id is not None:
        for d in shown:
            if d.track_id == target.track_id:
                return d
    else:
        best = max(shown, key=lambda d: _iou(d.box, target.scaled(scale).box), default=None)
        if best is not None and _iou(best.box, target.scaled(scale).box) > 0.5:
            return best
    return target.scaled(scale)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _r(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 2)


def _portable_paths(obj):
    """Rewrite absolute paths inside the project as project-relative POSIX paths.

    The run summary is shared with the outputs, so it must not carry machine-specific paths.
    """
    if isinstance(obj, dict):
        return {k: _portable_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_portable_paths(v) for v in obj]
    if isinstance(obj, str) and Path(obj).is_absolute():
        try:
            return Path(obj).resolve().relative_to(PROJECT_ROOT).as_posix()
        except (ValueError, OSError):
            return obj
    return obj


def _progress(n: int, total: int | None, elapsed: float) -> None:
    fps = n / max(elapsed, 1e-6)
    if total:
        eta = (total - n) / max(fps, 1e-6)
        log.info(
            "%5d / %d frames  (%4.1f%%)  %.1f fps  ETA %dm%02ds", n, total, 100 * n / total, fps, eta // 60, eta % 60
        )
    else:
        log.info("%5d frames  %.1f fps", n, fps)
