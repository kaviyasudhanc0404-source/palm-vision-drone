"""Command line interface.

python -m palm_angle videos/flight.mp4
python -m palm_angle videos/flight.mp4 --camera-pitch 25 --stride 2
python -m palm_angle videos/flight.mp4 --no-ripeness
python -m palm_angle videos/flight.mp4 --weight-scale 0.12:5,0.2:10,0.3:15,0.45:25
python -m palm_angle videos/DJI_0042.MP4 --telemetry videos/DJI_0042.SRT
python -m palm_angle photo.jpg
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .analyzer import DEFAULT_BRAND, DEFAULT_MODEL, AngleAnalyzer, RunConfig
from .weight import WeightScale


def _scale_text(scale: WeightScale) -> str:
    return ",".join(f"{r:g}:{w:g}" for r, w in zip(scale.ratios, scale.weights))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="palm_angle",
        description="Detect oil palms with YOLO26, measure the vertical / horizontal angle to the target palm "
        "and grade the ripeness of every fresh fruit bunch.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("source", help="video file, image file or webcam index (0)")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="YOLO26 weights (.pt or .onnx)")
    p.add_argument("--out", dest="out_dir", default=RunConfig.out_dir, help="output folder")

    g = p.add_argument_group("detection")
    g.add_argument("--conf", type=float, default=0.30, help="confidence threshold")
    g.add_argument(
        "--track-conf", type=float, default=0.10, help="weaker boxes that may still extend an existing track"
    )
    g.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold")
    g.add_argument("--imgsz", type=int, default=640, help="inference size")
    g.add_argument("--device", default=None, help="cpu, 0, 0,1 ... (default: auto)")

    g = p.add_argument_group("video")
    g.add_argument("--stride", type=int, default=1, help="process every N-th frame (2 = twice as fast)")
    g.add_argument("--start", dest="start_s", type=float, default=0.0, help="start time (s)")
    g.add_argument("--max-frames", type=int, default=None, help="stop after N processed frames")
    g.add_argument("--max-side", type=int, default=1920, help="long side of the output video (px)")
    g.add_argument("--crf", type=int, default=18, help="H.264 quality (lower = better, 18 = visually lossless)")
    g.add_argument("--show", action="store_true", help="show a live preview window")

    g = p.add_argument_group("camera and angles")
    g.add_argument(
        "--dfov",
        dest="dfov_deg",
        type=float,
        default=82.0,
        help="diagonal field of view of the camera in the recording mode (deg)",
    )
    g.add_argument(
        "--camera-pitch",
        type=float,
        default=None,
        help="fixed camera tilt (deg): 0 level, + up, - down. Default: DJI .SRT next to the video, else not set "
        "(vertical angles are then relative to the image centre)",
    )
    g.add_argument("--telemetry", default=None, help="DJI .SRT or flight-log .CSV with the gimbal pitch")
    g.add_argument(
        "--telemetry-offset",
        dest="telemetry_offset_s",
        type=float,
        default=0.0,
        help="flight-log time (s) at the first video frame (CSV only)",
    )
    g.add_argument(
        "--target-point",
        choices=("center", "top", "bottom"),
        default="center",
        help="point of the target box the angle is measured to",
    )
    g.add_argument(
        "--hold",
        dest="hold_seconds",
        type=float,
        default=1.0,
        help="keep a briefly lost target for this long before switching (s)",
    )

    g = p.add_argument_group("FFB ripeness")
    g.add_argument("--ripeness-model", default=RunConfig.ripeness_model, help="YOLO26-cls ripeness weights")
    g.add_argument("--no-ripeness", action="store_true", help="angles only, no ripeness grading")
    g.add_argument(
        "--min-bunch-frames", type=int, default=3, help="a bunch is counted once it was tracked for this many frames"
    )

    g = p.add_argument_group("FFB weight estimate (bunch size next to its trunk)")
    g.add_argument("--no-weight", action="store_true", help="do not estimate bunch weights")
    g.add_argument(
        "--weight-scale",
        default=None,
        help="bunch/trunk width ratio -> kg, as ratio:kg pairs. Default: " + _scale_text(WeightScale()),
    )
    g.add_argument(
        "--default-bunch-kg",
        type=float,
        default=None,
        help=f"weight of a bunch with no trunk to compare with (default {WeightScale().default_kg:g})",
    )

    g = p.add_argument_group("style")
    g.add_argument("--brand", default=DEFAULT_BRAND, help="footer text ('' to hide)")
    g.add_argument("--font", default=None, help="TrueType font file for the HUD")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.no_ripeness:
        args.ripeness_model = None
    args.estimate_weight = not args.no_weight
    if args.weight_scale:
        try:
            WeightScale.parse(args.weight_scale)
        except ValueError as err:
            parser.error(str(err))
    cfg = RunConfig(**{k: v for k, v in vars(args).items() if k not in ("no_ripeness", "no_weight")})
    cfg.brand = cfg.brand or None
    try:
        summary = AngleAnalyzer(cfg).run()
    except PermissionError as err:
        logging.error(err)
        return 1
    summary.pop("settings", None)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
