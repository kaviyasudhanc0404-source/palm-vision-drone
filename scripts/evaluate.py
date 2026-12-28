"""Evaluate a trained model on the held-out test split and print per-class metrics.

python scripts/evaluate.py
python scripts/evaluate.py --model RUNS/palm_detector_v2/weights/best.pt --split val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "RUNS" / "palm_yolo26_run" / "weights" / "best.pt"))
    ap.add_argument("--data", default=str(ROOT / "DATASETS" / "UNIFIED_PALM_YOLO26_V2" / "data.yaml"))
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--save-json", default=None, help="write the metrics to this file")
    args = ap.parse_args()

    metrics = YOLO(args.model).val(
        data=args.data, split=args.split, imgsz=args.imgsz, device=args.device, plots=True, verbose=False
    )
    names = metrics.names
    rows = {
        names[c]: {
            "precision": round(float(metrics.box.p[i]), 3),
            "recall": round(float(metrics.box.r[i]), 3),
            "mAP50": round(float(metrics.box.ap50[i]), 3),
            "mAP50-95": round(float(metrics.box.ap[i]), 3),
        }
        for i, c in enumerate(metrics.ap_class_index)
    }
    rows["all"] = {
        "precision": round(float(metrics.box.mp), 3),
        "recall": round(float(metrics.box.mr), 3),
        "mAP50": round(float(metrics.box.map50), 3),
        "mAP50-95": round(float(metrics.box.map), 3),
    }

    print(f"\n{'class':<12}{'P':>8}{'R':>8}{'mAP50':>9}{'mAP50-95':>10}")
    for name, m in rows.items():
        print(f"{name:<12}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['mAP50']:>9.3f}{m['mAP50-95']:>10.3f}")
    if args.save_json:
        Path(args.save_json).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
