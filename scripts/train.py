"""Train the YOLO26 palm-part detector.

    python scripts/train.py                                  # V2 dataset, yolo26s, 150 epochs
    python scripts/train.py --model yolo26m.pt --batch 8
    python scripts/train.py --resume RUNS/palm_detector_v2/weights/last.pt

Vertical flips are disabled: the drone films palms from the side, so trees are always upright.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "DATASETS" / "UNIFIED_PALM_YOLO26_V2" / "data.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--model", default="yolo26s.pt", help="pretrained checkpoint (n/s/m/l/x)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=30, help="early stopping patience (epochs)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto (60%% of GPU memory)")
    ap.add_argument("--device", default=None, help="0, 0,1, cpu ... (default: auto)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", default=str(ROOT / "RUNS"))
    ap.add_argument("--name", default="palm_detector_v2")
    ap.add_argument("--resume", default=None, help="last.pt of an interrupted run")
    args = ap.parse_args()

    if args.resume:
        YOLO(args.resume).train(resume=True)
        return

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=0,
        deterministic=True,
        flipud=0.0,  # side-view footage: never upside down
        fliplr=0.5,
        close_mosaic=10,
        plots=True,
    )
    best = Path(model.trainer.best)
    print(f"\nbest weights: {best}")
    YOLO(best).export(format="onnx", imgsz=args.imgsz, simplify=True)


if __name__ == "__main__":
    main()
