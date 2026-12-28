"""Train the FFB ripeness classifier (unripe / underripe / ripe / overripe / emptybunch).

    python scripts/train_ripeness.py                              # yolo26s-cls, 224 px, 100 epochs
    python scripts/train_ripeness.py --model yolo26n-cls.pt       # faster on CPU
    python scripts/train_ripeness.py --resume RUNS/ripeness_classifier/weights/last.pt

Dataset: DATASETS/Ripeness_Dataset (train / val / test, one folder per class).
NOTEBOOK/train_ripeness_classifier_colab.ipynb is the Colab version that produced RUNS/ripeness_dataset_run.

Colour is the ripeness signal (black/purple -> red-orange -> dull/brown), so hue jitter is off and
RandAugment is disabled: its posterize/solarize/colour operations would turn one stage into another.
Geometry (crop scale, flips) is augmented freely, since a bunch has no fixed up direction.
After training, the best weights are evaluated on the held-out test split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "DATASETS" / "Ripeness_Dataset"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--model", default="yolo26s-cls.pt", help="pretrained checkpoint (n/s/m/l/x)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25, help="early stopping patience (epochs)")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None, help="0, cpu ... (default: auto)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", default=str(ROOT / "RUNS"))
    ap.add_argument("--name", default="ripeness_classifier")
    ap.add_argument("--resume", default=None, help="last.pt of an interrupted run")
    args = ap.parse_args()

    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
    else:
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
            # augmentation: geometry yes, colour almost none
            auto_augment=None,
            hsv_h=0.0,
            hsv_s=0.15,
            hsv_v=0.25,
            fliplr=0.5,
            flipud=0.5,
            scale=0.3,  # random crops keep 70-100 % of the image
            erasing=0.2,
            dropout=0.1,
            plots=True,
        )

    best = Path(model.trainer.best)
    print(f"\nbest weights: {best}")
    metrics = YOLO(best).val(data=args.data, split="test", imgsz=args.imgsz, plots=True)
    print(f"test top-1 accuracy: {metrics.top1:.3f}   top-5: {metrics.top5:.3f}")
    YOLO(best).export(format="onnx", imgsz=args.imgsz)


if __name__ == "__main__":
    main()
