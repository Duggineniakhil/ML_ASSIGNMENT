"""Fine-tune a COCO-pretrained YOLO model on the merged navigation dataset (transfer learning).

The backbone already knows general visual features from COCO; we only retrain it on
our classes. Run this on a GPU (Kaggle T4/P100).

    python -m src.detection.train --data datasets/nav/data.yaml --model yolo11n.pt --epochs 50
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def train(data: str, model: str, epochs: int, imgsz: int, batch: int, device: str | None,
          name: str, patience: int, freeze: int | None, workers: int) -> Path:
    yolo = YOLO(model)  # loads pretrained COCO weights; the head is rebuilt for our classes
    yolo.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="runs/train",
        name=name,
        exist_ok=True,
        patience=patience,  # early stopping
        freeze=freeze,      # e.g. 10 freezes the backbone for faster, lighter fine-tuning
        workers=workers,
        cos_lr=True,
        plots=True,
    )
    best = Path(yolo.trainer.best)
    out = Path("weights") / f"{name}.pt"
    out.parent.mkdir(exist_ok=True)
    shutil.copy2(best, out)
    print(f"Best weights: {best}\nCopied to:    {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="datasets/nav/data.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained checkpoint (yolo11n/s/m.pt, yolov8n.pt, ...)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for first GPU, cpu for CPU")
    ap.add_argument("--name", default=None, help="run name (default: model name)")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--freeze", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    name = args.name or Path(args.model).stem + "_nav"
    train(args.data, args.model, args.epochs, args.imgsz, args.batch, args.device, name,
          args.patience, args.freeze, args.workers)


if __name__ == "__main__":
    main()
