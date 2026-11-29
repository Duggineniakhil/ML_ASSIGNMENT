"""Add stop-sign labels to BDD100K images using a COCO-pretrained YOLO model.

BDD100K only has a generic "traffic sign" class. COCO has "stop sign" (class 11), so a
COCO model can label stop signs in the BDD images. Without this, stop signs in BDD
would be unlabeled and teach the model that they are background.

A pseudo-label that overlaps an existing traffic_sign box replaces that box, so the
same sign is not labeled twice.

    python -m src.data.pseudo_label --dataset datasets/nav --prefix bdd_
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from src.utils import IMG_EXTS, load_class_names

COCO_STOP_SIGN = 11


def iou(a, b) -> float:
    """IoU of two YOLO boxes (xc, yc, w, h), normalised coords."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="datasets/nav")
    ap.add_argument("--prefix", default="bdd_", help="only relabel images whose name starts with this")
    ap.add_argument("--model", default="yolo11s.pt", help="COCO-pretrained model")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--classes", default="configs/classes.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    names = load_class_names(args.classes)
    stop_id, sign_id = names.index("stop_sign"), names.index("traffic_sign")
    model = YOLO(args.model)
    root = Path(args.dataset)

    added = 0
    for split in ("train", "val"):
        imgs = [p for p in sorted((root / "images" / split).glob(f"{args.prefix}*"))
                if p.suffix.lower() in IMG_EXTS]
        for i in range(0, len(imgs), args.batch):
            chunk = imgs[i:i + args.batch]
            results = model.predict([str(p) for p in chunk], classes=[COCO_STOP_SIGN], conf=args.conf,
                                    device=args.device, verbose=False)
            for img, r in zip(chunk, results):
                if len(r.boxes) == 0:
                    continue
                lbl = root / "labels" / split / f"{img.stem}.txt"
                rows = [l.split() for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
                for box in r.boxes.xywhn.tolist():
                    # Drop traffic_sign boxes that are really this stop sign
                    rows = [row for row in rows
                            if not (int(row[0]) == sign_id and iou(box, list(map(float, row[1:]))) > 0.5)]
                    rows.append([str(stop_id), *(f"{v:.6f}" for v in box)])
                    added += 1
                lbl.write_text("\n".join(" ".join(r) for r in rows), encoding="utf-8")
        print(f"{split}: processed {len(imgs)} images")
    print(f"Added {added} stop_sign pseudo-labels")


if __name__ == "__main__":
    main()
