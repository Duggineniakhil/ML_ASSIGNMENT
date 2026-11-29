"""Convert BDD100K detection labels (JSON) to YOLO txt format.

BDD100K JSON is a list of frames:
    [{"name": "abc.jpg", "labels": [{"category": "car", "box2d": {"x1":..,"y1":..,"x2":..,"y2":..}}, ...]}, ...]
Both the original release (bdd100k_labels_images_*.json) and det_20 use this layout.

Example:
    python -m src.data.convert_bdd --labels det_train.json --images images/100k/train \
        --out datasets/bdd_only --split train --max-images 6000
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.utils import link_or_copy, load_class_names, save_yaml

BDD_W, BDD_H = 1280, 720  # every BDD100K image has this size
MIN_BOX_PX = 4            # drop boxes smaller than this (mostly annotation noise)


def bdd_box_to_yolo(box: dict, w: int = BDD_W, h: int = BDD_H) -> tuple[float, float, float, float] | None:
    x1, y1 = max(0.0, box["x1"]), max(0.0, box["y1"])
    x2, y2 = min(float(w), box["x2"]), min(float(h), box["y2"])
    bw, bh = x2 - x1, y2 - y1
    if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
        return None
    return (x1 + bw / 2) / w, (y1 + bh / 2) / h, bw / w, bh / h


def convert_bdd(
    labels_json: str | Path,
    images_dir: str | Path,
    out_root: str | Path,
    split: str,
    class_map: dict[str, str],
    class_names: list[str],
    prefix: str = "bdd",
    max_images: int | None = None,
    seed: int = 0,
) -> int:
    """Write YOLO labels for one split. Returns the number of images written."""
    images_dir, out_root = Path(images_dir), Path(out_root)
    class_map = {k.lower(): v for k, v in class_map.items()}
    name_to_id = {n: i for i, n in enumerate(class_names)}

    with open(labels_json, "r", encoding="utf-8") as f:
        frames = json.load(f)

    if max_images and len(frames) > max_images:
        random.Random(seed).shuffle(frames)
        frames = frames[:max_images]

    written = 0
    for frame in frames:
        img_path = images_dir / frame["name"]
        if not img_path.exists():
            continue
        lines = []
        for lab in frame.get("labels") or []:
            target = class_map.get(str(lab.get("category", "")).lower())
            if target is None or "box2d" not in lab:
                continue
            yolo = bdd_box_to_yolo(lab["box2d"])
            if yolo:
                lines.append(f"{name_to_id[target]} " + " ".join(f"{v:.6f}" for v in yolo))

        stem = f"{prefix}_{img_path.stem}"
        link_or_copy(img_path, out_root / "images" / split / f"{stem}{img_path.suffix}")
        label_file = out_root / "labels" / split / f"{stem}.txt"
        label_file.parent.mkdir(parents=True, exist_ok=True)
        # Empty label files are kept on purpose: they are background images.
        label_file.write_text("\n".join(lines), encoding="utf-8")
        written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="BDD100K detection JSON")
    ap.add_argument("--images", required=True, help="folder with the matching images")
    ap.add_argument("--out", default="datasets/bdd_only")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--classes", default="configs/classes.yaml")
    ap.add_argument("--max-images", type=int, default=None)
    args = ap.parse_args()

    names = load_class_names(args.classes)
    cmap = {"traffic sign": "traffic_sign", "person": "person", "pedestrian": "person", "car": "car"}
    n = convert_bdd(args.labels, args.images, args.out, args.split, cmap, names, max_images=args.max_images)
    save_yaml({"path": str(Path(args.out).resolve()), "train": "images/train", "val": "images/val",
               "names": dict(enumerate(names))}, Path(args.out) / "data.yaml")
    print(f"Wrote {n} images to {args.out}/{args.split}")


if __name__ == "__main__":
    main()
