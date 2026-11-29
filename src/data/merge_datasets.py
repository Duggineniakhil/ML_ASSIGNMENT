"""Merge BDD100K and YOLO-format datasets into one dataset with a single class list.

Reads configs/sources.yaml, remaps each source's class names onto configs/classes.yaml,
links the images into <output>/images/{train,val} and writes <output>/data.yaml.

    python -m src.data.merge_datasets --config configs/sources.yaml
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from src.data.convert_bdd import convert_bdd
from src.utils import IMG_EXTS, link_or_copy, load_class_names, load_yaml, save_yaml

# Folder names used by different exporters -> our split names
# "test" is skipped unless a source sets include_test: true, because some test splits have no labels
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "val"}


def _source_names(root: Path) -> list[str]:
    """Class names of a YOLO dataset, from its data.yaml (list or {id: name} dict)."""
    for name in ("data.yaml", "dataset.yaml"):
        cfg = root / name
        if cfg.exists():
            names = load_yaml(cfg)["names"]
            return list(names.values()) if isinstance(names, dict) else list(names)
    raise FileNotFoundError(f"No data.yaml in {root}")


def _split_dirs(root: Path, include_test: bool = False):
    """Yield (our_split, images_dir, labels_dir) for both common YOLO layouts."""
    for folder, split in SPLIT_ALIASES.items():
        if folder == "test" and not include_test:
            continue
        # Roboflow layout: root/train/images + root/train/labels
        if (root / folder / "images").is_dir():
            yield split, root / folder / "images", root / folder / "labels"
        # Ultralytics layout: root/images/train + root/labels/train
        elif (root / "images" / folder).is_dir():
            yield split, root / "images" / folder, root / "labels" / folder


def merge_yolo_source(src: dict, out: Path, class_names: list[str]) -> Counter:
    root = Path(src["root"])
    src_names = _source_names(root)
    cmap = {k.lower(): v for k, v in src["class_map"].items()}
    # source class id -> our class id (None = drop)
    id_map = {i: (class_names.index(cmap[n.lower()]) if n.lower() in cmap else None)
              for i, n in enumerate(src_names)}
    unmapped = [n for n in src_names if n.lower() not in cmap]
    if unmapped:
        print(f"  [{src['name']}] dropping unmapped classes: {unmapped}")

    # max_images: an int for every split, or {train: n, val: n}
    limit = src.get("max_images")
    counts: Counter = Counter()
    for split, img_dir, lbl_dir in _split_dirs(root, src.get("include_test", False)):
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        n = limit.get(split) if isinstance(limit, dict) else limit
        if n and len(imgs) > n:
            imgs = random.Random(0).sample(imgs, n)
        for img in imgs:
            lines = []
            lbl = lbl_dir / f"{img.stem}.txt"
            if lbl.exists():
                for row in lbl.read_text(encoding="utf-8").splitlines():
                    parts = row.split()
                    # 5 values = box. More values = polygon; skip those to keep it simple.
                    if len(parts) != 5:
                        continue
                    new_id = id_map.get(int(parts[0]))
                    if new_id is not None:
                        lines.append(" ".join([str(new_id), *parts[1:]]))
            stem = f"{src['name']}_{img.stem}"
            link_or_copy(img, out / "images" / split / f"{stem}{img.suffix}")
            dst = out / "labels" / split / f"{stem}.txt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("\n".join(lines), encoding="utf-8")
            counts[split] += 1
    return counts


def class_histogram(out: Path, class_names: list[str]) -> dict[str, Counter]:
    hist = {}
    for split in ("train", "val"):
        c: Counter = Counter()
        for f in (out / "labels" / split).glob("*.txt"):
            for row in f.read_text(encoding="utf-8").splitlines():
                if row.strip():
                    c[class_names[int(row.split()[0])]] += 1
        hist[split] = c
    return hist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/sources.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    out = Path(cfg["output"])
    class_names = load_class_names(cfg.get("classes", "configs/classes.yaml"))

    for src in cfg["sources"]:
        print(f"Merging {src['name']} ({src['type']})")
        if src["type"] == "bdd":
            for split, s in src["splits"].items():
                n = convert_bdd(s["labels"], s["images"], out, split, src["class_map"], class_names,
                                prefix=src["name"], max_images=s.get("max_images"))
                print(f"  {split}: {n} images")
        elif src["type"] == "yolo":
            if not Path(src["root"]).exists():
                print(f"  SKIPPED: {src['root']} not found")
                continue
            print(f"  {dict(merge_yolo_source(src, out, class_names))}")
        else:
            raise ValueError(f"Unknown source type {src['type']}")

    save_yaml({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
               "names": dict(enumerate(class_names))}, out / "data.yaml")

    for split, c in class_histogram(out, class_names).items():
        print(f"{split} boxes per class: {dict(c)}")
    print(f"Dataset ready: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
