"""Merge BDD100K and YOLO-format datasets into one dataset with a single class list.

Reads configs/sources.yaml, remaps each source's class names onto configs/classes.yaml,
links the images into <output>/images/{train,val} and writes <output>/data.yaml.

    python -m src.data.merge_datasets --config configs/sources.yaml
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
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


def find_root(src: dict, search_dirs: list[str]) -> Path | None:
    """Locate a dataset by content: the first data.yaml whose class names include every
    class_map key. Used when `root` is wrong, because Kaggle mount paths vary."""
    wanted = {k.lower() for k in src["class_map"]}
    for base in search_dirs:
        for dirpath, dirnames, filenames in os.walk(base):
            # Never descend into image/label folders (tens of thousands of files)
            dirnames[:] = [d for d in dirnames if d not in ("images", "labels")]
            for name in ("data.yaml", "dataset.yaml"):
                if name in filenames:
                    try:
                        names = {n.lower() for n in _source_names(Path(dirpath))}
                    except Exception:
                        continue
                    if wanted <= names:
                        return Path(dirpath)
    return None


def merge_yolo_source(src: dict, root: Path, out: Path, class_names: list[str]) -> Counter:
    src_names = _source_names(root)
    cmap = {k.lower(): v for k, v in src["class_map"].items()}
    # source class id -> our class id (None = drop)
    id_map = {i: (class_names.index(cmap[n.lower()]) if n.lower() in cmap else None)
              for i, n in enumerate(src_names)}
    unmapped = [n for n in src_names if n.lower() not in cmap]
    if unmapped:
        print(f"  [{src['name']}] dropping unmapped classes: {unmapped}")

    # (split, image, label_dir) for every image
    items = []
    for split, img_dir, lbl_dir in _split_dirs(root, src.get("include_test", False)):
        items += [(split, p, lbl_dir) for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]

    # Some exports put everything in one split. Pool the images and re-split them
    # (always when resplit_val is set, automatically when there is no train split).
    val_ratio = src.get("resplit_val")
    if val_ratio is None and items and not any(s == "train" for s, _, _ in items):
        val_ratio = 0.2
        print(f"  [{src['name']}] no train split found, re-splitting 80/20")
    if val_ratio:
        random.Random(0).shuffle(items)
        n_val = int(len(items) * val_ratio)
        items = [("val" if i < n_val else "train", p, d) for i, (_, p, d) in enumerate(items)]

    # max_images: an int for every split, or {train: n, val: n}
    limit = src.get("max_images")
    if limit:
        by_split: dict[str, list] = {}
        for it in items:
            by_split.setdefault(it[0], []).append(it)
        items = []
        for split, its in by_split.items():
            n = limit.get(split) if isinstance(limit, dict) else limit
            items += random.Random(0).sample(its, n) if n and len(its) > n else its

    counts: Counter = Counter()
    for split, img, lbl_dir in items:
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

    # Start clean, so files from an earlier run (e.g. a different split) cannot linger
    for sub in ("images", "labels"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)

    for src in cfg["sources"]:
        print(f"Merging {src['name']} ({src['type']})")
        if src["type"] == "bdd":
            for split, s in src["splits"].items():
                n = convert_bdd(s["labels"], s["images"], out, split, src["class_map"], class_names,
                                prefix=src["name"], max_images=s.get("max_images"))
                print(f"  {split}: {n} images")
        elif src["type"] == "yolo":
            root = Path(src["root"])
            if not (root / "data.yaml").exists() and src.get("auto_find"):
                found = find_root(src, cfg.get("search_dirs", ["/kaggle/input"]))
                if found:
                    print(f"  {root} not found, using {found}")
                    root = found
            if not root.exists():
                print(f"  SKIPPED: {root} not found")
                continue
            print(f"  {dict(merge_yolo_source(src, root, out, class_names))}")
        else:
            raise ValueError(f"Unknown source type {src['type']}")

    save_yaml({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
               "names": dict(enumerate(class_names))}, out / "data.yaml")

    for split, c in class_histogram(out, class_names).items():
        print(f"{split} boxes per class: {dict(c)}")
    print(f"Dataset ready: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
