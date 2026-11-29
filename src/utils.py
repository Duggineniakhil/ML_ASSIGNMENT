"""Small helpers shared across the project."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def load_class_names(path: str | Path = "configs/classes.yaml") -> list[str]:
    return list(load_yaml(path)["names"])


def link_or_copy(src: Path, dst: Path) -> None:
    """Symlink src to dst (cheap on Kaggle/Linux); copy if symlinks are not allowed."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS)


def path_size_mb(path: str | Path) -> float:
    """Size of a file, or of every file in a directory (OpenVINO exports are folders)."""
    p = Path(path)
    if p.is_file():
        return p.stat().st_size / 1e6
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def pretty_name(name: str) -> str:
    """'stop_sign' -> 'Stop Sign'."""
    return name.replace("_", " ").title()
