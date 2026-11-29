"""Measure FPS (and optionally mAP) for several model variants on the same images.

Images are loaded into memory first, so disk reads are not timed. Each model gets
warm-up runs before timing. Results are appended to a CSV and printed as a Markdown
table you can paste into the README. One annotated sample per model is saved for the
before/after comparison.

    # Laptop CPU
    python -m src.optimize.benchmark --models weights/yolo11n_nav.pt weights/yolo11n_nav.onnx \
        weights/yolo11n_nav_openvino_model weights/yolo11n_nav_int8_openvino_model \
        --images datasets/nav/images/val --device cpu --tag laptop-i5-1335U

    # Kaggle GPU, with mAP
    python -m src.optimize.benchmark --models weights/yolo11n_nav.pt weights/yolo11n_nav.engine \
        --images datasets/nav/images/val --device 0 --half --data datasets/nav/data.yaml --tag kaggle-T4
"""
from __future__ import annotations

import argparse
import csv
import platform
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.detection.infer import to_detections
from src.distance.estimator import DistanceEstimator
from src.utils import list_images, path_size_mb
from src.viz.draw import draw_detections

FIELDS = ["tag", "model", "device", "half", "imgsz", "size_mb", "fps", "latency_ms", "map50", "map50_95"]


def benchmark_model(path: str, images: list, device: str, imgsz: int, half: bool, warmup: int) -> tuple[float, float]:
    model = YOLO(path, task="detect")
    for img in images[:warmup]:
        model.predict(img, imgsz=imgsz, device=device, half=half, verbose=False)
    t0 = time.perf_counter()
    for img in images:
        model.predict(img, imgsz=imgsz, device=device, half=half, verbose=False)
    total = time.perf_counter() - t0
    return len(images) / total, 1000 * total / len(images)


def evaluate_map(path: str, data: str, device: str, imgsz: int, half: bool) -> tuple[float, float]:
    m = YOLO(path, task="detect").val(data=data, imgsz=imgsz, device=device, half=half, batch=1,
                                      plots=False, verbose=False)
    return float(m.box.map50), float(m.box.map)


def save_sample(path: str, image, out_dir: Path, device: str, imgsz: int, estimator: DistanceEstimator) -> None:
    r = YOLO(path, task="detect").predict(image, imgsz=imgsz, device=device, conf=0.35, verbose=False)[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{Path(path).stem}.jpg"), draw_detections(r.orig_img, to_detections(r, estimator)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--images", required=True, help="folder of test images")
    ap.add_argument("--n", type=int, default=100, help="images to time")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--half", action="store_true", help="FP16 (GPU, .pt models only)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--data", default=None, help="data.yaml; if given, also compute mAP")
    ap.add_argument("--tag", default=platform.node(), help="label for this machine, e.g. kaggle-T4")
    ap.add_argument("--out", default="results/benchmark.csv")
    ap.add_argument("--samples", default="results/samples")
    ap.add_argument("--camera", default="configs/camera.yaml")
    args = ap.parse_args()

    paths = list_images(args.images)[: args.n]
    if not paths:
        raise SystemExit(f"No images in {args.images}")
    images = [cv2.imread(str(p)) for p in paths]
    estimator = DistanceEstimator(args.camera)

    rows = []
    for mp in args.models:
        if not Path(mp).exists():
            print(f"skip {mp} (not found)")
            continue
        # FP16 flag only applies to PyTorch weights; exported formats keep their own precision
        half = args.half and mp.endswith(".pt")
        print(f"Benchmarking {mp} on {args.device}{' FP16' if half else ''} ...")
        fps, lat = benchmark_model(mp, images, args.device, args.imgsz, half, args.warmup)
        map50 = map5095 = None
        if args.data:
            map50, map5095 = evaluate_map(mp, args.data, args.device, args.imgsz, half)
        save_sample(mp, images[0], Path(args.samples) / args.tag, args.device, args.imgsz, estimator)
        rows.append(dict(tag=args.tag, model=Path(mp).name, device=args.device, half=half, imgsz=args.imgsz,
                         size_mb=round(path_size_mb(mp), 2), fps=round(fps, 1), latency_ms=round(lat, 1),
                         map50=None if map50 is None else round(map50, 3),
                         map50_95=None if map5095 is None else round(map5095, 3)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerows(rows)

    print("\n| " + " | ".join(FIELDS) + " |")
    print("|" + "---|" * len(FIELDS))
    for r in rows:
        print("| " + " | ".join("-" if r[k] is None else str(r[k]) for k in FIELDS) + " |")
    print(f"\nAppended to {out}; samples in {Path(args.samples) / args.tag}")


if __name__ == "__main__":
    main()
