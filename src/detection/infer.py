"""Detect objects, estimate their distance, and save annotated images or video.

Works with any model Ultralytics can load: .pt, .onnx, *_openvino_model/, .engine.

    python -m src.detection.infer --weights weights/yolo11n_nav.pt --source samples/ --out results/infer
    python -m src.detection.infer --weights weights/yolo11n_nav.pt --source drive.mp4
    python -m src.detection.infer --weights yolo11n.pt --source 0 --show     # webcam
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.distance.estimator import DistanceEstimator
from src.utils import VIDEO_EXTS
from src.viz.draw import Detection, draw_detections, draw_fps


def to_detections(result, estimator: DistanceEstimator | None, method: str = "auto") -> list[Detection]:
    """Convert one Ultralytics result into Detection objects with distances."""
    h, w = result.orig_shape
    dets = []
    for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        name = result.names[int(cls)].replace(" ", "_")  # COCO 'stop sign' -> 'stop_sign'
        dist = None
        if estimator is not None:
            est = estimator.estimate(name, box, w, h, method)
            dist = est.range_m if est else None
        dets.append(Detection(name, conf, tuple(box), dist))
    return dets


def run(weights: str, source: str, out: str, camera: str, method: str, conf: float, imgsz: int,
        device: str | None, show: bool, show_conf: bool) -> None:
    model = YOLO(weights, task="detect")
    estimator = DistanceEstimator(camera)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = int(source) if source.isdigit() else source
    is_video = isinstance(src, int) or Path(source).suffix.lower() in VIDEO_EXTS
    writer = None
    fps_smooth = 0.0

    t_prev = time.perf_counter()
    for r in model.predict(src, stream=True, conf=conf, imgsz=imgsz, device=device, verbose=False):
        dets = to_detections(r, estimator, method)
        frame = draw_detections(r.orig_img, dets, show_conf)

        now = time.perf_counter()
        fps = 1.0 / max(now - t_prev, 1e-6)
        t_prev = now
        fps_smooth = fps if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * fps

        if is_video:
            draw_fps(frame, fps_smooth)
            if writer is None:
                h, w = frame.shape[:2]
                name = "webcam.mp4" if isinstance(src, int) else Path(source).stem + "_annotated.mp4"
                writer = cv2.VideoWriter(str(out_dir / name), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            writer.write(frame)
        else:
            cv2.imwrite(str(out_dir / Path(r.path).name), frame)
            summary = ", ".join(f"{d.name} {d.distance_m:.1f}m" if d.distance_m else d.name for d in dets)
            print(f"{Path(r.path).name}: {summary or 'nothing detected'}")

        if show:
            cv2.imshow("detections", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Saved to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="image, folder, video file, or webcam index")
    ap.add_argument("--out", default="results/infer")
    ap.add_argument("--camera", default="configs/camera.yaml")
    ap.add_argument("--method", default="auto", choices=["auto", "pinhole", "ground"])
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--show-conf", action="store_true")
    args = ap.parse_args()
    run(args.weights, args.source, args.out, args.camera, args.method, args.conf, args.imgsz,
        args.device, args.show, args.show_conf)


if __name__ == "__main__":
    main()
