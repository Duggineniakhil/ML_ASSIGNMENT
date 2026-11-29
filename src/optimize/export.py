"""Export a trained model to edge-friendly formats.

  onnx           FP32 ONNX, runs anywhere with ONNX Runtime
  openvino       FP32 OpenVINO, fast on Intel CPUs
  openvino_int8  INT8 post-training quantization (calibrated on --data images)
  engine_fp16    TensorRT FP16 (NVIDIA GPU only, e.g. on Kaggle)

    python -m src.optimize.export --weights weights/yolo11n_nav.pt --formats onnx openvino openvino_int8
    python -m src.optimize.export --weights weights/yolo11n_nav.pt --formats engine_fp16 --device 0
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

FORMATS = {
    "onnx": dict(format="onnx", simplify=True),
    "openvino": dict(format="openvino"),
    "openvino_int8": dict(format="openvino", int8=True),
    "engine_fp16": dict(format="engine", half=True),
}


def export(weights: str, fmt: str, imgsz: int, data: str | None, device: str | None) -> Path:
    kwargs = dict(FORMATS[fmt], imgsz=imgsz)
    if kwargs.get("int8"):
        if not data:
            raise ValueError("INT8 export needs --data for calibration images")
        kwargs["data"] = data
    if fmt == "engine_fp16":
        kwargs["device"] = device or 0

    out = Path(YOLO(weights).export(**kwargs))
    # FP32 and INT8 OpenVINO exports use the same folder name, so rename the INT8 one
    if fmt == "openvino_int8" and "int8" not in out.name:
        target = out.with_name(out.name.replace("_openvino_model", "_int8_openvino_model"))
        if target.exists():
            shutil.rmtree(target)
        out = out.rename(target)
    print(f"[{fmt}] -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--formats", nargs="+", default=["onnx", "openvino", "openvino_int8"], choices=list(FORMATS))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--data", default="datasets/nav/data.yaml", help="calibration data for INT8")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    # TensorRT goes first: it writes an intermediate .onnx that the FP32 ONNX export then replaces.
    # INT8 goes last: it must run after FP32 OpenVINO, or the rename step would clash with it.
    rank = {"engine_fp16": 0, "openvino_int8": 2}
    order = sorted(args.formats, key=lambda f: rank.get(f, 1))
    for fmt in order:
        export(args.weights, fmt, args.imgsz, args.data, args.device)


if __name__ == "__main__":
    main()
