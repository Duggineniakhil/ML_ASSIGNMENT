"""Magnitude pruning: zero out the smallest conv weights across the whole network.

Global L1 unstructured pruning removes the given fraction of conv weights with the
smallest absolute value. Note: zeroed weights are still stored as dense tensors, so this
alone does not speed up normal PyTorch/ONNX inference. What it shows is the accuracy
cost of sparsity and the smaller compressed file size. Real speed-ups come from
structured pruning (removing whole channels) or a lighter backbone (yolo11n vs yolo11s).

    python -m src.optimize.prune --weights weights/yolo11n_nav.pt --amount 0.3
"""
from __future__ import annotations

import argparse
import gzip
import io
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from ultralytics import YOLO


def sparsity(model: nn.Module) -> float:
    total = zeros = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            total += m.weight.numel()
            zeros += int((m.weight == 0).sum())
    return zeros / max(total, 1)


def gzip_size_mb(model: nn.Module) -> float:
    """Compressed size of the weights; zeros compress well, so this shows the pruning gain."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(gzip.compress(buf.getvalue(), compresslevel=6)) / 1e6


def prune_model(weights: str, amount: float, out: str) -> Path:
    yolo = YOLO(weights)
    net = yolo.model.float()
    print(f"Before: sparsity {sparsity(net):.1%}, gzip size {gzip_size_mb(net):.2f} MB")

    convs = [(m, "weight") for m in net.modules() if isinstance(m, nn.Conv2d)]
    prune.global_unstructured(convs, pruning_method=prune.L1Unstructured, amount=amount)
    for m, name in convs:
        prune.remove(m, name)  # make the zeros permanent and drop the mask

    print(f"After:  sparsity {sparsity(net):.1%}, gzip size {gzip_size_mb(net):.2f} MB")

    # Ultralytics loads 'ema' before 'model' if present; clear it so the pruned weights are used
    if isinstance(yolo.ckpt, dict):
        yolo.ckpt["ema"] = None
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yolo.save(str(out_path))
    print(f"Saved {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--amount", type=float, default=0.3, help="fraction of conv weights to zero")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or str(Path(args.weights).with_name(f"{Path(args.weights).stem}_pruned{int(args.amount * 100)}.pt"))
    prune_model(args.weights, args.amount, out)


if __name__ == "__main__":
    main()
