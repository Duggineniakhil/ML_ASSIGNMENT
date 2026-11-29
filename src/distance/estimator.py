"""Geometric distance estimation from a single camera.

Two methods, both from the pinhole camera model (a 3D point (X, Y, Z) projects to
u = fx * X / Z + cx,  v = fy * Y / Z + cy):

1. Known object size ("pinhole"):
   An object of real height H spanning h pixels is at depth
        Z = fy * H / h        (or fx * W / w using widths)

2. Ground plane ("ground"):
   With the camera at height Hc above a flat road, looking level, a point on the road
   at depth Z appears dy = v - v_horizon pixels below the horizon:
        dy = fy * Hc / Z   =>   Z = fy * Hc / dy
   It uses the bottom edge of the box, so it only works for objects that touch the road.

"auto" uses the known-size method, but falls back to the ground plane when the box is
cut off by the top/bottom of the image (its pixel height is then too small, so the
known-size method would overestimate the distance).

The reported range is the straight-line distance on the ground: sqrt(X^2 + Z^2),
where X = (u - cx) * Z / fx is the sideways offset.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from src.utils import load_yaml

BORDER_PX = 2  # a box within this many pixels of the edge counts as truncated


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float
    horizon_y: float


@dataclass
class DistanceEstimate:
    depth_m: float    # forward distance Z along the optical axis
    lateral_m: float  # sideways offset X (positive = right)
    range_m: float    # sqrt(X^2 + Z^2); this is what goes on the label
    method: str


def focal_from_config(cfg: dict) -> float:
    if cfg.get("focal_px"):
        return float(cfg["focal_px"])
    if cfg.get("focal_mm") and cfg.get("pixel_size_um"):
        return float(cfg["focal_mm"]) / (float(cfg["pixel_size_um"]) / 1000.0)
    if cfg.get("hfov_deg"):
        return (cfg["image_width"] / 2.0) / math.tan(math.radians(cfg["hfov_deg"]) / 2.0)
    raise ValueError("camera config needs focal_px, focal_mm + pixel_size_um, or hfov_deg")


class DistanceEstimator:
    def __init__(self, camera_cfg: dict | str | Path = "configs/camera.yaml"):
        self.cfg = load_yaml(camera_cfg) if isinstance(camera_cfg, (str, Path)) else camera_cfg
        self.objects: dict = self.cfg["objects"]
        self._f_ref = focal_from_config(self.cfg)
        self._cache: dict[tuple[int, int], Camera] = {}

    def camera(self, img_w: int, img_h: int) -> Camera:
        """Intrinsics scaled to the actual image size (focal length scales with resolution)."""
        key = (img_w, img_h)
        if key not in self._cache:
            sx = img_w / self.cfg["image_width"]
            sy = img_h / self.cfg["image_height"]
            horizon = self.cfg.get("horizon_y")
            self._cache[key] = Camera(
                fx=self._f_ref * sx,
                fy=self._f_ref * sy,
                cx=img_w / 2.0,
                cy=img_h / 2.0,
                height_m=float(self.cfg["camera_height_m"]),
                horizon_y=horizon * sy if horizon is not None else img_h / 2.0,
            )
        return self._cache[key]

    # Depth (Z) from each method

    def depth_pinhole(self, name: str, box, cam: Camera) -> float | None:
        obj = self.objects.get(name)
        if not obj:
            return None
        x1, y1, x2, y2 = box
        if "height_m" in obj and y2 - y1 > 0:
            return cam.fy * obj["height_m"] / (y2 - y1)
        if "width_m" in obj and x2 - x1 > 0:
            return cam.fx * obj["width_m"] / (x2 - x1)
        return None

    def depth_ground(self, box, cam: Camera) -> float | None:
        dy = box[3] - cam.horizon_y
        if dy <= 1:  # bottom edge at or above the horizon: not on the road in front of us
            return None
        return cam.fy * cam.height_m / dy

    # Public API

    def estimate(self, name: str, box, img_w: int, img_h: int, method: str = "auto") -> DistanceEstimate | None:
        """box = (x1, y1, x2, y2) in pixels. method = 'pinhole' | 'ground' | 'auto'."""
        cam = self.camera(img_w, img_h)
        obj = self.objects.get(name, {})
        on_ground = obj.get("on_ground", False)

        if method == "pinhole":
            z, used = self.depth_pinhole(name, box, cam), "pinhole"
        elif method == "ground":
            z, used = (self.depth_ground(box, cam) if on_ground else None), "ground"
        elif method == "auto":
            truncated = box[1] <= BORDER_PX or box[3] >= img_h - BORDER_PX
            uses_height = "height_m" in obj
            if truncated and uses_height and on_ground:
                z, used = self.depth_ground(box, cam), "ground"
            else:
                z, used = self.depth_pinhole(name, box, cam), "pinhole"
            if z is None and on_ground:
                z, used = self.depth_ground(box, cam), "ground"
        else:
            raise ValueError(f"unknown method {method}")

        if z is None:
            return None
        u = (box[0] + box[2]) / 2.0
        x = (u - cam.cx) * z / cam.fx
        return DistanceEstimate(depth_m=z, lateral_m=x, range_m=math.hypot(x, z), method=used)
