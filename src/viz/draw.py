"""Draw boxes labelled like 'Cone, 1.5m'."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.utils import pretty_name

# BGR colours per class; unknown classes get a colour from their name
PALETTE = {
    "cone": (0, 140, 255),
    "barrier": (0, 215, 255),
    "stop_sign": (40, 40, 220),
    "traffic_sign": (200, 120, 0),
    "person": (180, 80, 200),
    "car": (90, 180, 60),
}


@dataclass
class Detection:
    name: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 pixels
    distance_m: float | None = None


def color_for(name: str) -> tuple[int, int, int]:
    if name in PALETTE:
        return PALETTE[name]
    h = abs(hash(name))
    return (h % 200 + 55, (h // 200) % 200 + 55, (h // 40000) % 200 + 55)


def label_text(det: Detection, show_conf: bool = False) -> str:
    text = pretty_name(det.name)
    if det.distance_m is not None:
        text += f", {det.distance_m:.1f}m"
    if show_conf:
        text += f" ({det.conf:.2f})"
    return text


def draw_detections(img: np.ndarray, dets: list[Detection], show_conf: bool = False) -> np.ndarray:
    out = img.copy()
    scale = max(0.5, min(out.shape[:2]) / 900)
    thick = max(1, int(round(2 * scale)))
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        color = color_for(d.name)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = label_text(d, show_conf)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = y1 - 4 if y1 - th - 8 > 0 else y2 + th + 8  # put the label below the box if it would go off the top
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty + base), color, -1)
        cv2.putText(out, text, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                    cv2.LINE_AA)
    return out


def draw_fps(img: np.ndarray, fps: float) -> np.ndarray:
    cv2.putText(img, f"{fps:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    return img
