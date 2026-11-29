"""Extra credit: bird's-eye view with a homography (perspective transform).

Four points on the road plane (a trapezoid in the image, a rectangle in reality) are
mapped to a rectangle. cv2.getPerspectiveTransform solves the 3x3 homography H with
[u', v', 1]^T ~ H [u, v, 1]^T, and warpPerspective applies it to every pixel.

    python -m src.extras.birdseye --image road.jpg --out results/birdseye.jpg
    python -m src.extras.birdseye --image road.jpg --points "560,460;720,460;1180,700;100,700"
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np


def default_points(w: int, h: int) -> np.ndarray:
    """Rough road trapezoid for a forward-facing camera: top edge just below the horizon."""
    return np.float32([[0.43 * w, 0.62 * h], [0.57 * w, 0.62 * h], [0.95 * w, 0.97 * h], [0.05 * w, 0.97 * h]])


def birdseye(img: np.ndarray, src_pts: np.ndarray, out_size: tuple[int, int] = (500, 700)) -> tuple[np.ndarray, np.ndarray]:
    ow, oh = out_size
    dst_pts = np.float32([[0, 0], [ow, 0], [ow, oh], [0, oh]])
    H = cv2.getPerspectiveTransform(np.float32(src_pts), dst_pts)
    return cv2.warpPerspective(img, H, (ow, oh)), H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--points", default=None, help="'x,y;x,y;x,y;x,y' top-left, top-right, bottom-right, bottom-left")
    ap.add_argument("--out", default="results/birdseye.jpg")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    h, w = img.shape[:2]
    pts = (np.float32([list(map(float, p.split(","))) for p in args.points.split(";")])
           if args.points else default_points(w, h))
    top, H = birdseye(img, pts)

    overlay = img.copy()
    cv2.polylines(overlay, [pts.astype(np.int32)], True, (0, 255, 255), 2)
    side = cv2.resize(top, (int(top.shape[1] * h / top.shape[0]), h))
    cv2.imwrite(args.out, np.hstack([overlay, side]))
    print(f"Homography:\n{H}\nSaved {args.out}")


if __name__ == "__main__":
    main()
