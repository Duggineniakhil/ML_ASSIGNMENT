import math

from src.distance.estimator import DistanceEstimator, focal_from_config

CFG = {
    "image_width": 1280, "image_height": 720,
    "focal_px": 1000.0, "hfov_deg": None,
    "camera_height_m": 1.5, "horizon_y": None,
    "objects": {
        "cone": {"height_m": 0.7, "on_ground": True},
        "stop_sign": {"width_m": 0.75, "on_ground": False},
    },
}


def test_focal_from_hfov():
    f = focal_from_config({"image_width": 1280, "hfov_deg": 90})
    assert math.isclose(f, 640.0, rel_tol=1e-6)  # tan(45 deg) = 1


def test_pinhole_cone_centered():
    est = DistanceEstimator(CFG)
    # 0.7 m cone, 140 px tall, f = 1000 -> Z = 5 m; centred so the range equals the depth
    r = est.estimate("cone", (620, 300, 660, 440), 1280, 720, method="pinhole")
    assert math.isclose(r.depth_m, 5.0, rel_tol=1e-6)
    assert math.isclose(r.range_m, 5.0, rel_tol=1e-6)


def test_stop_sign_uses_width():
    est = DistanceEstimator(CFG)
    r = est.estimate("stop_sign", (600, 100, 750, 260), 1280, 720)  # 150 px wide -> 5 m
    assert math.isclose(r.depth_m, 5.0, rel_tol=1e-6)


def test_ground_plane():
    est = DistanceEstimator(CFG)
    # Bottom edge 300 px below the horizon (y = 360): Z = 1000 * 1.5 / 300 = 5 m
    r = est.estimate("cone", (620, 500, 660, 660), 1280, 720, method="ground")
    assert math.isclose(r.depth_m, 5.0, rel_tol=1e-6)


def test_auto_falls_back_to_ground_when_truncated():
    est = DistanceEstimator(CFG)
    r = est.estimate("cone", (600, 400, 700, 720), 1280, 720, method="auto")  # touches the bottom edge
    assert r.method == "ground"


def test_resolution_scaling():
    est = DistanceEstimator(CFG)
    # The same scene at half resolution must give the same distance
    full = est.estimate("cone", (620, 300, 660, 440), 1280, 720, method="pinhole")
    half = est.estimate("cone", (310, 150, 330, 220), 640, 360, method="pinhole")
    assert math.isclose(full.depth_m, half.depth_m, rel_tol=1e-6)


def test_lateral_offset():
    est = DistanceEstimator(CFG)
    # Centre 500 px right of cx at Z = 5 m -> X = 2.5 m
    r = est.estimate("cone", (1120, 300, 1160, 440), 1280, 720, method="pinhole")
    assert math.isclose(r.lateral_m, 2.5, rel_tol=1e-6)
    assert math.isclose(r.range_m, math.hypot(2.5, 5.0), rel_tol=1e-6)


def test_unknown_class_returns_none():
    assert DistanceEstimator(CFG).estimate("dog", (0, 0, 10, 10), 1280, 720) is None
