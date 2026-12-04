"""Synthetic tests: a simulated trail camera with known ground truth.
Run:  .venv/bin/python tests/test_geo.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geo  # noqa: E402

S = 0.1  # 10 cm per map pixel
W, H = 1920, 1080


def scene(seed=0, n=8, heading=60, tilt=12, height=2.5, hfov=70):
    gt = geo.CameraModel.from_pose([300, 400], height, heading, tilt, hfov, W, H, S)
    rng = np.random.default_rng(seed)
    C = gt.camera_center()
    pts = []
    for _ in range(n):
        d = rng.uniform(6, 40)
        a = math.radians(heading + rng.uniform(-28, 28))
        pts.append([C[0] + d * math.sin(a), C[1] + d * math.cos(a), 0])
    pts = np.array(pts)
    return gt, gt.project(pts), geo.ground_to_map_px(pts[:, :2], S), rng


def moose(gt, dist=20, bearing=55, h=1.8, w=1.2):
    C = gt.camera_center()
    P = C[:2] + dist * np.array([math.sin(math.radians(bearing)), math.cos(math.radians(bearing))])
    foot = gt.project([[*P, 0]])[0]
    top = gt.project([[*P, h]])[0]
    return P, (foot[0] - 30, top[1], foot[0] + 30, foot[1])


def test_homography_self_calibration():
    gt, img, mp, rng = scene()
    est = geo.CameraModel.from_points(img + rng.normal(0, 1, img.shape), mp, W, H, S)
    s = est.summary()
    assert abs(s["hfov_deg"] - 70) < 3, s
    assert abs(s["camera_height_m"] - 2.5) < 0.2, s
    assert abs(s["camera_heading_deg"] - 60) < 2, s
    P, bb = moose(gt)
    m = est.measure_bbox(bb, depth_correction=False)
    assert np.linalg.norm(np.array(m["ground_xy"]) - P) < 0.6, m
    assert abs(m["height_m"] - 1.8) < 0.15, m
    assert abs(m["distance_m"] - 20) < 0.6, m


def test_three_points_known_focal():
    gt, img, mp, rng = scene(seed=3, n=3)
    f = gt.K[0, 0]
    est = geo.CameraModel.from_points_known_focal(img + rng.normal(0, 0.5, img.shape), mp, W, H, S, f)
    P, bb = moose(gt)
    m = est.measure_bbox(bb, depth_correction=False)
    assert np.linalg.norm(np.array(m["ground_xy"]) - P) < 1.0, m
    assert abs(m["height_m"] - 1.8) < 0.2, m


def test_pose_mode_roundtrip():
    gt, img, mp, _ = scene()
    back = gt.img_to_map(img)
    assert np.abs(back - mp).max() < 1e-6


def test_tracker_heading():
    tr = geo.GroundTracker(gate_m=3)
    # a moose walking south-east at 1.5 m/s, plus a stationary deer
    hd = 135
    v = 1.5 * np.array([math.sin(math.radians(hd)), math.cos(math.radians(hd))])
    for k in range(12):
        t = k * 0.5
        dets = [{"ground_xy": (np.array([10, 10]) + v * t).tolist(), "cls": "moose"},
                {"ground_xy": [30, 5], "cls": "deer"}]
        tr.update(t, dets)
    moose_d = [d for d in dets if d["cls"] == "moose"][0]
    deer_d = [d for d in dets if d["cls"] == "deer"][0]
    assert abs(moose_d["heading_deg"] - hd) < 1 and abs(moose_d["speed_mps"] - 1.5) < 0.01
    assert deer_d["speed_mps"] < 1e-6
    assert moose_d["track_id"] != deer_d["track_id"]
    assert geo.compass(moose_d["heading_deg"]) == "SE"


def test_tracker_survives_occlusion():
    """two animals cross; the far one is hidden (occluded, position garbage) for 1 s -> still 2 tracks"""
    tr = geo.GroundTracker(gate_m=1.5, max_age=24)
    ids = {"A": set(), "B": set()}
    for k in range(72):
        t = k / 12
        a = {"ground_xy": [t * 1.0, 0.0], "cls": "elephant", "bbox": [0, 0, 1, 1]}
        hidden = 1.8 <= t <= 2.8
        b_true = np.array([8 - 1.2 * t, 14.0])
        b = {"ground_xy": (b_true + ([0, 6.0] if hidden else [0, 0])).tolist(), "cls": "elephant",
             "occluded": hidden, "bbox": [0, 0, 1, 1]}
        tr.update(t, [a, b])
        ids["A"].add(a["track_id"])
        if not hidden:
            ids["B"].add(b["track_id"])
    assert len(ids["A"]) == 1 and len(ids["B"]) == 1 and ids["A"] != ids["B"], ids


def test_flag_occlusions():
    near = {"bbox": [100, 300, 400, 600]}
    far = {"bbox": [300, 250, 450, 450]}          # its foot (375, 450) is inside the near box
    clear = {"bbox": [500, 250, 600, 450]}
    geo.flag_occlusions([near, far, clear])
    assert far["occluded"] and not near["occluded"] and not clear["occluded"]


def test_accuracy_vs_distance():
    """Report how click noise translates into position error with distance."""
    gt, img, mp, rng = scene(seed=1, n=6)
    errs = {}
    for dist in (10, 25, 50, 80):
        e = []
        for trial in range(30):
            est = geo.CameraModel.from_points(img + rng.normal(0, 2, img.shape), mp, W, H, S)
            P, bb = moose(gt, dist=dist)
            m = est.measure_bbox(bb, depth_correction=False)
            e.append(np.linalg.norm(np.array(m["ground_xy"]) - P))
        errs[dist] = float(np.median(e))
    print("  median position error with 2 px click noise:",
          ", ".join(f"{d} m -> {e:.2f} m" for d, e in errs.items()))
    assert errs[10] < errs[80]


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(fails)
