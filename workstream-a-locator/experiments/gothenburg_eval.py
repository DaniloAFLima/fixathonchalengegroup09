"""Real-world test: Red-Truck-Camera.jpeg (6th-floor-ish window, Gothenburg)
against Esri World Imagery zoom 19 (0.1595 m/px).

The satellite image predates the photo: cars moved and some structures changed,
so there are few reliable *point* landmarks. Instead the camera pose is fitted
to stable LINES (tram line, lot edges) plus one point (roundabout centre),
with the focal length fixed from the earlier self-calibration of the same phone.

Fit:  camera map position X,Y, height H, heading, tilt (roll fixed 0).

Held-out sanity checks (NOT used in the fit):
  * where the camera lands on the map (should be the venue's south facade)
  * camera height (window/balcony a few floors up)
  * sizes of the detected cars / van / box truck vs. typical real sizes
  * spacing between neighbouring parked cars (one parking bay ~2.5 m)
"""
import json
import math
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import geo  # noqa: E402
import render  # noqa: E402

from paths import DATA  # noqa: E402
PHOTO = os.path.join(DATA, "PICS for AI", "Red-Truck-Camera.jpeg")
MAP = os.path.join(ROOT, "data", "esri", "lot_z19.png")
S = 0.1595            # m per map px (Web Mercator z19 at 57.70 N)
FOCAL = 1716.0        # px, phone self-calibrated in the tabletop experiment
OUT = os.path.join(ROOT, "output", "gothenburg_FAILED_calibration")
os.makedirs(OUT, exist_ok=True)

ST = np.array([1.0, -0.05]) / np.hypot(1, 0.05)          # street direction on the map
LINES = {
    # name: (map point, map direction, [photo points on the line])
    "tram":       ((490, 1078), ST, [(300, 1232), (700, 1231), (1250, 1228)]),
    "lot_south":  ((500, 915), ST, [(300, 1392), (600, 1391), (900, 1390)]),
    "lot_west":   ((478, 720), np.array([12, 200]) / np.hypot(12, 200), [(1150, 1440), (1225, 1540), (1290, 1640)]),
}
POINTS = {"roundabout": ((490, 1078), (1290, 1232))}
# map-independent prior: building verticals converge at a vanishing point that
# gives tilt = 5.8 deg (roll ~0), see measure_tilt(); used as a soft prior (sigma 2 deg)
TILT_PRIOR = (5.8, 2.0)


def make_cam(p, w, h):
    x, y, H, hd, tl = p
    return geo.CameraModel.from_pose([x, y], H, hd, tl, 2 * math.degrees(math.atan(w / 2 / FOCAL)), w, h, S)


def residuals(p, w, h, line_w=1.0, pt_w=0.5):
    cam = make_cam(p, w, h)
    r = []
    for (mp, d, pts) in LINES.values():
        g = cam.img_to_map(np.array(pts, float))
        nrm = np.array([-d[1], d[0]])
        r += list(line_w * ((g - np.array(mp)) @ nrm) * S)        # metres off the line
    for mp, ip in POINTS.values():
        g = cam.img_to_map(np.array([ip], float))[0]
        r += list(pt_w * (g - np.array(mp)) * S)
    if TILT_PRIOR and "--no-tilt-prior" not in sys.argv:
        r.append((p[4] - TILT_PRIOR[0]) / TILT_PRIOR[1])   # 1 sigma ~ 1 m of line error
    return np.array(r)


def main():
    img = cv2.imread(PHOTO)
    h, w = img.shape[:2]
    mapimg = cv2.imread(MAP)

    # coarse grid of starts (camera somewhere north of the lot, facing roughly south)
    best = None
    for x0 in (450, 550, 650, 800):
        for y0 in (250, 400, 550):
            for H0 in (10, 20, 35, 50):
                for hd0 in (160, 180, 200):
                    p0 = [x0, y0, H0, hd0, 25]
                    try:
                        sol = least_squares(residuals, p0, args=(w, h), bounds=(
                            [0, 0, 2, 90, 2], [1792, 1100, 80, 270, 80]))
                    except Exception:
                        continue
                    if best is None or sol.cost < best.cost:
                        best = sol
    p = best.x
    cam = make_cam(p, w, h)
    res = residuals(p, w, h, 1.0, 1.0)[:-1] if (TILT_PRIOR and "--no-tilt-prior" not in sys.argv) else residuals(p, w, h, 1.0, 1.0)
    print(f"fit: camera map px ({p[0]:.0f},{p[1]:.0f})  height {p[2]:.1f} m  heading {p[3]:.1f} deg  tilt {p[4]:.1f} deg")
    print("line/point residuals (m):", " ".join(f"{r:+.2f}" for r in res), f"| RMS {np.sqrt(np.mean(res**2)):.2f} m")

    # leave-one-feature-out stability: refit without each feature, see how far the camera moves
    names = list(LINES) + list(POINTS)
    stab = {}
    for drop in names:
        L_back, P_back = dict(LINES), dict(POINTS)
        LINES.pop(drop, None)
        POINTS.pop(drop, None)
        try:
            s2 = least_squares(residuals, p, args=(w, h), bounds=([0, 0, 2, 90, 2], [1792, 1100, 80, 270, 80]))
            stab[drop] = (float(np.hypot(*(s2.x[:2] - p[:2])) * S), float(s2.x[2] - p[2]), float(s2.x[3] - p[3]))
        finally:
            LINES.clear(); LINES.update(L_back)
            POINTS.clear(); POINTS.update(P_back)
    for k, (dpos, dh, dhd) in stab.items():
        print(f"  without {k:10s}: camera moves {dpos:5.1f} m, height {dh:+5.1f} m, heading {dhd:+5.1f} deg")

    # detect and measure vehicles
    from ultralytics import YOLO
    det = YOLO(os.path.join(ROOT, "weights", "yolov8m.pt"))
    r = det(img, verbose=False, conf=0.35)[0]
    dets = []
    for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        name = r.names[int(c)]
        if name not in ("car", "truck", "bus", "person", "bicycle"):
            continue
        # keep the ground area between the window railing (y>1700 is behind the railing / below)
        m = cam.measure_bbox(b, depth_correction=False)
        m.update(cls=name, conf=float(s), track_id=None)
        m["foot_visible"] = b[3] < 1700
        dets.append(m)

    # held-out checks
    C = cam.camera_center()
    print("\nHELD-OUT CHECKS")
    print(f"  camera on map: px ({p[0]:.0f},{p[1]:.0f}). Venue (green roof + blue tower) south facade is at y~470-490, x~430-930")
    print(f"  camera height: {C[2]:.1f} m above the lot")
    front = sorted([d for d in dets if d["cls"] == "car" and 1500 < d["bbox"][3] < 1640 and 400 < d["bbox"][0] < 1100],
                   key=lambda d: d["bbox"][0])
    print("  front-row parked cars (left->right):")
    for d in front:
        print(f"    {d['cls']:5s} w {d['width_m']:.2f} m  h {d['height_m']:.2f} m  dist {d['distance_m']:.1f} m")
    gaps = [float(np.linalg.norm(np.array(a["ground_xy"]) - np.array(b["ground_xy"]))) for a, b in zip(front, front[1:])]
    print("  spacing between neighbouring front-row cars (m):", " ".join(f"{g:.2f}" for g in gaps))
    trucks = [d for d in dets if d["cls"] == "truck" and d["foot_visible"]]
    for d in trucks:
        print(f"  truck bbox x {d['bbox'][0]:.0f}-{d['bbox'][2]:.0f}: w {d['width_m']:.2f} m  h {d['height_m']:.2f} m  dist {d['distance_m']:.1f} m")

    allcars = [d for d in dets if d["cls"] == "car" and d["foot_visible"]]
    print(f"  {len(allcars)} cars with visible ground contact: median width {np.median([d['width_m'] for d in allcars]):.2f} m, "
          f"median height {np.median([d['height_m'] for d in allcars]):.2f} m  (typical car: ~1.8 m wide, ~1.5 m high)")

    # figures + json
    good = [d for d in dets if d["foot_visible"]]
    cv = render.draw_camera(img, cam, good)
    for (mp, d, pts) in LINES.values():
        for q in pts:
            cv2.circle(cv, tuple(map(int, q)), 9, (255, 255, 0), -1)
    mv = render.draw_map(mapimg, cam, good, max_dist=140, ring_step=20)
    for (mp, d, pts) in LINES.values():
        a = np.array(mp) - 400 * d
        b = np.array(mp) + 400 * d
        cv2.line(mv, tuple(map(int, a)), tuple(map(int, b)), (255, 255, 0), 2)
    for mp, ip in POINTS.values():
        cv2.circle(mv, tuple(map(int, mp)), 10, (255, 255, 0), 3)
    cv2.imwrite(os.path.join(OUT, "camera.jpg"), cv)
    cv2.imwrite(os.path.join(OUT, "map.jpg"), mv)
    cv2.imwrite(os.path.join(OUT, "side_by_side.jpg"), render.side_by_side(cv, mv, 1100))
    cam.meta = {"note": "line-fitted pose, see experiments/gothenburg_eval.py"}
    cam.to_json(os.path.join(OUT, "calib.json"))
    with open(os.path.join(OUT, "detections.json"), "w") as f:
        json.dump(geo.jsonable(dets), f, indent=1)
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
