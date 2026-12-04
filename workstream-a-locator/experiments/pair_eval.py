"""Moose-Elephant folder: AI-generated camera/satellite PAIRS of the same scene.

Moose pair: the camera pose is fitted to the gravel ROAD SHAPE (edges +
centreline from automatic segmentation) plus the big boulder. No hand-clicked
points on the road; the moose is held out. The moose is also visible in the
satellite image, which gives a ground truth for the predicted position.

Elephant pair: no road; see elephant section (landmarks = waterhole shore,
rock outcrop, trees).

Scale: the satellite has no scale bar, so metres assume a 3.5 m wide forest
road (moose) and are approximate. Position errors are therefore reported in
satellite pixels AND in "road widths" as well as metres.
"""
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

from paths import EXAMPLES  # noqa: E402
D = EXAMPLES + os.sep
OUT = os.path.join(ROOT, "output", "moose_elephant")
os.makedirs(OUT, exist_ok=True)


def road_mask(img, exclude=None):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 55) & (hsv[..., 2] > 95)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    if exclude is not None:
        x1, y1, x2, y2 = exclude
        m[y1:y2, x1:x2] = 0
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    i = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    return (lbl == i).astype(np.uint8)


def moose():
    cam_img = cv2.imread(D + "Moose-Camera.jpeg")
    sat = cv2.imread(D + "Moose-Satellite.jpeg")
    h, w = cam_img.shape[:2]

    # --- satellite road: boundary + centreline distance fields --------------------------
    BOULDER_SAT = (365, 405, 460, 495)
    rs = road_mask(sat, exclude=BOULDER_SAT)
    dt_in = cv2.distanceTransform(rs, cv2.DIST_L2, 5)
    road_w_px = 2 * float(np.percentile(dt_in[dt_in > 0], 98))
    S = 3.5 / road_w_px                                    # m per sat px, assuming a 3.5 m road
    boundary = cv2.morphologyEx(rs, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    dt_edge = cv2.distanceTransform((1 - boundary).astype(np.uint8), cv2.DIST_L2, 5)
    # centreline = ridge of the inside distance transform
    ridge = ((dt_in >= cv2.dilate(dt_in, np.ones((5, 5), np.uint8)) - 0.01) & (dt_in > road_w_px * 0.3)).astype(np.uint8)
    dt_centre = cv2.distanceTransform((1 - ridge).astype(np.uint8), cv2.DIST_L2, 5)
    boulder_ctr = np.array([412.0, 452.0])                 # centre of the boulder (plan view)
    BOULDER_R = 42.0                                       # plan-view radius (px)
    moose_sat = np.array([270.0, 432.0])                   # moose body centre in the satellite (ground truth)

    # --- camera road edges ----------------------------------------------------------------
    rc = road_mask(cam_img)
    left_pts, centre_pts = [], []
    for y in range(540, h - 5, 12):
        xs = np.where(rc[y])[0]
        if len(xs) < 10:
            continue
        xl, xr = xs.min(), xs.max()
        left_pts.append((xl, y))
        if xr < w - 6:                                   # right edge still inside the frame
            centre_pts.append(((xl + xr) / 2, y))
    left_pts, centre_pts = np.array(left_pts, float), np.array(centre_pts, float)
    # the camera sees the boulder's FRONT-bottom edge; it must map to the side of the boulder facing the
    # camera (not to its plan-view centre, which lies ~3 m further away)
    boulder_cam = np.array([600.0, 535.0])
    print(f"sat road width {road_w_px:.1f} px -> {S:.3f} m/px (3.5 m road assumed); "
          f"{len(left_pts)} left-edge and {len(centre_pts)} centre points from the camera road mask")

    def sample(dt, pts):
        H_, W_ = dt.shape
        out = []
        for x, y in pts:
            if not (0 <= x < W_ - 1 and 0 <= y < H_ - 1) or not np.isfinite(x + y):
                out.append(60.0)
            else:
                out.append(float(dt[int(y), int(x)]))
        return np.array(out)

    def make(p):
        x, y, H, hd, tl, fov = p
        return geo.CameraModel.from_pose([x, y], H, hd, tl, fov, w, h, S)

    def res(p):
        cam = make(p)
        r_edge = sample(dt_edge, cam.img_to_map(left_pts)) * S
        r_cen = sample(dt_centre, cam.img_to_map(centre_pts)) * S if len(centre_pts) else np.array([])
        C = cam.camera_center()
        cpx = geo.ground_to_map_px([C[:2]], S)[0]
        u = (boulder_ctr - cpx) / np.linalg.norm(boulder_ctr - cpx)
        boulder_sat = boulder_ctr - BOULDER_R * u
        r_b = (cam.img_to_map([boulder_cam])[0] - boulder_sat) * S
        return np.r_[r_edge, r_cen, 2 * r_b]

    best = None
    for x0, y0 in [(120, 650), (180, 600), (220, 560), (80, 690)]:
        for hd0 in (30, 45, 60):
            for fov in (40, 55, 70):
                p0 = [x0, y0, 1.7, hd0, 8, fov]
                s = least_squares(res, p0, bounds=([0, 300, 0.5, -30, -10, 25], [500, 945, 6, 120, 45, 90]),
                                  diff_step=1e-3)
                if best is None or s.cost < best.cost:
                    best = s
    p = best.x
    cam = make(p)
    r = res(p)
    print(f"fit: camera at sat px ({p[0]:.0f},{p[1]:.0f}), height {p[2]:.2f} m, heading {p[3]:.0f} deg, "
          f"tilt {p[4]:.1f} deg, hfov {p[5]:.0f} deg | residual RMS {np.sqrt(np.mean(r**2)):.2f} m")

    # --- detect the moose (held out) ----------------------------------------------------------
    from ultralytics import YOLO, YOLOWorld
    wm = YOLOWorld(os.path.join(ROOT, "weights", "yolov8s-worldv2.pt"))
    wm.set_classes(["moose", "deer", "elk"])
    rr = wm(cam_img, verbose=False, conf=0.1)[0]
    dets = [(b, rr.names[int(c)], float(s)) for b, c, s in zip(rr.boxes.xyxy.tolist(), rr.boxes.cls, rr.boxes.conf)]
    if not dets:
        co = YOLO(os.path.join(ROOT, "weights", "yolov8m.pt"))
        rr = co(cam_img, verbose=False, conf=0.25)[0]
        dets = [(b, rr.names[int(c)], float(s)) for b, c, s in zip(rr.boxes.xyxy.tolist(), rr.boxes.cls, rr.boxes.conf)
                if rr.names[int(c)] in ("cow", "horse", "sheep", "bear", "elephant", "dog")]
    b, cls, conf = max(dets, key=lambda d: d[2])
    m = cam.measure_bbox(b)
    err_px = float(np.linalg.norm(np.array(m["map_px"]) - moose_sat))
    print(f"detector: {cls} {conf:.2f}, bbox {[round(v) for v in b]}")
    print(f"MOOSE predicted at sat px ({m['map_px'][0]:.0f},{m['map_px'][1]:.0f}); visible in satellite at "
          f"({moose_sat[0]:.0f},{moose_sat[1]:.0f}) -> error {err_px:.0f} px = {err_px / road_w_px:.1f} road widths "
          f"= {err_px * S:.1f} m")
    print(f"  distance from camera {m['distance_m']:.1f} m, height {m['height_m']:.2f} m, length {m['width_m']:.2f} m "
          f"(real bull moose ~2.1-2.6 m tall incl. antlers, ~2.5-3.1 m long)")
    # baseline: a naive guess that ignores geometry (moose 'somewhere left of the road, half way to the boulder')
    cam_px = np.array(cam.summary()["camera_map_px"])
    print(f"  for scale: camera->true moose {np.linalg.norm(moose_sat - cam_px) * S:.1f} m; "
          f"moose->boulder {np.linalg.norm(moose_sat - boulder_ctr) * S:.1f} m")

    d = dict(m, cls=f"moose? ({cls})", track_id=None)
    cv = render.draw_camera(cam_img, cam, [d])
    for q in left_pts:
        cv2.circle(cv, tuple(map(int, q)), 3, (255, 255, 0), -1)
    for q in centre_pts:
        cv2.circle(cv, tuple(map(int, q)), 3, (0, 255, 255), -1)
    mv = render.draw_map(sat, cam, [d], max_dist=60, ring_step=10, truth=[moose_sat])
    # projected camera road edge on the satellite
    off = np.array(mv.shape[1::-1]) - np.array(sat.shape[1::-1])
    for q in cam.img_to_map(left_pts):
        cv2.circle(mv, tuple(map(int, q + off)), 3, (255, 255, 0), -1)
    cv2.imwrite(os.path.join(OUT, "moose_side_by_side.jpg"), render.side_by_side(cv, mv, 900))
    cam.to_json(os.path.join(OUT, "moose_calib.json"))
    return dict(err_px=err_px, err_road_widths=err_px / road_w_px, err_m=err_px * S, rms=float(np.sqrt(np.mean(r ** 2))),
                height=m["height_m"], length=m["width_m"], dist=m["distance_m"])


if __name__ == "__main__" and "--elephant" not in sys.argv:
    moose()


# -------------------------------------------------------------------------------------------------
# Elephant pair
# -------------------------------------------------------------------------------------------------
WATER_SAT = [(405, 410), (440, 406), (475, 420), (492, 460), (495, 500), (480, 530), (440, 548), (400, 552),
             (388, 542), (397, 520), (407, 498), (414, 470), (410, 440)]
ROCK_SAT = [(150, 300), (230, 295), (270, 330), (275, 400), (268, 460), (240, 500), (180, 510), (115, 495),
            (105, 420), (115, 350)]
WATER_NEAR_CAM = [(431, 566), (450, 610), (500, 635), (550, 654), (600, 676), (656, 694), (712, 707)]
WATER_FAR_CAM = [(475, 524), (562, 519), (656, 519), (712, 522)]
ROCK_BASE_CAM = [(20, 455), (335, 390)]
ELEPHANT_SAT_CANDIDATE = np.array([366.0, 537.0])   # ~5 px dark blob west of the waterhole (weak truth)


def poly_edge_dt(poly, shape):
    m = np.zeros(shape, np.uint8)
    cv2.polylines(m, [np.array(poly, np.int32)], True, 1, 1)
    return cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5)


def elephant(elephant_height_m=3.2):
    cam_img = cv2.imread(D + "Elephant-Camera.jpeg")
    sat = cv2.imread(D + "Elephant-Satellite.jpeg")
    h, w = cam_img.shape[:2]
    S0 = 0.5                                     # nominal m/px; rescaled afterwards from the elephant's height
    dt_w = poly_edge_dt(WATER_SAT, sat.shape[:2])
    dt_r = poly_edge_dt(ROCK_SAT, sat.shape[:2])
    water_pts = np.array(WATER_NEAR_CAM + WATER_FAR_CAM, float)
    rock_pts = np.array(ROCK_BASE_CAM, float)
    # image pixels that are clearly open water must land INSIDE the satellite water polygon
    inside_pts = np.array([(470, 560), (520, 560), (580, 545), (650, 540), (700, 560), (540, 610), (620, 630),
                           (690, 660), (690, 600), (600, 590)], float)
    wmask = np.zeros(sat.shape[:2], np.uint8)
    cv2.fillPoly(wmask, [np.array(WATER_SAT, np.int32)], 1)
    dt_out = cv2.distanceTransform((1 - wmask).astype(np.uint8), cv2.DIST_L2, 5)   # 0 inside water

    def sample(dt, pts):
        out = []
        for x, y in pts:
            if not np.isfinite(x + y) or not (0 <= x < dt.shape[1] - 1 and 0 <= y < dt.shape[0] - 1):
                out.append(80.0)
            else:
                out.append(float(dt[int(y), int(x)]))
        return np.array(out)

    def make(p):
        x, y, H, hd, tl, fov = p
        return geo.CameraModel.from_pose([x, y], H, hd, tl, fov, w, h, S0)

    def res(p):
        cam = make(p)
        return np.r_[sample(dt_w, cam.img_to_map(water_pts)), sample(dt_r, cam.img_to_map(rock_pts)),
                     sample(dt_out, cam.img_to_map(inside_pts))]

    best = None
    for x0 in (300, 380, 450):
        for y0 in (650, 750, 850):
            for hd0 in (-30, -10, 10, 30):
                for fov in (45, 60):
                    for H0 in (1.5, 3):
                        p0 = [x0, y0, H0, hd0, 6, fov]
                        try:
                            s = least_squares(res, p0, bounds=([0, 450, 0.3, -90, -5, 25], [708, 1400, 30, 90, 40, 95]),
                                              diff_step=1e-3)
                        except Exception:
                            continue
                        if best is None or s.cost < best.cost:
                            best = s
    p = best.x
    cam = make(p)
    r = res(p)
    print(f"\nELEPHANT fit: camera at sat px ({p[0]:.0f},{p[1]:.0f}), heading {p[3]:.0f} deg, tilt {p[4]:.1f}, "
          f"hfov {p[5]:.0f} | residual RMS {np.sqrt(np.mean(r**2)):.1f} sat px "
          f"(water {np.sqrt(np.mean(r[:len(water_pts)]**2)):.1f}, rock {np.sqrt(np.mean(r[len(water_pts):len(water_pts)+2]**2)):.1f}, "
          f"water-inside {np.sqrt(np.mean(r[len(water_pts)+2:]**2)):.1f})")

    from ultralytics import YOLO
    co = YOLO(os.path.join(ROOT, "weights", "yolov8m.pt"))
    rr = co(cam_img, verbose=False, conf=0.25)[0]
    dets = [(b, rr.names[int(c)], float(s)) for b, c, s in zip(rr.boxes.xyxy.tolist(), rr.boxes.cls, rr.boxes.conf)
            if rr.names[int(c)] == "elephant"]
    b, cls, conf = max(dets, key=lambda d: d[2])
    m = cam.measure_bbox(b)
    # metric scale from the elephant itself: bbox top ~ top of back/head (~3.2 m for an adult African elephant)
    k = elephant_height_m / m["height_m"]
    S = S0 * k
    err_px = float(np.linalg.norm(np.array(m["map_px"]) - ELEPHANT_SAT_CANDIDATE))
    water_size_px = 150.0
    print(f"detector: {cls} {conf:.2f}")
    print(f"ELEPHANT predicted at sat px ({m['map_px'][0]:.0f},{m['map_px'][1]:.0f}); candidate blob in satellite at "
          f"({ELEPHANT_SAT_CANDIDATE[0]:.0f},{ELEPHANT_SAT_CANDIDATE[1]:.0f}) -> {err_px:.0f} px "
          f"({err_px / water_size_px:.2f} waterhole lengths)")
    print(f"  if the elephant is {elephant_height_m} m tall: map scale {S:.2f} m/px, camera height {p[2] * k:.1f} m, "
          f"elephant {m['distance_m'] * k:.0f} m away, {m['width_m'] * k:.1f} m long, error {err_px * S:.0f} m, "
          f"waterhole ~{water_size_px * S:.0f} m long")

    d = dict(m, cls="elephant", track_id=None, height_m=elephant_height_m, width_m=m["width_m"] * k,
             distance_m=m["distance_m"] * k)
    cv = render.draw_camera(cam_img, cam, [d])
    for q in water_pts:
        cv2.circle(cv, tuple(map(int, q)), 4, (255, 255, 0), -1)
    for q in rock_pts:
        cv2.circle(cv, tuple(map(int, q)), 5, (0, 0, 255), -1)
    satv = sat.copy()
    cv2.polylines(satv, [np.array(WATER_SAT, np.int32)], True, (255, 255, 0), 1)
    cv2.polylines(satv, [np.array(ROCK_SAT, np.int32)], True, (0, 0, 255), 1)
    cam_s = geo.CameraModel(cam.img_w, cam.img_h, S, cam.H_i2m, cam.K, cam.R, cam.t * k, cam.focal_source)
    d2 = dict(d, map_px=m["map_px"])
    mv = render.draw_map(satv, cam_s, [d2], max_dist=250, ring_step=50, truth=[ELEPHANT_SAT_CANDIDATE])
    off = np.array(mv.shape[1::-1]) - np.array(sat.shape[1::-1])
    for q in cam.img_to_map(water_pts):
        cv2.circle(mv, tuple(map(int, q + off)), 3, (255, 255, 0), -1)
    for q in cam.img_to_map(rock_pts):
        cv2.circle(mv, tuple(map(int, q + off)), 4, (0, 0, 255), -1)
    for q in cam.img_to_map(inside_pts):
        cv2.circle(mv, tuple(map(int, q + off)), 2, (255, 0, 255), -1)
    for q in inside_pts:
        cv2.circle(cv, tuple(map(int, q)), 3, (255, 0, 255), -1)
    cv2.imwrite(os.path.join(OUT, "elephant_side_by_side.jpg"), render.side_by_side(cv, mv, 900))
    cam_s.meta = {"note": "scale from assumed elephant height %.1f m" % elephant_height_m}
    cam_s.to_json(os.path.join(OUT, "elephant_calib.json"))
    return dict(err_px=err_px, rms=float(np.sqrt(np.mean(r ** 2))), cam_h=p[2] * k, scale=S)


if __name__ == "__main__" and "--elephant" in sys.argv:
    elephant()
