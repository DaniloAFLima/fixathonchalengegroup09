"""Test on the AI-generated (Gemini) wildlife-road images.

These images are NOT camera/map pairs (each is a separate generation), so the
camera<->satellite calibration cannot be tested on them. What can be tested:

1. Detection of the actual target species (moose, roe deer, reindeer),
   including tiled inference for small animals in aerial shots.
2. Metric localisation WITHOUT any map: the road itself is the calibration
   target. Lane lines are parallel with standard spacing (3.5 m lanes), so
   fitting the camera to them gives a metric ground frame. A bird's-eye view
   (inverse perspective map) of the road serves as the "map".
3. Held-out sanity check: are the measured animal sizes plausible for the
   species? (moose bull with antlers ~2.2-2.6 m tall, body ~2.5-3.1 m long;
   roe deer ~0.9-1.2 m tall incl. head, ~1.0-1.35 m long; reindeer body ~1.6-2.1 m)

Focal length is not observable from parallel lines alone, so every fit is
repeated for several assumed horizontal FOVs and the spread is reported.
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

from paths import DATA  # noqa: E402
D = os.path.join(DATA, "Synthetic-Pics") + os.sep
OUT = os.path.join(ROOT, "output", "synthetic")
os.makedirs(OUT, exist_ok=True)
S = 0.05            # map resolution (m/px)
XMAP = 15.0         # map spans X in [-15, 15] m across the road
LANE = 3.5

# road frame: X across (0 = road centre line, + = right), Y along the road (away from camera)
SNOW_EDGES = [(60, 1160, 1255), (100, 1115, 1218), (140, 1070, 1181), (180, 1024, 1144), (220, 978, 1110),
              (260, 975, 1073), (300, 931, 1035), (420, 801, 921), (460, 764, 836), (500, 726, 847),
              (540, 676, 746), (580, 630, 707), (620, 584, 729), (660, 534, 641), (700, 490, 591), (740, 444, 629)]

SCENES = {
    "dashcam_deer": dict(
        file="Gemini_Generated_Image_fxd2kbfxd2kbfxd2(1).jpeg", kind="ground",
        lines={-LANE: [(86, 593), (229, 549), (327, 517), (394, 496), (440, 481)],      # left edge
               0.0: [(562, 494), (632, 450), (658, 436)],                              # centre line
               LANE: [(808, 578), (856, 665)]},                                         # right edge
        detector=("world", ["deer", "moose", "reindeer"]), species="roe deer",
        expect={"height_m": (0.9, 1.25), "length_m": (0.95, 1.35)}, hfovs=(70, 90, 110), y_range=(0, 45)),
    "dashcam_moose": dict(
        file="Gemini_Generated_Image_fxd2kbfxd2kbfxd2.jpeg", kind="ground",
        lines={-LANE: [(150, 528), (300, 477), (390, 447)],
               LANE: [(1092, 608), (975, 525), (900, 472), (862, 442)]},
        detector=("coco", ["cow", "horse", "sheep", "deer", "bear", "dog", "elephant"]), species="moose (bull)",
        expect={"height_m": (2.1, 2.7), "length_m": (2.5, 3.2)}, hfovs=(70, 90, 110), y_range=(0, 45)),
    "aerial_moose": dict(
        file="Gemini_Generated_Image_s9c0kqs9c0kqs9c0(1).jpeg", kind="aerial",
        lines={-LANE: [(852, 60), (762, 200), (698, 280), (583, 460), (542, 540), (490, 620), (438, 700), (406, 750)],
               LANE: [(956, 60), (880, 200), (820, 280), (709, 460), (661, 540), (561, 700), (531, 750)]},
        detector=("tiled-coco", None), species="moose",
        expect={"length_m": (2.5, 3.2)}, hfovs=(50, 70, 90), y_range=None),
    "aerial_reindeer_snow": dict(
        file="Gemini_Generated_Image_eh7yt2eh7yt2eh7y.jpeg", kind="aerial",
        lines={-LANE: [(l, y) for y, l, r in SNOW_EDGES], LANE: [(r, y) for y, l, r in SNOW_EDGES]},
        detector=("tiled-coco", None), species="reindeer",
        expect={"length_m": (1.6, 2.1)}, hfovs=(60, 80, 100), y_range=None, robust=True),
}


def cam_from_params(p, w, h, hfov, cam_my):
    mx, H, hd, tl = p
    return geo.CameraModel.from_pose([mx, cam_my], H, hd, tl, hfov, w, h, S)


def line_residuals(p, sc, w, h, hfov, cam_my):
    try:
        cam = cam_from_params(p, w, h, hfov, cam_my)
    except Exception:
        return np.full(sum(len(v) for v in sc["lines"].values()), 1e3)
    r = []
    for X, pts in sc["lines"].items():
        mp = cam.img_to_map(np.array(pts, float))
        r += list(mp[:, 0] * S - (X + XMAP))          # metres off the expected lateral position
    r = np.array(r)
    r[~np.isfinite(r)] = 1e3
    return r


def fit(sc, w, h, hfov, cam_my):
    best = None
    starts = ([[XMAP / S + LANE / 2 / S, H0, 0, t0] for H0 in (1.2, 1.5) for t0 in (0, 3, 8)]
              if sc["kind"] == "ground" else
              [[XMAP / S + dx / S, H0, hd0, t0] for dx in (-40, 0, 40) for H0 in (30, 70, 150)
               for hd0 in (-60, -30, 0, 30, 60) for t0 in (30, 50, 75)])
    for p0 in starts:
        try:
            s = least_squares(line_residuals, p0, args=(sc, w, h, hfov, cam_my),
                              loss="soft_l1" if sc.get("robust") else "linear", f_scale=0.3,
                              bounds=([0, 0.3, -179, -5], [2 * XMAP / S, 400, 179, 89]))
        except Exception:
            continue
        if best is None or s.cost < best.cost:
            best = s
    return best


def detect(sc, img):
    from ultralytics import YOLO, YOLOWorld
    kind, classes = sc["detector"]
    anim = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
    if kind == "world":
        m = YOLOWorld(os.path.join(ROOT, "weights", "yolov8s-worldv2.pt"))
        m.set_classes(classes)
        r = m(img, verbose=False, conf=0.2)[0]
        return [(b, r.names[int(c)], float(s)) for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls, r.boxes.conf)]
    m = YOLO(os.path.join(ROOT, "weights", "yolov8m.pt"))
    if kind == "coco":
        r = m(img, verbose=False, conf=0.3)[0]
        return [(b, r.names[int(c)], float(s)) for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls, r.boxes.conf)
                if r.names[int(c)] in classes]
    # tiled + upscaled inference for small animals seen from above
    H, W = img.shape[:2]
    tile, up, conf = 320, 3, 0.2
    st = int(tile * 0.75)
    out = []
    for y in range(0, H - tile + st, st):
        for x in range(0, W - tile + st, st):
            y0, x0 = min(y, H - tile), min(x, W - tile)
            crop = cv2.resize(img[y0:y0 + tile, x0:x0 + tile], None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
            r = m(crop, verbose=False, conf=conf)[0]
            for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if r.names[int(c)] in anim:
                    out.append(([x0 + b[0] / up, y0 + b[1] / up, x0 + b[2] / up, y0 + b[3] / up], r.names[int(c)], s))
    if not out:
        return []
    idx = cv2.dnn.NMSBoxes([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b, _, _ in out], [s for _, _, s in out], conf, 0.3)
    return [out[i] for i in np.array(idx).ravel()]


def footprint_length(cam, b):
    """Ground extent of the box (aerial views): project the 4 corners, take the longest side."""
    x1, y1, x2, y2 = b
    g = cam.img_to_ground(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float))
    return float(max(np.linalg.norm(g[i] - g[(i + 1) % 4]) for i in range(4)))


def ipm(img, cam, y_max_m):
    """Bird's-eye view of the road (ground below the horizon) as the map image."""
    W = int(2 * XMAP / S)
    Hm = int(y_max_m / S)
    M = cam.H_i2m.copy()
    warped = cv2.warpPerspective(img, M, (W, Hm), flags=cv2.INTER_LINEAR, borderValue=(40, 40, 40))
    # mask out everything at/above the horizon
    mask = np.ones(img.shape[:2], np.uint8) * 255
    C = cam.camera_center()
    hz = cam.project([[C[0] + 0, C[1] + 1e4, 0]])[0][1]  # horizon row straight ahead
    mask[: int(max(0, min(img.shape[0], hz + 5)))] = 0
    mw = cv2.warpPerspective(mask, M, (W, Hm), flags=cv2.INTER_NEAREST)
    warped[mw == 0] = (40, 40, 40)
    for X in (-LANE, 0, LANE):
        cv2.line(warped, (int((X + XMAP) / S), 0), (int((X + XMAP) / S), Hm), (0, 200, 255), 1)
    return warped, mw


def main():
    global S, XMAP
    summary = []
    for name, sc in SCENES.items():
        if sc["kind"] == "aerial":
            S, XMAP, YMAX = 0.1, 60.0, 250.0
        else:
            S, XMAP, YMAX = 0.05, 15.0, sc["y_range"][1]
        img = cv2.imread(D + sc["file"])
        h, w = img.shape[:2]
        dets = detect(sc, img)
        print(f"\n=== {name}  ({sc['species']}) : {len(dets)} detections")
        per_fov = []
        for hfov in sc["hfovs"]:
            # put the camera near the bottom of the map (Y=0 at map bottom)
            cam_my = YMAX / S
            sol = fit(sc, w, h, hfov, cam_my)
            cam = cam_from_params(sol.x, w, h, hfov, cam_my)
            rms = float(np.sqrt(np.mean(line_residuals(sol.x, sc, w, h, hfov, cam_my) ** 2)))
            rows = []
            for b, cls, conf in dets:
                m = cam.measure_bbox(b, depth_correction=(sc["kind"] == "ground"))
                lat = m["ground_xy"][0] - XMAP                  # metres right of the road centre line
                rows.append(dict(cls=cls, conf=conf, bbox=b, dist=m["distance_m"], height=m["height_m"],
                                 width=m["width_m"], lateral=lat, length=footprint_length(cam, b),
                                 meas=m))
            per_fov.append((hfov, cam, rms, rows))
            s = cam.summary()
            print(f"  hfov {hfov:3d}: lane-fit RMS {rms:.2f} m | camera height {s['camera_height_m']:.1f} m, tilt {s['camera_tilt_deg']:.1f} deg")
            for r in rows:
                if sc["kind"] == "ground":
                    print(f"     {r['cls']:6s} {r['conf']:.2f}: distance {r['dist']:5.1f} m, {r['lateral']:+.1f} m from centre line, "
                          f"height {r['height']:.2f} m, width {r['width']:.2f} m")
                else:
                    print(f"     {r['cls']:6s} {r['conf']:.2f}: {r['lateral']:+.1f} m from road centre, ground footprint {r['length']:.2f} m")
        # plausibility check at the middle FOV
        hfov, cam, rms, rows = per_fov[len(per_fov) // 2]
        key = "height" if "height_m" in sc["expect"] else "length"
        lo, hi = sc["expect"][key + "_m"]
        vals = [r[key] for r in rows]
        spread = [np.median([r[key] for r in pf[3]]) for pf in per_fov if pf[3]]
        if vals:
            ok = [lo * 0.8 <= v <= hi * 1.2 for v in vals]
            print(f"  CHECK {key}: measured {', '.join(f'{v:.2f}' for v in vals)} m vs expected {lo}-{hi} m for {sc['species']}"
                  f"  -> {sum(ok)}/{len(ok)} plausible (±20%)  | spread over FOV assumptions: "
                  f"{min(spread):.2f}-{max(spread):.2f} m")
            summary.append((name, sc["species"], key, vals, (lo, hi), sum(ok), len(ok), rms))

        # figures (middle FOV)
        vis_dets = []
        for r in rows:
            d = dict(r["meas"], cls=r["cls"], track_id=None)
            if sc["kind"] == "aerial":
                # looking (nearly) straight down: height-from-box-top and distance-to-drone are meaningless;
                # report body length and position relative to the road instead
                side = "R" if r["lateral"] > 0 else "L"
                d.update(cls=f"{sc['species']} {r['width']:.1f} m, {abs(r['lateral']):.1f} m {side} of centre",
                         height_m=None, distance_m=None)
            vis_dets.append(d)
        cv = render.draw_camera(img, cam, vis_dets)
        for X, pts in sc["lines"].items():
            for q in pts:
                cv2.circle(cv, tuple(map(int, q)), 4, (255, 255, 0), -1)
        mapimg, valid = ipm(img, cam, YMAX)
        if sc["kind"] == "aerial":
            mv = render.draw_map(mapimg, cam, vis_dets, max_dist=YMAX * 2, ring_step=25, pad_to_camera=False)
            # crop to the part of the ground the drone actually sees
            ys, xs = np.where(valid > 0)
            pad = 20
            mv = mv[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad]
        else:
            mv = render.draw_map(mapimg, cam, vis_dets, max_dist=YMAX, ring_step=10, pad_to_camera=True)
        cv2.imwrite(os.path.join(OUT, f"{name}_side_by_side.jpg"), render.side_by_side(cv, mv, 800))

    print("\nSUMMARY")
    for name, sp, key, vals, (lo, hi), ok, n, rms in summary:
        print(f"  {name:22s} {sp:14s} {key:6s} median {np.median(vals):.2f} m (expected {lo}-{hi})  plausible {ok}/{n}  lane-fit RMS {rms:.2f} m")


if __name__ == "__main__":
    main()
