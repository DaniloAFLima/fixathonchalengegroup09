"""Generate a geometrically EXACT camera/satellite pair with a known animal position.

The AI-generated pairs (collage, Moose-Elephant/) are separate generations, so the
two views never agree. Here the camera view is *rendered* from the satellite with a
known pose, so ground truth is exact:

  satellite  = examples/Moose-Satellite.jpeg, original moose removed (inpainted),
               a top-down moose drawn at the true position. Scale 0.0833 m/px.
  camera     = ground plane of that satellite warped through the true camera
               (flat ground: trees become a carpet), sky above the horizon, and a
               cut-out moose sprite (from examples/Moose-Camera.jpeg) standing at
               the true position at its true size (2.3 m incl. antlers).
  points     = 8 ground landmarks (corners in the satellite) projected into the
               camera + 1.5 px Gaussian noise -> simulates hand clicks.

usage: python experiments/make_synthetic_pair.py [--seed 0] [--out output/synth_pair]
then:  calibrate.py --camera OUT/camera.jpg --map OUT/satellite.jpg --points OUT/points.json --scale 0.0833 --out OUT/calib.json
       locate.py --calib OUT/calib.json --map OUT/satellite.jpg --source OUT/camera.jpg --world moose deer animal --out OUT/run
       experiments/make_synthetic_pair.py --score
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import geo  # noqa: E402
from paths import EXAMPLES  # noqa: E402

S = 0.0833                      # m per satellite px (examples/moose_calib.json)
W, H = 1280, 720                # camera image
POSE = dict(cam_px=(120.0, 760.0), height=3.0, heading=30.0, tilt=9.0, hfov=60.0)
MOOSE_PX = (215.0, 560.0)       # true moose body centre on the satellite (on the road)
MOOSE_H = 2.3                   # m, hooves to antler tips
MOOSE_DEPTH = 0.9               # m, body width seen from above
OLD_MOOSE = (235, 400, 320, 455)  # x1 y1 x2 y2 of the moose already in the satellite
SRC_MOOSE = (120, 340, 420, 635)  # rect around the moose in Moose-Camera.jpeg


def cut_moose():
    img = cv2.imread(os.path.join(EXAMPLES, "Moose-Camera.jpeg"))
    x1, y1, x2, y2 = SRC_MOOSE
    mask = np.zeros(img.shape[:2], np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, (x1, y1, x2 - x1, y2 - y1), bg, fg, 8, cv2.GC_INIT_WITH_RECT)
    m = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lbl == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    ys, xs = np.where(m > 0)
    bx1, by1, bx2, by2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    rgba = np.dstack([img[by1:by2, bx1:bx2], cv2.GaussianBlur(m[by1:by2, bx1:bx2], (3, 3), 0)])
    # hoof contact x (centre of the lowest 3% of the mask), relative to the crop
    low = np.where(ys >= by2 - 0.03 * (by2 - by1))[0]
    return rgba, float(xs[low].mean() - bx1)


def paste(dst, rgba, x0, y0):
    h, w = rgba.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(dst.shape[1], x0 + w), min(dst.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return
    s = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    a = s[..., 3:4].astype(float) / 255
    dst[Y0:Y1, X0:X1] = (a * s[..., :3] + (1 - a) * dst[Y0:Y1, X0:X1]).astype(np.uint8)


def generate(out, seed):
    rng = np.random.default_rng(seed)
    sat = cv2.imread(os.path.join(EXAMPLES, "Moose-Satellite.jpeg"))
    # 1. remove the original moose from the satellite
    m = np.zeros(sat.shape[:2], np.uint8)
    x1, y1, x2, y2 = OLD_MOOSE
    m[y1:y2, x1:x2] = 255
    sat_clean = cv2.inpaint(sat, m, 9, cv2.INPAINT_TELEA)

    cam = geo.CameraModel.from_pose(POSE["cam_px"], POSE["height"], POSE["heading"], POSE["tilt"],
                                    POSE["hfov"], W, H, S)
    # 2. render the camera view of the (clean) ground plane
    H_m2i = np.linalg.inv(cam.H_i2m)
    ground = cv2.warpPerspective(sat_clean, H_m2i, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(60, 90, 60))
    # sky: rows above the horizon (+ a margin where ground is > 120 m away)
    Kinv, C = np.linalg.inv(cam.K), cam.camera_center()
    vv, uu = np.mgrid[0:H, 0:W]
    d = np.einsum("ij,jhw->ihw", cam.R.T @ Kinv, np.stack([uu, vv, np.ones_like(uu)]).astype(float))
    dist = np.where(d[2] < 0, -C[2] / np.minimum(d[2], -1e-9) * np.hypot(d[0], d[1]), np.inf)
    sky = np.zeros((H, W, 3), np.uint8)
    t = (vv / H)[..., None]
    sky[:] = ((1 - t) * np.array([235, 200, 150]) + t * np.array([245, 235, 220])).astype(np.uint8)
    far = np.clip((dist - 60) / 60, 0, 1)[..., None]          # haze from 60 m, sky beyond 120 m
    camimg = (far * sky + (1 - far) * ground).astype(np.uint8)
    camimg = cv2.GaussianBlur(camimg, (3, 3), 0)

    # 3. moose sprite at the true position and size
    g = geo.map_px_to_ground([MOOSE_PX], S)[0]
    foot = cam.project([[g[0], g[1], 0.0]])[0]
    top = cam.project([[g[0], g[1], MOOSE_H]])[0]
    rgba, hoof_x = cut_moose()
    k = (foot[1] - top[1]) / rgba.shape[0]
    rgba = cv2.resize(rgba, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    moose_len = rgba.shape[1] * MOOSE_H / rgba.shape[0]     # metric nose-to-tail of the sprite (side-on)
    # soft contact shadow
    sh = camimg.copy()
    cv2.ellipse(sh, (int(foot[0]), int(foot[1])), (int(rgba.shape[1] * 0.45), max(3, int(rgba.shape[0] * 0.04))),
                0, 0, 360, (20, 25, 20), -1)
    camimg = cv2.addWeighted(sh, 0.5, camimg, 0.5, 0)
    paste(camimg, rgba, int(round(foot[0] - hoof_x * k)), int(round(foot[1] - rgba.shape[0])))
    camimg = np.clip(camimg.astype(float) + rng.normal(0, 3, camimg.shape), 0, 255).astype(np.uint8)

    # 4. top-down moose in the satellite (body axis = image-right direction of the camera)
    sat_out = sat_clean.copy()
    ang = -(POSE["heading"] + 90)                               # map-image angle (deg, y down)
    L, Wd = moose_len / S, MOOSE_DEPTH / S
    cv2.ellipse(sat_out, (int(MOOSE_PX[0] + 4), int(MOOSE_PX[1] + 5)), (int(L / 2), int(Wd / 2)), ang, 0, 360,
                (30, 40, 30), -1)                               # shadow
    cv2.ellipse(sat_out, (int(MOOSE_PX[0]), int(MOOSE_PX[1])), (int(L / 2), int(Wd / 2)), ang, 0, 360,
                (35, 50, 75), -1)
    hd = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    hp = np.array(MOOSE_PX) + hd * (L / 2 - 0.2 / S)
    cv2.circle(sat_out, (int(hp[0]), int(hp[1])), int(0.3 / S), (40, 60, 90), -1)

    # 5. simulated landmark clicks: corners in the visible ground, 5-45 m from the camera,
    #    away from the moose, spread out
    gray = cv2.cvtColor(sat_clean, cv2.COLOR_BGR2GRAY)
    cands = cv2.goodFeaturesToTrack(gray, 400, 0.02, 25).reshape(-1, 2)
    gc = geo.map_px_to_ground(cands, S)
    ip = cam.project(np.c_[gc, np.zeros(len(gc))])
    rng_m = np.hypot(*(gc - C[:2]).T)
    ok = ((ip[:, 0] > 30) & (ip[:, 0] < W - 30) & (ip[:, 1] > 0) & (ip[:, 1] < H - 20)
          & (rng_m > 5) & (rng_m < 45) & (np.hypot(*(cands - MOOSE_PX).T) * S > 4))
    cands, ip, rng_m = cands[ok], ip[ok], rng_m[ok]
    # farthest-point sampling in the camera image for good spread
    sel = [int(np.argmax(rng_m))]
    while len(sel) < 8 and len(sel) < len(cands):
        dmin = np.min(np.linalg.norm(ip[:, None] - ip[sel][None], axis=2), axis=1)
        sel.append(int(np.argmax(dmin)))
    pairs = [{"cam": (ip[i] + rng.normal(0, 1.5, 2)).tolist(), "map": cands[i].tolist(),
              "range_m": float(rng_m[i])} for i in sel]

    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "camera.jpg"), camimg, [cv2.IMWRITE_JPEG_QUALITY, 93])
    cv2.imwrite(os.path.join(out, "satellite.jpg"), sat_out, [cv2.IMWRITE_JPEG_QUALITY, 93])
    with open(os.path.join(out, "points.json"), "w") as f:
        json.dump({"pairs": pairs}, f, indent=1)
    truth = {"m_per_px": S, "pose": POSE, "moose_map_px": MOOSE_PX, "moose_height_m": MOOSE_H,
             "moose_length_m": moose_len, "moose_depth_m": MOOSE_DEPTH,
             "moose_distance_m": float(np.linalg.norm(g - C[:2])),
             "moose_bbox_px_true_scale": [float(foot[0] - hoof_x * k), float(top[1]),
                                          float(foot[0] - hoof_x * k + rgba.shape[1]), float(foot[1])]}
    with open(os.path.join(out, "truth.json"), "w") as f:
        json.dump(truth, f, indent=1)
    # preview with landmarks
    a, b = camimg.copy(), sat_out.copy()
    for i, p in enumerate(pairs):
        for im, q in ((a, p["cam"]), (b, p["map"])):
            cv2.drawMarker(im, tuple(map(int, q)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
            cv2.putText(im, str(i + 1), (int(q[0]) + 8, int(q[1]) - 8), 0, 0.7, (0, 255, 255), 2)
    cv2.circle(b, tuple(map(int, MOOSE_PX)), int(1.0 / S), (0, 0, 255), 2)
    cv2.drawMarker(b, tuple(map(int, POSE["cam_px"])), (255, 0, 255), cv2.MARKER_TRIANGLE_UP, 20, 2)
    b = cv2.resize(b, (int(b.shape[1] * H / b.shape[0]), H))
    cv2.imwrite(os.path.join(out, "preview.jpg"), cv2.hconcat([a, b]))
    print(f"wrote {out}/camera.jpg satellite.jpg points.json truth.json preview.jpg")
    print(f"true moose: map px {MOOSE_PX}, {truth['moose_distance_m']:.1f} m from the camera, "
          f"{MOOSE_H} m tall; {len(pairs)} landmarks at {min(p['range_m'] for p in pairs):.0f}-"
          f"{max(p['range_m'] for p in pairs):.0f} m")


def score(out):
    truth = json.load(open(os.path.join(out, "truth.json")))
    calib = geo.CameraModel.from_json(os.path.join(out, "calib.json"))
    dets = [json.loads(l) for l in open(os.path.join(out, "run", "detections.jsonl"))]
    if not dets:
        sys.exit("no detections")
    S_ = truth["m_per_px"]
    t = np.array(truth["moose_map_px"])
    d = min(dets, key=lambda d: np.linalg.norm(np.array(d["map_px"]) - t))
    sm = calib.summary()
    P = truth["pose"]
    print("== calibration vs truth ==")
    print(f"  camera pos err {np.linalg.norm(np.array(sm['camera_map_px']) - P['cam_px']) * S_:.2f} m | "
          f"height {sm['camera_height_m']:.2f} (true {P['height']}) | heading {sm['camera_heading_deg']:.1f} "
          f"(true {P['heading']}) | tilt {sm['camera_tilt_deg']:.1f} (true {P['tilt']}) | "
          f"hfov {sm['hfov_deg']:.1f} (true {P['hfov']}) [{sm['focal_source']}]")
    print("== moose ==")
    print(f"  label {d.get('cls')} ({d.get('species_check', {}).get('detector')} from detector) conf {d.get('conf', float('nan')):.2f}")
    err = np.linalg.norm(np.array(d["map_px"]) - t) * S_
    raw = np.linalg.norm(geo.ground_to_map_px([d["foot_ground_raw"]], S_)[0] - t) * S_
    print(f"  position error {err:.2f} m (raw foot point, no depth push: {raw:.2f} m)")
    print(f"  distance {d.get('distance_m', float('nan')):.2f} m (true {truth['moose_distance_m']:.2f})")
    print(f"  height   {d.get('height_m', float('nan')):.2f} m (true {truth['moose_height_m']})")
    print(f"  width    {d.get('width_m', float('nan')):.2f} m (true side-on length {truth['moose_length_m']:.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "synth_pair"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", action="store_true", help="compare calib.json + run/detections.jsonl to truth")
    a = ap.parse_args()
    score(a.out) if a.score else generate(a.out, a.seed)
