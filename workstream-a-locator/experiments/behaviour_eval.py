"""Where is each animal headed, how big is it, and how far from roads / landmarks?

Uses the calibrations fitted by pair_eval.py (run that first):
    output/moose_elephant/moose_calib.json, elephant_calib.json

Heading from a single still image
---------------------------------
A still frame has no motion, so "heading" = the direction the body points.
The ground contact points of the hind legs and front legs are mapped onto the
ground plane; hind-midpoint -> front-midpoint is the body axis on the ground,
already corrected for perspective foreshortening. Front legs = head end, so this
is the facing direction (not just an axis). The paw points come automatically from
the ViTPose++ AP-10K animal keypoint model (keypoints.py); hand-clicked hooves are
kept only as a reference to check the model against.
Uncertainty: Monte-Carlo with 3 px noise on every paw point.

North = up in the satellite image (no compass in the generated images).
"""
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import geo  # noqa: E402
from pair_eval import D, OUT, road_mask, WATER_SAT, ROCK_SAT, ELEPHANT_SAT_CANDIDATE  # noqa: E402

_KP = None


def auto_feet(img, bbox, hand, name):
    """paws from the keypoint model, ordered [hind L, hind R, front L, front R]; compared with hand clicks"""
    global _KP
    from keypoints import AnimalKeypoints, draw as kp_draw
    if _KP is None:
        _KP = AnimalKeypoints()
    r = _KP(img, bbox)
    sc = r["scores"]
    print(f"\n[{name}] keypoint scores: " + ", ".join(f"{n} {v:.2f}" for n, v in zip(r["names"], sc)
                                                    if "paw" in n or n in ("nose", "tail_root")))
    cv2.imwrite(os.path.join(OUT, f"{name}_keypoints.jpg"), kp_draw(img, r))
    if len(r["feet"]["front"]) == 0 or len(r["feet"]["hind"]) == 0:
        print(f"[{name}] keypoint model did not find both front and hind paws -> falling back to hand clicks")
        return hand[:2], hand[2:], "hand"
    hind = sorted(r["feet"]["hind"], key=lambda p: p[0])
    front = sorted(r["feet"]["front"], key=lambda p: p[0])
    hm, fm = np.mean(hind, 0), np.mean(front, 0)
    hhm, hfm = hand[:2].mean(0), hand[2:].mean(0)
    print(f"[{name}] paws (model) hind {np.round(hind).astype(int).tolist()} front {np.round(front).astype(int).tolist()}")
    print(f"[{name}] vs hand clicks: hind-mid off by {np.linalg.norm(hm - hhm):.1f} px, front-mid off by "
          f"{np.linalg.norm(fm - hfm):.1f} px")
    return np.array(hind, float), np.array(front, float), "keypoints"


WALK = {"moose": 1.5, "elephant": 1.4}          # typical walking speed, m/s (assumption, for "time to reach")


def bearing(v):
    """ground vector (east, north) -> compass bearing in degrees"""
    return math.degrees(math.atan2(v[0], v[1])) % 360


def px2g(p, s):
    p = np.asarray(p, float)
    return np.array([p[..., 0] * s, -p[..., 1] * s]).T


def axis_from_feet(cam, hind, front, noise=3.0, n=500, seed=0):
    rng = np.random.default_rng(seed)
    hind, front = np.array(hind, float), np.array(front, float)

    def one(h, f):
        g = cam.img_to_ground(np.vstack([h, f]))
        hg, fg = g[:len(h)].mean(0), g[len(h):].mean(0)
        return fg - hg, (hg + fg) / 2

    v, c = one(hind, front)
    hd = [bearing(one(hind + rng.normal(0, noise, hind.shape), front + rng.normal(0, noise, front.shape))[0])
          for _ in range(n)]
    dev = (np.array(hd) - bearing(v) + 180) % 360 - 180
    return v, c, float(np.percentile(np.abs(dev), 90))


def ray_hit(start_px, dir_px, inside, max_px=600, step=0.5):
    """march from start along dir until inside(p) is true; returns distance in px or None"""
    d = dir_px / np.linalg.norm(dir_px)
    for k in np.arange(0, max_px, step):
        p = start_px + k * d
        if inside(p):
            return k, p
    return None, None


def local_dir(pts, p, r=40):
    q = pts[np.linalg.norm(pts - p, axis=1) < r]
    q = q - q.mean(0)
    return np.linalg.svd(q, full_matrices=False)[2][0]


def facing_vs_line(heading_px, line_dir):
    a = math.degrees(math.acos(abs(np.dot(heading_px, line_dir)) / np.linalg.norm(heading_px)))
    return a        # 90 = straight across, 0 = parallel


def draw(sat, cam, animal, extras, crop, scale, path, cam_img, hind, front):
    x0, y0, x1, y1 = crop
    v = sat.copy()
    for kind, a, b, col, txt in extras:
        if kind == "line":
            cv2.line(v, tuple(map(int, a)), tuple(map(int, b)), col, 1, cv2.LINE_AA)
        elif kind == "dot":
            cv2.circle(v, tuple(map(int, a)), 3, col, -1, cv2.LINE_AA)
    v = cv2.resize(v[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    T = lambda p: (int((p[0] - x0) * scale), int((p[1] - y0) * scale))   # noqa: E731
    for kind, a, b, col, txt in extras:
        if kind == "arrow":
            cv2.arrowedLine(v, T(a), T(b), col, 3, cv2.LINE_AA, tipLength=0.25)
        if txt:
            q = T(b if b is not None else a)
            (tw, th), _ = cv2.getTextSize(txt, 0, 0.5, 1)
            cv2.rectangle(v, (q[0] + 4, q[1] - th - 6), (q[0] + 8 + tw, q[1] + 2), (0, 0, 0), -1)
            cv2.putText(v, txt, (q[0] + 6, q[1] - 2), 0, 0.5, col, 1, cv2.LINE_AA)
    cv2.putText(v, "N ^", (10, 25), 0, 0.7, (255, 255, 255), 2)
    c = cam_img.copy()
    for p in np.vstack([hind, front]):
        cv2.circle(c, tuple(map(int, p)), 5, (0, 255, 255), -1)
    hm, fm = np.mean(hind, 0), np.mean(front, 0)
    cv2.arrowedLine(c, tuple(map(int, hm)), tuple(map(int, fm + 1.6 * (fm - hm))), (0, 255, 255), 3, tipLength=0.2)
    hh = v.shape[0]
    c = cv2.resize(c, (int(c.shape[1] * hh / c.shape[0]), hh))
    cv2.imwrite(path, np.hstack([c, np.full((hh, 6, 3), 255, np.uint8), v]))


def report(name, rows):
    print(f"\n=== {name.upper()} ===")
    for k, val in rows:
        print(f"  {k:38s} {val}")


def moose():
    cam = geo.CameraModel.from_json(os.path.join(OUT, "moose_calib.json"))
    s = cam.m_per_px
    sat, cimg = cv2.imread(D + "Moose-Satellite.jpeg"), cv2.imread(D + "Moose-Camera.jpeg")
    hand = np.array([(140, 626), (179, 617), (270, 610), (307, 607)], float)    # reference only
    bbox = [128, 357, 412, 628]                                                  # YOLO-World box (pair_eval)
    feet_h, feet_f, src = auto_feet(cimg, bbox, hand, "moose")
    v, c, unc = axis_from_feet(cam, feet_h, feet_f)
    v_hand, _, _ = axis_from_feet(cam, hand[:2], hand[2:], n=1)
    hd = bearing(v)
    m = cam.measure_bbox(bbox)
    c_px = geo.ground_to_map_px([c], s)[0]
    dir_px = np.array([v[0], -v[1]])

    rs = road_mask(sat, exclude=(365, 405, 460, 495))
    inner = cv2.distanceTransform(rs, cv2.DIST_L2, 5)
    ridge = ((inner >= cv2.dilate(inner, np.ones((5, 5), np.uint8)) - 0.01) & (inner > inner.max() * 0.6))
    ridge_pts = np.argwhere(ridge)[:, ::-1].astype(float)
    bnd = np.argwhere(cv2.morphologyEx(rs, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0)[:, ::-1].astype(float)
    boulder_c, boulder_r = np.array([412.0, 452.0]), 42.0
    cam_px = np.array(cam.summary()["camera_map_px"])

    def landmarks(p):
        e = bnd[np.argmin(np.linalg.norm(bnd - p, axis=1))]
        cl = ridge_pts[np.argmin(np.linalg.norm(ridge_pts - p, axis=1))]
        return e, cl, (np.linalg.norm(p - e) * s, np.linalg.norm(p - cl) * s,
                       (np.linalg.norm(p - boulder_c) - boulder_r) * s, np.linalg.norm(p - cam_px) * s)

    e, cl, (d_edge, d_cl, d_boul, d_cam) = landmarks(c_px)
    k, hit = ray_hit(c_px, dir_px, lambda p: rs[int(p[1]), int(p[0])] > 0)
    cross = facing_vs_line(dir_px, local_dir(ridge_pts, hit)) if hit is not None else None
    k2, exitp = ray_hit(hit, dir_px, lambda p: rs[int(p[1]), int(p[0])] == 0) if hit is not None else (None, None)

    # satellite-visible moose: tail ~(240,430), nose ~(306,429); hooves hind ~(243,447) front ~(281,447)
    sat_c, sat_dir = np.array([270.0, 432.0]), np.array([306 - 240, 429 - 430.0])
    hd_sat = bearing([sat_dir[0], -sat_dir[1]])
    _, _, (sd_edge, sd_cl, sd_boul, sd_cam) = landmarks(sat_c)
    ks, _ = ray_hit(sat_c, sat_dir, lambda p: rs[int(p[1]), int(p[0])] > 0)

    rows = [
        ("facing / heading (camera, paws)", f"{hd:.0f} deg ({geo.compass(hd)}), +/-{unc:.0f} deg (90% for 3 px paw noise) [{src}]"),
        ("  same, from hand-clicked hooves", f"{bearing(v_hand):.0f} deg"),
        ("facing (satellite, independent)", f"{hd_sat:.0f} deg ({geo.compass(hd_sat)})  -> difference {abs((hd - hd_sat + 180) % 360 - 180):.0f} deg"),
        ("relative to the camera", f"walking across the view, left->right, angled {abs((hd - bearing(c - cam.camera_center()[:2]) + 180) % 360 - 180):.0f} deg off the line of sight"),
        ("headed for", f"the ROAD: reaches the edge in {k * s:.1f} m (~{k * s / WALK['moose']:.0f} s at a walk), "
                       f"crossing at {cross:.0f} deg to the road (90 = straight across), road {k2 * s:.1f} m wide along its path"),
        ("size (bbox)", f"{m['height_m']:.2f} m tall incl. antlers, {m['width_m']:.2f} m long"),
        ("hoof spacing front<->hind (ground)", f"{np.linalg.norm(v):.2f} m (real bull moose ~1.5-1.8 m)"),
        ("distance from camera", f"{d_cam:.1f} m"),
        ("distance to road edge / centreline", f"{d_edge:.1f} m / {d_cl:.1f} m"),
        ("distance to boulder (edge)", f"{d_boul:.1f} m"),
        ("-- satellite moose, same measures --", f"road edge {sd_edge:.1f} m, centre {sd_cl:.1f} m, boulder {sd_boul:.1f} m, "
                                                 f"camera {sd_cam:.1f} m; reaches road in {ks * s:.1f} m"),
        ("satellite moose length (tail-nose)", f"{np.linalg.norm(sat_dir) * s:.1f} m  <- drawn ~2x too big for a 3.5 m road"),
    ]
    report("moose", rows)
    L = 25
    ex = [("line", c_px, e, (0, 255, 255), f"edge {d_edge:.1f} m"),
          ("line", c_px, boulder_c - boulder_r * (boulder_c - c_px) / np.linalg.norm(boulder_c - c_px), (255, 255, 255), f"boulder {d_boul:.1f} m"),
          ("line", c_px, cam_px, (255, 128, 0), f"camera {d_cam:.1f} m"),
          ("dot", sat_c, None, (0, 255, 0), "satellite moose"),
          ("arrow", sat_c, sat_c + L * sat_dir / np.linalg.norm(sat_dir), (0, 255, 0), None),
          ("dot", c_px, None, (0, 165, 255), None),
          ("arrow", c_px, c_px + L * dir_px / np.linalg.norm(dir_px), (0, 165, 255), f"camera est.: {hd:.0f} deg, road in {k * s:.1f} m")]
    draw(sat, cam, "moose", ex, (110, 330, 470, 650), 2.4, os.path.join(OUT, "moose_heading.jpg"), cimg, feet_h, feet_f)


def elephant():
    cam = geo.CameraModel.from_json(os.path.join(OUT, "elephant_calib.json"))
    s = cam.m_per_px
    sat, cimg = cv2.imread(D + "Elephant-Satellite.jpeg"), cv2.imread(D + "Elephant-Camera.jpeg")
    hand = np.array([(170, 572), (230, 575), (287, 575), (340, 577)], float)    # reference only
    bbox = [163, 436, 410, 584]                                                  # YOLO COCO "elephant"
    feet_h, feet_f, src = auto_feet(cimg, bbox, hand, "elephant")
    v, c, unc = axis_from_feet(cam, feet_h, feet_f)
    v_hand, _, _ = axis_from_feet(cam, hand[:2], hand[2:], n=1)
    hd = bearing(v)
    c_px = geo.ground_to_map_px([c], s)[0]
    dir_px = np.array([v[0], -v[1]])
    water, rock = np.array(WATER_SAT, np.float32), np.array(ROCK_SAT, np.float32)
    cam_px = np.array(cam.summary()["camera_map_px"])

    def nearest_on_poly(poly, p):
        best = None
        for a, b in zip(poly, np.roll(poly, -1, 0)):
            t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
            q = a + t * (b - a)
            if best is None or np.linalg.norm(p - q) < np.linalg.norm(p - best):
                best = q
        return best

    w_near, r_near = nearest_on_poly(water, c_px), nearest_on_poly(rock, c_px)
    d_w, d_r, d_cam = (np.linalg.norm(c_px - w_near) * s, np.linalg.norm(c_px - r_near) * s,
                       np.linalg.norm(c_px - cam_px) * s)
    k, hit = ray_hit(c_px, dir_px, lambda p: cv2.pointPolygonTest(water, tuple(map(float, p)), False) >= 0, max_px=400)
    to_water = bearing([w_near[0] - c_px[0], -(w_near[1] - c_px[1])])
    off = abs((hd - to_water + 180) % 360 - 180)
    k_cand, _ = ray_hit(ELEPHANT_SAT_CANDIDATE, dir_px,
                        lambda p: cv2.pointPolygonTest(water, tuple(map(float, p)), False) >= 0, max_px=400)
    bb_w = np.linalg.norm(cam.img_to_ground([[163, 585]])[0] - cam.img_to_ground([[411, 585]])[0])
    rows = [
        ("facing / heading (camera, paws)", f"{hd:.0f} deg ({geo.compass(hd)}), +/-{unc:.0f} deg (90% for 3 px paw noise) [{src}]"),
        ("  same, from hand-clicked feet", f"{bearing(v_hand):.0f} deg"),
        ("facing (satellite)", "not measurable - the candidate blob is ~8x5 px, no visible orientation"),
        ("headed for",
         (f"the WATERHOLE: reaches the shore in {k * s:.1f} m (~{k * s / WALK['elephant']:.0f} s at a walk)" if k is not None
          else f"misses the waterhole: heading is {off:.0f} deg off the direction to the nearest shore")),
        ("direction to nearest shore", f"{to_water:.0f} deg ({geo.compass(to_water)}); heading is {off:.0f} deg off it"),
        ("if it is at the satellite blob", ("reaches the shore in %.1f m" % (k_cand * s)) if k_cand is not None else "misses the waterhole"),
        ("size", "height 3.2 m ASSUMED (it sets the metric scale);"
                 f" hoof spacing {np.linalg.norm(v):.2f} m (real ~2.0-2.5 m)"),
        ("distance from camera", f"{d_cam:.1f} m"),
        ("distance to waterhole shore", f"{d_w:.1f} m"),
        ("distance to rock outcrop edge", f"{d_r:.1f} m"),
        ("roads", "none in this scene (only game trails)"),
    ]
    report("elephant", rows)
    L = 25
    ex = [("line", c_px, w_near, (255, 255, 0), f"water {d_w:.1f} m"),
          ("line", c_px, r_near, (0, 0, 255), f"rocks {d_r:.1f} m"),
          ("line", c_px, cam_px, (255, 128, 0), f"camera {d_cam:.0f} m"),
          ("dot", ELEPHANT_SAT_CANDIDATE, None, (0, 255, 0), "sat blob?"),
          ("dot", c_px, None, (0, 165, 255), None),
          ("arrow", c_px, c_px + L * dir_px / np.linalg.norm(dir_px), (0, 165, 255),
           f"heading {hd:.0f} deg" + (f", water in {k * s:.1f} m" if k is not None else ""))]
    draw(sat, cam, "elephant", ex, (230, 380, 520, 660), 2.4, os.path.join(OUT, "elephant_heading.jpg"), cimg, feet_h, feet_f)


if __name__ == "__main__":
    moose()
    elephant()
