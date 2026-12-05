"""Tabletop validation of the camera->map localisation.

Scene: tissue scraps = landmarks, a Cuba Cola 33cl can = "the moose",
Table-Satellite.jpeg = the aerial map. Three can placements (A, B, C), each
photographed from an oblique "trail camera" view and from roughly overhead.

Ground truth: rim centre of the can in the overhead photo, mapped onto the
map. Overhead photos are not perfectly nadir, so the rim (14.6 cm above the
table) is corrected for parallax using the overhead photo's recovered pose.

Metric scale: the only known dimension in the scene is the can (height
~146 mm, diameter ~57 mm; standard 33cl "sleek" can). We derive metres/px
from the can height measured in the *other* camera views (leave-one-out) so
each view's height estimate is an honest prediction.
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import geo  # noqa: E402
from landmarks import refine_blob  # noqa: E402
from tabletop_points import APPROX  # noqa: E402

CAN_H = 0.146
CAN_D = 0.057
MODE = "shared" if "--shared-focal" in sys.argv else "self"
OUT = os.path.join(os.path.dirname(HERE), "output", "tabletop_" + MODE)
os.makedirs(OUT, exist_ok=True)

# can rim centres in the overhead photos (HoughCircles, see README)
RIM = {"top_A": (909.2, 365.2), "top_B": (689.2, 424.8), "top_C": (990.2, 1046.2)}
# tissue the can is standing on in each placement (secondary sanity check)
COVERED = {"A": "T2", "B": "T1", "C": "T3"}


def load_landmarks():
    pts = {}
    for k, (f, approx) in APPROX.items():
        img = cv2.imread(f)
        pts[k] = {n: refine_blob(img, p)[0] for n, p in approx.items()}
    return pts


def pairs(lm, view):
    names = [n for n in lm[view] if n in lm["map"]]
    return names, np.array([lm[view][n] for n in names]), np.array([lm["map"][n] for n in names])


def main():
    from ultralytics import YOLO
    det = YOLO(os.path.join(os.path.dirname(HERE), "weights", "yolov8m.pt"))
    lm = load_landmarks()
    mapimg = cv2.imread(APPROX["map"][0])
    report = {}

    # 1) landmark-only accuracy on the empty scene (5 landmarks, leave-one-out)
    names, ip, mp = pairs(lm, "cam_empty")
    h, w = cv2.imread(APPROX["cam_empty"][0]).shape[:2]
    cam0 = geo.CameraModel.from_points(ip, mp, w, h, 1.0)
    report["cam_empty"] = {"summary_px_units": cam0.summary(),
                           **geo.reprojection_report(cam0, ip, mp)}

    # 2) oblique camera views with the can: detect the can
    meas = {}
    for v in "ABC":
        key = f"cam_{v}"
        img = cv2.imread(APPROX[key][0])
        r = det(img, verbose=False, conf=0.3)[0]
        boxes = [(b, r.names[int(c)], float(s)) for b, c, s in
                 zip(r.boxes.xyxy.tolist(), r.boxes.cls, r.boxes.conf) if r.names[int(c)] in ("cup", "bottle")]
        bbox, cls, conf = max(boxes, key=lambda x: x[2])
        names = pairs(lm, key)[0]
        meas[v] = {"bbox": bbox, "cls": cls, "conf": conf, "n_landmarks": len(names), "landmarks": names, "img": img}

    # phone focal length: self-calibrated from every view with >= 4 landmarks
    focals = []
    for key in ["cam_empty"] + [f"cam_{v}" for v in "ABC"]:
        names, ip, mp = pairs(lm, key)
        if len(names) >= 4:
            h, w = cv2.imread(APPROX[key][0]).shape[:2]
            c = geo.CameraModel.from_points(ip, mp, w, h, 1.0)
            if c.focal_source == "self-calibrated":
                focals.append(c.K[0, 0])
    f_phone = float(np.median(focals))
    report["focals_per_view"] = focals

    def fit(v, s):
        names, ip, mp = pairs(lm, f"cam_{v}")
        h, w = meas[v]["img"].shape[:2]
        if len(names) >= 4 and MODE == "self":
            return geo.CameraModel.from_points(ip, mp, w, h, s)
        return geo.CameraModel.from_points_known_focal(ip, mp, w, h, s, f_phone)

    # 3) metric scale: leave-one-out from the can height in the *other* views
    h_units = {v: fit(v, 1.0).measure_bbox(meas[v]["bbox"], body_depth_ratio=None)["height_m"] for v in "ABC"}
    # (negative heights = failed pose; excluded from the scale estimate)
    scale = {v: float(np.median([CAN_H / h_units[u] for u in "ABC" if u != v and h_units[u] > 0])) for v in "ABC"}
    s_all = float(np.median([CAN_H / h_units[u] for u in "ABC" if h_units[u] > 0]))

    # 4) ground truth from overhead views (parallax-corrected rim centre)
    gt = {}
    for v in "ABC":
        key = f"top_{v}"
        img = cv2.imread(APPROX[key][0])
        h, w = img.shape[:2]
        names, ip, mp = pairs(lm, key)
        top = geo.CameraModel.from_points_known_focal(ip, mp, w, h, s_all, f_phone)
        rim = np.array(RIM[key])
        naive = top.img_to_map([rim])[0]
        C = top.camera_center()
        d = top.R.T @ (np.linalg.inv(top.K) @ np.r_[rim, 1.0])
        P = C + (CAN_H - C[2]) / d[2] * d
        gt[v] = {"map_px": geo.ground_to_map_px([P[:2]], s_all)[0], "naive_map_px": naive,
                 "covered_tissue_px": np.array(lm["map"][COVERED[v]]),
                 "top_cam_height_m": float(C[2])}

    # 5) evaluate
    rows = []
    for v in "ABC":
        s = scale[v]
        c_m = fit(v, s)
        m = c_m.measure_bbox(meas[v]["bbox"], body_depth_ratio=None)  # round can: full width
        m_raw = c_m.measure_bbox(meas[v]["bbox"], depth_correction=False)
        g = gt[v]["map_px"]
        err = float(np.linalg.norm(np.array(m["map_px"]) - g) * s)
        err_raw = float(np.linalg.norm(np.array(m_raw["map_px"]) - g) * s)
        err_tissue = float(np.linalg.norm(np.array(m["map_px"]) - gt[v]["covered_tissue_px"]) * s)
        row = {
            "view": v, "detector": f'{meas[v]["cls"]} {meas[v]["conf"]:.2f}',
            "landmarks": meas[v]["n_landmarks"], "calib": c_m.focal_source,
            "pos_err_cm": 100 * err, "pos_err_no_depthcorr_cm": 100 * err_raw,
            "pos_err_vs_covered_tissue_cm": 100 * err_tissue,
            "distance_cm": 100 * m["distance_m"], "height_cm": 100 * m["height_m"],
            "width_cm": 100 * m["width_m"], "m_per_px_used": s,
            "camera": c_m.summary(),
        }
        rows.append(row)
        meas[v]["result"] = m
        meas[v]["cam_m"] = c_m

    # 6) robustness: same views calibrated with only 3 landmarks + known focal (all subsets)
    sub = []
    import itertools
    for v in "AB":
        names, ip, mp = pairs(lm, f"cam_{v}")
        h, w = meas[v]["img"].shape[:2]
        for idx in itertools.combinations(range(len(names)), 3):
            try:
                c3 = geo.CameraModel.from_points_known_focal(ip[list(idx)], mp[list(idx)], w, h, scale[v], f_phone)
            except ValueError:
                continue
            m3 = c3.measure_bbox(meas[v]["bbox"], body_depth_ratio=None)
            sub.append((v, [names[i] for i in idx], 100 * np.linalg.norm(np.array(m3["map_px"]) - gt[v]["map_px"]) * scale[v],
                        100 * m3["height_m"]))
    report["three_point_subsets"] = sub
    report["views"] = rows
    report["phone_focal_px"] = f_phone
    report["m_per_px_all"] = s_all
    report["cam_empty_loo_err_cm"] = [100 * e * s_all for e in report["cam_empty"]["loo_err_m"]]
    report["gt"] = {v: {k: (np.asarray(x).tolist() if not isinstance(x, float) else x) for k, x in d.items()}
                    for v, d in gt.items()}

    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(geo.jsonable(report), f, indent=2)

    # ---- print ---------------------------------------------------------------
    print(f"phone focal (self-calibrated, median of views): {f_phone:.0f} px")
    print(f"map scale from can height: {s_all*1000:.3f} mm/px")
    print("empty scene, landmark leave-one-out error (cm):",
          " ".join(f"{e:.1f}" for e in report["cam_empty_loo_err_cm"]))
    print()
    for v, nm, e, hh in sub:
        print(f"  3-landmark PnP, view {v} using {'+'.join(nm)}: pos err {e:.1f} cm, height {hh:.1f} cm")
    print()
    hdr = f"{'view':4} {'det':10} {'LM':>2} {'err':>6} {'err*':>6} {'dist':>6} {'height':>7} {'width':>6} {'cam h':>6} {'hfov':>5} {'tilt':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        cs = r["camera"]
        print(f"{r['view']:4} {r['detector']:10} {r['landmarks']:>2} {r['pos_err_cm']:5.1f}cm {r['pos_err_no_depthcorr_cm']:5.1f}cm "
              f"{r['distance_cm']:5.1f}cm {r['height_cm']:6.1f}cm {r['width_cm']:5.1f}cm "
              f"{100*cs['camera_height_m']:5.1f}cm {cs['hfov_deg']:5.1f} {cs['camera_tilt_deg']:5.1f}  {r['calib']}")
    print("err = position error vs overhead ground truth; err* = without depth correction")
    print(f"truth: can height {CAN_H*100:.1f} cm, diameter {CAN_D*100:.1f} cm")
    for v in "ABC":
        print(f"  GT {v}: parallax shift corrected {np.linalg.norm(gt[v]['map_px']-gt[v]['naive_map_px'])*s_all*100:.1f} cm, "
              f"GT vs covered tissue {COVERED[v]}: {np.linalg.norm(gt[v]['map_px']-gt[v]['covered_tissue_px'])*s_all*100:.1f} cm")

    # ---- figures ------------------------------------------------------------
    import render
    for v in "ABC":
        c_m, m = meas[v]["cam_m"], meas[v]["result"]
        m = dict(m, cls="can", track_id=None)
        cam_vis = render.draw_camera(meas[v]["img"], c_m, [m],
                                     landmarks=pairs(lm, f"cam_{v}")[1])
        map_vis = render.draw_map(mapimg, c_m, [m], max_dist=1.2, ring_step=0.25,
                                  landmarks=np.array(list(lm["map"].values())),
                                  truth=[gt[v]["map_px"]])
        cv2.imwrite(os.path.join(OUT, f"{v}_camera.jpg"), cam_vis)
        cv2.imwrite(os.path.join(OUT, f"{v}_map.jpg"), map_vis)
        cv2.imwrite(os.path.join(OUT, f"{v}_side_by_side.jpg"), render.side_by_side(cam_vis, map_vis))
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
