#!/usr/bin/env python3
"""Calibrate a fixed (trail) camera against an aerial/satellite map.

Three ways, from most to least manual effort:

1. Click correspondences (GUI):
     python calibrate.py --camera cam.jpg --map sat.png --scale 0.3 --out calib.json
   Click a ground landmark in the CAMERA window, then the same landmark in the
   MAP window. Repeat for >= 4 landmarks (>= 3 if --focal/--hfov is given).
   Keys: u = undo last pair, s = save & quit, q = quit without saving.
   Good landmarks lie ON THE GROUND and are spread out: path crossings, rocks,
   stumps, fence posts' feet, field corners, road markings.

2. Correspondences from a JSON file (no GUI):
     python calibrate.py --camera cam.jpg --points pts.json --scale 0.3 --out calib.json
   pts.json = {"pairs": [{"cam": [x, y], "map": [x, y]}, ...]}

3. Known mounting parameters only (zero clicks):
     python calibrate.py --camera cam.jpg --scale 0.3 --out calib.json \\
         --pose CAM_MAP_X CAM_MAP_Y HEIGHT_M HEADING_DEG TILT_DEG HFOV_DEG

Map scale (metres per map pixel) is given with --scale, or measured with
--scale-line X1 Y1 X2 Y2 METRES (two map pixels with a known distance, e.g.
from a scale bar).  For Web-Mercator tiles: m/px = 156543.03 * cos(lat) / 2**zoom.
"""
import argparse
import json
import math
import sys

import cv2
import numpy as np

import geo
from landmarks import refine_blob


def click_pairs(cam_img, map_img, snap=False, min_pairs=4):
    pairs, pending = [], [None]
    cam_win, map_win = "CAMERA - click ground landmark", "MAP - click same landmark"
    # display scaling for large images
    def fit(img, maxw=1200, maxh=900):
        f = min(1.0, maxw / img.shape[1], maxh / img.shape[0])
        return f
    fc, fm = fit(cam_img), fit(map_img)

    def redraw():
        c = cv2.resize(cam_img, None, fx=fc, fy=fc)
        m = cv2.resize(map_img, None, fx=fm, fy=fm)
        for i, (pc, pm) in enumerate(pairs):
            for img, p, f in ((c, pc, fc), (m, pm, fm)):
                q = (int(p[0] * f), int(p[1] * f))
                cv2.drawMarker(img, q, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
                cv2.putText(img, str(i + 1), (q[0] + 8, q[1] - 8), 0, 0.7, (0, 255, 255), 2)
        if pending[0] is not None:
            q = (int(pending[0][0] * fc), int(pending[0][1] * fc))
            cv2.drawMarker(c, q, (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
        msg = f"{len(pairs)} pairs - {'now click MAP' if pending[0] is not None else 'click CAMERA'} | u=undo s=save q=quit"
        cv2.putText(c, msg, (10, 25), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(c, msg, (10, 25), 0, 0.7, (255, 255, 255), 2)
        cv2.imshow(cam_win, c)
        cv2.imshow(map_win, m)

    def on_cam(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            p = np.array([x / fc, y / fc])
            if snap:
                p = refine_blob(cam_img, p)[0]
            pending[0] = p
            redraw()

    def on_map(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and pending[0] is not None:
            p = np.array([x / fm, y / fm])
            if snap:
                p = refine_blob(map_img, p)[0]
            pairs.append((pending[0], p))
            pending[0] = None
            redraw()

    cv2.namedWindow(cam_win)
    cv2.namedWindow(map_win)
    cv2.setMouseCallback(cam_win, on_cam)
    cv2.setMouseCallback(map_win, on_map)
    redraw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and pairs:
            pairs.pop()
            redraw()
        elif k == ord("s"):
            if len(pairs) >= min_pairs:
                break
            print(f"need at least {min_pairs} pairs (have {len(pairs)})")
        elif k == ord("q"):
            cv2.destroyAllWindows()
            sys.exit("aborted")
    cv2.destroyAllWindows()
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True, help="a frame from the fixed camera")
    ap.add_argument("--map", help="aerial / satellite image (required for GUI clicking)")
    ap.add_argument("--out", default="calib.json")
    ap.add_argument("--scale", type=float, help="map metres per pixel")
    ap.add_argument("--scale-line", type=float, nargs=5, metavar=("X1", "Y1", "X2", "Y2", "M"))
    ap.add_argument("--points", help="JSON file with correspondences (skips the GUI)")
    ap.add_argument("--pose", type=float, nargs=6,
                    metavar=("CAM_X", "CAM_Y", "HEIGHT", "HEADING", "TILT", "HFOV"),
                    help="calibrate from known mounting parameters, no clicks")
    ap.add_argument("--focal", type=float, help="known focal length in px (enables 3-point calibration)")
    ap.add_argument("--hfov", type=float, help="known horizontal FOV in degrees (alternative to --focal)")
    ap.add_argument("--snap", action="store_true", help="snap clicks to the centre of bright markers")
    args = ap.parse_args()

    if args.scale_line:
        x1, y1, x2, y2, d = args.scale_line
        s = d / math.hypot(x2 - x1, y2 - y1)
    elif args.scale:
        s = args.scale
    else:
        ap.error("give --scale or --scale-line")

    cam_img = cv2.imread(args.camera)
    if cam_img is None:
        ap.error(f"cannot read {args.camera}")
    h, w = cam_img.shape[:2]
    focal = args.focal
    if focal is None and args.hfov:
        focal = (w / 2) / math.tan(math.radians(args.hfov) / 2)

    if args.pose:
        cx, cy, H, hd, tl, fov = args.pose
        cam = geo.CameraModel.from_pose([cx, cy], H, hd, tl, fov, w, h, s)
        pairs = []
    else:
        if args.points:
            with open(args.points) as f:
                d = json.load(f)
            pairs = [(np.array(p["cam"], float), np.array(p["map"], float)) for p in d["pairs"]]
        else:
            if not args.map:
                ap.error("--map is required for clicking")
            pairs = click_pairs(cam_img, cv2.imread(args.map), args.snap, 3 if focal else 4)
        ip = np.array([p[0] for p in pairs])
        mp = np.array([p[1] for p in pairs])
        if focal:
            cam = geo.CameraModel.from_points_known_focal(ip, mp, w, h, s, focal)
        else:
            cam = geo.CameraModel.from_points(ip, mp, w, h, s)
        rep = geo.reprojection_report(cam, ip, mp)
        print("fit error per landmark (m):", " ".join(f"{e:.2f}" for e in rep["fit_err_m"]))
        if rep["loo_err_m"]:
            print("leave-one-out error (m):   ", " ".join(f"{e:.2f}" for e in rep["loo_err_m"]),
                  "  <- expected localisation accuracy near landmarks")
        else:
            print("(add a 5th landmark to get a leave-one-out accuracy estimate)")

    cam.meta = {"camera_image": args.camera, "map_image": args.map,
                "pairs": [{"cam": p[0].tolist(), "map": p[1].tolist()} for p in pairs]}
    cam.to_json(args.out)
    sm = cam.summary()
    if cam.has_pose:
        print(f"camera on map at px ({sm['camera_map_px'][0]:.0f}, {sm['camera_map_px'][1]:.0f}), "
              f"height {sm['camera_height_m']:.2f} m, heading {sm['camera_heading_deg']:.0f} deg "
              f"({geo.compass(sm['camera_heading_deg'])}), tilt {sm['camera_tilt_deg']:.0f} deg down, "
              f"hfov {sm['hfov_deg']:.0f} deg [{sm['focal_source']}]")
        print("  -> sanity-check these against reality; a wrong camera height/heading means bad clicks")
    print("saved", args.out)


if __name__ == "__main__":
    main()
