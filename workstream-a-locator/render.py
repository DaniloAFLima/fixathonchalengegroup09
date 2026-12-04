"""Visualisation: annotated camera frame + map view."""
import math

import cv2
import numpy as np

import geo

COL = [(0, 140, 255), (255, 80, 200), (60, 220, 60), (255, 200, 0), (0, 220, 255), (200, 120, 255)]


def _col(det):
    tid = det.get("track_id") or 0
    return COL[tid % len(COL)]


def _fmt_len(m):
    return f"{m*100:.1f} cm" if abs(m) < 2 else f"{m:.1f} m"


def _label(img, text, org, col, scale):
    th = max(1, int(scale * 2))
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y - tht - 6), (x + tw + 6, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def draw_camera(img, cam, dets, landmarks=None):
    vis = img.copy()
    sc = max(0.6, img.shape[1] / 1600)
    if landmarks is not None:
        for p in landmarks:
            cv2.drawMarker(vis, tuple(map(int, p)), (255, 255, 0), cv2.MARKER_TILTED_CROSS, int(30 * sc), 3)
    for d in dets:
        c = _col(d)
        x1, y1, x2, y2 = map(int, d["bbox"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, max(2, int(3 * sc)))
        paws = d.get("paws_img")
        if paws:
            for p in paws["front"] + paws["hind"]:
                cv2.circle(vis, tuple(map(int, p)), int(6 * sc), (0, 255, 255), -1)
            if paws["front"] and paws["hind"]:
                hm, fm = np.mean(paws["hind"], 0), np.mean(paws["front"], 0)
                cv2.arrowedLine(vis, tuple(map(int, hm)), tuple(map(int, fm + 0.6 * (fm - hm))), (0, 255, 255),
                                max(2, int(3 * sc)), tipLength=0.2)
        else:
            cv2.circle(vis, (int((x1 + x2) / 2), y2), int(8 * sc), (0, 0, 255), -1)
        lines = [f"{d.get('cls', 'animal')}" + (f" #{d['track_id']}" if d.get("track_id") else "")]
        if d.get("distance_m") is not None:
            lines.append(f"dist {_fmt_len(d['distance_m'])}")
        if d.get("height_m") is not None:
            lines.append(f"h {_fmt_len(d['height_m'])}  w {_fmt_len(d['width_m'])}")
        if d.get("heading_deg") is not None:
            lines.append(f"heading {d['heading_deg']:.0f} deg {geo.compass(d['heading_deg'])}  {d['speed_mps']:.1f} m/s")
        if d.get("facing_deg") is not None:
            lines.append(f"facing {d['facing_deg']:.0f} deg {geo.compass(d['facing_deg'])}")
        for i, t in enumerate(lines):
            _label(vis, t, (x1, y1 - 10 - (len(lines) - 1 - i) * int(38 * sc)), c, 0.9 * sc)
    return vis


def draw_map(mapimg, cam, dets, max_dist=50.0, ring_step=10.0, landmarks=None, truth=None, tracks=None,
             pad_to_camera=True):
    vis = mapimg.copy()
    sc = max(0.6, max(vis.shape[:2]) / 1600)
    s = cam.m_per_px
    off = np.zeros(2)
    if pad_to_camera and cam.has_pose:
        # grow the canvas so the camera itself is visible
        cp = geo.ground_to_map_px([cam.camera_center()[:2]], s)[0]
        m = int(60 * sc)
        l, t_ = max(0, int(m - cp[0])), max(0, int(m - cp[1]))
        r_, b = max(0, int(cp[0] + m - vis.shape[1])), max(0, int(cp[1] + m - vis.shape[0]))
        if l or t_ or r_ or b:
            vis = cv2.copyMakeBorder(vis, t_, b, l, r_, cv2.BORDER_CONSTANT, value=(60, 60, 60))
            off = np.array([l, t_], float)
    P = lambda p: tuple(int(round(v)) for v in (np.asarray(p, float) + off))
    if cam.has_pose:
        poly = (cam.ground_rays_polygon(max_dist=max_dist) + off).astype(np.int32)
        over = vis.copy()
        cv2.fillPoly(over, [poly], (255, 200, 80))
        vis = cv2.addWeighted(over, 0.25, vis, 0.75, 0)
        cv2.polylines(vis, [poly], True, (255, 160, 0), max(1, int(2 * sc)))
        C = cam.camera_center()
        cpx = geo.ground_to_map_px([C[:2]], s)[0] + off
        r = ring_step
        while r <= max_dist + 1e-9:
            cv2.circle(vis, tuple(map(int, cpx)), int(r / s), (200, 200, 200), 1, cv2.LINE_AA)
            _label(vis, _fmt_len(r), (cpx[0] + r / s * 0.7071, cpx[1] - r / s * 0.7071), (220, 220, 220), 0.5 * sc)
            r += ring_step
        cv2.circle(vis, tuple(map(int, cpx)), int(12 * sc), (255, 120, 0), -1)
        _label(vis, f"camera h={_fmt_len(C[2])}", (cpx[0] + 15 * sc, cpx[1] + 30 * sc), (255, 160, 0), 0.7 * sc)
    if landmarks is not None:
        for p in landmarks:
            cv2.drawMarker(vis, P(p), (255, 255, 0), cv2.MARKER_TILTED_CROSS, int(25 * sc), 2)
    if tracks:
        for tid, tr in tracks.items():
            pts = (geo.ground_to_map_px(np.array([p[1:] for p in tr["points"]]), s) + off).astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(vis, [pts], False, COL[tid % len(COL)], max(2, int(2 * sc)), cv2.LINE_AA)
    if truth is not None:
        for p in truth:
            q = np.asarray(p, float) + off
            cv2.circle(vis, P(p), int(14 * sc), (0, 255, 0), max(2, int(3 * sc)))
            _label(vis, "truth", (q[0] + 18 * sc, q[1] + 25 * sc), (0, 255, 0), 0.6 * sc)
    for d in dets:
        c = _col(d)
        p = np.asarray(d["map_px"], float) + off
        if cam.has_pose:
            cv2.line(vis, tuple(map(int, cpx)), tuple(map(int, p)), c, 1, cv2.LINE_AA)
        # footprint: circle with estimated width
        cv2.circle(vis, tuple(map(int, p)), max(int(d["width_m"] / 2 / s), 4), c, max(2, int(2 * sc)))
        cv2.circle(vis, tuple(map(int, p)), int(6 * sc), (0, 0, 255), -1)
        if d.get("heading_deg") is not None and d.get("speed_mps"):
            hd = math.radians(d["heading_deg"])
            L = 60 * sc
            q = (p[0] + L * math.sin(hd), p[1] - L * math.cos(hd))
            cv2.arrowedLine(vis, tuple(map(int, p)), tuple(map(int, q)), c, max(2, int(3 * sc)), tipLength=0.3)
        if d.get("facing_deg") is not None:      # body orientation from paw keypoints (dashed-look: yellow)
            fd = math.radians(d["facing_deg"])
            L = 45 * sc
            q = (p[0] + L * math.sin(fd), p[1] - L * math.cos(fd))
            cv2.arrowedLine(vis, tuple(map(int, p)), tuple(map(int, q)), (0, 255, 255), max(2, int(2 * sc)),
                            tipLength=0.3)
        txt = f"{d.get('cls', 'animal')}"
        if d.get("distance_m") is not None:
            txt += f" {_fmt_len(d['distance_m'])}"
        _label(vis, txt, (p[0] + 15 * sc, p[1] - 15 * sc), c, 0.7 * sc)
    return vis


def side_by_side(a, b, height=900):
    ra = cv2.resize(a, (int(a.shape[1] * height / a.shape[0]), height))
    rb = cv2.resize(b, (int(b.shape[1] * height / b.shape[0]), height))
    return np.hstack([ra, np.full((height, 8, 3), 255, np.uint8), rb])
