"""Ground-plane geometry: camera view <-> aerial/satellite map.

Conventions
-----------
* Map image pixels (mx, my), y pointing down.
* Ground metric frame (X, Y, Z): X = east/right, Y = north/up, Z = up, metres.
  X = mx * s, Y = -my * s, where s = metres per map pixel.
* Camera model: x ~ K (R X + t), K = [[f,0,cx],[0,f,cy],[0,0,1]].

The key idea: animals stand on the ground, and the ground is (locally) a plane.
A plane-to-plane mapping between the camera image and the map is a homography
that needs only >= 4 point correspondences. From that homography we can also
recover the focal length and full camera pose (Zhang-style), which lets us
estimate object height and the camera's own position/heading on the map.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict

import numpy as np
import cv2

# torso width / standing height (incl. head) of a typical quadruped: moose ~0.38,
# deer ~0.35, boar ~0.5, fox ~0.45. Caps the depth push in measure_bbox().
BODY_DEPTH_RATIO = 0.4


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def map_px_to_ground(pts_px, s):
    p = np.asarray(pts_px, float).reshape(-1, 2)
    return np.c_[p[:, 0] * s, -p[:, 1] * s]


def ground_to_map_px(pts_g, s):
    g = np.asarray(pts_g, float).reshape(-1, 2)
    return np.c_[g[:, 0] / s, -g[:, 1] / s]


def apply_h(H, pts):
    p = np.asarray(pts, float).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def estimate_focal_from_h(Hg2i, cx, cy):
    """Estimate focal length (px) from a ground->image homography, assuming
    square pixels and the principal point at the image centre.
    Uses the rotation constraints r1.r2 = 0 and |r1| = |r2|.
    Returns None if the geometry is degenerate (e.g. near-nadir view)."""
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    H = T @ Hg2i
    h11, h21, h31 = H[:, 0]
    h12, h22, h32 = H[:, 1]
    # a * w + b = 0 with w = 1/f^2
    rows = [
        (h11 * h12 + h21 * h22, h31 * h32),
        (h11**2 + h21**2 - h12**2 - h22**2, h31**2 - h32**2),
    ]
    a = np.array([r[0] for r in rows])
    b = np.array([r[1] for r in rows])
    # individual solutions, keep only physically valid ones (w > 0)
    ws = [-bi / ai for ai, bi in zip(a, b) if abs(ai) > 1e-12 and -bi / ai > 0]
    if not ws:
        return None
    w = float(np.median(ws))
    return 1.0 / math.sqrt(w)


def decompose_pose(Hg2i, K, ground_pts):
    """Ground(metric, Z=0)->image homography + intrinsics -> R, t.
    ground_pts (N,2) are used to pick the sign for which they lie in front of the camera."""
    gp = np.c_[np.asarray(ground_pts, float).reshape(-1, 2), np.zeros(len(ground_pts))]
    A = np.linalg.inv(K) @ Hg2i
    lam = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    best = None
    for sign in (1, -1):
        r1 = sign * lam * A[:, 0]
        r2 = sign * lam * A[:, 1]
        t = sign * lam * A[:, 2]
        r3 = np.cross(r1, r2)
        R = np.c_[r1, r2, r3]
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            R = U @ np.diag([1, 1, -1]) @ Vt
        # the calibration points must lie in front of the camera
        depth = (gp @ R.T + t)[:, 2]
        if np.median(depth) > 0:
            best = (R, t)
    if best is None:
        raise ValueError("Could not find a valid camera pose")
    return best


def pose_from_params(cam_xy, height, heading_deg, tilt_deg, hfov_deg, img_w, img_h, roll_deg=0.0):
    """Build K, R, t from 'known' trail-camera parameters (no clicks).
    heading: compass bearing of the optical axis, 0 = map up (north), 90 = right (east).
    tilt: degrees below horizontal."""
    f = (img_w / 2) / math.tan(math.radians(hfov_deg) / 2)
    K = np.array([[f, 0, img_w / 2], [0, f, img_h / 2], [0, 0, 1.0]])
    hd, tl, rl = map(math.radians, (heading_deg, tilt_deg, roll_deg))
    fwd = np.array([math.sin(hd) * math.cos(tl), math.cos(hd) * math.cos(tl), -math.sin(tl)])
    right = np.array([math.cos(hd), -math.sin(hd), 0.0])
    down = np.cross(fwd, right)
    # apply roll about forward axis
    right, down = (math.cos(rl) * right + math.sin(rl) * down,
                   -math.sin(rl) * right + math.cos(rl) * down)
    R = np.vstack([right, down, fwd])  # world -> camera rows
    C = np.array([cam_xy[0], cam_xy[1], height])
    t = -R @ C
    return K, R, t


# ----------------------------------------------------------------------------
# camera model
# ----------------------------------------------------------------------------
@dataclass
class CameraModel:
    img_w: int
    img_h: int
    m_per_px: float                    # map scale
    H_i2m: np.ndarray                  # image px -> map px
    K: np.ndarray | None = None
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    focal_source: str = "none"
    meta: dict = field(default_factory=dict)

    # -- construction -------------------------------------------------------
    @classmethod
    def from_points(cls, img_pts, map_pts, img_w, img_h, m_per_px, hfov_guess=70.0,
                    focal=None):
        img_pts = np.asarray(img_pts, float)
        map_pts = np.asarray(map_pts, float)
        if len(img_pts) < 4:
            raise ValueError("Need at least 4 correspondences")
        method = cv2.RANSAC if len(img_pts) >= 6 else 0
        H_i2m, _ = cv2.findHomography(img_pts, map_pts, method, 5.0)
        cam = cls(img_w, img_h, m_per_px, H_i2m)
        cam._fit_pose(img_pts, map_pts, hfov_guess, focal)
        return cam

    @classmethod
    def from_points_known_focal(cls, img_pts, map_pts, img_w, img_h, m_per_px, focal):
        """Pose from >= 3 correspondences when the focal length is already known
        (e.g. same camera model calibrated before). Uses SQPnP."""
        img_pts = np.asarray(img_pts, float)
        g = map_px_to_ground(map_pts, m_per_px)
        obj = np.c_[g, np.zeros(len(g))]
        K = np.array([[focal, 0, img_w / 2], [0, focal, img_h / 2], [0, 0, 1.0]])
        if len(img_pts) == 3:
            # 3 points: P3P has up to 4 exact solutions. Keep physically valid ones
            # (camera above ground, points in front) and use the prior that a
            # mounted camera is roughly level (small roll).
            n, rvecs, tvecs = cv2.solveP3P(obj, img_pts, K, None, flags=cv2.SOLVEPNP_P3P)
            cands = []
            for rv, tv in zip(rvecs, tvecs):
                Rc, _ = cv2.Rodrigues(rv)
                tc = tv.ravel()
                if (-Rc.T @ tc)[2] <= 0 or np.any((obj @ Rc.T + tc)[:, 2] <= 0):
                    continue
                roll = abs(math.degrees(math.asin(np.clip(Rc[0, 2], -1, 1))))
                cands.append((roll, Rc, tc))
            if not cands:
                raise ValueError("P3P found no valid pose")
            _, R, t = min(cands, key=lambda c: c[0])
        else:
            ok, rvec, tvec = cv2.solvePnP(obj, img_pts, K, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                raise ValueError("PnP failed")
            R, _ = cv2.Rodrigues(rvec)
            t = tvec.ravel()
        Hg2i = K @ np.c_[R[:, 0], R[:, 1], t]
        S = np.array([[m_per_px, 0, 0], [0, -m_per_px, 0], [0, 0, 1.0]])
        H_i2m = np.linalg.inv(S) @ np.linalg.inv(Hg2i)
        cam = cls(img_w, img_h, m_per_px, H_i2m / H_i2m[2, 2], K, R, t, "known-focal (PnP)")
        if cam.camera_center()[2] < 0:
            raise ValueError("PnP returned a camera below the ground plane")
        return cam

    @classmethod
    def from_pose(cls, cam_xy_px, height, heading_deg, tilt_deg, hfov_deg, img_w, img_h,
                  m_per_px, roll_deg=0.0):
        cam_g = map_px_to_ground([cam_xy_px], m_per_px)[0]
        K, R, t = pose_from_params(cam_g, height, heading_deg, tilt_deg, hfov_deg,
                                   img_w, img_h, roll_deg)
        Hg2i = K @ np.c_[R[:, 0], R[:, 1], t]
        S = np.array([[m_per_px, 0, 0], [0, -m_per_px, 0], [0, 0, 1.0]])  # map px -> ground
        H_i2m = np.linalg.inv(S) @ np.linalg.inv(Hg2i)
        cam = cls(img_w, img_h, m_per_px, H_i2m / H_i2m[2, 2], K, R, t, "given-fov")
        return cam

    def _fit_pose(self, img_pts, map_pts, hfov_guess, focal):
        g = map_px_to_ground(map_pts, self.m_per_px)
        Hg2i, _ = cv2.findHomography(g, img_pts, 0)
        cx, cy = self.img_w / 2, self.img_h / 2
        src = "user"
        f = focal
        if f is None:
            f = estimate_focal_from_h(Hg2i, cx, cy)
            src = "self-calibrated"
            fov_f = (self.img_w / 2) / math.tan(math.radians(hfov_guess) / 2)
            # reject wild estimates (degenerate geometry, noisy points)
            if f is None or not (0.4 * fov_f < f < 2.5 * fov_f):
                f, src = fov_f, f"assumed hfov={hfov_guess}"
        self.K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        self.R, self.t = decompose_pose(Hg2i, self.K, g)
        self.focal_source = src

    # -- geometry -------------------------------------------------------------
    @property
    def has_pose(self):
        return self.R is not None

    def img_to_map(self, pts):
        return apply_h(self.H_i2m, pts)

    def map_to_img(self, pts):
        return apply_h(np.linalg.inv(self.H_i2m), pts)

    def img_to_ground(self, pts):
        return map_px_to_ground(self.img_to_map(pts), self.m_per_px)

    def camera_center(self):
        """Camera centre in ground metric coords (X, Y, Z=height)."""
        return -self.R.T @ self.t

    def camera_heading_deg(self):
        """Compass bearing of the optical axis (0 = map up)."""
        fwd = self.R[2]  # optical axis in world
        return math.degrees(math.atan2(fwd[0], fwd[1])) % 360

    def camera_tilt_deg(self):
        fwd = self.R[2]
        return math.degrees(math.asin(-fwd[2] / np.linalg.norm(fwd)))

    def hfov_deg(self):
        return math.degrees(2 * math.atan((self.img_w / 2) / self.K[0, 0]))

    def project(self, Xw):
        Xw = np.asarray(Xw, float).reshape(-1, 3)
        pc = (self.R @ Xw.T).T + self.t
        p = (self.K @ pc.T).T
        return p[:, :2] / p[:, 2:3]

    def height_above_ground(self, ground_xy, v_top):
        """Height Z of a vertical point above ground_xy that projects to image row v_top."""
        P = self.K @ np.c_[self.R, self.t]
        X = np.array([ground_xy[0], ground_xy[1], 0.0, 1.0])
        ez = np.array([0, 0, 1.0, 0])
        a, b = P[1] @ X, P[1] @ ez
        c, d = P[2] @ X, P[2] @ ez
        denom = v_top * d - b
        if abs(denom) < 1e-12:
            return float("nan")
        return float((a - v_top * c) / denom)

    def ground_rays_polygon(self, max_dist=50.0, n=24):
        """Polygon (map px) of the ground visible in the image, clipped at max_dist."""
        C = self.camera_center()
        Kinv = np.linalg.inv(self.K)
        poly = [C[:2]]
        us = np.linspace(0, self.img_w, n)
        for u in us:
            # walk rows from bottom upwards; take the farthest ground hit within max_dist
            best = None
            for v in np.linspace(self.img_h, 0, 60):
                d = self.R.T @ (Kinv @ np.array([u, v, 1.0]))
                if d[2] >= -1e-9:
                    break
                lam = -C[2] / d[2]
                hit = C + lam * d
                if np.linalg.norm(hit[:2] - C[:2]) > max_dist:
                    dirn = (hit[:2] - C[:2]) / np.linalg.norm(hit[:2] - C[:2])
                    best = C[:2] + dirn * max_dist
                    break
                best = hit[:2]
            if best is not None:
                poly.append(best)
        return ground_to_map_px(np.array(poly), self.m_per_px)

    # -- object measurement ----------------------------------------------------
    def measure_bbox(self, bbox, depth_correction=True, body_depth_ratio=BODY_DEPTH_RATIO):
        """bbox = (x1, y1, x2, y2) in image px. Returns dict with map position etc.

        depth_correction: the bbox bottom is the *front* edge of the body, so the body
        centre is pushed back along the viewing ray by half the body's depth.
        body_depth_ratio: depth along the ray is taken as min(ground width,
        ratio * height). An animal seen side-on has a box as wide as its body is LONG,
        but its depth is only its torso width (~0.4 x its height for quadrupeds).
        Head-on, the ground width already is the torso width. None = use the full
        ground width (correct for round objects such as cans and cups)."""
        x1, y1, x2, y2 = map(float, bbox)
        cxb = (x1 + x2) / 2
        foot_img = np.array([[cxb, y2], [x1, y2], [x2, y2]])
        foot_g = self.img_to_ground(foot_img)
        width_m = float(np.linalg.norm(foot_g[2] - foot_g[1]))
        pos = foot_g[0].copy()
        out = {"bbox": [x1, y1, x2, y2], "foot_ground_raw": pos.tolist(), "width_m": width_m}
        if self.has_pose:
            C = self.camera_center()
            v = pos - C[:2]
            dist_raw = float(np.linalg.norm(v))
            if depth_correction and dist_raw > 0:
                depth = width_m
                if body_depth_ratio is not None:
                    h0 = self.height_above_ground(pos, y1)
                    if np.isfinite(h0) and h0 > 0:
                        depth = min(width_m, body_depth_ratio * h0)
                pos = pos + v / dist_raw * depth / 2
                out["depth_push_m"] = depth / 2
            h = self.height_above_ground(pos, y1)
            out["height_m"] = h
            out["distance_m"] = float(np.linalg.norm(pos - C[:2]))
            out["distance_3d_m"] = float(np.linalg.norm(np.r_[pos, 0] - C))
            out["bearing_from_camera_deg"] = math.degrees(math.atan2(v[0], v[1])) % 360
        out["ground_xy"] = pos.tolist()
        out["map_px"] = ground_to_map_px([pos], self.m_per_px)[0].tolist()
        return out

    def measure_feet(self, m, front, hind):
        """Refine a measure_bbox() result with paw/hoof ground contacts (image px).

        position = centre of the paws on the ground (replaces the bbox-bottom + depth-push
        heuristic); facing = bearing hind-paw midpoint -> front-paw midpoint, i.e. the
        perspective-corrected direction the body points (head end = front paws)."""
        front, hind = np.asarray(front, float).reshape(-1, 2), np.asarray(hind, float).reshape(-1, 2)
        if len(front) == 0 and len(hind) == 0:
            return m
        m = dict(m)
        allp = self.img_to_ground(np.vstack([p for p in (front, hind) if len(p)]))
        if len(front) and len(hind):
            fg, hg = allp[:len(front)].mean(0), allp[len(front):].mean(0)
            pos = (fg + hg) / 2
            v = fg - hg
            m["facing_deg"] = math.degrees(math.atan2(v[0], v[1])) % 360
            m["paw_spacing_m"] = float(np.linalg.norm(v))
        else:
            pos = allp.mean(0)
        m["foot_source"] = "keypoints"
        m["paws_img"] = {"front": front.tolist(), "hind": hind.tolist()}
        m["ground_xy"] = pos.tolist()
        m["map_px"] = ground_to_map_px([pos], self.m_per_px)[0].tolist()
        if self.has_pose:
            C = self.camera_center()
            v = pos - C[:2]
            m["height_m"] = self.height_above_ground(pos, m["bbox"][1])
            m["distance_m"] = float(np.linalg.norm(v))
            m["distance_3d_m"] = float(np.linalg.norm(np.r_[pos, 0] - C))
            m["bearing_from_camera_deg"] = math.degrees(math.atan2(v[0], v[1])) % 360
        return m

    # -- io --------------------------------------------------------------------
    def summary(self):
        d = {"focal_px": None, "focal_source": self.focal_source}
        if self.has_pose:
            C = self.camera_center()
            d.update({
                "focal_px": float(self.K[0, 0]),
                "hfov_deg": self.hfov_deg(),
                "camera_map_px": ground_to_map_px([C[:2]], self.m_per_px)[0].tolist(),
                "camera_height_m": float(C[2]),
                "camera_heading_deg": self.camera_heading_deg(),
                "camera_tilt_deg": self.camera_tilt_deg(),
            })
        return d

    def to_json(self, path):
        d = {
            "img_w": self.img_w, "img_h": self.img_h, "m_per_px": self.m_per_px,
            "H_i2m": self.H_i2m.tolist(),
            "K": None if self.K is None else self.K.tolist(),
            "R": None if self.R is None else self.R.tolist(),
            "t": None if self.t is None else self.t.tolist(),
            "focal_source": self.focal_source, "meta": self.meta,
        }
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        arr = lambda k: None if d.get(k) is None else np.array(d[k], float)
        return cls(d["img_w"], d["img_h"], d["m_per_px"], arr("H_i2m"), arr("K"), arr("R"),
                   arr("t"), d.get("focal_source", ""), d.get("meta", {}))


def reprojection_report(cam: CameraModel, img_pts, map_pts):
    """Per-point error (metres) of image->map mapping, plus leave-one-out error."""
    img_pts = np.asarray(img_pts, float)
    map_pts = np.asarray(map_pts, float)
    s = cam.m_per_px
    fit = np.linalg.norm(cam.img_to_map(img_pts) - map_pts, axis=1) * s
    loo = []
    if len(img_pts) >= 5:
        for i in range(len(img_pts)):
            m = np.ones(len(img_pts), bool)
            m[i] = False
            H, _ = cv2.findHomography(img_pts[m], map_pts[m], 0)
            pred = apply_h(H, img_pts[i:i + 1])[0]
            loo.append(float(np.linalg.norm(pred - map_pts[i]) * s))
    return {"fit_err_m": fit.tolist(), "loo_err_m": loo}


# ----------------------------------------------------------------------------
# tracking & heading (for video / image sequences from a fixed camera)
# ----------------------------------------------------------------------------
def flag_occlusions(dets, margin=0.03):
    """Mark detections whose ground-contact point is hidden behind a NEARER animal.

    In a ground-level view the nearer animal has the lower box bottom. If another box's
    bottom-centre lies inside a nearer box, its feet are (probably) occluded, so its box
    bottom / paws do not touch the ground where they appear -> position unreliable.
    Sets d["occluded"] = True/False."""
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        fx, fy = (x1 + x2) / 2, y2
        d["occluded"] = False
        for o in dets:
            if o is d:
                continue
            ox1, oy1, ox2, oy2 = o["bbox"]
            if oy2 > y2 + margin * (y2 - y1) and ox1 <= fx <= ox2 and oy1 <= fy <= oy2:
                d["occluded"] = True
                break
    return dets


class GroundTracker:
    """Nearest-neighbour tracker in ground coordinates (metres) with constant-velocity
    prediction. The gate grows with the time since a track was last seen, so a track
    survives short gaps; detections flagged `occluded` keep a track id but neither move
    the track nor start new ones."""

    def __init__(self, gate_m=5.0, max_age=15, gate_growth_mps=2.0):
        self.gate = gate_m
        self.max_age = max_age
        self.growth = gate_growth_mps
        self.tracks = {}   # id -> dict(points=[(t,x,y)], cls, age)
        self._next = 1

    def _predict(self, tid, t):
        pts = self.tracks[tid]["points"]
        last = np.array(pts[-1][1:])
        m = self.motion(tid)
        if m["speed_mps"] and len(pts) >= 3:
            hd = math.radians(m["heading_deg"]) if m["heading_deg"] is not None else 0.0
            v = m["speed_mps"] * np.array([math.sin(hd), math.cos(hd)])
            return last + v * (t - pts[-1][0])
        return last

    def update(self, t, detections):
        """detections: list of dicts with 'ground_xy', 'cls' (and optionally 'occluded').
        Adds 'track_id', 'heading_deg', 'speed_mps'."""
        pred = {tid: self._predict(tid, t) for tid in self.tracks}
        gate = {tid: self.gate + self.growth * max(0.0, t - tr["points"][-1][0] - 1e-9) * (tr["age"] > 0)
                for tid, tr in self.tracks.items()}
        pairs = []
        for k, det in enumerate(detections):
            p = np.array(det["ground_xy"])
            for tid, q in pred.items():
                dd = float(np.linalg.norm(p - q))
                g = gate[tid] * (2.0 if det.get("occluded") else 1.0)
                if dd < g:
                    pairs.append((dd, k, tid))
        used_d, used_t = set(), set()
        for dd, k, tid in sorted(pairs):                         # greedy, globally closest first
            if k in used_d or tid in used_t:
                continue
            used_d.add(k)
            used_t.add(tid)
            detections[k]["track_id"] = tid
        for k, det in enumerate(detections):
            if k not in used_d:
                if det.get("occluded"):
                    det["track_id"] = None
                    det.update({"heading_deg": None, "speed_mps": None})
                    continue
                tid = self._next
                self._next += 1
                self.tracks[tid] = {"points": [], "cls": det.get("cls"), "age": 0}
                det["track_id"] = tid
                used_t.add(tid)
            tid = det["track_id"]
            tr = self.tracks[tid]
            if not det.get("occluded"):
                p = det["ground_xy"]
                tr["points"].append((t, float(p[0]), float(p[1])))
                tr["age"] = 0
            det.update(self.motion(tid))
        for tid in list(self.tracks):
            if tid not in used_t:
                self.tracks[tid]["age"] += 1
                if self.tracks[tid]["age"] > self.max_age:
                    del self.tracks[tid]
        return detections

    def motion(self, tid, window=10):
        pts = np.array(self.tracks[tid]["points"][-window:])
        if len(pts) < 2 or pts[-1, 0] - pts[0, 0] <= 0:
            return {"heading_deg": None, "speed_mps": None}
        tt = pts[:, 0] - pts[0, 0]
        vx = np.polyfit(tt, pts[:, 1], 1)[0]
        vy = np.polyfit(tt, pts[:, 2], 1)[0]
        sp = math.hypot(vx, vy)
        hd = math.degrees(math.atan2(vx, vy)) % 360 if sp > 1e-6 else None
        return {"heading_deg": hd, "speed_mps": sp}


def compass(deg):
    if deg is None:
        return "-"
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return names[int((deg % 360) / 45 + 0.5) % 8]


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o
