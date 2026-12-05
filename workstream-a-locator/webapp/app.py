#!/usr/bin/env python3
"""Interactive web app: "Where exactly is that moose?"

    .venv/bin/python webapp/app.py            # then open http://127.0.0.1:7860

Workflow in the browser:
  1. load a camera frame + aerial/satellite map (upload, or pick an example)
  2. calibrate: click >= 4 ground landmarks in both images (3 with a known FOV),
     set the map scale (m/px or a drawn scale line), fit -> camera pose + error checks
     (or load an existing calib.json, or enter the known camera mounting)
  3. detect animals (COCO / open-vocabulary YOLO-World / hand-drawn box), optional
     paw keypoints -> map position, distance, bearing, height, length, facing
  4. add named landmarks on the map -> distances, and what each animal is headed for

Local single-user tool: state lives in memory, keyed by a browser cookie.
"""
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import uuid

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory, make_response

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import geo  # noqa: E402

from paths import DATA, EXAMPLES  # noqa: E402
AIFIX = os.path.join(DATA, "PICS for AI") + os.sep  # extra local photos (tabletop rig), not in the repo
EX = EXAMPLES + os.sep                    # bundled AI-generated pairs + calibrations
EXAMPLES = {
    "tabletop": {
        "title": "Tabletop test rig (can = 'moose', 4 tissue landmarks)",
        "camera": AIFIX + "WhatsApp Image 2026-12-04 at 14.58.22 (1).jpeg",
        "map": AIFIX + "Table-Satellite.jpeg",
        "pairs": [{"cam": [869.6, 780.9], "map": [1078.7, 932.8]}, {"cam": [1257.8, 1222.1], "map": [211.4, 1086.7]},
                  {"cam": [1672.5, 960.7], "map": [455.2, 1663.0]}, {"cam": [1440.9, 736.2], "map": [1038.5, 1650.9]}],
        "m_per_px": 0.000236, "hfov": 61.4, "detector": {"mode": "coco", "classes": "cup bottle"},
    },
    "moose": {
        "title": "AI-generated moose: trail camera + drone view",
        "camera": EX + "Moose-Camera.jpeg",
        "map": EX + "Moose-Satellite.jpeg",
        "calib": EX + "moose_calib.json",
        "detector": {"mode": "world", "prompts": "moose deer elk", "conf": 0.1},
        "landmarks": [
            {"name": "boulder", "type": "point", "pts": [[412, 452]]},
            {"name": "road edge", "type": "line", "pts": [  # north/west edge of the gravel road (from the road mask)
                [0, 690], [50, 663], [100, 631], [150, 601], [200, 569], [225, 550], [250, 527], [275, 503], [300, 469],
                [325, 429], [350, 390], [375, 357], [400, 337], [425, 326], [450, 318], [500, 322], [550, 348],
                [600, 389], [650, 420], [675, 427]]}],
    },
    "elephant": {
        "title": "AI-generated elephant: waterhole camera + satellite",
        "camera": EX + "Elephant-Camera.jpeg",
        "map": EX + "Elephant-Satellite.jpeg",
        "calib": EX + "elephant_calib.json",
        "detector": {"mode": "coco", "classes": "elephant"},
        "landmarks": [   # outlines (closed polylines), so distances are to the edge, not the centre
            {"name": "waterhole shore", "type": "line", "pts": [
                [405, 410], [440, 406], [475, 420], [492, 460], [495, 500], [480, 530], [440, 548], [400, 552],
                [388, 542], [397, 520], [407, 498], [414, 470], [410, 440], [405, 410]]},
            {"name": "rock outcrop", "type": "line", "pts": [
                [150, 300], [230, 295], [270, 330], [275, 400], [268, 460], [240, 500], [180, 510], [115, 495],
                [105, 420], [115, 350], [150, 300]]}],
    },
    "elephant_video": {
        "title": "Video: two elephants at the waterhole (synthetic clip, known truth)",
        "camera": os.path.join(ROOT, "output", "video_test", "elephants.mp4"),
        "map": EX + "Elephant-Satellite.jpeg",
        "calib": EX + "elephant_calib.json",
        "detector": {"mode": "coco", "classes": "elephant"},
        "landmarks": None,          # filled from the elephant example below
    },
}
EXAMPLES["elephant_video"]["landmarks"] = EXAMPLES["elephant"]["landmarks"]
COCO_ANIMALS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg"}

app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024        # 1 GB (videos)
UPLOAD_ROOT = tempfile.mkdtemp(prefix="moose_web_")
SESSIONS = {}
MODEL_LOCK = threading.Lock()
_MODELS = {}


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def sess():
    sid = request.cookies.get("sid")
    if not sid or sid not in SESSIONS:
        sid = uuid.uuid4().hex
        SESSIONS[sid] = {"dir": os.path.join(UPLOAD_ROOT, sid)}
        os.makedirs(SESSIONS[sid]["dir"], exist_ok=True)
    s = SESSIONS[sid]
    s["id"] = sid
    return s


def reply(s, payload, status=200):
    r = make_response(jsonify(geo.jsonable(payload)), status)
    r.set_cookie("sid", s["id"], httponly=True, samesite="Lax")
    return r


def err(s, msg, status=400):
    return reply(s, {"error": msg}, status)


def img_info(path):
    im = cv2.imread(path)
    if im is None:
        raise ValueError(f"cannot read image {os.path.basename(path)}")
    return {"w": im.shape[1], "h": im.shape[0]}


class VideoSource:
    """random access to frames of an uploaded video (seek + small cache)"""

    def __init__(self, path):
        self.path = path
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError("cannot open the video (unsupported codec/container?)")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not (0 < self.fps < 1000):
            self.fps = 25.0
        self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, f = cap.read()
        if not ok:
            raise ValueError("the video has no readable frames")
        self.h, self.w = f.shape[:2]
        if self.n <= 0:                          # some containers do not report a frame count
            self.n = 1
            while cap.grab():
                self.n += 1
        cap.release()
        self.cap = cv2.VideoCapture(path)
        self.pos = 0
        self.lock = threading.Lock()
        self.cache = {}
        self.id = uuid.uuid4().hex[:8]

    def frame(self, i):
        i = int(min(max(i, 0), self.n - 1))
        with self.lock:
            if i in self.cache:
                return self.cache[i]
            if i != self.pos:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = self.cap.read()
            self.pos = i + 1 if ok else -1
            if not ok:
                raise ValueError(f"cannot read frame {i}")
            if len(self.cache) > 48:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = f
            return f

    def info(self):
        return {"fps": self.fps, "n": self.n, "w": self.w, "h": self.h, "duration": self.n / self.fps, "id": self.id}


def open_video(s, path):
    """make `path` the session's camera source; frame 0 becomes the calibration image"""
    v = VideoSource(path)
    still = os.path.join(s["dir"], f"frame_{v.id}_0.jpg")
    cv2.imwrite(still, v.frame(0))
    s.update(video=v, camera=still, frame_idx=0, job=None)
    return v


def cam_payload(cam, pairs=None, map_path=None):
    """everything the browser needs to draw the calibration and project points itself"""
    out = {"m_per_px": cam.m_per_px, "H_i2m": cam.H_i2m.tolist(), "has_pose": cam.has_pose,
           "summary": cam.summary(), "focal_source": cam.focal_source, "img_w": cam.img_w, "img_h": cam.img_h}
    warn = []
    if cam.has_pose:
        s = cam.m_per_px
        S = np.array([[s, 0, 0], [0, -s, 0], [0, 0, 1.0]])                  # map px -> ground metres
        Hg2i = cam.K @ np.c_[cam.R[:, 0], cam.R[:, 1], cam.t]
        out["M2I"] = (Hg2i @ S).tolist()     # map px -> image px; 3rd coord = depth (>0: in front of camera)
        C = cam.camera_center()
        out["camera"] = {"map_px": geo.ground_to_map_px([C[:2]], s)[0].tolist(), "height_m": float(C[2])}
        sm = cam.summary()
        try:
            mi = img_info(map_path) if map_path else {"w": 1000, "h": 1000}
            reach = math.hypot(mi["w"], mi["h"]) * s                       # map diagonal in metres
            out["fov_poly"] = cam.ground_rays_polygon(max_dist=reach).tolist()
        except Exception:
            out["fov_poly"] = None
        if C[2] <= 0:
            warn.append("Camera comes out BELOW the ground: the clicked pairs are inconsistent (swapped or mirrored?).")
        elif s > 0.01 and not (0.3 <= C[2] <= 60):
            warn.append(f"Camera height {C[2]:.1f} m is unusual for a trail/surveillance camera - check clicks and map scale.")
        if not (20 <= sm["hfov_deg"] <= 120):
            warn.append(f"Field of view {sm['hfov_deg']:.0f} deg is implausible - add landmarks or enter the known FOV.")
        if sm["camera_tilt_deg"] < -5:
            warn.append("Camera tilts upward: that is unusual, check the clicks.")
    else:
        out["M2I"] = np.linalg.inv(cam.H_i2m).tolist()
        warn.append("Homography only (no camera pose): positions work, but no distance-from-camera or height.")
    if pairs is not None and len(pairs) >= 4:
        ip = np.array([p["cam"] for p in pairs], float)
        mp = np.array([p["map"] for p in pairs], float)
        rep = geo.reprojection_report(cam, ip, mp)
        out["fit_err_m"], out["loo_err_m"] = rep["fit_err_m"], rep["loo_err_m"]
        hull = cv2.convexHull(mp.astype(np.float32))
        spread = cv2.contourArea(hull) * cam.m_per_px ** 2
        out["landmark_area_m2"] = float(spread)
        if max(rep["fit_err_m"]) > 0.05 * max(1.0, math.sqrt(spread)):
            warn.append("A landmark has a large fit error - one pair is probably mis-clicked (see the per-point list).")
        if rep["loo_err_m"]:
            out["loo_median_m"] = float(np.median(rep["loo_err_m"]))
        else:
            warn.append("Add a 5th landmark to get a leave-one-out accuracy estimate.")
    out["warnings"] = warn
    return out


def get_model(kind):
    with MODEL_LOCK:
        if kind not in _MODELS:
            if kind == "coco":
                from ultralytics import YOLO
                _MODELS[kind] = YOLO(os.path.join(ROOT, "weights", "yolov8m.pt"))
            elif kind == "world":
                from ultralytics import YOLOWorld
                _MODELS[kind] = YOLOWorld(os.path.join(ROOT, "weights", "yolov8s-worldv2.pt"))
            elif kind == "species":
                from species_check import SpeciesChecker
                _MODELS[kind] = SpeciesChecker()
            elif kind == "kp":
                from keypoints import AnimalKeypoints
                _MODELS[kind] = AnimalKeypoints()
        return _MODELS[kind]


def keypoints_available():
    try:
        import onnxruntime  # noqa: F401
        from keypoints import DEFAULT_WEIGHTS
        return os.path.isfile(DEFAULT_WEIGHTS)
    except Exception:
        return False


def species_check_available():
    try:
        import species_check
        return species_check.available()
    except Exception:
        return False


def check_species(frame, rows, d):
    """CLIP cross-check of the detector's species label (species_check.py).
    rows: (bbox, cls, conf, is_animal) -> (bbox, cls, conf, is_animal, species_check or None)"""
    if not d.get("species_check", True) or not species_check_available():
        return [(*r, None) for r in rows]
    extra = None
    if d.get("mode") == "world" and not d.get("boxes"):
        extra = [p.strip() for p in (d.get("prompts") or "").replace(",", " ").split() if p.strip()]
    chk = get_model("species")
    out = []
    for b, cls, sc, animal in rows:
        if not (animal or cls in COCO_ANIMALS):                   # e.g. the tabletop "cup": not an animal
            out.append((b, cls, sc, animal, None))
            continue
        with MODEL_LOCK:
            r = chk.check(frame, {"bbox": b, "cls": cls}, extra)
        out.append((b, r["cls"], sc, animal, r["species_check"]))
    return out


def measure_one(cam, frame, bbox, cls, conf, use_kp, depth_corr=True, is_animal=True, species=None):
    m = cam.measure_bbox(bbox, depth_correction=depth_corr,
                         body_depth_ratio=geo.BODY_DEPTH_RATIO if is_animal else None)
    m.update(cls=cls, conf=conf, foot_source="bbox", foot_visible=bbox[3] < frame.shape[0] - 3)
    if species is not None:
        m["species_check"] = species
    if use_kp and is_animal:
        r = get_model("kp")(frame, bbox)
        m["keypoints"] = {"xy": r["keypoints"].tolist(), "score": r["scores"].tolist(), "names": r["names"]}
        if r["feet"]["front"] or r["feet"]["hind"]:
            m = cam.measure_feet(m, r["feet"]["front"], r["feet"]["hind"])
            m["foot_visible"] = True
    return m


# ------------------------------------------------------------------------------------------------
# routes
# ------------------------------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/info")
def info():
    s = sess()
    ex = {k: {"title": v["title"], "available": os.path.isfile(v["camera"]) and os.path.isfile(v["map"])}
          for k, v in EXAMPLES.items()}
    return reply(s, {"examples": ex, "keypoints": keypoints_available(), "species_check": species_check_available(),
                     "coco_animals": COCO_ANIMALS})


@app.route("/api/example", methods=["POST"])
def load_example():
    s = sess()
    name = (request.get_json(silent=True) or {}).get("name")
    ex = EXAMPLES.get(name)
    if ex is None or not os.path.isfile(ex["camera"]) or not os.path.isfile(ex["map"]):
        return err(s, "example not available on this machine")
    s.update(camera=ex["camera"], map=ex["map"], cam=None, pairs=[], video=None, job=None)
    out = {}
    if os.path.splitext(ex["camera"])[1].lower() in VID_EXT:
        out["video"] = open_video(s, ex["camera"]).info()
    out.update({"camera": img_info(s["camera"]), "map": img_info(ex["map"]), "example": name,
           "pairs": ex.get("pairs", []), "m_per_px": ex.get("m_per_px"), "hfov": ex.get("hfov"),
           "detector": ex.get("detector"), "landmarks": ex.get("landmarks", [])})
    if ex.get("calib") and os.path.isfile(ex["calib"]):
        cam = geo.CameraModel.from_json(ex["calib"])
        s["cam"] = cam
        out["calib"] = cam_payload(cam, map_path=s["map"])
        out["m_per_px"] = cam.m_per_px
    return reply(s, out)


@app.route("/api/upload", methods=["POST"])
def upload():
    s = sess()
    out = {}
    for role in ("camera", "map"):
        f = request.files.get(role)
        if f and f.filename:
            ext = os.path.splitext(f.filename)[1].lower()
            is_video = role == "camera" and ext in VID_EXT
            if ext not in IMG_EXT and not is_video:
                return err(s, f"{role}: unsupported file type {ext}"
                              + (" (videos: " + ", ".join(sorted(VID_EXT)) + ")" if role == "camera" else ""))
            path = os.path.join(s["dir"], f"{role}_{uuid.uuid4().hex[:8]}{ext}")
            f.save(path)
            try:
                if is_video:
                    out["video"] = open_video(s, path).info()
                    out[role] = img_info(s["camera"])
                else:
                    out[role] = img_info(path)
                    s[role] = path
                    if role == "camera":
                        s.update(video=None, job=None)
            except ValueError as e:
                return err(s, str(e))
            s["cam"] = None
    f = request.files.get("calib")
    if f and f.filename:
        try:
            d = json.load(f.stream)
            p = os.path.join(s["dir"], "calib.json")
            with open(p, "w") as fh:
                json.dump(d, fh)
            cam = geo.CameraModel.from_json(p)
        except Exception as e:
            return err(s, f"calib.json not readable: {e}")
        if s.get("camera"):
            ci = img_info(s["camera"])
            if abs((ci["w"] / ci["h"]) / (cam.img_w / cam.img_h) - 1) > 0.02:
                return err(s, f"calib.json is for a {cam.img_w}x{cam.img_h} camera image, "
                              f"but the loaded frame is {ci['w']}x{ci['h']} (different shape)")
        s["cam"] = cam
        out["calib"] = cam_payload(cam, cam.meta.get("pairs") if isinstance(cam.meta, dict) else None, s.get("map"))
        if isinstance(cam.meta, dict) and cam.meta.get("pairs"):
            out["pairs"] = cam.meta["pairs"]
        out["m_per_px"] = cam.m_per_px
    return reply(s, out)


@app.route("/img/<role>")
def image(role):
    s = sess()
    if role not in ("camera", "map") or not s.get(role):
        return err(s, "no image", 404)
    r = make_response(send_file(s[role]))
    r.headers["Cache-Control"] = "no-store"
    return r


@app.route("/api/calibrate", methods=["POST"])
def calibrate():
    s = sess()
    if not s.get("camera") or not s.get("map"):
        return err(s, "load a camera image and a map first")
    d = request.get_json(silent=True) or {}
    try:
        mpp = float(d.get("m_per_px") or 0)
    except (TypeError, ValueError):
        mpp = 0
    if mpp <= 0:
        return err(s, "set the map scale first (metres per map pixel, or draw a scale line)")
    ci = img_info(s["camera"])
    hfov = d.get("hfov")
    focal = None
    if hfov not in (None, ""):
        hfov = float(hfov)
        if not 5 < hfov < 175:
            return err(s, "FOV must be between 5 and 175 degrees")
        focal = (ci["w"] / 2) / math.tan(math.radians(hfov) / 2)
    try:
        if d.get("mode") == "pose":
            p = d["pose"]
            cam = geo.CameraModel.from_pose(p["map_px"], float(p["height"]), float(p["heading"]), float(p["tilt"]),
                                            float(hfov or p.get("hfov") or 60), ci["w"], ci["h"], mpp)
            pairs = None
        else:
            pairs = [p for p in d.get("pairs", []) if p.get("cam") and p.get("map")]
            need = 3 if focal else 4
            if len(pairs) < need:
                return err(s, f"need at least {need} complete landmark pairs ({len(pairs)} so far)"
                              + ("" if focal else " - or enter the known FOV to calibrate with 3"))
            ip = np.array([p["cam"] for p in pairs], float)
            mp = np.array([p["map"] for p in pairs], float)
            if len(pairs) == 3 or (focal and len(pairs) < 4):
                cam = geo.CameraModel.from_points_known_focal(ip, mp, ci["w"], ci["h"], mpp, focal)
            else:
                cam = geo.CameraModel.from_points(ip, mp, ci["w"], ci["h"], mpp, focal=focal)
    except Exception as e:
        return err(s, f"calibration failed: {e}")
    cam.meta = {"camera_image": os.path.basename(s["camera"]), "map_image": os.path.basename(s["map"]),
                "pairs": pairs or []}
    s["cam"] = cam
    return reply(s, {"calib": cam_payload(cam, pairs, s["map"])})


@app.route("/api/calib.json")
def download_calib():
    s = sess()
    if s.get("cam") is None:
        return err(s, "not calibrated yet", 404)
    p = os.path.join(s["dir"], "calib_download.json")
    s["cam"].to_json(p)
    return send_file(p, as_attachment=True, download_name="calib.json")


def run_detector(frame, d):
    """-> list of (bbox, cls, conf, is_animal) for one frame, according to the UI's detector settings"""
    conf = float(d.get("conf") or 0.25)
    if d.get("boxes"):                                             # hand-drawn boxes
        return [(list(map(float, b)), "animal (manual)", 1.0, True) for b in d["boxes"]]
    if d.get("mode") == "world":
        prompts = [p.strip() for p in (d.get("prompts") or "moose deer").replace(",", " ").split() if p.strip()]
        m = get_model("world")
        with MODEL_LOCK:
            if getattr(m, "_web_prompts", None) != prompts:
                m.set_classes(prompts)
                m._web_prompts = prompts
            r = m(frame, verbose=False, conf=conf)[0]
        return [(b, r.names[int(c)], float(sc), True) for b, c, sc in
                zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    keep = [c.strip() for c in (d.get("classes") or "").replace(",", " ").split() if c.strip()] or COCO_ANIMALS
    m = get_model("coco")
    with MODEL_LOCK:
        r = m(frame, verbose=False, conf=conf)[0]
    # paw keypoints only make sense for quadrupeds; COCO non-animal classes (e.g. "cup") skip them
    return [(b, r.names[int(c)], float(sc), r.names[int(c)] in COCO_ANIMALS and r.names[int(c)] != "bird")
            for b, c, sc in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())
            if r.names[int(c)] in keep]


def current_frame(s, cam, d):
    if s.get("video") is not None and d.get("frame") is not None:
        frame = s["video"].frame(int(d["frame"]))
    else:
        frame = cv2.imread(s["camera"])
    if (frame.shape[1], frame.shape[0]) != (cam.img_w, cam.img_h):
        frame = cv2.resize(frame, (cam.img_w, cam.img_h))
    return frame


@app.route("/api/detect", methods=["POST"])
def detect():
    s = sess()
    cam = s.get("cam")
    if cam is None:
        return err(s, "calibrate first (or load a calib.json)")
    d = request.get_json(silent=True) or {}
    use_kp = bool(d.get("keypoints")) and keypoints_available()
    try:
        frame = current_frame(s, cam, d)
        dets = geo.flag_occlusions([measure_one(cam, frame, b, cls, sc, use_kp, d.get("depth_correction", True), animal, chk)
                                    for b, cls, sc, animal, chk in check_species(frame, run_detector(frame, d), d)])
    except FileNotFoundError as e:
        return err(s, str(e))
    except Exception as e:
        return err(s, f"detection failed: {e}", 500)
    for i, m in enumerate(dets):
        m["id"] = i + 1
    return reply(s, {"detections": dets, "keypoints_used": use_kp})


# ------------------------------------------------------------------------------------------------
# video
# ------------------------------------------------------------------------------------------------
@app.route("/video/frame/<int:i>")
def video_frame(i):
    s = sess()
    v = s.get("video")
    if v is None:
        return err(s, "no video loaded", 404)
    try:
        ok, buf = cv2.imencode(".jpg", v.frame(i), [cv2.IMWRITE_JPEG_QUALITY, 85])
    except ValueError as e:
        return err(s, str(e), 404)
    r = make_response(buf.tobytes())
    r.headers["Content-Type"] = "image/jpeg"
    r.headers["Cache-Control"] = "private, max-age=3600"
    return r


def summarize_tracks(frames, cam):
    """per-track statistics from the per-frame results (the live tracker forgets old tracks)"""
    by = {}
    for fr in frames:
        for d in fr["dets"]:
            if d.get("track_id") is None or d.get("occluded"):
                continue
            by.setdefault(d["track_id"], []).append((fr["t"], fr["i"], d))
    C = cam.camera_center() if cam.has_pose else None
    out = []
    for tid, rows in sorted(by.items()):
        ts = np.array([r[0] for r in rows])
        g = np.array([r[2]["ground_xy"] for r in rows], float)
        classes = [r[2]["cls"] for r in rows]
        cls = max(set(classes), key=classes.count)
        dur = float(ts[-1] - ts[0])
        path = float(np.sum(np.linalg.norm(np.diff(g, axis=0), axis=1))) if len(g) > 1 else 0.0
        net = float(np.linalg.norm(g[-1] - g[0])) if len(g) > 1 else 0.0
        speed = heading = None
        if len(g) >= 3 and dur > 0:
            vx, vy = np.polyfit(ts - ts[0], g[:, 0], 1)[0], np.polyfit(ts - ts[0], g[:, 1], 1)[0]
            speed = float(math.hypot(vx, vy))
            heading = float(math.degrees(math.atan2(vx, vy)) % 360) if speed > 0.15 else None
        fac = [r[2]["facing_deg"] for r in rows if r[2].get("facing_deg") is not None]
        facing = None
        if fac:
            a = np.radians(fac)
            facing = float(math.degrees(math.atan2(np.mean(np.sin(a)), np.mean(np.cos(a)))) % 360)
        dists = [r[2]["distance_m"] for r in rows if r[2].get("distance_m") is not None]
        out.append({
            "track_id": tid, "cls": cls, "n": len(rows), "t0": float(ts[0]), "t1": float(ts[-1]), "duration_s": dur,
            "first_frame": rows[0][1], "last_frame": rows[-1][1],
            "path_m": path, "net_m": net, "speed_mps": speed, "heading_deg": heading, "moving": bool(speed and speed > 0.15),
            "facing_deg": facing, "min_dist_m": min(dists) if dists else None,
            "mean_height_m": float(np.median([r[2]["height_m"] for r in rows if r[2].get("height_m") is not None]))
            if any(r[2].get("height_m") is not None for r in rows) else None,
            "points": [[float(r[0]), *map(float, r[2]["map_px"])] for r in rows],
        })
    return out


def video_job(s, job, d):
    try:
        v, cam = s["video"], s["cam"]
        use_kp = bool(d.get("keypoints")) and keypoints_available()
        stride = max(1, int(d.get("stride") or 1))
        i0 = max(0, int(d.get("start") or 0))
        i1 = min(v.n - 1, int(d.get("end") if d.get("end") not in (None, "") else v.n - 1))
        dt = stride / v.fps
        tracker = geo.GroundTracker(gate_m=max(1.5, 8.0 * dt), max_age=max(3, int(round(2.0 / dt))))
        cap = cv2.VideoCapture(v.path)
        if i0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        writer = None
        if d.get("render"):
            import render
            mapimg = cv2.imread(s["map"])
            reach = math.hypot(mapimg.shape[1], mapimg.shape[0]) * cam.m_per_px
            step = 10 ** math.floor(math.log10(max(reach / 5, 1e-9)))
        frames = []
        i = i0
        while i <= i1 and not job["cancel"]:
            ok, frame = cap.read()
            if not ok:
                break
            if (i - i0) % stride == 0:
                if (frame.shape[1], frame.shape[0]) != (cam.img_w, cam.img_h):
                    frame = cv2.resize(frame, (cam.img_w, cam.img_h))
                t = i / v.fps
                dets = geo.flag_occlusions([measure_one(cam, frame, b, cls, sc, use_kp, True, animal, chk)
                                            for b, cls, sc, animal, chk in check_species(frame, run_detector(frame, d), d)])
                tracker.update(t, [m for m in dets if m["foot_visible"]])
                for k, m in enumerate(dets):
                    m["id"] = k + 1
                frames.append({"i": i, "t": t, "dets": dets})
                if d.get("render"):
                    vis_img = render.side_by_side(render.draw_camera(frame, cam, dets),
                                                  render.draw_map(mapimg, cam, dets, reach, step, tracks=tracker.tracks), 720)
                    if writer is None:
                        job["video_path"] = os.path.join(s["dir"], f"annotated_{v.id}.mp4")
                        writer = cv2.VideoWriter(job["video_path"], cv2.VideoWriter_fourcc(*"mp4v"),
                                                 v.fps / stride, (vis_img.shape[1], vis_img.shape[0]))
                    writer.write(vis_img)
                job["progress"] = (i - i0 + 1) / max(1, i1 - i0 + 1)
                job["processed"] = len(frames)
            i += 1
        cap.release()
        if writer is not None:
            writer.release()
        job["result"] = {"frames": frames, "tracks": summarize_tracks(frames, cam), "stride": stride,
                         "fps": v.fps, "keypoints_used": use_kp}
        job["status"] = "cancelled" if job["cancel"] else "done"
    except Exception as e:                                            # report, do not kill the server
        job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"


@app.route("/api/video/process", methods=["POST"])
def video_process():
    s = sess()
    if s.get("video") is None:
        return err(s, "no video loaded")
    if s.get("cam") is None:
        return err(s, "calibrate first (or load a calib.json)")
    v = s["video"]
    cw, ch = s["cam"].img_w, s["cam"].img_h
    if abs((v.w / v.h) / (cw / ch) - 1) > 0.02:     # same shape -> frames are resized to the calibration size
        return err(s, f"calibration is for a {cw}x{ch} image but the video is {v.w}x{v.h} (different shape)")
    if s.get("job") and s["job"]["status"] == "running":
        return err(s, "a video job is already running")
    d = request.get_json(silent=True) or {}
    job = {"status": "running", "progress": 0.0, "processed": 0, "cancel": False, "error": None, "result": None,
           "video_path": None, "video_id": v.id}
    s["job"] = job
    threading.Thread(target=video_job, args=(s, job, d), daemon=True).start()
    return reply(s, {"started": True})


@app.route("/api/video/status")
def video_status():
    s = sess()
    job = s.get("job")
    if job is None:
        return reply(s, {"status": "idle"})
    out = {k: job[k] for k in ("status", "progress", "processed", "error")}
    out["has_video"] = bool(job["video_path"]) and job["status"] in ("done", "cancelled")
    if job["status"] in ("done", "cancelled") and request.args.get("full"):
        out["result"] = job["result"]
    return reply(s, out)


@app.route("/api/video/cancel", methods=["POST"])
def video_cancel():
    s = sess()
    if s.get("job"):
        s["job"]["cancel"] = True
    return reply(s, {"ok": True})


@app.route("/api/video/annotated.mp4")
def video_annotated():
    s = sess()
    job = s.get("job")
    if not job or not job.get("video_path") or not os.path.isfile(job["video_path"]):
        return err(s, "no annotated video (tick 'render annotated video' before processing)", 404)
    return send_file(job["video_path"], as_attachment=True, download_name="annotated.mp4")


@app.route("/api/height", methods=["POST"])
def height():
    """height of a vertical object: foot (ground contact) + top point clicked in the camera image"""
    s = sess()
    cam = s.get("cam")
    if cam is None or not cam.has_pose:
        return err(s, "needs a calibrated camera pose")
    d = request.get_json(silent=True) or {}
    foot, top = np.array(d["foot"], float), np.array(d["top"], float)
    g = cam.img_to_ground([foot])[0]
    C = cam.camera_center()
    return reply(s, {"height_m": cam.height_above_ground(g, float(top[1])), "distance_m": float(np.linalg.norm(g - C[:2])),
                     "map_px": geo.ground_to_map_px([g], cam.m_per_px)[0].tolist()})


def main():
    import argparse
    ap = argparse.ArgumentParser(description="moose locator web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    print(f"open http://{a.host}:{a.port}")
    try:
        app.run(host=a.host, port=a.port, threaded=True, debug=False)
    finally:
        shutil.rmtree(UPLOAD_ROOT, ignore_errors=True)


if __name__ == "__main__":
    main()
