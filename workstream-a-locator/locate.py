#!/usr/bin/env python3
"""Where exactly is that moose?  Detect animals in a fixed camera's images or
video and place them on the aerial map: position, distance, size, heading.

  python locate.py --calib calib.json --map sat.png --source frame.jpg
  python locate.py --calib calib.json --map sat.png --source clip.mp4 --world moose deer "wild boar"
  python locate.py --calib calib.json --map sat.png --source frames_dir/ --classes cow horse
  python locate.py ... --keypoints      # paw keypoints: better foot point + facing direction
  python locate.py ... --no-species-check   # skip the CLIP species cross-check (on by default)

Outputs (in --out): annotated side-by-side images (or an .mp4 for video) and
detections.jsonl with one record per detection.
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np

import geo
import render

COCO_ANIMALS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]
HERE = os.path.dirname(os.path.abspath(__file__))


class Detector:
    def __init__(self, model=None, classes=None, world=None, conf=0.3):
        from ultralytics import YOLO
        self.conf = conf
        if world:
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(model or os.path.join(HERE, "weights", "yolov8s-worldv2.pt"))
            self.model.set_classes(list(world))
            self.keep = None
        else:
            self.model = YOLO(model or os.path.join(HERE, "weights", "yolov8m.pt"))
            self.keep = set(classes or COCO_ANIMALS)

    def __call__(self, img):
        r = self.model(img, verbose=False, conf=self.conf)[0]
        out = []
        for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            name = r.names[int(c)]
            if self.keep is None or name in self.keep:
                out.append({"bbox": b, "cls": name, "conf": float(s)})
        return out


def measure(cam, dets, img_h, frame=None, kp=None):
    out = []
    for d in dets:
        m = cam.measure_bbox(d["bbox"])
        m.update(cls=d["cls"], conf=d["conf"], foot_source="bbox")
        if "species_check" in d:
            m["species_check"] = d["species_check"]
        # boxes cut by the bottom image edge have no visible foot point
        m["foot_visible"] = d["bbox"][3] < img_h - 3
        if kp is not None and frame is not None:
            r = kp(frame, d["bbox"])
            if r["feet"]["front"] or r["feet"]["hind"]:
                m = cam.measure_feet(m, r["feet"]["front"], r["feet"]["hind"])
                m["foot_visible"] = True
        out.append(m)
    return geo.flag_occlusions(out)


def summarize(d):
    s = f"{d['cls']:>8} {d['conf']:.2f}  map px ({d['map_px'][0]:7.1f},{d['map_px'][1]:7.1f})"
    if d.get("distance_m") is not None:
        s += f"  dist {d['distance_m']:6.2f} m  bearing {d['bearing_from_camera_deg']:5.1f}"
        s += f"  h {d['height_m']:.2f} m  w {d['width_m']:.2f} m"
    if d.get("heading_deg") is not None:
        s += f"  heading {d['heading_deg']:.0f} ({geo.compass(d['heading_deg'])}) {d['speed_mps']:.2f} m/s"
    if d.get("facing_deg") is not None:
        s += f"  facing {d['facing_deg']:.0f} ({geo.compass(d['facing_deg'])}) [paw keypoints]"
    sc = d.get("species_check")
    if sc and sc["status"] == "corrected":
        s += f"  [species: detector said {sc['detector']}, CLIP {sc['p']:.2f}]"
    elif sc and sc["status"] == "uncertain":
        s += f"  [species uncertain: CLIP says {sc['clip']} {sc['p']:.2f}]"
    if not d["foot_visible"]:
        s += "  [foot out of frame: position unreliable]"
    elif d.get("occluded"):
        s += "  [feet hidden behind a nearer animal: position unreliable]"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--source", required=True, help="image, directory of images, or video")
    ap.add_argument("--out", default="output/run")
    ap.add_argument("--model", help="YOLO weights (default yolov8m COCO / yolov8s-worldv2)")
    ap.add_argument("--classes", nargs="+", help="COCO class names to keep (default: animals)")
    ap.add_argument("--world", nargs="+", help="open-vocabulary prompts, e.g. moose deer 'wild boar'")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--max-dist", type=float, default=None, help="FOV wedge length on the map (m)")
    ap.add_argument("--ring", type=float, default=None, help="distance ring spacing (m)")
    ap.add_argument("--fps", type=float, default=None, help="override video fps / image-sequence rate")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth video frame")
    ap.add_argument("--keypoints", action="store_true",
                    help="animal paw keypoints (ViTPose++ AP-10K): foot position from the paws + facing direction")
    ap.add_argument("--no-species-check", dest="species_check", action="store_false",
                    help="skip the CLIP species cross-check of each detection (see species_check.py)")
    args = ap.parse_args()

    cam = geo.CameraModel.from_json(args.calib)
    mapimg = cv2.imread(args.map)
    det = Detector(args.model, args.classes, args.world, args.conf)
    checker = None
    if args.species_check:
        import species_check
        if species_check.available():
            checker = species_check.SpeciesChecker()
        else:
            print("species check skipped: CLIP package or weights/clip/ViT-B-32.pt missing")
    kp = None
    if args.keypoints:
        from keypoints import AnimalKeypoints
        kp = AnimalKeypoints()
    tracker = geo.GroundTracker(gate_m=max(1.0, 0.05 * (args.max_dist or 50)))
    os.makedirs(args.out, exist_ok=True)
    jl = open(os.path.join(args.out, "detections.jsonl"), "w")

    # sensible map annotation defaults from the visible ground extent
    if args.max_dist is None:
        args.max_dist = 50.0
        if cam.has_pose:
            ext = np.linalg.norm(np.array([mapimg.shape[1], mapimg.shape[0]])) * cam.m_per_px
            args.max_dist = float(ext)
    if args.ring is None:
        mag = 10 ** math.floor(math.log10(args.max_dist / 4))
        args.ring = mag * min((1, 2, 5), key=lambda k: abs(args.max_dist / 4 - k * mag))

    print("camera:", json.dumps(geo.jsonable(cam.summary())))

    def process(frame, t, name):
        if frame.shape[1] != cam.img_w or frame.shape[0] != cam.img_h:
            frame = cv2.resize(frame, (cam.img_w, cam.img_h))
        raw = det(frame)
        if checker is not None:
            raw = [checker.check(frame, d, extra=args.world) for d in raw]
        dets = measure(cam, raw, frame.shape[0], frame, kp)
        dets = tracker.update(t, [d for d in dets if d["foot_visible"]]) + [d for d in dets if not d["foot_visible"]]
        for d in dets:
            jl.write(json.dumps(geo.jsonable(dict(d, frame=name, t=t))) + "\n")
            print(f"[{name}] {summarize(d)}")
        cv = render.draw_camera(frame, cam, dets)
        mv = render.draw_map(mapimg, cam, dets, args.max_dist, args.ring, tracks=tracker.tracks)
        return render.side_by_side(cv, mv)

    src = args.source
    is_video = os.path.isfile(src) and os.path.splitext(src)[1].lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm")
    if is_video:
        capt = cv2.VideoCapture(src)
        fps = args.fps or capt.get(cv2.CAP_PROP_FPS) or 25
        writer, i = None, 0
        while True:
            ok, frame = capt.read()
            if not ok:
                break
            if i % args.stride == 0:
                vis = process(frame, i / fps, f"f{i:06d}")
                if writer is None:
                    writer = cv2.VideoWriter(os.path.join(args.out, "annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps / args.stride,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            i += 1
        if writer:
            writer.release()
    else:
        files = sorted(glob.glob(os.path.join(src, "*"))) if os.path.isdir(src) else [src]
        files = [f for f in files if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp")]
        rate = args.fps or 1.0
        for i, f in enumerate(files):
            vis = process(cv2.imread(f), i / rate, os.path.basename(f))
            cv2.imwrite(os.path.join(args.out, os.path.splitext(os.path.basename(f))[0] + "_located.jpg"), vis)
    jl.close()
    print("results ->", args.out)


if __name__ == "__main__":
    main()
