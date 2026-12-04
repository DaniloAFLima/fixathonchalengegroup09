"""Synthetic test clip with known ground truth for the video pipeline.

The elephant is cut out of Elephant-Camera.jpeg (GrabCut), the background is
inpainted, and the sprite is pasted back along known ground trajectories using the
saved elephant calibration: position = projection of the ground point, size scaled
by 1/distance. Two animals:
  A  the original elephant walking to the waterhole: heading 71 deg, 1.0 m/s
  B  a second (mirrored) elephant further back walking west: heading 265 deg, 1.2 m/s

    .venv/bin/python experiments/make_test_video.py  ->  output/video_test/elephants.mp4 + truth.json

Caveat: a pasted sprite does not change its viewing angle or gait; it only tests the
geometry + tracking chain (detector -> foot point -> map -> track -> heading/speed).
"""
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
SRC = os.path.join(EXAMPLES, "Elephant-Camera.jpeg")
CALIB = os.path.join(EXAMPLES, "elephant_calib.json")
OUT = os.path.join(ROOT, "output", "video_test")
BBOX = (163, 436, 410, 584)            # YOLO box of the elephant in the photo
FPS, SECONDS = 12, 6


def cutout(img):
    x1, y1, x2, y2 = BBOX
    mask = np.zeros(img.shape[:2], np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, (x1, y1, x2 - x1, y2 - y1), bg, fg, 6, cv2.GC_INIT_WITH_RECT)
    m = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    m = ((lbl == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) * 255).astype(np.uint8)
    # fill the whole (padded) box with ground texture reflected from just left of it, rows kept
    # (inpainting a hole this big leaves a blurry ghost); then feather the seam
    background = img.copy()
    px1, py1, px2, py2 = x1 - 6, y1 - 4, x2 + 8, y2 + 6
    wfill = px2 - px1
    for y in range(py1, py2):
        src = img[y, :px1][::-1]                                 # mirror of the strip left of the box
        reps = int(np.ceil(wfill / len(src))) + 1
        strip = np.concatenate([src if k % 2 == 0 else src[::-1] for k in range(reps)])[:wfill]
        background[y, px1:px2] = strip
    feather = np.zeros(img.shape[:2], np.float32)
    feather[py1:py2, px1:px2] = 1
    feather = cv2.GaussianBlur(feather, (21, 21), 0)[..., None]
    background = (feather * background + (1 - feather) * img).astype(np.uint8)
    sprite = img[y1:y2 + 1, x1:x2 + 1].copy()
    alpha = cv2.GaussianBlur(m[y1:y2 + 1, x1:x2 + 1], (5, 5), 0).astype(np.float32) / 255
    anchor = np.array([(x2 - x1) / 2, y2 - y1], float)          # bbox bottom-centre in sprite coords
    return background, sprite, alpha, anchor


def paste(frame, sprite, alpha, anchor, foot_xy, scale, flip=False):
    if flip:
        sprite, alpha = sprite[:, ::-1], alpha[:, ::-1]
        anchor = np.array([sprite.shape[1] - anchor[0], anchor[1]])
    sp = cv2.resize(sprite, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    al = cv2.resize(alpha, (sp.shape[1], sp.shape[0]))
    ox, oy = (np.asarray(foot_xy) - anchor * scale).round().astype(int)
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + sp.shape[1], W), min(oy + sp.shape[0], H)
    if x1 <= x0 or y1 <= y0:
        return None
    a = al[y0 - oy:y1 - oy, x0 - ox:x1 - ox, None]
    frame[y0:y1, x0:x1] = (a * sp[y0 - oy:y1 - oy, x0 - ox:x1 - ox] + (1 - a) * frame[y0:y1, x0:x1]).astype(np.uint8)
    return [x0, y0, x1, y1]


def main():
    os.makedirs(OUT, exist_ok=True)
    img = cv2.imread(SRC)
    cam = geo.CameraModel.from_json(CALIB)
    bgd, sprite, alpha, anchor = cutout(img)
    C = cam.camera_center()
    start_a = cam.img_to_ground([[(BBOX[0] + BBOX[2]) / 2, BBOX[3]]])[0]
    d0 = float(np.linalg.norm(np.r_[start_a, 0] - C))           # 3-D distance of the original sprite

    def walker(start, heading, speed, flip):
        v = speed * np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading))])
        return {"start": np.asarray(start, float), "v": v, "heading": heading, "speed": speed, "flip": flip}

    # B: 14 m further from the camera along the view ray to A, then 6 m east, walking west
    ray = (start_a - C[:2]) / np.linalg.norm(start_a - C[:2])
    start_b = start_a + 14 * ray + np.array([6.0, 0.0])
    animals = {"A": walker(start_a, 71, 1.0, False), "B": walker(start_b, 265, 1.2, True)}

    w, h = img.shape[1], img.shape[0]
    path = os.path.join(OUT, "elephants.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    truth = {"fps": FPS, "animals": {k: {"heading_deg": a["heading"], "speed_mps": a["speed"]} for k, a in animals.items()},
             "frames": []}
    for i in range(FPS * SECONDS):
        t = i / FPS
        frame = bgd.copy()
        rows = []
        order = sorted(animals.items(), key=lambda kv: -np.linalg.norm(kv[1]["start"] + kv[1]["v"] * t - C[:2]))
        for name, a in order:                                     # far first, near last (occlusion)
            g = a["start"] + a["v"] * t
            foot = cam.project([[g[0], g[1], 0.0]])[0]
            scale = d0 / float(np.linalg.norm(np.r_[g, 0] - C))
            box = paste(frame, sprite, alpha, anchor, foot, scale, a["flip"])
            rows.append({"name": name, "ground_xy": g.tolist(), "map_px": geo.ground_to_map_px([g], cam.m_per_px)[0].tolist(),
                         "bbox": box})
        vw.write(frame)
        truth["frames"].append({"i": i, "t": t, "animals": rows})
    vw.release()
    with open(os.path.join(OUT, "truth.json"), "w") as f:
        json.dump(geo.jsonable(truth), f)
    print("wrote", path, f"({FPS * SECONDS} frames @ {FPS} fps, {w}x{h})")


if __name__ == "__main__":
    main()
