"""Animal keypoints (paws/hooves) for foot-point and facing-direction estimation.

Model: ViTPose-B trained on AP-10K (17 quadruped keypoints, 54 mammal species),
ONNX export from the easy_ViTPose project, run with onnxruntime on CPU.
Weights (360 MB):
    mkdir -p weights/vitpose-ap10k && curl -L -o weights/vitpose-ap10k/vitpose-b-ap10k.onnx \\
      https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/onnx/ap10k/vitpose-b-ap10k.onnx

(The Hugging Face `transformers` ViTPose++ port is NOT usable for this: it ships
only the human COCO head, so its AP-10K expert has no matching animal head.)

AP-10K keypoints:
  0 L_eye 1 R_eye 2 nose 3 neck 4 tail_root 5 L_shoulder 6 L_elbow 7 L_front_paw
  8 R_shoulder 9 R_elbow 10 R_front_paw 11 L_hip 12 L_knee 13 L_back_paw
  14 R_hip 15 R_knee 16 R_back_paw

Usage:
    kp = AnimalKeypoints()
    r = kp(img_bgr, [x1, y1, x2, y2])
    r["feet"] -> {"front": [(x, y), ...], "hind": [(x, y), ...]}   (confident paws only)
"""
import os

import cv2
import numpy as np

AP10K = ["L_eye", "R_eye", "nose", "neck", "tail_root", "L_shoulder", "L_elbow", "L_front_paw",
         "R_shoulder", "R_elbow", "R_front_paw", "L_hip", "L_knee", "L_back_paw", "R_hip", "R_knee", "R_back_paw"]
FRONT_PAWS, BACK_PAWS = (7, 10), (13, 16)
FLIP = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]      # left<->right swap
BONES = [(0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (5, 6), (6, 7), (3, 8), (8, 9), (9, 10),
         (4, 11), (11, 12), (12, 13), (4, 14), (14, 15), (15, 16)]
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "weights", "vitpose-ap10k", "vitpose-b-ap10k.onnx")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class AnimalKeypoints:
    def __init__(self, weights=DEFAULT_WEIGHTS, min_score=0.3, padding=1.25, flip_test=True):
        import onnxruntime as ort
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"{weights} missing - see the download command at the top of keypoints.py")
        self.sess = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        _, _, self.H, self.W = self.sess.get_inputs()[0].shape          # 256 x 192
        self.min_score, self.padding, self.flip_test = min_score, padding, flip_test

    def _affine(self, bbox):
        x1, y1, x2, y2 = map(float, bbox)
        c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        w, h = x2 - x1, y2 - y1
        ar = self.W / self.H                                     # keep the model's 3:4 aspect
        if w > ar * h:
            h = w / ar
        else:
            w = h * ar
        w, h = w * self.padding, h * self.padding
        src = np.float32([c, c + [0, -h / 2], c + [-w / 2, -h / 2]])
        dst = np.float32([[self.W / 2, self.H / 2], [self.W / 2, 0], [0, 0]])
        return cv2.getAffineTransform(src, dst)

    def _run(self, crop_rgb):
        x = ((crop_rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        return self.sess.run(None, {self.inp: x})[0][0]                 # 17 x 64 x 48 heatmaps

    def __call__(self, img_bgr, bbox):
        A = self._affine(bbox)
        crop = cv2.warpAffine(img_bgr, A, (self.W, self.H), flags=cv2.INTER_LINEAR)[..., ::-1]
        hm = self._run(np.ascontiguousarray(crop))
        if self.flip_test:
            hf = self._run(np.ascontiguousarray(crop[:, ::-1]))[:, :, ::-1][FLIP]
            hf = np.roll(hf, 1, axis=2)              # standard ViTPose flip-test shift by one heatmap px
            hm = (hm + hf) / 2
        K, hh, hw = hm.shape
        pts, sc = np.zeros((K, 2)), np.zeros(K)
        for k in range(K):
            i = int(np.argmax(hm[k]))
            y, x = divmod(i, hw)
            sc[k] = hm[k, y, x]
            px, py = float(x), float(y)
            if 0 < x < hw - 1:                       # quarter-pixel refinement towards the higher neighbour
                px += 0.25 * np.sign(hm[k, y, x + 1] - hm[k, y, x - 1])
            if 0 < y < hh - 1:
                py += 0.25 * np.sign(hm[k, y + 1, x] - hm[k, y - 1, x])
            pts[k] = [px * self.W / hw, py * self.H / hh]
        Ai = cv2.invertAffineTransform(A)
        kps = (np.c_[pts, np.ones(K)] @ Ai.T)
        ok = sc >= self.min_score
        # plausibility: a paw must touch the ground, i.e. lie in the lower part of the box (and not far outside it)
        bx1, by1, bx2, by2 = map(float, bbox)
        bw, bh = bx2 - bx1, by2 - by1

        def paw_ok(i):
            x, y = kps[i]
            return ok[i] and by1 + 0.55 * bh <= y <= by2 + 0.12 * bh and bx1 - 0.1 * bw <= x <= bx2 + 0.1 * bw
        feet = {"front": [tuple(kps[i]) for i in FRONT_PAWS if paw_ok(i)],
                "hind": [tuple(kps[i]) for i in BACK_PAWS if paw_ok(i)]}
        head = [i for i in (0, 1, 2) if ok[i]]
        return {"keypoints": kps, "scores": sc, "names": AP10K, "feet": feet,
                "head_xy": tuple(kps[head].mean(0)) if head else None,
                "tail_xy": tuple(kps[4]) if ok[4] else None}


def draw(img, res, min_score=0.3):
    out = img.copy()
    k, s = res["keypoints"], res["scores"]
    for a, b in BONES:
        if s[a] >= min_score and s[b] >= min_score:
            cv2.line(out, tuple(map(int, k[a])), tuple(map(int, k[b])), (255, 200, 0), 2, cv2.LINE_AA)
    for i, (p, c) in enumerate(zip(k, s)):
        if c >= min_score:
            paw = i in FRONT_PAWS + BACK_PAWS
            cv2.circle(out, tuple(map(int, p)), 6 if paw else 3, (0, 255, 255) if paw else (255, 255, 255), -1,
                       cv2.LINE_AA)
    return out
