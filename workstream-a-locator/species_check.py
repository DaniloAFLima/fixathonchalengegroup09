"""Species cross-check: a second, independent opinion on the detector's label.

The detectors often get the animal right but the species wrong. COCO only knows
10 animal classes, so a wild boar comes out as "bear" and a fox as "dog", and
YOLO-World makes similar mistakes. The deterrent sound depends on the species,
so each detected box is cropped and classified with CLIP against a species list.

Per detection:
  cls            final species (the CLIP label when CLIP corrects the detector)
  species_check  {"detector": raw detector label, "clip": CLIP's top label,
                  "p": CLIP probability, "status": ...}

  status  confirmed  CLIP agrees with the detector
          corrected  CLIP is confident (p >= threshold) and disagrees -> cls replaced
          uncertain  CLIP is not confident -> detector label kept, flag for review
          classified the detector gave no species (hand-drawn box) -> CLIP label used

Weights: weights/clip/ViT-B-32.pt (the same file YOLO-World uses).
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLIP_DIR = os.path.join(HERE, "weights", "clip")

# Nordic road wildlife first (the product's use case), then the other test animals.
SPECIES = ["moose", "roe deer", "red deer", "fallow deer", "reindeer", "wild boar", "red fox", "wolf", "brown bear",
           "lynx", "badger", "hare", "elephant", "zebra", "giraffe", "mountain goat", "sheep", "cow", "horse",
           "dog", "cat", "goose", "bird"]

# labels that count as the same animal (detector names, YOLO-World prompts, CLIP names)
_GROUP = {
    "deer": "deer", "roe deer": "deer", "red deer": "deer", "fallow deer": "deer", "elk": "moose",
    "bear": "bear", "brown bear": "bear",
    "fox": "fox", "red fox": "fox",
    "boar": "boar", "wild boar": "boar", "pig": "boar",
    "goat": "goat", "mountain goat": "goat",
    "bird": "bird", "goose": "bird", "geese": "bird", "birds": "bird",
}
GENERIC = {"animal", "animal (manual)", ""}
THRESHOLD = 0.8          # CLIP probability needed to overrule the detector


def same_animal(a, b):
    a, b = a.strip().lower(), b.strip().lower()
    return _GROUP.get(a, a) == _GROUP.get(b, b)


def decide(detector_label, clip_label, p, threshold=THRESHOLD):
    """-> (final label, status). Pure logic, no model."""
    if detector_label.strip().lower() in GENERIC:
        return clip_label, "classified"
    if same_animal(detector_label, clip_label):
        # keep the more specific name ("deer" + CLIP "roe deer" -> "roe deer")
        return (clip_label if p >= threshold else detector_label), "confirmed"
    if p >= threshold:
        return clip_label, "corrected"
    return detector_label, "uncertain"


def available():
    try:
        import clip  # noqa: F401
        return os.path.isfile(os.path.join(CLIP_DIR, "ViT-B-32.pt"))
    except Exception:
        return False


class SpeciesChecker:
    def __init__(self, species=None, device="cpu"):
        import clip
        import torch
        self._torch, self._clip = torch, clip
        self.model, self.pre = clip.load("ViT-B/32", device=device, download_root=CLIP_DIR)
        self.device = device
        self._text = {}
        self.species = list(species or SPECIES)

    def _labels(self, extra):
        labels = list(self.species)
        for e in extra or []:
            e = e.strip().lower()
            if e and not any(same_animal(e, s) for s in labels):
                labels.append(e)
        return labels

    def _text_emb(self, labels):
        key = tuple(labels)
        if key not in self._text:
            with self._torch.no_grad():
                t = self.model.encode_text(self._clip.tokenize([f"a photo of a {s}" for s in labels]).to(self.device))
            self._text[key] = t / t.norm(dim=-1, keepdim=True)
        return self._text[key]

    def classify(self, frame, bbox, extra=None):
        """frame: BGR image, bbox: x1,y1,x2,y2 -> (label, probability)"""
        from PIL import Image
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(float, bbox)
        px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)                     # a little context around the box
        x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None, 0.0
        crop = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        labels = self._labels(extra)
        with self._torch.no_grad():
            im = self.model.encode_image(self.pre(crop).unsqueeze(0).to(self.device))
            im = im / im.norm(dim=-1, keepdim=True)
            p = (100.0 * im @ self._text_emb(labels).T).softmax(-1)[0].cpu().numpy()
        k = int(np.argmax(p))
        return labels[k], float(p[k])

    def check(self, frame, det, extra=None, threshold=THRESHOLD):
        """det: dict with 'bbox' and 'cls'. Sets det['cls'] and det['species_check']; returns det."""
        raw = det["cls"]
        label, p = self.classify(frame, det["bbox"], extra)
        if label is None:
            det["species_check"] = {"detector": raw, "clip": None, "p": 0.0, "status": "uncertain"}
            return det
        final, status = decide(raw, label, p, threshold)
        det["cls"] = final
        det["species_check"] = {"detector": raw, "clip": label, "p": p, "status": status}
        return det
