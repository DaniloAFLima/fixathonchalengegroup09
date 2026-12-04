"""Species cross-check (species_check.py).
Run:  .venv/bin/python tests/test_species_check.py
The decision logic needs no model; the CLIP checks run on the bundled examples
and are skipped if the CLIP package or weights are missing."""
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import species_check as sp  # noqa: E402


def test_decide():
    assert sp.decide("bear", "wild boar", 0.99) == ("wild boar", "corrected")      # COCO's boar mistake
    assert sp.decide("dog", "red fox", 0.95) == ("red fox", "corrected")
    assert sp.decide("bird", "mountain goat", 0.74) == ("bird", "uncertain")       # tiny crop, not sure enough
    assert sp.decide("elephant", "elephant", 0.99) == ("elephant", "confirmed")
    assert sp.decide("deer", "roe deer", 0.9) == ("roe deer", "confirmed")         # same animal, more specific
    assert sp.decide("deer", "roe deer", 0.3) == ("deer", "confirmed")
    assert sp.decide("bear", "brown bear", 0.99) == ("brown bear", "confirmed")
    assert sp.decide("animal (manual)", "moose", 0.4) == ("moose", "classified")   # hand-drawn box
    assert sp.decide("elk", "moose", 0.9) == ("moose", "confirmed")


def test_clip_on_examples():
    if not sp.available():
        print("  (skipped: CLIP package or weights missing)")
        return
    chk = sp.SpeciesChecker()
    ex = os.path.join(ROOT, "examples")
    moose = chk.check(cv2.imread(os.path.join(ex, "Moose-Camera.jpeg")), {"bbox": [128, 353, 412, 631], "cls": "cow"})
    assert moose["cls"] == "moose" and moose["species_check"]["status"] == "corrected", moose
    ele = chk.check(cv2.imread(os.path.join(ex, "Elephant-Camera.jpeg")), {"bbox": [163, 436, 410, 584], "cls": "elephant"})
    assert ele["cls"] == "elephant" and ele["species_check"]["status"] == "confirmed", ele
    # a custom YOLO-World prompt joins the CLIP vocabulary
    assert "aurochs" in chk._labels(["aurochs", "roe deer"]) and chk._labels(["roe deer"]).count("roe deer") == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
