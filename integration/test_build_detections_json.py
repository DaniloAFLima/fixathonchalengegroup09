"""Self-test with synthetic locator records (no YOLO/torch needed).
Run: python integration/test_build_detections_json.py"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_detections_json as b  # noqa: E402

SOUNDS = {"roe_deer": {"species": "roe_deer", "tags": "<roe_deer> <alarm call> <n=3> <pitch=low>",
                       "file": "sounds/roe_deer_n3_low_dsp.wav"}}


def rec(t, gx, gy, heading, speed, cls="deer", sc=None, **kw):
    # camera sits at ground (0, 0); animal at (gx, gy)
    d = math.hypot(gx, gy)
    r = {"t": t, "cls": cls, "conf": 0.9, "bbox": [10, 20, 30, 40], "ground_xy": [gx, gy], "distance_m": d,
         "bearing_from_camera_deg": math.degrees(math.atan2(gx, gy)) % 360, "heading_deg": heading,
         "speed_mps": speed, "foot_visible": True}
    if sc:
        r["species_check"] = sc
    r.update(kw)
    return r


def args(**kw):
    a = argparse.Namespace(clip="x.mp4", camera_lat=57.70, camera_lon=11.94, camera_yaw=0, audio_json=None,
                           deter_within_m=25.0, toward_deg=60.0,
                           # road: east-west line 30 m north of the camera
                           road=[57.70 + 30 / b.M_PER_DEG_LAT, 11.9399, 57.70 + 30 / b.M_PER_DEG_LAT, 11.9401])
    a.__dict__.update(kw)
    return a


def test_species_correction_and_sound():
    sc = {"status": "corrected", "clip": "roe deer", "detector": "dog", "p": 0.9}
    out = b.build([rec(1, 0, 20, 0, 1.0, cls="dog", sc=sc)], args(), SOUNDS)
    f = out["frames"][0]
    assert f["species"] == "roe_deer" and f["decision"] == "deter"
    assert f["sound"]["file"].endswith("roe_deer_n3_low_dsp.wav")
    assert abs(f["to_road_m"] - 10.0) < 0.2, f["to_road_m"]


def test_moving_away_is_log_only():
    out = b.build([rec(1, 0, 20, 180, 1.0, cls="roe_deer")], args(), SOUNDS)
    assert out["frames"][0]["decision"] == "log_only" and "sound" not in out["frames"][0]


def test_no_sound_for_species_is_log_only():
    out = b.build([rec(1, 0, 20, 0, 1.0, cls="moose")], args(), {})
    assert out["frames"][0]["decision"] == "log_only"


def test_uncertain_species_never_deters():
    sc = {"status": "uncertain", "clip": "dog", "p": 0.5}
    out = b.build([rec(1, 0, 20, 0, 1.0, cls="roe_deer", sc=sc)], args(), SOUNDS)
    f = out["frames"][0]
    assert f["decision"] == "log_only" and f["species_uncertain"]


def test_untrusted_positions_dropped():
    recs = [rec(1, 0, 20, 0, 1, foot_visible=False), rec(2, 0, 20, 0, 1, occluded=True)]
    assert b.build(recs, args(), SOUNDS)["frames"] == []


def test_latlon_and_err():
    out = b.build([rec(1, 0, 50, None, None, cls="roe_deer")], args(road=None), SOUNDS)
    f = out["frames"][0]
    assert abs((f["lat"] - 57.70) * b.M_PER_DEG_LAT - 50) < 0.1 and abs(f["lon"] - 11.94) < 1e-6
    assert f["err_m"] == 1.59 and f["to_road_m"] is None and f["decision"] == "log_only"


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
            print("PASS", n)
