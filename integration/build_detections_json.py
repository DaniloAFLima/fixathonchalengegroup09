#!/usr/bin/env python3
"""Bridge: Workstream A (Locator) output -> shared `detections.json` contract.

Reads the `detections.jsonl` written by `workstream-a-locator/locate.py`
(one record per detection: map px, ground metres, distance, bearing, heading, ...)
and writes the per-clip `detections.json` that the product app reads.

What it adds on top of the locator output:
  * lat/lon      - from the camera's real-world position (--camera-lat/--camera-lon);
                   the map is assumed north-up (ground_xy: x = east, y = north).
  * err_m        - estimated position error, interpolated from the locator's own
                   synthetic accuracy test (tests/test_geo.py). An ESTIMATE, not measured.
  * to_road_m    - distance to the road polyline (--road LAT LON LAT LON ...).
  * decision     - "deter" only if the animal is moving toward the road, is close
                   enough, its species is certain, and we have a sound for it;
                   otherwise "log_only".
  * sound        - looked up in workstream-c-voice/sounds.json (tags + file verbatim).

`audio_detection` / `driver_alert` (Workstream C) are copied from --audio-json when
given, otherwise omitted. The UI must treat missing fields as "no driver alert".

Usage:
  python integration/build_detections_json.py \
      --locator-jsonl output/run/detections.jsonl --clip trailcam_roe_01.mp4 \
      --camera-lat 57.70 --camera-lon 11.94 --camera-yaw 140 \
      --road 57.7001 11.9402 57.7010 11.9431 --out detections.json
"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
M_PER_DEG_LAT = 111_320.0

# (distance_m, median error_m) from workstream-a-locator/tests/test_geo.py,
# 2 px click noise, synthetic scene. Linearly interpolated, extrapolated beyond the end.
ERR_TABLE = [(10, 0.10), (25, 0.16), (50, 1.59), (80, 4.79)]


def est_err_m(dist_m):
    if dist_m is None:
        return None
    if dist_m <= ERR_TABLE[0][0]:
        return ERR_TABLE[0][1]
    for (d0, e0), (d1, e1) in zip(ERR_TABLE, ERR_TABLE[1:]):
        if dist_m <= d1:
            return round(e0 + (e1 - e0) * (dist_m - d0) / (d1 - d0), 2)
    (d0, e0), (d1, e1) = ERR_TABLE[-2:]
    return round(e1 + (e1 - e0) / (d1 - d0) * (dist_m - d1), 2)


def norm_species(name):
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def species_of(rec):
    """(species, uncertain). CLIP's label replaces the detector's when the cross-check corrected it."""
    sc = rec.get("species_check") or {}
    if sc.get("status") == "corrected" and sc.get("clip"):
        return norm_species(sc["clip"]), False
    return norm_species(rec["cls"]), sc.get("status") == "uncertain"


def to_local(lat, lon, lat0, lon0):
    """lat/lon -> metres (east, north) of (lat0, lon0)."""
    return ((lon - lon0) * M_PER_DEG_LAT * math.cos(math.radians(lat0)), (lat - lat0) * M_PER_DEG_LAT)


def to_latlon(x, y, lat0, lon0):
    lat = lat0 + y / M_PER_DEG_LAT
    return lat, lon0 + x / (M_PER_DEG_LAT * math.cos(math.radians(lat0)))


def nearest_on_polyline(p, poly):
    """(distance, nearest point) from p to a polyline of (x, y) points, all metres."""
    best = (math.inf, None)
    for (ax, ay), (bx, by) in zip(poly, poly[1:]):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
        q = (ax + t * dx, ay + t * dy)
        d = math.hypot(p[0] - q[0], p[1] - q[1])
        if d < best[0]:
            best = (d, q)
    return best


def angle_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def load_sounds(path):
    with open(path, encoding="utf-8") as f:
        return {s["species"]: s for s in json.load(f)}


def build(records, args, sounds):
    road_local = None
    if args.road:
        pts = list(zip(args.road[0::2], args.road[1::2]))
        road_local = [to_local(la, lo, args.camera_lat, args.camera_lon) for la, lo in pts]

    frames = []
    for r in sorted(records, key=lambda r: r.get("t", 0)):
        # skip detections without a trustworthy ground position
        if r.get("distance_m") is None or not r.get("foot_visible", True) or r.get("occluded"):
            continue
        species, uncertain = species_of(r)
        # express the animal relative to the camera (derived from this record), then offset the real camera lat/lon
        b = math.radians(r["bearing_from_camera_deg"])
        gx, gy = r["ground_xy"]
        x = r["distance_m"] * math.sin(b)
        y = r["distance_m"] * math.cos(b)
        lat, lon = to_latlon(x, y, args.camera_lat, args.camera_lon)

        heading, speed = r.get("heading_deg"), r.get("speed_mps")
        to_road, toward_road = None, False
        if road_local:
            to_road, q = nearest_on_polyline((x, y), road_local)
            if heading is not None and speed and speed > 0.15 and to_road > 0:
                bearing_to_road = math.degrees(math.atan2(q[0] - x, q[1] - y)) % 360
                toward_road = angle_diff(heading, bearing_to_road) <= args.toward_deg
            to_road = round(to_road, 1)

        sound = sounds.get(species)
        deter = bool(sound) and toward_road and to_road <= args.deter_within_m and not uncertain
        f = {
            "t": round(r.get("t", 0.0), 2),
            "species": species,
            "conf": round(r["conf"], 3),
            "box": [round(v) for v in r["bbox"]],
            "lat": round(lat, 7), "lon": round(lon, 7),
            "dist_m": round(r["distance_m"], 1),
            "err_m": est_err_m(r["distance_m"]),
            "heading_deg": None if heading is None else round(heading),
            "speed_mps": None if speed is None else round(speed, 2),
            "to_road_m": to_road,
            "decision": "deter" if deter else "log_only",
        }
        if uncertain:
            f["species_uncertain"] = True
        if deter:
            f["sound"] = {"tags": sound["tags"], "file": sound["file"]}
        frames.append(f)

    out = {
        "clip": args.clip,
        "camera": {"lat": args.camera_lat, "lon": args.camera_lon, "yaw_deg": args.camera_yaw, "mode": "fixed"},
        "frames": frames,
    }
    if args.road:
        out["road"] = [[la, lo] for la, lo in zip(args.road[0::2], args.road[1::2])]
    if args.audio_json:
        with open(args.audio_json, encoding="utf-8") as f:
            a = json.load(f)
        for k in ("audio_detection", "driver_alert"):
            if k in a:
                out[k] = a[k]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locator-jsonl", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--camera-lat", type=float, required=True)
    ap.add_argument("--camera-lon", type=float, required=True)
    ap.add_argument("--camera-yaw", type=float, default=None, help="camera heading, degrees from north")
    ap.add_argument("--road", type=float, nargs="+", help="road polyline as LAT LON LAT LON ...")
    ap.add_argument("--sounds", default=os.path.join(REPO, "workstream-c-voice", "sounds.json"))
    ap.add_argument("--audio-json", help="JSON with audio_detection / driver_alert from Workstream C")
    ap.add_argument("--deter-within-m", type=float, default=25.0,
                    help="max distance to the road for a 'deter' decision (default 25 m; tune with the team)")
    ap.add_argument("--toward-deg", type=float, default=60.0,
                    help="max angle between heading and the road for 'moving toward road' (default 60)")
    ap.add_argument("--out", default="detections.json")
    args = ap.parse_args()
    if args.road and len(args.road) % 2:
        ap.error("--road needs LAT LON pairs")

    with open(args.locator_jsonl, encoding="utf-8") as f:
        records = [json.loads(l) for l in f if l.strip()]
    out = build(records, args, load_sounds(args.sounds))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    n_deter = sum(fr["decision"] == "deter" for fr in out["frames"])
    print(f"{len(out['frames'])} frames ({n_deter} deter) -> {args.out}")


if __name__ == "__main__":
    main()
