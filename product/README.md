# Product (Lars) - integration guide to the final prototype

Scope: Lovable app, field test, deck, video. This doc walks through exactly what Workstream A
(Grace, Locator) and Workstream C (Danilo, Voice) hand you, in what shape, and how to combine
them into the demo app described in the plan - without waiting on either teammate to be 100%
done first.

## Status as of 2026-12-05 (update; the Workstream C part below is from the 2026-12-04 freeze)

- **Workstream A (Grace, Locator):** pushed (`workstream-a-locator/`): homography
  self-calibration, YOLO/YOLO-World detection, CLIP species cross-check, ground tracking
  (heading/speed in m and m/s) and a local web app. Geometry tests pass. **Its native output
  (`detections.jsonl` / the web app's export) is NOT the `detections.json` contract** - it has map
  pixels and ground metres, but no `lat/lon`, `err_m`, `decision` or `sound`. Use the bridge
  script below to convert it. Her demos are AI-generated moose/elephant images and a synthetic
  clip, so there is no real roe-deer/boar footage validated yet.
- **Bridge (new):** `integration/build_detections_json.py` converts Grace's output into the
  contract. See "Locator -> contract bridge" below.
- **Workstream C (Danilo, Voice):** a LoRA adapter is trained and committed
  (`workstream-c-voice/models/lora_adapter/adapter/`), but live sample generation from it hit a
  Colab GPU/library bug that wasn't resolved before the freeze (see
  `workstream-c-voice/notebooks/finetune_colab.ipynb` for the full trail). What you have to work
  with **right now** is real, usable audio: a DSP baseline (pitch-shifted/re-sequenced real
  calls) for all 5 species, cataloged in `workstream-c-voice/sounds.json`. If Danilo gets real
  fine-tuned samples generated later, they'll replace these same entries - the schema doesn't
  change, only `sounds.json`'s `source` field and `file` path will.

## The shared contract: `detections.json`

One file per demo clip, example at the repo root (`detections.json`) and mirrored at
`workstream-c-voice/scripts/schema_example.json`. This is the **only** thing your app reads -
per the plan, "Python does the heavy lifting offline and writes JSON plus media; the app only
reads files. No live model calls during the demo."

```json
{
  "clip": "trailcam_roe_01.mp4",
  "camera": {"lat": 57.70, "lon": 11.94, "yaw_deg": 140, "mode": "fixed"},
  "road": [[57.7001, 11.9402], [57.7010, 11.9431]],
  "audio_detection": {
    "species": "roe_deer", "conf": 0.78, "mode": "fixed", "sustained": true
  },
  "driver_alert": {
    "level": "initial",
    "message": "Slow down - animal crossing risk",
    "gated_by": ["audio_confidence_sustained", "visual_quick_check"],
    "visual_quick_check": true
  },
  "frames": [
    {
      "t": 3.2, "species": "roe_deer", "conf": 0.91, "box": [412, 300, 520, 410],
      "lat": 57.7004, "lon": 11.9411, "dist_m": 38.5, "err_m": 4.0,
      "heading_deg": 75, "speed_mps": 1.4, "to_road_m": 12.0,
      "decision": "deter",
      "sound": { "tags": "<roe_deer> <alarm_bark> <n=3> <pitch=low>", "file": "roe_alarm_017.wav" }
    }
  ]
}
```

Field-by-field, who owns what:

| Field | Comes from | What your app does with it |
|---|---|---|
| `clip` | Grace (A) | Video file to show on the left |
| `camera`, `road` | Grace (A) | Fixed camera position + road polyline, drawn on the map |
| `frames[].box`, `.conf` | Grace (A) | Bounding box overlay on the video at timestamp `t` |
| `frames[].lat/lon/dist_m/err_m/heading_deg/speed_mps/to_road_m` | Grace (A) | Animal dot, heading arrow, uncertainty circle on the map |
| `frames[].decision` | Grace (A) | `"deter"` or `"log_only"` - drives the decision panel text |
| `audio_detection` | Danilo (C) | Internal only - **don't surface this to the driver directly** |
| `driver_alert` | Danilo (C) + Grace (A) | The dashboard message. **Only show it when `gated_by` conditions are satisfied** - see gating below |
| `frames[].sound.tags` / `.file` | Danilo (C) | Audio player + spectrogram in the decision panel, and the "Voice lab" tab |

### Why `driver_alert` is gated, and what to actually build

Audio detection alone is noisy (false positives from wind, birds, branches). The design is a
two-tier gate so a single bad audio reading never reaches the driver:

1. Low/medium-confidence single-window audio only widens camera attention (`audio_detection`
   updates) - **nothing shown to the user**.
2. High-confidence **and** sustained audio (`audio_detection.sustained: true`) triggers a cheap
   visual quick-check. Only when **both** `audio_detection.sustained` is true **and**
   `driver_alert.visual_quick_check` is true should the UI actually render `driver_alert.message`.

In the app, this is just a conditional render: `if (audio_detection.sustained && driver_alert.visual_quick_check) { showDriverAlert(driver_alert.message) }`. Everything else (the species-specific deterrent sound tied to `frames[].decision === "deter"`) always requires the full position confirmation anyway, independent of this gate.

See `workstream-c-voice/README.md` (section "Confidence tests") and
`workstream-c-voice/scripts/test_gating_policy.py` if you want the reasoning/numbers behind why
it's built this way.

## `sounds.json`: what to put in the "Voice lab" tab

`workstream-c-voice/sounds.json` is the catalog for the second tab the plan describes ("pick
species and tags, play generated vs real, show the evaluation numbers"). Each entry:

```json
{
  "species": "roe_deer",
  "tags": "<roe_deer> <alarm call> <n=3> <pitch=low>",
  "file": "sounds/roe_deer_n3_low_dsp.wav",
  "source": "dsp_baseline",
  "notes": "..."
}
```

- `file` is relative to `workstream-c-voice/` - the actual audio lives at
  `workstream-c-voice/sounds/*.wav` (5 files, one per MVP+predator species).
- `source` is currently `"dsp_baseline"` for all 5 (edited real recordings, not generated by the
  model). If/when Danilo lands real fine-tuned generations, he'll update the `source` and `file`
  fields in place - your UI code doesn't need to change, just re-read the JSON.
- There's no "real recording" or evaluation-score field populated yet (species correctness, FAD,
  etc. per the plan's eval section) - if you want a "generated vs real" comparison in the UI now,
  pair each `sounds.json` entry against the matching real clip in
  `workstream-c-voice/data/processed/{species}/*.wav` if you have local access to that folder
  (it's gitignored, ask Danilo for a copy of 1-2 real clips per species if you need them for the
  demo specifically).

## Locator -> contract bridge

```bash
python workstream-a-locator/locate.py --calib calib.json --map sat.png --source clip.mp4 \
    --world moose deer "wild boar" --out output/run          # Grace's tool -> detections.jsonl
python integration/build_detections_json.py --locator-jsonl output/run/detections.jsonl \
    --clip clip.mp4 --camera-lat 57.70 --camera-lon 11.94 --camera-yaw 140 \
    --road 57.7001 11.9402 57.7010 11.9431 --out detections.json
```

What the bridge decides (all defaults are tunable CLI flags, agree on them as a team):

- `lat/lon`: camera's real position + the animal's offset (map assumed north-up).
- `err_m`: **estimated** from Grace's synthetic accuracy test (0.1 m at 10 m ... 4.8 m at 80 m),
  not measured on real footage. Say so on the "Proof A" slide.
- `decision = "deter"` only if: moving toward the road (within 60 deg), within 25 m of it, the
  species is certain (CLIP didn't flag it uncertain) and `sounds.json` has a sound for it.
  Everything else is `"log_only"` and has no `sound`.
- `sound.tags` / `sound.file` are copied verbatim from `sounds.json`. Those tags use the real
  training format (e.g. `<alarm call>`), not the `<alarm_bark>` in the illustrative example above.
- Detections with the foot out of frame or occluded are dropped (no trustworthy position).
- `audio_detection` / `driver_alert` are only included if you pass `--audio-json`. If they are
  missing, **render no driver alert** (same rule as the gate above).
- Self-test: `python integration/test_build_detections_json.py`.

## Building with mock data

Until a real clip has been run through the pipeline, use the `detections.json` at the repo root
as-is for map/video/decision-panel wiring - it has the exact shape the bridge produces. When a
real one exists, swap it in; your app logic doesn't change, only the data source does.

## Path to the final prototype (checklist)

1. [ ] App reads one `detections.json` and renders: video+boxes (left), map+dot+heading+arrow+uncertainty circle (right), decision panel with audio player + spectrogram (bottom) - against the mock/example data now.
2. [ ] Driver alert only renders under the gating condition above, not on raw `audio_detection`.
3. [ ] "Voice lab" tab reads `sounds.json`, lets you pick a species, plays the matching `sounds/*.wav`.
4. [ ] Run a clip through `locate.py` + the bridge and swap in the resulting `detections.json` (same schema, no app changes expected).
5. [ ] Swap in Danilo's real fine-tuned samples in `sounds.json`/`sounds/` when/if they land (same schema).
6. [ ] Field-test numbers (error in metres vs distance, from Grace) go on the "Proof A" deck slide - not blocking the app itself.
7. [ ] Record screen captures of the working app for the demo video once 1-4 are done.
