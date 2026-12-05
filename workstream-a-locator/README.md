# Workstream A — Locator: "Where exactly is that moose?" (ground camera ➜ satellite map)

Gothenburg Fixathon · Team 09 · Physical AI · Challenge 1, Alternative A.
Shared integration contract: [`../detections.json`](../detections.json). See the
*Integration* note at the end.

A fixed trail camera sees an animal. This tool tells you **where it is on the
aerial map**, **how far away** it is, **how big** it is, and (in video) **which
way it is heading**, using a few clicked landmarks as the only manual calibration.

```
camera frame ──YOLO──► bbox ──foot point──► homography ──► map position
                                   │                         │
            4+ landmark clicks ──► camera pose (self-calibrated focal, height, tilt, heading)
                                   │
                                   └──► distance · height · width · track ➜ heading & speed
```

## How it works

1. **The ground is a plane.** Locally, the camera image and the satellite image
   both show the same ground plane, so a *homography* maps one onto the other.
   It needs only **4 ground landmarks** clicked in both images (path crossings,
   rocks, stumps, fence-post feet...).
2. **Self-calibration.** We decompose that homography (Zhang's constraints) to
   recover the camera's **focal length, height, tilt, heading and position on
   the map**, with no camera specs needed. These come out as plain numbers you
   can sanity-check ("camera is 2.4 m up a tree, looking NE"), which is a free
   check on bad clicks.
3. **Fewer clicks when the camera is known.** If the focal length is known (same
   camera model calibrated once), **3 clicks** are enough (PnP). The 3-point
   ambiguity is resolved with the prior that a mounted camera is roughly level.
   With **zero clicks**, the known mounting parameters (map position, height,
   heading, tilt, FOV) give the model directly.
4. **Locate.** Detector (YOLOv8 COCO animals, or **YOLO-World** with text
   prompts like `moose`) ➜ bottom-centre of the box = where the animal touches the
   ground ➜ map. The box bottom is the *front* of the body, so we push the point
   back along the viewing ray by half the body's depth: the ground width of the
   box, capped at 0.4 × the measured height (`geo.BODY_DEPTH_RATIO`). A side-on
   animal's box is as wide as the body is long, but its depth is only the torso
   width. Round objects (cups, cans) use the full width (`body_depth_ratio=None`).
   **Species cross-check** (`species_check.py`, on by default): each box is
   cropped and classified by CLIP against a species list. The detectors often
   find the animal but name it wrongly (COCO has no boar, fox or moose, so they
   come out as "bear", "dog" and "cow"). If CLIP is at least 80% sure and
   disagrees, it replaces the label; if it is less sure, the detector's label is
   kept and flagged as uncertain. See the results table below.
5. **Measure.** Width from the ground-projected box bottom. **Height**: with the
   full camera pose we solve for how high above the foot point the box top is.
6. **Heading.** Tracks are linked in ground coordinates (metres), so heading and
   speed are real-world quantities (deg / m/s), not pixels.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
# YOLO weights (yolov8m.pt, yolov8s-worldv2.pt) download automatically into weights/ on first use.
# Optional paw-keypoint model (360 MB), see the top of keypoints.py:
mkdir -p weights/vitpose-ap10k && curl -L -o weights/vitpose-ap10k/vitpose-b-ap10k.onnx \
  https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/onnx/ap10k/vitpose-b-ap10k.onnx

# easiest start: the web app with bundled examples (examples/ = AI-generated moose + elephant pairs)
.venv/bin/python webapp/app.py            # http://127.0.0.1:7860
# video example: generate the synthetic two-elephant clip once
.venv/bin/python experiments/make_test_video.py

# 1) calibrate once per camera: click >= 4 ground landmarks camera<->map
.venv/bin/python calibrate.py --camera frame.jpg --map sat.png --scale 0.3 --out calib.json
#    map scale: --scale m/px, or --scale-line X1 Y1 X2 Y2 METRES from a scale bar
#    known focal: add --hfov 70 (then 3 clicks suffice)
#    zero clicks: --pose CAM_X CAM_Y HEIGHT HEADING TILT HFOV

# 2) locate animals in images, a folder, or a video
.venv/bin/python locate.py --calib calib.json --map sat.png --source clip.mp4 --world moose deer
#    add --keypoints for paw-based foot position + facing direction
#    (pip install onnxruntime; weights: see the top of keypoints.py)
```

Output: side-by-side annotated images or `annotated.mp4`, plus `detections.jsonl`
(map pixel, ground metres, distance, bearing, height, width, track id, heading, speed).

## Interactive web app

```bash
.venv/bin/python webapp/app.py          # open http://127.0.0.1:7860
```

Everything in one browser page, with no command line needed:

1. **Load** a camera frame + aerial/satellite map (upload), or pick an example:
   the tabletop rig, the moose pair or the elephant pair. You can also upload an
   existing `calib.json`.
2. **Calibrate.** Set the map scale, either as m/px or by drawing a 📏 scale
   line over something of known length. Then click 📍 landmark pairs: a ground
   point in the camera, then the same point on the map.
   * The camera fit updates live after every pair. It shows camera height,
     viewing direction, tilt, FOV and position on the map.
   * Each landmark gets its fit error, and with 5+ landmarks a held-out
     accuracy estimate.
   * Plausibility warnings: camera below ground, odd height, impossible FOV.
   * Magenta whiskers show how far each clicked point is from where the model
     puts it. Drag points to fine-tune.
   * The ground horizon implied by the calibration is drawn on the camera
     image, a quick visual check.
   * Know the FOV? 3 pairs are enough. No landmarks at all? Enter the camera's
     mounting (position, height, heading, tilt, FOV).
3. **Detect** with COCO animals, chosen COCO classes, or open-vocabulary
   YOLO-World prompts ("moose deer wild boar"). There is optional
   **paw keypoints** for the facing direction, and ⬚ *Draw box* for animals the
   detector misses. The **species cross-check** box (on by default) adds a
   CLIP second opinion: ✎ after the species means CLIP corrected the detector,
   ? means CLIP was unsure (hover for details). Hand-drawn boxes get their
   species from CLIP.
4. **Map landmarks.** ◆ points (boulder, feeder) and 〰 lines (road edge,
   fence, shoreline; also closed outlines). For each animal the results table
   gives: distance and bearing from the camera, height, length, facing, the
   nearest landmark, and **what it is headed for** ("→ road edge, reaches it
   in 1.7 m").
5. Extra tools:
   * ↔ measure distances on the map
   * ⇕ height of any vertical object (click its foot, then its top)
   * hover probe: move over the camera image to see the matching map point,
     with its distance and bearing from the camera, and vice versa
6. **Video.** Upload a clip (mp4/mov/avi/mkv/webm) as the camera source.
   * **Scrub and calibrate:** scrub or play it, and calibrate on any frame
     where the landmarks are visible (the camera must not move). *Detect*
     works on the frame shown.
   * **Process video:** runs detection, ground position and tracking on every
     Nth frame (optionally a time range) as a background job with progress and
     cancel.
   * **Tracks table:** per track it shows time seen, speed, direction of
     motion, facing (with keypoints), net distance moved, closest approach to
     the camera, what it is **headed for** with an ETA, and which map lines it
     **crossed** ("road edge @ 3.4 s").
   * **Map and playback:** tracks are drawn on the map; playback shows each
     frame's detections with track ID, speed and heading.
   * **Downloads:** `tracks.json`, plus an optional annotated side-by-side
     `annotated.mp4`.
   * Try it with the **two-elephants video** example.
7. Export `calib.json` (also usable with `locate.py`) and `detections.json`.

Mouse: wheel zoom, right-drag pan (or drag in ✋ Pan mode), double-click to fit.
Esc cancels a half-finished tool and Ctrl+Z removes the last landmark pair.

Notes:
* The app is a local, single-user tool. It binds to `127.0.0.1` by default;
  `--host 0.0.0.0` shares it on your network, but it has no authentication.
* Uploads go to a temp folder that is deleted when the server stops.
* The annotated MP4 uses the `mp4v` codec (plays in VLC and most players, not in
  every browser). Playback inside the app uses decoded frames, so any codec
  OpenCV can read works.
* Browser test: `tests/test_webapp_ui.py` drives the real UI in headless
  Chromium with Playwright. It loads all three examples, clicks the landmark
  pairs, detects, draws a road line, and checks the results and the JS console.
  To run it: `pip install playwright`, start the server, then run the test.

### Video test: two elephants with known ground truth

There is no real trail-camera clip of this scene, so
`experiments/make_test_video.py` makes one. It cuts the elephant out of the
photo, fills in the background, and moves two copies along known ground paths
using the saved calibration (position from the projection, size scaled by
1/distance):
* **A** walks to the waterhole at 71°, 1.0 m/s.
* **B** walks west at 265°, 1.2 m/s, further back. It passes *behind* A, so its
  legs are hidden for about 1 s.

Result (72 frames, every frame):

| | truth | box foot point | paw keypoints |
|---|---|---|---|
| A speed / heading | 1.0 m/s / 71° | 1.15 / 71° | **1.03 / 71°** |
| B speed / heading | 1.2 m/s / 265° | 1.28 / 261° | **1.23 / 262°** |
| mean position offset A / B | | 2.6 / 2.7 m | 0.9 / 1.4 m |
| tracks | 2 | 2 | 2 |

The first version split B into **4–6 tracks** during the occlusion. A nearer
animal's body cut B's box short, so B's foot point jumped metres further away,
outside the tracker gate. Two fixes, now used by both the web app and
`locate.py`:
* **`geo.flag_occlusions`** marks an animal whose foot point lies inside a
  nearer animal's box as `occluded`. Its position is not trusted.
* **`GroundTracker`** now predicts each track forward at constant velocity, and
  its gate grows with time since the track was last seen. Matching is greedy by
  global distance. Occluded detections keep their track ID but neither move a
  track nor start a new one.

Caveat: a pasted sprite never turns or changes its gait, so this tests the
geometry and tracking chain, not the detector on real footage.

## Validation: tabletop test rig

We had no geo-referenced trail-camera footage with ground truth, so we built a
miniature one. Torn tissue scraps on a table are the landmarks (T1–T5), a top-down
photo is the "satellite map", a Cuba Cola can is the "moose", and handheld photos
from low and oblique angles are the "trail camera". The can was placed in three
spots (A, B, C), each photographed obliquely and from roughly overhead. The
overhead photo is the ground truth (rim centre, corrected for parallax because
the rim is 14.6 cm above the table).

Run: `.venv/bin/python experiments/tabletop_eval.py --shared-focal`

| | A | B | C |
|---|---|---|---|
| landmarks visible | 4 | 4 | **3** (can hides one) |
| detector | YOLO `cup` 0.83 | `cup` 0.73 | `cup` 0.84 |
| distance camera ➜ can | 43.9 cm | 33.3 cm | 30.4 cm |
| **position error vs overhead truth** | 9.8 cm | **4.1 cm** | **3.8 cm** |
| position error vs tissue the can stood on | 4.3 cm | 1.4 cm | 1.0 cm |
| **estimated height** (true 14.6 cm) | 15.2 cm | 14.1 cm | 14.5 cm |
| estimated width (true 5.7 cm) | 7.0 cm | 7.3 cm | 6.6 cm |

* Landmark-only leave-one-out error (empty scene, 5 landmarks): **3–6 cm**.
* Metric scale comes from the can's known height, leave-one-out: each view's
  height is predicted with a scale taken from the *other* views.
* Phone focal length was self-calibrated from the views (median of 3), with no
  camera specs used.
* Figures: `output/tabletop_shared/*_side_by_side.jpg`.

**Honest caveats.** This is 3 placements, at table scale, with landmarks about
3–5 cm across, so treat the numbers as a proof of concept, not a benchmark.
A's overhead "truth" is the weakest: it is the most oblique overhead photo, and
the prediction actually sits on the tissue the can was standing on. Width is
overestimated by 1–1.5 cm because the box of a cylinder seen from above includes
its top ellipse. Per-view self-calibration with exactly 4 points is noisy (one
view gave a 96° FOV), so calibrating focal length once per camera model and
reusing it is clearly better.

## Real-world attempt: Gothenburg window view (failed, kept as a lesson)

`Red-Truck-Camera.jpeg` (looking south from the venue at a parking lot, tram
line and roundabout) was tested against Esri World Imagery zoom 19 (0.16 m/px,
fetched with `tools_fetch_tiles.py` into `data/esri/`). None of the provided
satellite crops covered that lot. Script: `experiments/gothenburg_eval.py`.

**Outcome: calibration not trustworthy, and the held-out checks caught it.**
* The satellite imagery is older than the photo: the cars have moved, a long
  building east of the lot is gone, and a ramp/gravel bed is new. The tram
  street is in deep building shadow. No 4 point landmarks could be matched
  with confidence.
* A pose fit to stable *lines* (tram line, lot edges) plus the roundabout put
  the camera inside the lot (not on the venue facade). It gave cars as
  1.9–2.0 m tall (real ≈ 1.5 m), a tilt of 2° versus 5.8° measured
  independently from the building verticals' vanishing point, and an 8 m
  roundabout miss. Dropping one line moved the camera 20–60 m.
* So the map-side features I identified don't match the photo. The output is
  in `output/gothenburg_FAILED_calibration/`; do not use it as a result.

What would fix it: current imagery (a fresh Google/Lantmäteriet orthophoto or
your own drone shot) and 4–6 crisp ground points visible in both, such as
parking-bay line corners, crosswalk corners or manhole covers. The sanity
checks (camera position and height, car sizes ≈ 1.8 × 1.5 m) are worth keeping
in the pipeline as an automatic "is this calibration believable?" gate.

## AI-generated wildlife-road images (Gemini)

5 images in `AI-Fix/Synthetic-Pics`: 2 dashcam (roe deer, bull moose), 3 aerial
(moose pair, deer herd, reindeer in snow). They are separate generations, not
camera/map pairs. So instead of a satellite map, **the road itself is the
calibration**: lane lines are parallel, with 3.5 m lanes assumed. Fitting the
camera to them gives a metric ground frame, and a bird's-eye warp of the road
is the "map". Script: `experiments/synthetic_eval.py`, figures in
`output/synthetic/`.

**Detection** (COCO has no moose, deer or reindeer):

| image | plain YOLO (COCO) | YOLO-World "moose/deer/reindeer" | tiled + 3× upscale |
|---|---|---|---|
| dashcam roe deer ×2 | 2× "sheep" | **2× deer 0.88/0.85** | – |
| dashcam bull moose | **"cow" 0.94** | "deer" 0.26 (never "moose") | – |
| aerial reindeer ×5 | 3× "dog" | none | 4× "sheep" (5th hidden by a tree) |
| aerial moose ×2 | none | none | **2× found** (as "bird") |
| aerial deer herd ×~12 | none | none | none (animals ~10 px) |

➜ Boxes are usable, but species names are not. A detector fine-tuned on
Nordic wildlife (or Flox's own data) is needed, especially for small animals
seen from above.

**Geometry, with animal size as a held-out plausibility check:**

| scene | measured | expected | |
|---|---|---|---|
| dashcam bull moose | 2.66 m tall, 3.1 m long, 7.5 m ahead in right lane | 2.1–2.7 m with antlers, 2.5–3.2 m | ✅ |
| aerial moose pair | 2.1 / 2.2 m long, 0.9 m L and 4.1 m R of centre line | 2.5–3.2 m | borderline |
| dashcam roe deer | 1.49 / 1.59 m tall | 0.9–1.25 m | ❌ ~35 % big |
| aerial reindeer | 3.2–3.5 m long | 1.6–2.1 m | ❌ ~70 % big |

* **Size is robust; distance is not.** Changing the assumed FOV from 70° to
  110° moves the moose height by only 2.61→2.72 m, but its distance by
  10.0→5.7 m. The road fixes metric scale, but distance along the road needs
  the camera's focal length (calibrate once per camera model).
* **The failures are in the images, not the fit.** Checked by hand: the
  reindeer are about half the road's width long (≈ 3.3 m), so Gemini drew
  them too big for the road. The deer may also be oversized, although the
  1.9 m fitted camera height suggests the lanes might be narrower than
  3.5 m, which would shrink everything by up to ~15 %.
* **Bonus for Alternative B:** this size check is a cheap automatic QA filter
  for synthetic training data. It flags generated images whose animals are
  physically the wrong size for the scene.

## Camera + satellite pairs (AI-generated, `AI-Fix/Moose-Elephant`)

Two generated pairs: a ground view and a "satellite" view of the same invented
scene. These are the closest match to the challenge setup, but they are separate
generations, so nothing guarantees they agree geometrically. There are no clean
point landmarks, so the camera pose (map x/y, height, heading, tilt, FOV) is fit
to **shapes**: camera-image edge points must land on the matching satellite
edges (distance-transform residuals). Script: `experiments/pair_eval.py`
(`--elephant` for the second pair). Figures: `output/moose_elephant/`.

**Moose on a forest road.** Map scale comes from the road width (3.5 m = 42 px
➜ 0.083 m/px). The fit uses the road edges, the centre line and the camera-facing
side of a boulder: camera 2.4 m high, tilt 3.6°, hfov 43°, RMS 0.33 m.
YOLO-World found the moose as "deer" 0.29.
* Predicted position is **4.9 m (1.4 road widths) from the moose in the
  satellite image**, mostly along the viewing direction (10.8 m vs 15.2 m).
  (4.1 m with the old uncapped half-width push: the push was too big, but it
  happened to offset the pair's own disagreement. On the exact synthetic pair
  below, the cap brings the error down from 2.1 m to 0.27 m.)
* Moose size: 3.1 m tall, 3.2 m long. Plausible for a bull with antlers, if
  slightly large.
* Most of the error comes from the images disagreeing. In the ground view the
  moose stands at about 45–50 % of the distance to the boulder; in the satellite
  view it is at about 80 %. No single camera can satisfy both.

**Elephant at a waterhole.** The satellite view has no scale reference, so the
pose is fit in pixel units. Inputs:
* the near and far shorelines matched to the waterhole outline
* the visible rock-outcrop base matched to the outcrop outline
* "image pixels that are water must map inside the water polygon"

Without that last constraint, both shorelines snapped to the same satellite edge
(a degenerate fit). Metric scale is then taken from the elephant itself (assumed
3.2 m shoulder/back height). YOLO COCO: `elephant` 0.95.
* Predicted position is **10 px (≈ 2 m) from a dark blob in the satellite**
  just west of the waterhole. It is the only distinct object there, but at
  about 1.4 × 0.9 m it is too small to be an adult elephant seen from above, so
  this "truth" is weak.
* Implied scene: map 0.18 m/px, waterhole ≈ 28 m long, elephant 20 m away and
  6.2 m long including trunk and tusks (plausible), camera 6.8 m high.
* That camera height fits one cue in the photo (the elephant's back is below
  the horizon, so the camera is above 3.2 m) but contradicts its low,
  eye-level look. The fit is also weakly constrained: every water feature the
  camera sees maps into one ~25 px corner of the waterhole, and the rock
  residual is about 12 px. Treat this as "consistent", not "validated".


**Heading, size and distances to landmarks** (`experiments/behaviour_eval.py`,
figures `output/moose_elephant/*_heading.jpg`, `*_keypoints.jpg`). A still frame
shows no motion, so "heading" here means the direction the body faces. An
**animal keypoint model** finds the paws/hooves automatically. It is ViTPose-B
trained on AP-10K (17 quadruped keypoints, 54 species), run as ONNX
(`keypoints.py`). The hind-paw and front-paw ground contacts are mapped onto
the ground, and the line from hind to front gives a perspective-corrected
facing direction. The centre of the paws also replaces the "bbox bottom + half
body width" guess for position. North = up in the satellite image.

| | moose | elephant |
|---|---|---|
| paws found (model confidence) | 4/4 (0.89–0.96) | 4/4 (0.88–0.95) |
| model paws vs my hand clicks | 5–11 px (model sits at hoof top, not tip) | 4–7 px |
| **facing (keypoints)** | **115° (ESE)** ±10° | **73° (ENE)** ±7° |
| facing (hand-clicked hooves) | 105° | 72° |
| facing (satellite, independent) | 89° (E): 26° apart (16° for hand clicks) | not visible |
| headed for | **the road**: edge in 1.9 m, crossing at ~80° (nearly straight across) | **the waterhole**: shore in 5.4 m |
| size | 3.1 m tall, 3.2 m long, hoof spacing 1.6 m (real 1.5–1.8) | 3.2 m tall (assumed, sets scale); hoof spacing 2.8 m (real ~2.0–2.5 m) |
| distance from camera | 11.4 m (satellite moose: 15.2 m) | 17.8 m |
| distances to landmarks | road edge 1.5 m (sat: 3.5 m), road centre 3.5 m, boulder 9.1 m | shore 4.6 m, rock outcrop ~23 m (coarse outline) |

In the main pipeline: `locate.py ... --keypoints` adds `facing_deg`,
`paw_spacing_m` and `paws_img` to every detection. It also draws the paws and a
facing arrow (yellow) on both views (`output/moose_elephant/locate_kp/`). For
video, the tracker's motion heading (`heading_deg`, from successive positions)
and the body facing direction are reported separately.

Notes:
* The weights are not bundled (360 MB). Get them with the `curl` command at the
  top of `keypoints.py`.
* The Hugging Face `transformers` port of ViTPose++ does **not** work here. It
  keeps the six backbone experts but ships only the human COCO head, so it has
  no real AP-10K animal head.
* The 10° moose difference between model and hand clicks comes from the hind
  hooves. The model puts them ~10 px higher (hoof top instead of tip). With a
  low camera, a few pixels of vertical shift move a hoof's ground position by
  tens of cm, and the front-to-hind baseline is only 1.6 m.

➜ Shape-based calibration (shorelines, road edges) works when there are no
point landmarks. It needs inside/outside constraints, not only edge distances.
On generated pairs the remaining error is dominated by the images' own
inconsistency. A real camera + orthophoto pair is still the decisive test.

## Synthetic tests (simulated 2.5 m trail camera)

`.venv/bin/python tests/test_geo.py` checks pose recovery, 3-point calibration
and heading tracking. It also shows the main practical lesson:

| moose distance | 10 m | 25 m | 50 m | 80 m |
|---|---|---|---|---|
| median position error (2 px click noise, landmarks at 6–40 m) | 0.10 m | 0.16 m | 1.6 m | 4.8 m |

➜ **Accuracy is good inside the landmark area and degrades fast outside it.**
Pick landmarks that cover the whole range you care about, especially the far end.

### Exact rendered pair (end to end, real detector)

`experiments/make_synthetic_pair.py` renders a camera view *from*
`examples/Moose-Satellite.jpeg` with a known pose (3 m high, heading 30°, tilt
9°, hfov 60°), with a cut-out moose standing on the road 18.4 m away at true
size. It writes 8 landmark "clicks" (1.5 px noise) and the ground truth to
`output/synth_pair/`. Run calibrate.py --points, locate.py, then `--score`
(full commands are at the top of the script).

| | result | truth |
|---|---|---|
| camera pose (self-calibrated) | 0.33 m, 2.98 m high, 30.2°, tilt 9.0°, hfov 59.8° | 3.0 m, 30°, 9°, 60° |
| moose position | **0.27 m** error (2.08 m with the old uncapped push) | |
| distance / height / ground width | 18.6 m / 2.27 m / 4.61 m | 18.4 / 2.30 / 4.58 m |

The detector only fires with the prompt `animal` (box within 2 px of truth).
CLIP labels this antler-less cut-out "wild boar" (p = 0.33), which is flagged
as uncertain.

## Limitations / what's next

* **Flat-ground assumption.** On slopes, use a DEM (e.g. Copernicus DEM) and
  intersect rays with terrain instead of a plane.
* **Feet hidden** in grass or snow, or cut off by the frame edge, bias the
  position (flagged in output as `foot_visible: false`).
* **Night/IR, fog, occlusion:** detector-dependent. Moose and deer need
  YOLO-World or a fine-tuned detector (COCO has no moose class).
* **Automatic landmark matching** (ground view ↔ satellite) with LoFTR/RoMa-style
  matchers, to get rid of clicks entirely. The pose priors above make the
  search much easier.
* **Real-world run:** the same pipeline works on a real camera + satellite pair
  (e.g. `Red-Truck-Camera.jpeg` + a satellite crop of that spot). It only needs
  4–6 clicked correspondences and a map scale. Not yet done or verified here.

## Data in this repo

* `examples/` contains the AI-generated moose and elephant camera + satellite
  pairs and their fitted calibrations. That is enough for the web app examples,
  `experiments/pair_eval.py` and `experiments/behaviour_eval.py`.
* Not committed:
  * model weights (downloaded, see Quick start)
  * Esri tiles (licence; re-fetch with `tools_fetch_tiles.py`)
  * the tabletop and Gothenburg photos (personal photos)
  * everything under `output/` (all figures are regenerated by the scripts)
* To rerun the tabletop / Gothenburg / Gemini-road experiments, point
  `MOOSE_DATA` at a folder holding those photos (default `~/AI-Work/AI-Fix`).
  Expected layout: tabletop rig and Gothenburg photos in `PICS for AI/`,
  Gemini road images in `Synthetic-Pics/`.

## Integration with `../detections.json`

Per detection or track we produce:
* `distance_m` (≙ `dist_m`)
* `heading_deg`, `speed_mps` (tracks), `facing_deg` (keypoints)
* `cls` (≙ `species`), checked by CLIP; `species_check.status` is
  `confirmed` / `corrected` / `uncertain`. An uncertain species should not pick
  a species-specific sound on its own.
* the distance to map lines such as a road edge (≙ `to_road_m`, web app /
  `tracks.json`)
* the position as map pixels + local metres

Still to do for the shared schema:
* `lat`/`lon`: needs a geo-referenced map. Map px ➜ lat/lon is a Web-Mercator
  transform when the map comes from `tools_fetch_tiles.py`.
* `err_m`: use the calibration's held-out error.
* a small converter that writes the contract format.

## Files

| file | role |
|---|---|
| `geo.py` | camera model: homography, self-calibration, pose, PnP, height, tracking |
| `calibrate.py` | click / points-file / pose-only calibration ➜ `calib.json` |
| `locate.py` | detect ➜ locate ➜ track ➜ render, for images/folders/video |
| `render.py` | camera overlay + map with FOV wedge, distance rings, tracks |
| `landmarks.py` | snap clicks to the centre of bright markers |
| `species_check.py` | CLIP second opinion on the detector's species label |
| `keypoints.py` | animal paw/hoof keypoints (ViTPose-B AP-10K, ONNX) ➜ foot point + facing |
| `webapp/` | interactive browser app (`app.py` Flask backend, `static/` canvas UI) |
| `experiments/` | tabletop validation, Gothenburg attempt, synthetic road images, camera+satellite pairs (`pair_eval.py`), synthetic test video (`make_test_video.py`) |
| `tests/test_geo.py` | synthetic tests |
| `tests/test_species_check.py` | species cross-check: decision rules + CLIP on the examples |
| `tests/test_webapp_ui.py` | end-to-end browser test of the web app |
| `paths.py`, `examples/` | data locations; bundled AI-generated example pairs + calibrations |

### Species cross-check results (`AI-Fix/Moose-Elephant`, 17 camera images)

Detector = YOLOv8m COCO. CLIP = ViT-B/32 on the padded box crop.

| animal | detector | after the check |
|---|---|---|
| moose | cow | **moose** (corrected) |
| wild boar (×2) | bear | **wild boar** (corrected) |
| red fox (×2) | dog | **red fox** (corrected) |
| wolf | dog | **wolf** (corrected) |
| hare | sheep | **hare** (corrected) |
| mountain goat (×2) | sheep | **mountain goat** (corrected) |
| elephant (×2), zebras, birds, bear | correct | confirmed |
| deer herd (one box over several deer) | zebra 0.25 | uncertain (CLIP 0.17), flagged |

Nothing that the detector named correctly was overruled. "Uncertain" also shows
up on boxes covering overlapping zebras and on one tiny goose.

