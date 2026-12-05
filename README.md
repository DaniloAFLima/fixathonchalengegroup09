# Locate, then speak — Fixathon Gothenburg 2026, Team 09

Norrsken AI-for-good hackathon · **Physical AI** track · **Challenge 1** (Flox partner)

Wildlife–vehicle collisions are a daily risk on Swedish roads. Our idea combines two of the
challenge's alternatives into one pipeline:

1. **Locate (Alternative A):** a camera sees an animal and we work out *where exactly it is on
   the satellite map*, how far away, how big, and which way it is heading, using a few clicked
   landmarks as the only manual calibration.
2. **Speak (Alternative C):** once we know the animal is near the road and heading toward it,
   a fine-tuned audio model generates a **species-specific deterrent sound** from structured
   tags (e.g. `<roe_deer> <alarm call> <n=3> <pitch=low>`) to turn it away. The driver only ever
   gets a dashboard message, never the animal-facing sound.

```
 fixed camera ──► detect + species ──► homography ──► map position, heading, speed
      │                                                        │
 microphone ──► audio classifier ──► two-tier gate             ▼
                       │                         collision risk? ──► deter sound (LoRA-tuned
                       └─► attention / driver alert (gated)               Stable Audio Open)
```

**Species (MVP):** roe deer, moose, wild boar — the most common and most deadly collision
species in Sweden. Wolf and lynx calls are used as deterrent sound sources, not as animals to
protect.

## Team and repo layout

| Who | Workstream | Folder |
|---|---|---|
| Grace | **A — Locator:** detection, homography self-calibration, map projection, tracking | [`workstream-a-locator/`](workstream-a-locator/) |
| Danilo | **C — Voice:** audio data, fine-tuning, evaluation, audio gate | [`workstream-c-voice/`](workstream-c-voice/) |
| Lars | **Product/story:** app, field test, deck, video | [`product/`](product/) |
| all | **Integration:** shared contract + bridge script | [`detections.json`](detections.json), [`integration/`](integration/) |

Each workstream README goes deep on its own part. This page is the map.

## Submission materials

- Pitch deck: [`docs/Team9_Pitch_deck.pdf`](docs/Team9_Pitch_deck.pdf) (6 slides, ends with an honest-status slide)
- Planning docs: [`docs/Team9_Fixathon_Plan.docx`](docs/Team9_Fixathon_Plan.docx) (scope, roles, what past winners did) and [`docs/Team9_Video_Plan.docx`](docs/Team9_Video_Plan.docx)
- Stills from the demo film and slides, and the team photo: [`media/`](media/)

The film is a **concept film**: the scenes are rendered from our own calibration and results, the
dashboard in it is not a running app, and the demo sounds are edited real recordings.

![Team 9 at the Fixathon](media/team_photo.jpg)
![Locate: moose placed on the map](media/slide_4.png)

## How the pieces connect: the `detections.json` contract

Everything meets in one JSON file per demo clip. Python does the heavy lifting offline and the
app only reads files, so there are no live model calls during the demo.

- `frames[]` — per detection: species, box, `lat/lon`, distance, estimated error, heading,
  speed, distance to the road, `decision` (`deter` / `log_only`) and, when deterring, the
  `sound` (tags + file).
- `audio_detection` / `driver_alert` — the sound-based detector and the gated dashboard message.
  The UI must show `driver_alert` **only** when `audio_detection.sustained` is true *and* the
  visual quick-check confirmed it.

The locator's native output is map pixels and ground metres, not this contract.
[`integration/build_detections_json.py`](integration/build_detections_json.py) converts it
(lat/lon, error estimate, road distance, decision, sound lookup in
[`workstream-c-voice/sounds.json`](workstream-c-voice/sounds.json)). It has a self-test:
`python integration/test_build_detections_json.py`.

## How the project developed, and what was hard

### Workstream C — Voice

**Data.** We pulled recordings from Xeno-canto (API v3). Availability decided the plan: roe
deer 15 usable clips, wild boar 35, wolf 40, lynx 18 — but **moose has only 13** recordings,
below the ~20 clean clips our own risk analysis said we needed. Decision: cover moose with
non-vocal sounds (hoofbeats, forest-floor footsteps from CC0 Freesound clips) instead of calls.
That also became the stretch goal of generalising the tag schema beyond vocal calls to "foley".

**Tagging bug.** The first auto-tagger counted calls with music-style onset detection, which
fired on the noise floor of field recordings and reported 50–150 calls per 10 s clip. Spectrogram
inspection showed it was wrong. Replacing it with split-on-silence gave plausible counts (1–10),
which is also what the controllability demo (`<n=1>` … `<n=5>`) needs; training on the inflated
counts would have broken that evaluation entirely.

**Why the audio gate looks the way it does.** We analysed wind/tyre noise and concluded a
car-mounted mic cannot hear animal calls at driving speed (noise scales roughly with v^5.7 and
overlaps the 500 Hz–5 kHz call band), so **audio detection is fixed-camera only**. Because
false alarms destroy driver trust, audio never alerts the driver directly: weak audio only
widens camera attention; strong *and sustained* audio triggers a cheap visual check; only then
does a generic alert fire. The animal-facing sound still waits for full position and heading
confirmation, so we never startle an animal onto the road.

**Tuning the gate before any classifier existed.** A Monte Carlo test
(`scripts/test_gating_policy.py`) showed our first setting (3 windows above 0.75) collapsed
recall to 0.43. The final operating point — **2 consecutive windows above 0.6 plus the visual
check** — cuts false alerts ~99.8% (0.249 → 0.001) for −0.003 recall. These numbers use
*illustrative* confidence distributions, not measured ones; they must be re-run with a real
classifier.

**Fine-tuning on Colab (the long night).** Training Stable Audio Open with LoRA (via `audiyo`)
hit a chain of problems, each worth knowing:
1. Variable clip lengths (2–10 s) forced shape recompilation and stalled training for 10+
   minutes. Fix: pad every clip to a fixed 10 s of trailing silence.
2. `torchsde` was missing, and installing it needs a full session restart to take effect.
3. Calling `finetune()`/`load_adapter()` on a model that already has an adapter breaks PEFT's
   module-name matching. Fix: reload a fresh base model each time.
4. One runtime had **no GPU at all** despite selecting a T4: "Restart session" does not re-apply
   a runtime type; only "Disconnect and delete runtime" does. ~90 s/step was the CPU tell.
5. `memory_mode="balanced"` crashes inside `generate()` when a LoRA adapter is loaded (a
   `_hf_hook` incompatibility between audiyo, accelerate and peft).

**Where it stands.** The 50-step LoRA fine-tune completed (loss 0.646 → 0.370; all audiyo checks
passed) and the adapter is committed under `workstream-c-voice/models/lora_adapter/`. **Sample
generation from the trained adapter was not resolved before the feature freeze**, and zero-shot
baseline samples were lost to session restarts. What actually ships in `sounds.json` today is a
**DSP baseline** (pitch-shifted, re-sequenced *real* calls) for all five species, which is the
floor the fine-tune was meant to beat. We report it as exactly that, not as generated audio.

**Evaluation tooling.** `eval_controllability.py` measures requested vs measured call count and
pitch. Self-test on the DSP baseline: exact count match for the four vocal species, but moose
over-counts (12 measured vs 4 requested) because "number of calls" is not well defined for
continuous footsteps. That is a known limitation (it needs a density/duration metric), not a bug
we hid.

### Workstream A — Locator

**Core idea.** The ground is locally a plane, so camera image and satellite image are related
by a homography. From **4 clicked ground landmarks** we decompose it to recover the camera's
focal length, height, tilt, heading and map position; with a known focal length 3 clicks are
enough. Detections (YOLOv8 or YOLO-World text prompts, plus a CLIP species cross-check that
fixes labels like "cow" for a moose) are projected through it. Tracks are kept in metres, so
heading and speed are real-world units.

**Validation, and its limits.**
- Geometry tests on a simulated camera pass; median position error with 2 px click noise is
  0.10 m at 10 m, 0.16 m at 25 m, 1.6 m at 50 m and 4.8 m at 80 m.
- A **tabletop rig** (tissue landmarks, a can as the "moose", phone photos) gave 4–10 cm position
  error and ~14.5 cm height for a true 14.6 cm: a proof of concept at table scale, 3 placements.
- A **synthetic two-elephant video** exposed an occlusion problem: the tracker split one animal
  into 4–6 tracks when it walked behind another. Occlusion flagging plus constant-velocity
  prediction fixed it. Caveat: a pasted sprite tests geometry and tracking, not the detector.
- A **real-world window view over Gothenburg failed**: the satellite imagery was older than the
  photo and no trustworthy landmarks could be matched. The held-out checks caught it, and
  the failure is documented rather than reported as a result.

Demos use AI-generated moose/elephant images. **No real footage of roe deer or wild boar has
been validated yet.**

### Integration

Grace's output and the contract were designed in parallel and did not match, so the bridge
script was written. Its `err_m` is *estimated* from the synthetic accuracy test above, and its
`deter` rule (moving toward the road within 60°, within 25 m, species not flagged uncertain,
a sound exists) uses defaults the team should confirm.

## Honest status

| Part | Status |
|---|---|
| Audio data, cleaning, tagging (5 species) | Done |
| LoRA adapter (50 steps) | Trained and committed |
| Generated samples from the adapter | **Not done** — DSP baseline ships instead |
| Audio classifier | **Not built** — the gate logic is simulated only |
| Locator (calibration, detection, tracking, web app) | Done, validated on tabletop/synthetic data |
| Real wildlife footage through the pipeline | **Not done** |
| Locator → contract bridge | Done, tested on synthetic records only |
| App (Lovable), field test, deck | See [`product/`](product/) |

## Running things

```bash
# Locator web app (see workstream-a-locator/README.md for the full setup)
python workstream-a-locator/webapp/app.py            # http://127.0.0.1:7860

# Locator output -> shared contract
python integration/build_detections_json.py --help

# Audio gate decision-logic simulation
python workstream-c-voice/scripts/test_gating_policy.py

# Voice pipeline: workstream-c-voice/scripts/ (collect -> clean -> tag -> build training set),
# then workstream-c-voice/notebooks/finetune_colab.ipynb on a GPU runtime
```

Raw audio, processed data and evaluation outputs are not in the repo (`.gitignore`); the trained
adapter and the DSP-baseline sounds are.

## Thanks

To **Norrsken** for organising the Fixathon, to **AI Gothenburg Hub** for hosting us, and to
**Flox** and **NVIDIA** for the Physical AI challenge. Thanks also to Lovable and Anthropic for
the credits that let a three-person team build this in 24 hours.

## What we would do next

1. Fix sample generation from the adapter (use `memory_mode="performance"` on a real GPU runtime)
   and replace the DSP entries in `sounds.json`.
2. Train a real audio classifier and re-run the gate simulation with measured numbers.
3. Run real roe deer / wild boar footage through the locator and measure error against
   surveyed ground truth.
4. Replace moose call-count with a density metric for footsteps.
5. Confirm the `deter` rule and its thresholds with the team and with domain experts.
