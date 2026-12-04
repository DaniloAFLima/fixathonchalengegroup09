# Workstream C - Voice (Danilo)

Generates controllable, species-specific animal sounds for the "Locate, then speak" pipeline
(Fixathon Gothenburg 2026, Team 9, Physical AI track, Flox challenge, Alternatives A + C combined).

## Role in the pipeline

1. **Detect (audio, fixed-camera mode only):** a lightweight classifier listens on the fixed
   trail camera's microphone and flags animal presence/species from sound. Car mode has no
   microphone - wind/tire noise scales with speed (~v^5.7) and overlaps the same 500 Hz-5 kHz
   band as the target calls, so at normal driving speed the SNR at a car-mounted mic is
   negative and no mic spec fixes that; audio stays fixed-camera-only.
   This feeds a two-tier gate, designed to keep false positives from reaching the driver
   (false alerts erode trust fast):
   - **Low/medium confidence, single window:** only widens the attention signal sent to the
     camera/map system (Workstream A). Costs nothing if wrong - the driver never sees it.
   - **High confidence, sustained across consecutive windows:** triggers a cheap visual
     quick-check (motion/change detection, not full species classification) on the camera feed.
     Only if that quick-check also comes back positive does the initial generic driver
     dashboard alert (`driver_alert`) fire, *before* full position confirmation.
   The species-specific deterrent sound (step 2) still requires the full position/heading
   confirmation regardless of this gate. See `scripts/test_gating_policy.py` for the confidence
   test that validated the sustain-window/threshold parameters below.
2. **Speak (generation):** once Workstream A confirms the animal is near the road and heading
   toward it, a fine-tuned text-to-audio model generates a species-specific deterrent sound from
   structured tags, e.g. `<roe_deer> <alarm_bark> <n=3> <pitch=low>`. This sound targets the
   animal, not the driver - the driver only ever sees a dashboard message.
3. **Evaluate:** species correctness, controllability (requested vs measured tags), realism
   (Frechet Audio Distance vs real recordings), and anti-habituation (variety across repeated
   generations with the same tags).

## Species

MVP: roe deer, moose, wild boar (most common, most deadly, fastest-growing collision species in
Sweden). Predator cues (wolf, lynx) are used as deterrent sound sources, not targets to protect.

## Folder structure

```
data/raw/{species}/        downloaded audio clips, one subfolder per species
data/processed/            cleaned clips (resampled, trimmed, loudness-normalized)
tags/                      auto-generated tag captions and sounds.json
models/                    LoRA checkpoints for the fine-tuned generation model
eval/                      evaluation outputs: metrics, spectrograms, FAD scores
scripts/                   collection, cleaning, tagging, training, evaluation scripts
```

## Shared integration contract

This workstream reads/writes two JSON fields inside the team's shared `detections.json`
(see `scripts/schema_example.json`):

- `audio_detection`: output of the sound-based classifier (fixed-camera mode only), including
  `confidence` and `sustained` (true once confidence holds across consecutive windows)
- `driver_alert`: the initial generic warning shown on the dashboard. Only fires when
  `audio_detection.sustained` is true AND a cheap visual quick-check also confirms (see
  `driver_alert.gated_by` in the schema) - a single noisy audio window never reaches the driver
- `sound`: the tag-conditioned deterrent audio generated once Workstream A confirms collision risk

## Confidence tests

`scripts/test_gating_policy.py` is a Monte Carlo confidence test for the two-tier gate above -
it validates the *decision logic*, not a trained model (there isn't one yet). It simulates many
scenes with/without a real animal event, using illustrative (not measured) classifier confidence
distributions, and compares the naive "single window over threshold -> alert" policy against the
two-tier policy on false alert rate, recall, and latency.

Run it with `python scripts/test_gating_policy.py`. Current validated operating point
(2026-12-04): **2 consecutive windows above 0.6 confidence** + visual quick-check cuts the
false alert rate by ~99.8% (0.249 -> 0.001) for a recall cost of only -0.003 and +1.5s latency.
An earlier draft (3 windows above 0.75) was too strict and collapsed recall to 0.425, because
normal classifier noise breaks a 3-window streak at that height too often - the test caught this
before it became code. Re-run with real `--tp-conf-mean` / `--fp-conf-mean` / etc. once
`auto_tag.py` and an actual classifier exist, and re-tune `--sustain-windows` /
`--sustain-threshold` against real data before trusting this operating point in the field.

## Stretch goal: non-vocal sounds

Beyond vocal alarm calls, the same tag schema can cover non-vocal "foley" sounds (hooves,
breathing, brush rustle), e.g. `<species> <sound_type=footsteps> <surface=gravel>`. These are
cheaper to add because Stable Audio Open already handles foley well zero-shot, and Freesound has
abundant source material - this must not compete with GPU time for the core vocal fine-tune.
