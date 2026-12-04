# Workstream C - Voice (Danilo)

Generates controllable, species-specific animal sounds for the "Locate, then speak" pipeline
(Fixathon Gothenburg 2026, Team 9, Physical AI track, Flox challenge, Alternatives A + C combined).

## Role in the pipeline

1. **Detect (audio, fixed-camera mode only):** a lightweight classifier listens on the fixed
   trail camera's microphone and flags animal presence/species from sound. This fires two
   immediate outputs, independent of the vision pipeline: a broader attention signal for the
   camera/map system (Workstream A), and an initial generic driver dashboard alert
   (`driver_alert`) before position is confirmed. Car mode has no microphone (wind/tire noise
   makes it unusable), so this step only applies to fixed cameras.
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

- `audio_detection`: output of the sound-based classifier (fixed-camera mode only)
- `driver_alert`: the initial generic warning shown on the dashboard before a position-based
  decision is made
- `sound`: the tag-conditioned deterrent audio generated once Workstream A confirms collision risk

## Stretch goal: non-vocal sounds

Beyond vocal alarm calls, the same tag schema can cover non-vocal "foley" sounds (hooves,
breathing, brush rustle), e.g. `<species> <sound_type=footsteps> <surface=gravel>`. These are
cheaper to add because Stable Audio Open already handles foley well zero-shot, and Freesound has
abundant source material - this must not compete with GPU time for the core vocal fine-tune.
