# Fixathon Gothenburg Team 09

Norrsken AI-for-good hackathon, Physical AI track, Challenge 1 (Flox partner).

Car-mounted wildlife locator + generated animal deterrent sounds (combining Alternative A: camera-to-satellite animal geolocation, and Alternative C: generated animal sounds).

## Team

- **Grace** — Workstream A: Locator (detection, homography, map projection) → `workstream-a-locator/`
- **Danilo** — Workstream C: Voice (audio data, GPU, fine-tuning, evaluation) → `workstream-c-voice/`
- **Lars** — Product/story (Lovable app, field test, deck, video) → `product/`

## Integration contract

All workstreams integrate through `detections.json` (schema at repo root). It carries species detection, position/heading, collision decision, and sound tags/driver alert fields produced across the pipeline.
