"""Auto-tag cleaned clips with structured captions for the text-to-audio fine-tune.

Per the team plan, captions are tags, not words or syllables (avoids anthropocentric bias):
<species> <call_type> <n=count> <interval=Ns> <pitch=low|mid|high> <intensity=low|mid|high>

- call count: onset detection (number of distinct calls in the clip)
- interval: mean time between consecutive onsets
- pitch bin: median fundamental frequency (f0) via librosa.pyin, bucketed into low/mid/high
  using species-relative terciles computed across the whole species batch
- intensity bin: RMS energy, bucketed the same way

call_type must be supplied from the Xeno-canto 'type' metadata field (already present in
metadata.json from collect_xenocanto.py) since it is not reliably inferable from audio alone.

Usage:
    python auto_tag.py --species roe_deer
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR.parent / "data" / "raw"
PROCESSED_DIR = SCRIPT_DIR.parent / "data" / "processed"
TAGS_DIR = SCRIPT_DIR.parent / "tags"


def bucket(value: float, low_threshold: float, high_threshold: float) -> str:
    if value < low_threshold:
        return "low"
    if value > high_threshold:
        return "high"
    return "mid"


def count_calls(samples: np.ndarray, sr: int, min_gap_s: float, top_db: float) -> np.ndarray:
    """Count calls as energy bursts above the background noise floor, not raw onsets.

    librosa.onset.onset_detect fires on background noise/texture between calls in sparse
    field recordings (verified visually against a spectrogram - see
    eval/sanity_checks/roe_deer_onset_check.png), wildly overcounting. Splitting on silence
    (the same approach clean_audio.py already uses to trim clips) tracks the real call
    structure far better: each non-silent interval is one call, and intervals closer than
    min_gap_s are merged (a single call's amplitude can dip mid-call without going silent).
    """
    intervals = librosa.effects.split(samples, top_db=top_db)
    if len(intervals) == 0:
        return np.array([])

    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        gap_s = (start - merged[-1][1]) / sr
        if gap_s < min_gap_s:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return np.array([(start + end) / 2 / sr for start, end in merged])  # onset "time" = call midpoint


def analyze_clip(audio_path: Path, min_call_gap_s: float, top_db: float) -> dict:
    samples, sr = librosa.load(audio_path, sr=None, mono=True)

    onset_frames = count_calls(samples, sr, min_call_gap_s, top_db)
    call_count = max(len(onset_frames), 1)
    if len(onset_frames) > 1:
        mean_interval = float(np.mean(np.diff(onset_frames)))
    else:
        mean_interval = 0.0

    f0, voiced_flag, _ = librosa.pyin(samples, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"))
    voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
    median_f0 = float(np.median(voiced_f0)) if voiced_f0.size > 0 else 0.0

    rms = float(np.mean(librosa.feature.rms(y=samples)))

    return {"call_count": call_count, "mean_interval_s": round(mean_interval, 2), "median_f0_hz": round(median_f0, 1), "rms": rms}


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-tag cleaned clips for one species")
    parser.add_argument("--species", required=True)
    parser.add_argument(
        "--min-call-gap",
        type=float,
        default=0.3,
        help="minimum seconds of silence between energy bursts to count as separate calls",
    )
    parser.add_argument(
        "--top-db",
        type=float,
        default=20.0,
        help="dB below clip peak treated as silence when splitting into calls - tuned against "
        "eval/sanity_checks (30, clean_audio.py's trim default, still miscounted background noise "
        "as calls; 20 matched the visually-verified call count)",
    )
    args = parser.parse_args()

    processed_species_dir = PROCESSED_DIR / args.species
    raw_metadata_path = RAW_DIR / args.species / "metadata.json"
    call_types_by_id = {}
    if raw_metadata_path.exists():
        raw_metadata = json.loads(raw_metadata_path.read_text(encoding="utf-8"))
        call_types_by_id = {entry["id"]: entry.get("type") or "call" for entry in raw_metadata}

    analyses = []
    for wav_path in sorted(processed_species_dir.glob("*.wav")):
        recording_id = wav_path.stem
        metrics = analyze_clip(wav_path, args.min_call_gap, args.top_db)
        metrics["file"] = wav_path.name
        metrics["recording_id"] = recording_id
        metrics["call_type"] = call_types_by_id.get(recording_id) or "call"
        analyses.append(metrics)

    if not analyses:
        print(f"No cleaned clips found for {args.species} in {processed_species_dir}")
        return

    f0_values = [a["median_f0_hz"] for a in analyses if a["median_f0_hz"] > 0]
    rms_values = [a["rms"] for a in analyses]
    f0_low, f0_high = np.percentile(f0_values, [33, 66]) if f0_values else (0, 0)
    rms_low, rms_high = np.percentile(rms_values, [33, 66])

    tagged = []
    for a in analyses:
        pitch_label = bucket(a["median_f0_hz"], f0_low, f0_high) if a["median_f0_hz"] > 0 else "mid"
        intensity_label = bucket(a["rms"], rms_low, rms_high)
        tags = (
            f"<{args.species}> <{a['call_type']}> <n={a['call_count']}> "
            f"<interval={a['mean_interval_s']}s> <pitch={pitch_label}> <intensity={intensity_label}>"
        )
        tagged.append({"file": a["file"], "tags": tags})
        print(f"{a['file']}: {tags}")

    TAGS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = TAGS_DIR / f"{args.species}_tags.json"
    output_path.write_text(json.dumps(tagged, indent=2), encoding="utf-8")
    print(f"Saved {len(tagged)} tagged entries to {output_path}")


if __name__ == "__main__":
    main()
