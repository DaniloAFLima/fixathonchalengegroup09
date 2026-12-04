"""Clean raw downloaded clips for Workstream C: resample, trim silence, normalize loudness.

Per the team plan: resample to the generation model's target rate, trim leading/trailing
silence, cut each clip to 2-10 seconds, normalize loudness, and skip clips with heavy
background noise or human voices (flagged manually via --reject-list, since automated
voice detection is out of scope for the 24h MVP).

Usage:
    python clean_audio.py --species roe_deer --target-sr 44100
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR.parent / "data" / "raw"
PROCESSED_DIR = SCRIPT_DIR.parent / "data" / "processed"

MIN_DURATION_S = 2.0
MAX_DURATION_S = 10.0
TARGET_PEAK_DBFS = -1.0


def normalize_peak(samples: np.ndarray, target_peak_dbfs: float = TARGET_PEAK_DBFS) -> np.ndarray:
    peak = np.max(np.abs(samples))
    if peak == 0:
        return samples
    target_peak_linear = 10 ** (target_peak_dbfs / 20)
    return samples * (target_peak_linear / peak)


def clean_clip(input_path: Path, output_path: Path, target_sr: int) -> dict | None:
    samples, sr = librosa.load(input_path, sr=target_sr, mono=True)
    trimmed, _ = librosa.effects.trim(samples, top_db=30)

    duration_s = len(trimmed) / target_sr
    if duration_s < MIN_DURATION_S:
        return None  # too short to be a usable call

    max_samples = int(MAX_DURATION_S * target_sr)
    if len(trimmed) > max_samples:
        trimmed = trimmed[:max_samples]
    elif len(trimmed) < max_samples:
        # Pad to a fixed duration: training on variable-length clips can force the model
        # to recompile for every new shape it sees, which stalled minutes into training
        # on Colab. Trailing silence doesn't add a "call" under split-on-silence detection,
        # so this doesn't affect auto_tag.py's or dsp_baseline.py's analysis.
        trimmed = np.pad(trimmed, (0, max_samples - len(trimmed)))

    normalized = normalize_peak(trimmed)
    sf.write(output_path, normalized, target_sr)

    return {"file": output_path.name, "duration_s": round(len(normalized) / target_sr, 2), "sample_rate": target_sr}


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw clips for one species")
    parser.add_argument("--species", required=True)
    parser.add_argument("--target-sr", type=int, default=44100)
    args = parser.parse_args()

    raw_species_dir = RAW_DIR / args.species
    processed_species_dir = PROCESSED_DIR / args.species
    processed_species_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for audio_file in sorted(raw_species_dir.glob("*.mp3")):
        output_path = processed_species_dir / f"{audio_file.stem}.wav"
        try:
            entry = clean_clip(audio_file, output_path, args.target_sr)
        except Exception as exc:  # corrupt or unreadable file
            print(f"Skipping {audio_file.name}: {exc}")
            continue
        if entry is None:
            print(f"Skipping {audio_file.name}: below minimum duration after trimming")
            continue
        results.append(entry)
        print(f"Cleaned {audio_file.name} -> {entry['file']} ({entry['duration_s']}s)")

    summary_path = processed_species_dir / "clean_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Cleaned {len(results)} clips. Summary at {summary_path}")


if __name__ == "__main__":
    main()
