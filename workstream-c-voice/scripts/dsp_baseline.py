"""DSP baseline: pitch-shift and re-sequence real recorded calls to match a requested tag set.

Per the team plan: "Generate the same prompts with (a) the base model zero-shot and (b) a DSP
baseline that pitch-shifts and re-sequences real calls. The fine-tune must beat both." This
script builds (b) - no generative model involved, just editing real clips to roughly match a
requested <species> <n=...> <pitch=...> tag, as a floor the LoRA fine-tune has to clear.

The pitch shift is a fixed semitone offset per pitch bin (low/mid/high), not a calibrated
target frequency - good enough as a crude baseline, not a claim of acoustic precision.

Usage:
    python dsp_baseline.py --species roe_deer --n 3 --pitch low --interval 0.5
"""

import argparse
import json
import random
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = SCRIPT_DIR.parent / "data" / "processed"
TAGS_DIR = SCRIPT_DIR.parent / "tags"
BASELINE_DIR = SCRIPT_DIR.parent / "eval" / "dsp_baseline"

PITCH_SHIFT_SEMITONES = {"low": -4, "mid": 0, "high": 4}


def extract_call_segments(samples: np.ndarray, sr: int, top_db: float = 20.0, min_gap_s: float = 0.3) -> list[np.ndarray]:
    """Same split-on-silence logic validated in auto_tag.py (see eval/sanity_checks/)."""
    intervals = librosa.effects.split(samples, top_db=top_db)
    if len(intervals) == 0:
        return []

    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        gap_s = (start - merged[-1][1]) / sr
        if gap_s < min_gap_s:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [samples[s:e] for s, e in merged]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--species", required=True)
    parser.add_argument("--n", type=int, required=True, help="requested call count")
    parser.add_argument("--pitch", choices=["low", "mid", "high"], default="mid")
    parser.add_argument("--interval", type=float, default=0.5, help="seconds of silence between calls")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tags_path = TAGS_DIR / f"{args.species}_tags.json"
    entries = json.loads(tags_path.read_text(encoding="utf-8"))

    rng = random.Random(args.seed)
    candidates = list(entries)
    rng.shuffle(candidates)

    segments = []
    sr_ref = None
    for entry in candidates:
        wav_path = PROCESSED_DIR / args.species / entry["file"]
        samples, sr = librosa.load(wav_path, sr=None, mono=True)
        sr_ref = sr_ref or sr
        segments.extend(extract_call_segments(samples, sr))
        if len(segments) >= args.n:
            break

    if not segments:
        raise SystemExit(f"No call segments found for {args.species} - run clean_audio.py/auto_tag.py first")

    chosen = [segments[i % len(segments)] for i in range(args.n)]
    shift = PITCH_SHIFT_SEMITONES[args.pitch]
    shifted = [librosa.effects.pitch_shift(seg, sr=sr_ref, n_steps=shift) for seg in chosen]

    gap = np.zeros(int(args.interval * sr_ref))
    pieces = []
    for i, seg in enumerate(shifted):
        pieces.append(seg)
        if i < len(shifted) - 1:
            pieces.append(gap)
    output = np.concatenate(pieces)

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = BASELINE_DIR / f"{args.species}_n{args.n}_{args.pitch}_dsp.wav"
    sf.write(out_path, output, sr_ref)
    print(f"<{args.species}> <n={args.n}> <pitch={args.pitch}> -> {out_path} ({len(output) / sr_ref:.2f}s, {len(chosen)} real segments)")


if __name__ == "__main__":
    main()
