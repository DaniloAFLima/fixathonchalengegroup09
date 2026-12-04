"""Controllability evaluation: does a generated clip actually match its requested tags?

Per the team plan: "ask for n = 1 to 5 calls and three pitch bins; measure count and pitch on
the output; show requested vs measured." This works on any wav files that were generated from a
known request - the DSP baseline (eval/dsp_baseline/, filenames encode the request), the
zero-shot baseline, or the fine-tuned model's output pulled down from Drive.

Pitch is reported as measured median f0 (Hz), not forced into low/mid/high buckets - those
buckets are species-relative percentiles computed per training batch in auto_tag.py, which
doesn't give a fixed Hz threshold to re-apply to new clips. Instead this checks whether
requesting low < mid < high pitch produces f0 in that same relative order (the actual
controllability claim), via a monotonicity check across each species' three requests.

Usage:
    python eval_controllability.py --manifest eval/dsp_baseline_manifest.json
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_DIR = SCRIPT_DIR.parent / "eval"

PITCH_RANK = {"low": 0, "mid": 1, "high": 2}


def count_calls(samples: np.ndarray, sr: int, top_db: float = 20.0, min_gap_s: float = 0.3) -> int:
    """Same split-on-silence approach validated in auto_tag.py (see eval/sanity_checks/)."""
    intervals = librosa.effects.split(samples, top_db=top_db)
    if len(intervals) == 0:
        return 0
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        gap_s = (start - merged[-1][1]) / sr
        if gap_s < min_gap_s:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return len(merged)


def median_f0(samples: np.ndarray, sr: int) -> float:
    f0, voiced_flag, _ = librosa.pyin(samples, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"))
    voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
    return float(np.median(voiced_f0)) if voiced_f0.size > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="JSON list of {file, species, requested_n, requested_pitch}")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))

    rows = []
    for entry in entries:
        wav_path = Path(entry["file"])
        samples, sr = librosa.load(wav_path, sr=None, mono=True)
        measured_n = count_calls(samples, sr)
        measured_f0 = median_f0(samples, sr)
        rows.append({**entry, "measured_n": measured_n, "measured_f0_hz": round(measured_f0, 1)})
        print(
            f"{entry['species']:>10} | requested n={entry['requested_n']:<2} measured n={measured_n:<2} | "
            f"requested pitch={entry.get('requested_pitch', '-'):<4} measured f0={measured_f0:.1f}Hz"
        )

    n_errors = [abs(r["measured_n"] - r["requested_n"]) for r in rows]
    print(f"\nMean absolute error on call count (n): {np.mean(n_errors):.2f}")

    # Monotonicity check: within each species, does low < mid < high pitch produce increasing f0?
    by_species: dict[str, dict[str, float]] = {}
    for r in rows:
        if "requested_pitch" in r:
            by_species.setdefault(r["species"], {})[r["requested_pitch"]] = r["measured_f0_hz"]

    print("\nPitch monotonicity (per species, only meaningful with >=2 pitch bins requested for that species):")
    for species, bins in by_species.items():
        ordered = sorted(bins.items(), key=lambda kv: PITCH_RANK.get(kv[0], -1))
        values = [v for _, v in ordered]
        monotonic = all(a <= b for a, b in zip(values, values[1:])) if len(values) > 1 else None
        print(f"  {species}: {ordered} -> monotonic={monotonic}")


if __name__ == "__main__":
    main()
