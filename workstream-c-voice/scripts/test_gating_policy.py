"""System confidence test: Monte Carlo validation of the two-tier audio confidence gate.

Validates the design decision from the pipeline docs (see detections.json schema:
audio_detection.sustained, driver_alert.gated_by) before any classifier is trained: does
requiring sustained high confidence plus a cheap visual quick-check actually cut the rate of
driver-facing false alerts, and at what cost in recall/latency?

Naive policy: driver alert fires on the first window where confidence crosses a threshold.
Two-tier policy: confidence must stay above a threshold for N consecutive windows (sustained),
and each window in that state rolls an independent visual quick-check before the driver alert
fires.

Validated operating point (2026-12-04, illustrative assumptions - see below):
--sustain-windows 2 --sustain-threshold 0.6 cuts the false alert rate by ~99.8% (0.249 -> 0.001)
versus the naive policy, for a recall cost of only -0.003 (0.997) and +1.5s latency. The earlier
--sustain-windows 3 --sustain-threshold 0.75 draft was too strict: it dropped recall to 0.425
because normal classifier confidence noise breaks a 3-window streak at that height too often.
These are now the script's defaults.

Assumptions (all overridable via CLI) are illustrative, not measured - there is no trained
classifier yet. Re-run this confidence test with --tp-conf-mean/--fp-conf-mean etc. set to real
validation numbers once auto_tag.py / a classifier exist, and re-tune --sustain-windows /
--sustain-threshold against real data before trusting this operating point in the field.

Usage:
    python test_gating_policy.py
    python test_gating_policy.py --n-scenes 20000 --visual-fp-rate 0.2
"""

import argparse
from dataclasses import dataclass

import numpy as np


@dataclass
class Scene:
    confidences: np.ndarray  # one value per audio window, in [0, 1]
    animal_present: bool


def simulate_scene(rng: np.random.Generator, args: argparse.Namespace) -> Scene:
    n_windows = int(round(args.scene_duration_s / args.window_s))
    animal_present = rng.random() < args.p_animal_present

    conf = np.clip(rng.normal(args.fp_conf_mean, args.fp_conf_std, n_windows), 0.0, 1.0)
    spikes = rng.random(n_windows) < args.fp_spike_rate
    conf[spikes] = np.clip(rng.normal(args.spike_conf_mean, args.spike_conf_std, spikes.sum()), 0.0, 1.0)

    if animal_present:
        event_len = min(n_windows, max(1, int(round(args.event_duration_s / args.window_s))))
        start = rng.integers(0, n_windows - event_len + 1)
        conf[start : start + event_len] = np.clip(
            rng.normal(args.tp_conf_mean, args.tp_conf_std, event_len), 0.0, 1.0
        )

    return Scene(confidences=conf, animal_present=animal_present)


def run_naive_policy(scene: Scene, args: argparse.Namespace) -> int | None:
    hits = np.where(scene.confidences > args.naive_threshold)[0]
    return int(hits[0]) if len(hits) else None


def run_two_tier_policy(scene: Scene, rng: np.random.Generator, args: argparse.Namespace) -> int | None:
    run_length = 0
    for i, c in enumerate(scene.confidences):
        run_length = run_length + 1 if c > args.sustain_threshold else 0
        if run_length < args.sustain_windows:
            continue
        visual_tp_rate = args.visual_tp_rate if scene.animal_present else args.visual_fp_rate
        if rng.random() < visual_tp_rate:
            return i
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-scenes", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-s", type=float, default=1.0)
    parser.add_argument("--scene-duration-s", type=float, default=15.0)
    parser.add_argument("--event-duration-s", type=float, default=6.0, help="how long the animal call lasts within a positive scene")
    parser.add_argument("--p-animal-present", type=float, default=0.3)

    parser.add_argument("--tp-conf-mean", type=float, default=0.78, help="classifier confidence while a real call is happening")
    parser.add_argument("--tp-conf-std", type=float, default=0.12)
    parser.add_argument("--fp-conf-mean", type=float, default=0.15, help="classifier confidence on plain background")
    parser.add_argument("--fp-conf-std", type=float, default=0.10)
    parser.add_argument("--fp-spike-rate", type=float, default=0.03, help="probability per window of a noise spike (bird, branch snap, wind gust)")
    parser.add_argument("--spike-conf-mean", type=float, default=0.65, help="classifier confidence during a noise spike")
    parser.add_argument("--spike-conf-std", type=float, default=0.15)

    parser.add_argument("--naive-threshold", type=float, default=0.6)
    parser.add_argument("--sustain-threshold", type=float, default=0.6)
    parser.add_argument("--sustain-windows", type=int, default=2)
    parser.add_argument("--visual-tp-rate", type=float, default=0.9, help="P(visual quick-check confirms | animal really present)")
    parser.add_argument("--visual-fp-rate", type=float, default=0.1, help="P(visual quick-check falsely confirms | nothing present)")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    scenes = [simulate_scene(rng, args) for _ in range(args.n_scenes)]

    def summarize(name: str, latencies: list[int | None]):
        present = [s.animal_present for s in scenes]
        fired = [lat is not None for lat in latencies]

        n_present = sum(present)
        n_absent = len(scenes) - n_present
        hits_on_present = sum(f for f, p in zip(fired, present) if p)
        fires_on_absent = sum(f for f, p in zip(fired, present) if not p)

        recall = hits_on_present / n_present if n_present else float("nan")
        false_alert_rate = fires_on_absent / n_absent if n_absent else float("nan")
        tp_latencies = [lat * args.window_s for lat, p, f in zip(latencies, present, fired) if p and f]
        mean_latency = sum(tp_latencies) / len(tp_latencies) if tp_latencies else float("nan")

        print(f"\n{name}")
        print(f"  recall (animal present, alert fired):   {recall:.3f}  ({hits_on_present}/{n_present})")
        print(f"  false alert rate (nothing present):     {false_alert_rate:.3f}  ({fires_on_absent}/{n_absent})")
        print(f"  mean latency to alert, true positives:  {mean_latency:.2f}s")
        return false_alert_rate, recall

    naive_latencies = [run_naive_policy(s, args) for s in scenes]
    two_tier_latencies = [run_two_tier_policy(s, rng, args) for s in scenes]

    print(f"Simulated {args.n_scenes} scenes ({args.p_animal_present:.0%} with a real animal event)")
    naive_fa, naive_recall = summarize("Naive policy (single-window threshold -> driver alert)", naive_latencies)
    gated_fa, gated_recall = summarize("Two-tier policy (sustained confidence + visual quick-check -> driver alert)", two_tier_latencies)

    if naive_fa > 0:
        print(f"\nFalse alert rate reduced by {1 - gated_fa / naive_fa:.1%}; recall change: {gated_recall - naive_recall:+.3f}")


if __name__ == "__main__":
    main()
