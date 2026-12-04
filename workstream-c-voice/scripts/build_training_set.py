"""Assemble the audiyo LoRA fine-tune training folder from cleaned clips + auto-tag captions.

audiyo expects a flat folder of paired files with matching basenames:
    my_data/rain.wav
    my_data/rain.txt
(https://github.com/TeamAudiyo/Audiyo)

This copies every clip listed in tags/{species}_tags.json from data/processed/{species}/ into
one combined folder, renamed to "{species}_{recording_id}" to avoid basename collisions across
species (Xeno-canto and Freesound IDs are not namespaced against each other), and writes the
tag caption as the matching .txt file.

Usage:
    python build_training_set.py
    python build_training_set.py --species roe_deer moose
"""

import argparse
import shutil
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = SCRIPT_DIR.parent / "data" / "processed"
TAGS_DIR = SCRIPT_DIR.parent / "tags"
TRAINING_DIR = SCRIPT_DIR.parent / "training_data"

ALL_SPECIES = ["roe_deer", "wolf", "wild_boar", "lynx", "moose"]


def build_for_species(species: str) -> int:
    tags_path = TAGS_DIR / f"{species}_tags.json"
    if not tags_path.exists():
        print(f"Skipping {species}: no {tags_path.name} (run auto_tag.py first)")
        return 0

    import json

    entries = json.loads(tags_path.read_text(encoding="utf-8"))
    count = 0
    for entry in entries:
        src_wav = PROCESSED_DIR / species / entry["file"]
        if not src_wav.exists():
            print(f"Skipping {entry['file']}: not found in data/processed/{species}/")
            continue

        stem = f"{species}_{src_wav.stem}"
        shutil.copy2(src_wav, TRAINING_DIR / f"{stem}.wav")
        (TRAINING_DIR / f"{stem}.txt").write_text(entry["tags"], encoding="utf-8")
        count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the combined audiyo training folder")
    parser.add_argument("--species", nargs="+", default=ALL_SPECIES, choices=ALL_SPECIES)
    args = parser.parse_args()

    TRAINING_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    for species in args.species:
        n = build_for_species(species)
        print(f"{species}: {n} clips")
        total += n

    print(f"\nTotal: {total} wav/txt pairs in {TRAINING_DIR}")


if __name__ == "__main__":
    main()
