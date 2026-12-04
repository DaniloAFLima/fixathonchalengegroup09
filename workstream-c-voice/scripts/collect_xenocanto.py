"""Download animal call recordings from the Xeno-canto API for Workstream C.

Xeno-canto opened its catalogue to land mammals in early 2025, alongside birds, bats,
frogs and grasshoppers. This script queries by scientific name, downloads the audio
files into data/raw/{species}/, and writes a metadata.json per species recording the
source URL, license and call type so we can credit recordings and filter by type later.

Since October 2025, Xeno-canto API v3 requires an API key. Register (free, needs a
verified email) at https://xeno-canto.org/account and pass the key via --api-key or
the XC_API_KEY environment variable.

Since November 2026, every request must include a User-Agent header, or the bot
protection blocks it. We also filter on grp:"land mammals" to avoid cross-taxon
false positives (e.g. a shared specific epithet with a frog or bat).

Restricted species have their 'file' field redacted (set to "restricted_species"
instead of a URL) to protect sensitive locations; these are skipped.

Usage:
    python collect_xenocanto.py --species roe_deer --scientific-name "Capreolus capreolus" --limit 50 --api-key YOUR_KEY
"""

import argparse
import json
import os
import time
from pathlib import Path

import requests

API_URL = "https://xeno-canto.org/api/3/recordings"
USER_AGENT = "FixathonGothenburg2026-WorkstreamC/1.0 (contact: team9-fixathon)"
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_RAW_DIR = SCRIPT_DIR.parent / "data" / "raw"


def fetch_recordings(scientific_name: str, limit: int, api_key: str) -> list[dict]:
    recordings: list[dict] = []
    page = 1
    headers = {"User-Agent": USER_AGENT}
    while len(recordings) < limit:
        params = {
            "query": f'sp:"{scientific_name}" grp:"land mammals"',
            "per_page": 500,
            "page": page,
            "key": api_key,
        }
        response = requests.get(API_URL, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        payload = response.json()
        page_recordings = payload.get("recordings", [])
        if not page_recordings:
            break
        recordings.extend(page_recordings)
        if page >= int(payload.get("numPages", 1)):
            break
        page += 1
        time.sleep(1)  # be polite to the API
    return recordings[:limit]


def download_recording(recording: dict, species_dir: Path) -> dict | None:
    file_url = recording.get("file")
    if not file_url or not file_url.startswith("http"):
        return None  # missing or redacted (restricted species)
    recording_id = recording["id"]
    audio_path = species_dir / f"{recording_id}.mp3"
    response = requests.get(file_url, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    audio_path.write_bytes(response.content)
    return {
        "id": recording_id,
        "file": audio_path.name,
        "type": recording.get("type"),
        "license": recording.get("lic"),
        "quality": recording.get("q"),
        "length": recording.get("length"),  # "MM:SS" string, not seconds
        "source_url": recording.get("url"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Xeno-canto recordings for one species")
    parser.add_argument("--species", required=True, help="Folder name, e.g. roe_deer")
    parser.add_argument("--scientific-name", required=True, help='e.g. "Capreolus capreolus"')
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--api-key", default=os.environ.get("XC_API_KEY"),
                         help="Xeno-canto API key (or set XC_API_KEY env var)")
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit(
            "Missing API key. Register at https://xeno-canto.org/account and pass "
            "--api-key YOUR_KEY or set the XC_API_KEY environment variable."
        )

    species_dir = DATA_RAW_DIR / args.species
    species_dir.mkdir(parents=True, exist_ok=True)

    recordings = fetch_recordings(args.scientific_name, args.limit, args.api_key)
    print(f"Found {len(recordings)} recordings for {args.scientific_name}")

    metadata = []
    for recording in recordings:
        entry = download_recording(recording, species_dir)
        if entry:
            metadata.append(entry)
            print(f"Downloaded {entry['file']} (license: {entry['license']})")

    metadata_path = species_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved metadata for {len(metadata)} clips to {metadata_path}")


if __name__ == "__main__":
    main()
