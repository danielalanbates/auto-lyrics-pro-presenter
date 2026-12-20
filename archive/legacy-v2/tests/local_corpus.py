"""Find which of this Mac's own music can actually be followed, and how varied it is.

A test corpus assembled from real files rather than from LRCLIB search results:
these are the tracks that will really be played out of the speakers, at their
real durations, so a song that passes here has passed on the audio the room
would hear.

    python -m tests.local_corpus                 # scan, resolve, report
    python -m tests.local_corpus --refresh       # ignore the cache

Writes `workspace/local-corpus.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger  # noqa: E402

from src.local_playback import scan  # noqa: E402
from src.lyrics_source import fetch, to_slides  # noqa: E402

ROOTS = [
    Path.home() / "Music",
    Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/Music",
]
OUT = Path(__file__).resolve().parents[1] / "workspace" / "local-corpus.json"
PAUSE_S = 0.34          # LRCLIB is a free community API; don't hammer it


def _genre(path: Path) -> str:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format_tags=genre",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=15,
        )
        return r.stdout.strip()
    except subprocess.SubprocessError:
        return ""


def build(refresh: bool = False) -> list[dict]:
    cache: dict[str, dict] = {}
    if OUT.exists() and not refresh:
        try:
            cache = {e["path"]: e for e in json.loads(OUT.read_text())}
        except (json.JSONDecodeError, KeyError):
            cache = {}

    tracks = scan(*ROOTS)
    logger.info(f"{len(tracks)} audio files on this Mac")

    entries: list[dict] = []
    for i, t in enumerate(tracks, 1):
        key = str(t.path)
        if key in cache and not refresh:
            entries.append(cache[key])
            continue

        entry = {
            "path": key,
            "name": t.name,
            "artist": t.artist,
            "album": t.album,
            "duration": round(t.duration, 2),
            "genre": _genre(t.path),
            "synced": False,
            "slides": 0,
            "coverage": 0.0,
        }
        if t.duration >= 45:            # skip clips, interludes and voice memos
            try:
                got = fetch(t.name, t.duration, artist_hint=t.artist)
            except Exception as e:      # a corpus scan must not die on one lookup
                logger.warning(f"{t.name}: {e}")
                got = None
            if got and got.synced:
                slides = to_slides(got, song_duration=t.duration)
                if slides:
                    entry["synced"] = True
                    entry["slides"] = len(slides)
                    entry["coverage"] = round(slides[-1].start_s / t.duration, 3)
            time.sleep(PAUSE_S)

        entries.append(entry)
        mark = "✓" if entry["synced"] else "·"
        logger.info(f"[{i:>3}/{len(tracks)}] {mark} {t.artist} — {t.name} "
                    f"({t.duration:.0f}s){' ' + str(entry['slides']) + ' slides' if entry['synced'] else ''}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(entries, indent=2))
    return entries


def report(entries: list[dict]) -> None:
    ok = [e for e in entries if e["synced"]]
    print(f"\n{len(ok)} of {len(entries)} tracks have usable synced lyrics\n")
    by_genre: dict[str, int] = {}
    for e in ok:
        by_genre[e["genre"] or "(untagged)"] = by_genre.get(e["genre"] or "(untagged)", 0) + 1
    print("genres:", ", ".join(f"{g} {n}" for g, n in sorted(by_genre.items(), key=lambda x: -x[1])))
    if ok:
        durs = sorted(e["duration"] for e in ok)
        slides = sorted(e["slides"] for e in ok)
        print(f"duration: {durs[0]:.0f}s – {durs[-1]:.0f}s (median {durs[len(durs) // 2]:.0f}s)")
        print(f"slides:   {slides[0]} – {slides[-1]} (median {slides[len(slides) // 2]})")
    print()
    for e in sorted(ok, key=lambda e: e["duration"]):
        print(f"  {e['duration']:6.0f}s {e['slides']:>3} slides  {e['genre'][:14]:<14} "
              f"{e['artist'][:24]:<24} {e['name'][:40]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    report(build(refresh=args.refresh))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
