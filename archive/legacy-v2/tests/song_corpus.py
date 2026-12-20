"""Assemble a varied corpus of real worship songs to test against.

Pulled from LRCLIB itself, which gives the one thing a corpus needs and a
hand-written list can't: a trustworthy duration per release. Duration is what
makes the lyric lookup safe, so a corpus without it would test the pipeline
against songs it could never confidently match in the first place.

    python -m tests.song_corpus            # build/refresh workspace/corpus.json
    python -m tests.song_corpus --show
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from loguru import logger

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.lyrics_source import USER_AGENT, _sync_covers, parse_lrc  # noqa: E402

CORPUS = REPO / "workspace" / "corpus.json"

# Deliberately varied: hymns, modern anthems, gospel, quiet ballads, long live
# cuts. Uniform material would hide the failures that matter — a 40-second
# instrumental bridge, a one-line slide, a song that repeats one phrase 30 times.
QUERIES = [
    "Hillsong Worship", "Phil Wickham", "Chris Tomlin", "Elevation Worship",
    "Bethel Music", "Passion worship", "Jesus Culture", "Maverick City Music",
    "North Point Worship", "Vertical Worship", "Cory Asbury", "Brandon Lake",
    "Matt Redman", "Kari Jobe", "Housefires", "All Sons and Daughters",
    "Shane and Shane hymn", "Keith Getty hymn", "CityAlight", "Sovereign Grace Music",
    "Amazing Grace hymn", "How Great Thou Art", "It Is Well hymn", "Great Is Thy Faithfulness",
    "Tasha Cobbs", "Travis Greene gospel", "Israel Houghton", "Hezekiah Walker",
]


def _api(path: str, **params):
    url = "https://lrclib.net/api/" + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.load(r)


def build(limit: int = 140) -> list[dict]:
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for q in QUERIES:
        if len(out) >= limit:
            break
        try:
            hits = _api("search", q=q)
        except Exception as e:
            logger.warning(f"search '{q}' failed: {e}")
            continue
        for h in hits if isinstance(hits, list) else []:
            name, artist = (h.get("trackName") or "").strip(), (h.get("artistName") or "").strip()
            dur = float(h.get("duration") or 0)
            synced = h.get("syncedLyrics") or ""
            key = (name.lower(), artist.lower())
            if not name or not artist or key in seen:
                continue
            # Only songs we could actually drive: real timestamps spanning the
            # track, and long enough to have structure worth testing.
            if dur < 90 or not _sync_covers(synced, dur):
                continue
            lines = parse_lrc(synced)
            if len(lines) < 8:
                continue
            seen.add(key)
            out.append({"track": name, "artist": artist, "duration": dur,
                        "lines": len(lines)})
            if len(out) >= limit:
                break
        time.sleep(0.4)
    return out


def load() -> list[dict]:
    if not CORPUS.exists():
        raise SystemExit("no corpus — run: python -m tests.song_corpus")
    return json.loads(CORPUS.read_text())


def _main():
    if "--show" in sys.argv:
        songs = load()
        for i, s in enumerate(songs):
            print(f"{i:3} {s['artist'][:26]:28} {s['track'][:40]:42} "
                  f"{s['duration']:6.0f}s {s['lines']:4} lines")
        print(f"\n{len(songs)} songs")
        return
    songs = build()
    CORPUS.parent.mkdir(parents=True, exist_ok=True)
    CORPUS.write_text(json.dumps(songs, indent=1))
    print(f"{len(songs)} songs -> {CORPUS}")
    durs = sorted(s["duration"] for s in songs)
    if durs:
        print(f"duration {durs[0]:.0f}s .. {durs[-1]:.0f}s "
              f"(median {durs[len(durs)//2]:.0f}s)")


if __name__ == "__main__":
    _main()
