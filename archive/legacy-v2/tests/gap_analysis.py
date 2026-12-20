"""How much time does a *reactive* matcher actually have?

The listening path reacts: it waits for a window to close, transcribes it, and
only then decides. That costs `hop + transcribe` seconds before the earliest
possible response to a word. If a slide's first word arrives sooner than that
after the cue that predicts it, no amount of matcher tuning can be on time —
the information does not exist yet.

This measures the budget rather than the matcher: across real decks, how far
apart are consecutive slides, and what share of hand-offs are closer together
than the reaction floor?

    python -m tests.gap_analysis --songs 40
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger  # noqa: E402

from src.deck_loader import DeckLoader  # noqa: E402
from src.local_playback import probe  # noqa: E402
from src.now_playing import NowPlaying  # noqa: E402
from tests.listen_replay import usable_songs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, default=40)
    ap.add_argument("--floor", type=float, default=4.6,
                    help="reaction floor: hop + transcribe latency, seconds")
    args = ap.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    gaps: list[float] = []
    per_song = []
    for entry in usable_songs()[:args.songs]:
        try:
            track = probe(entry["path"])
            slides = DeckLoader(None, dry_run=True).load(NowPlaying(
                track.key, track.name, track.artist, track.album,
                track.duration, 0.0, False))
        except Exception:
            continue
        if not slides or len(slides) < 3:
            continue
        g = [slides[i].start_s - slides[i - 1].start_s for i in range(1, len(slides))]
        g = [x for x in g if x > 0]
        if not g:
            continue
        gaps.extend(g)
        tight = sum(1 for x in g if x < args.floor)
        per_song.append((f"{track.artist} — {track.name}", len(slides),
                         round(statistics.median(g), 1), tight, len(g)))

    gaps.sort()
    n = len(gaps)
    tight = sum(1 for x in gaps if x < args.floor)
    print(f"\n{len(per_song)} songs, {n} slide hand-offs\n")
    for name, ns, med, t, tot in per_song[:25]:
        print(f"  {med:5.1f}s median gap  {t:3d}/{tot:3d} under {args.floor}s  "
              f"{ns:3d} slides  {name[:50]}")
    print(f"\n  median gap between slides : {statistics.median(gaps):.1f}s")
    print(f"  10th percentile           : {gaps[int(0.10 * n)]:.1f}s")
    print(f"  25th percentile           : {gaps[int(0.25 * n)]:.1f}s")
    print(f"  hand-offs under {args.floor}s      : {tight}/{n} ({100 * tight / n:.1f}%)")
    print(f"\n  => a reactive matcher is structurally late on {100 * tight / n:.1f}% of slides,")
    print("     no matter how good its transcription or scoring is.")


if __name__ == "__main__":
    main()
