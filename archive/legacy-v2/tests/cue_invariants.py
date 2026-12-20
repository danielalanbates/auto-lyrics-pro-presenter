"""Check the cue arithmetic on every song in the corpus, not just the played ones.

Playing a song out loud is the honest test, and it costs four minutes a song.
This is the other half: the properties that must hold for *every* song, checked
on all of them in about a minute, so a rule that breaks on the 40th song is not
waiting for someone to happen to play it.

    python -m tests.cue_invariants

Nothing is played and ProPresenter is not touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger  # noqa: E402

from src.deck_loader import DeckLoader  # noqa: E402
from src.now_playing import NowPlaying  # noqa: E402
from src.section_timing import MIN_LEAD, TimingModel, song_key  # noqa: E402
from src.timeline_driver import DEFAULT_MIN_DISPLAY, build_cues  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "workspace" / "local-corpus.json"
EPS = 1e-6


def failures(entry: dict, slides, cues) -> list[str]:
    bad: list[str] = []
    times = [c.fire_at for c in cues]

    if len(cues) != len(slides):
        bad.append(f"{len(cues)} cues for {len(slides)} slides")
    if times and abs(times[0]) > EPS:
        bad.append(f"first cue at {times[0]:.2f}s, not 0")

    for i in range(1, len(times)):
        if times[i] <= times[i - 1] + EPS:
            bad.append(f"cue {i} not after cue {i-1} ({times[i]:.2f} <= {times[i-1]:.2f})")
            break

    for i, (c, s) in enumerate(zip(cues, slides)):
        # The whole point: a slide is on screen before its own first word.
        if c.fire_at > s.start_s + EPS:
            bad.append(f"cue {i} fires {c.fire_at - s.start_s:.2f}s AFTER its first word")
            break
        if i and c.fire_at > s.start_s - MIN_LEAD + EPS:
            bad.append(f"cue {i} has only {s.start_s - c.fire_at:.2f}s lead (min {MIN_LEAD})")
            break

    for i in range(1, len(times)):
        room = slides[i].start_s - times[i - 1]
        held = times[i] - times[i - 1]
        # A slide may be shown briefly only when the lyrics themselves are that
        # tight — holding it longer would then show it late instead.
        if held < DEFAULT_MIN_DISPLAY - EPS and room >= DEFAULT_MIN_DISPLAY:
            bad.append(f"slide {i-1} shown for only {held:.2f}s with {room:.2f}s available")
            break

    if times and times[-1] > entry["duration"] + EPS:
        bad.append(f"last cue at {times[-1]:.1f}s, past the {entry['duration']:.0f}s track")
    if any(t < -EPS for t in times):
        bad.append("a cue before zero")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from tests.timeline_playback import load_corpus
    entries = load_corpus()[: args.limit]
    loader = DeckLoader(None, dry_run=True)
    model = TimingModel()

    checked = skipped = 0
    broken: list[tuple[str, list[str]]] = []
    total_slides = 0
    for e in entries:
        np_ = NowPlaying(e["path"], e["name"], e["artist"], e["album"],
                         e["duration"], 0.0, False)
        slides = loader.load(np_)
        if not slides:
            skipped += 1
            continue
        cues = build_cues(slides, pp_latency=0.0, model=model,
                          song_id=song_key(e["artist"], e["name"]), title=e["name"])
        bad = failures(e, slides, cues)
        checked += 1
        total_slides += len(slides)
        if bad:
            broken.append((f"{e['artist']} — {e['name']}", bad))
            logger.warning(f"{e['artist']} — {e['name']}: {bad[0]}")

    print("\n" + "=" * 72)
    print(f"{checked} songs / {total_slides} slides checked, {skipped} skipped (no lyrics)")
    if broken:
        print(f"\n{len(broken)} songs break an invariant:")
        for name, bad in broken:
            print(f"  {name}")
            for b in bad:
                print(f"      {b}")
    else:
        print("\nevery cue: in order, before its own first word, never a flash, "
              "never past the track")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
