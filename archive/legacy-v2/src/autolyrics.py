"""AutoLyrics — ProPresenter advances itself, in time with the music.

    python -m src.autolyrics "song.m4a"          # play it; ProPresenter follows
    python -m src.autolyrics ~/Music/Set --all   # a whole folder, in order
    python -m src.autolyrics "song.m4a" --bake   # only build the deck, play nothing
    python -m src.autolyrics "song.m4a" --plan   # show the cues, touch nothing

The deck AutoLyrics builds carries its own ProPresenter timeline, so the
advancing happens *inside* ProPresenter rather than being driven from outside
it. `--bake` is worth knowing about: it writes the deck and stops, and that deck
will advance itself the next time anyone opens it and presses play — with
AutoLyrics not running at all.

The operator presses play once and watches.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from loguru import logger

from .config import AppConfig
from .deck_loader import DeckLoader
from .follow_local import collect
from .local_playback import LocalPlayer, PlaybackError, Track
from .now_playing import NowPlaying
from .propresenter_bridge import ProPresenterBridge
from .section_timing import TimingModel, song_key
from .timeline_deck import TimelineDeck
from .timeline_driver import build_cues


def _np(track: Track) -> NowPlaying:
    return NowPlaying(track.key, track.name, track.artist, track.album,
                      track.duration, 0.0, False)


def plan(track: Track) -> bool:
    """Print what would happen, without touching ProPresenter or the speakers."""
    slides = LYRICS.load(_np(track))
    if not slides:
        return False
    model = TimingModel()
    sid = song_key(track.artist, track.name)
    cues = build_cues(slides, model=model, song_id=sid, title=track.name)
    print(f"\n{track.artist} — {track.name}   {track.duration:.0f}s   {len(cues)} slides")
    print(f"word rate {model.word_rate(sid):.2f} w/s\n")
    for c, s in zip(cues, slides):
        print(f"[{c.slide_index:2}] fire {c.fire_at:6.1f}s  (first word {s.start_s:6.1f}s, "
              f"lead {s.start_s - c.fire_at:4.2f}s)  {c.section:<10} {c.display[:44]}")
    return True


# Lyrics only — the deck is built by TimelineDeck, not by the loader. Shared so
# a set list that repeats a song doesn't ask LRCLIB for it twice.
LYRICS = DeckLoader(None, dry_run=True)


def run_track(track: Track, bridge: ProPresenterBridge, model: TimingModel,
              player: Optional[LocalPlayer], bake_only: bool = False) -> Optional[object]:
    """Build the self-advancing deck for one track, and optionally play it."""
    slides = LYRICS.load(_np(track))
    if not slides:
        return None

    deck = TimelineDeck(bridge, model)
    if not deck.prepare(track, slides):
        return None
    if bake_only:
        logger.info(
            f"baked '{track.name}' — open it in ProPresenter and press play; "
            f"it advances itself"
        )
        return deck
    return deck.run(player, track)


def summarise(reports: list) -> None:
    from .timeline_deck import Report

    reports = [r for r in reports if isinstance(r, Report)]
    if not reports:
        return
    print("\n" + "=" * 72)
    clean = 0
    for r in reports:
        leads = r.leads()
        late = r.late()
        ok = r.completed and not late and len(r.fired) == r.slides
        clean += bool(ok)
        med = sorted(leads)[len(leads) // 2] if leads else 0.0
        print(f"{'PASS' if ok else 'FAIL'}  {r.track[:44]:<44} "
              f"{len(r.fired):>3}/{r.slides:<3} slides  "
              f"median lead {med:5.2f}s  tightest {min(leads, default=0):5.2f}s  "
              f"sync {r.sync_offset * 1000:+.0f}ms  drift {r.max_drift * 1000:.0f}ms"
              + (f"  LATE: {late}" if late else ""))
    print(f"\n{clean}/{len(reports)} songs with every slide live before its first word")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="autolyrics", description=__doc__)
    ap.add_argument("paths", nargs="+", help="audio files or folders")
    ap.add_argument("--bake", action="store_true",
                    help="write self-advancing decks and stop; play nothing")
    ap.add_argument("--plan", action="store_true", help="print the cues and stop")
    ap.add_argument("--all", action="store_true", help="play every track found")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--no-learn", action="store_true")
    args = ap.parse_args(argv)

    tracks = collect(args.paths, shuffle=args.shuffle,
                     limit=args.limit or (None if args.all else 1))
    if not tracks:
        print("nothing playable in those paths")
        return 1

    if args.plan:
        for t in tracks:
            plan(t)
        return 0

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    if not bridge.connect():
        logger.error("ProPresenter unreachable — Settings → Network → Enable Network")
        return 2

    model = TimingModel()
    player = None if args.bake else LocalPlayer()
    reports = []
    try:
        for track in tracks:
            try:
                got = run_track(track, bridge, model, player, bake_only=args.bake)
                if got is not None:
                    reports.append(got)
            except PlaybackError as e:
                logger.warning(f"skipping {track.path.name}: {e}")
    except KeyboardInterrupt:
        logger.info("stopped")
    finally:
        if player is not None:
            player.stop()

    if not args.bake:
        summarise(reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
