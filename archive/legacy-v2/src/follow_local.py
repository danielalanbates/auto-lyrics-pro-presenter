"""AutoLyrics playing the music itself: speakers out, ProPresenter in step.

    python -m src.follow_local "song.m4a"           # one track
    python -m src.follow_local ~/Music --shuffle    # a folder, as a playlist
    python -m src.follow_local song.m4a --dry-run   # show the cues, play nothing

This is the strongest form of the timeline path. AutoLyrics decodes the file,
puts it out of this Mac's speakers and therefore knows the playhead to the
sample — no Spotify, no sign-in, no Automation grant, and no AppleScript round
trip in the poll loop. Slides land where the arithmetic says they should.

The operator presses play once and watches.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Optional

from loguru import logger

from .config import AppConfig
from .deck_loader import DeckLoader
from .local_playback import AUDIO_SUFFIXES, LocalPlayer, PlaybackError, Track, probe, scan
from .propresenter_bridge import ProPresenterBridge
from .section_timing import TimingModel, song_key
from .timeline_driver import TimelineDriver, build_cues

# We own the clock, so polling is arithmetic rather than an AppleScript round
# trip: it can be fast and cheap, and the cue overshoot it leaves behind is
# small enough to stop mattering.
POLL_S = 0.05


def collect(paths: list[str], shuffle: bool = False, limit: Optional[int] = None) -> list[Track]:
    """Everything playable in these paths, as a playlist."""
    tracks: list[Track] = []
    roots: list[str] = []
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            roots.append(str(p))
        elif p.suffix.lower() in AUDIO_SUFFIXES:
            try:
                tracks.append(probe(p))
            except PlaybackError as e:
                logger.warning(str(e))
        else:
            logger.warning(f"not an audio file: {p}")
    if roots:
        tracks.extend(scan(*roots))
    if shuffle:
        random.shuffle(tracks)
    return tracks[:limit] if limit else tracks


def play_track(track: Track, driver: TimelineDriver, player: LocalPlayer) -> bool:
    """Play one track through, driving ProPresenter. True if it was followed."""
    player.play(track)
    try:
        while player.playing:
            driver.tick(player.now_playing())
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        player.stop()
        raise
    finally:
        # Bank what this song taught the timing model before the next one asks.
        driver._finish_track()
        player.stop()
    return bool(driver._cues)


def _dry_run(track: Track, loader: DeckLoader) -> None:
    np_ = _still(track)
    slides = loader.load(np_)
    if not slides:
        return
    model = TimingModel()
    sid = song_key(track.artist, track.name)
    cues = build_cues(slides, model=model, song_id=sid, title=track.name)
    print(f"\n{track.artist} — {track.name}   {track.duration:.0f}s   {len(cues)} cues")
    print(f"word rate {model.word_rate(sid):.2f} w/s   "
          f"PP latency {model.latency.mean * 1000:.0f}ms ({model.latency.n:.0f} samples)\n")
    for c, s in zip(cues, slides):
        print(f"[{c.slide_index:2}] fire {c.fire_at:6.1f}s  (word at {s.start_s:6.1f}s, "
              f"lead {s.start_s - c.fire_at:4.2f}s)  {c.section:<10} {c.display[:44]}")


def _still(track: Track):
    """A NowPlaying for a track that isn't playing yet — for planning only."""
    from .now_playing import NowPlaying
    return NowPlaying(
        track_id=track.key, name=track.name, artist=track.artist, album=track.album,
        duration=track.duration, position=0.0, playing=False,
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="follow_local", description=__doc__)
    ap.add_argument("paths", nargs="+", help="audio files or folders to play")
    ap.add_argument("--dry-run", action="store_true", help="print cues, play nothing")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="max tracks to play")
    ap.add_argument("--no-learn", action="store_true", help="don't update the timing model")
    args = ap.parse_args(argv)

    tracks = collect(args.paths, shuffle=args.shuffle, limit=args.limit)
    if not tracks:
        print("nothing playable in those paths")
        return 1

    if args.dry_run:
        loader = DeckLoader(None, dry_run=True)
        for t in tracks:
            _dry_run(t, loader)
        return 0

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    if not bridge.connect():
        logger.error("ProPresenter unreachable — Settings → Network → Enable Network")
        return 2

    loader = DeckLoader(bridge)
    player = LocalPlayer()
    driver = TimelineDriver(
        bridge, loader.load, poll_s=POLL_S, learn=not args.no_learn,
    )

    logger.info(f"AutoLyrics: {len(tracks)} track(s) — Ctrl-C to stop")
    followed = 0
    try:
        for track in tracks:
            try:
                if play_track(track, driver, player):
                    followed += 1
            except PlaybackError as e:
                logger.warning(f"skipping {track.path.name}: {e}")
    except KeyboardInterrupt:
        logger.info("stopped")
    finally:
        player.stop()

    logger.info(
        f"followed {followed}/{len(tracks)} tracks; "
        f"ProPresenter transition latency {driver.latency.value * 1000:.0f}ms "
        f"over {driver.latency.samples} samples"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
