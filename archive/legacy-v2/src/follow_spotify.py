"""AutoLyrics for recorded playback: ProPresenter follows Spotify.

Press play on a playlist. This watches what Spotify is playing, pulls that
track's timestamped lyrics from LRCLIB, builds a ProPresenter deck of the real
words, and fires each slide off the playhead. The operator just watches.

    python -m src.follow_spotify              # follow whatever plays
    python -m src.follow_spotify --once       # stop after the current track
    python -m src.follow_spotify --dry-run    # show the cues, don't drive PP

Nothing is transcribed and nothing is heard: for a recording, the timeline is
known, so the slide change is a lookup. The microphone engine (src/main.py)
remains the path for a live band, where there is no playhead to read.
"""

import sys
import time
from pathlib import Path
from typing import Optional

from loguru import logger

from .config import AppConfig
from .deck_loader import DeckLoader
from .propresenter_bridge import ProPresenterBridge
from .section_timing import TimingModel, song_key
from .spotify_source import NowPlaying, SpotifyError, is_running, launch, now_playing
from .timeline_driver import TimelineDriver, build_cues


def _dry_run(np_: NowPlaying, follower: DeckLoader) -> None:
    slides = follower.load(np_)
    if not slides:
        return
    # Plan through the same learned model the live run uses, so a dry run shows
    # what would actually happen rather than a generic version of it.
    model = TimingModel()
    sid = song_key(np_.artist, np_.name)
    cues = build_cues(slides, model=model, song_id=sid, title=np_.name)
    learned = model.describe(sid)
    print(f"\n{np_.artist} — {np_.name}   {np_.duration:.0f}s   {len(cues)} cues")
    print(f"word rate {model.word_rate(sid):.2f} w/s   "
          f"PP latency {model.latency.mean * 1000:.0f}ms "
          f"({model.latency.n:.0f} samples)\n")
    for c, s in zip(cues, slides):
        print(f"[{c.slide_index:2}] fire {c.fire_at:6.1f}s  (word at {s.start_s:6.1f}s, "
              f"lead {s.start_s - c.fire_at:4.2f}s)  {c.section:<10} {c.display[:44]}")
    if learned:
        print("\nlearned for this song:")
        for line in learned:
            print(f"  {line}")


def main() -> int:
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    dry = "--dry-run" in flags

    if not is_running():
        logger.info("launching Spotify")
        launch()

    try:
        np_ = now_playing()
    except SpotifyError as e:
        logger.error(str(e))
        return 2
    if np_ is None:
        print("Spotify is stopped — press play on a playlist, then run this again.")
        return 1

    bridge = None
    if not dry:
        config = AppConfig()
        bridge = ProPresenterBridge(config.propresenter)
        if not bridge.connect():
            logger.error("ProPresenter unreachable — Settings → Network → Enable Network")
            return 2

    follower = DeckLoader(bridge, dry_run=dry)
    if dry:
        _dry_run(np_, follower)
        return 0

    driver = TimelineDriver(bridge, follower.load)
    logger.info("following Spotify — Ctrl-C to stop")
    first_key = np_.key
    try:
        while True:
            try:
                cur = now_playing()
            except SpotifyError as e:
                logger.warning(str(e))
                time.sleep(1)
                continue
            driver.tick(cur)
            if "--once" in flags and cur is not None and cur.key != first_key:
                logger.info("track changed — stopping (--once)")
                break
            time.sleep(driver.poll_s)
    except KeyboardInterrupt:
        logger.info("stopped")
    logger.info(
        f"ProPresenter transition latency: {driver.latency.value * 1000:.0f}ms "
        f"over {driver.latency.samples} samples"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
