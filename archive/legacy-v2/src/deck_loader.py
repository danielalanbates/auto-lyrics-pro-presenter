"""Turn "this track is playing" into "ProPresenter has this deck, focused".

Shared by both playback sources, because none of it depends on who is playing
the music: the track's title and exact duration go to LRCLIB, the timed lines
become slides, the slides become a `.pro` deck, and ProPresenter is pointed at
it. What differs between Spotify and local playback is only where the playhead
comes from.
"""

from __future__ import annotations

import hashlib
import time
from typing import Optional

from loguru import logger

from .lyrics_source import LyricSlide, fetch, to_slides
from .now_playing import NowPlaying


def deck_name(np_: NowPlaying, body: str) -> str:
    """Deck name keyed on the CONTENT, not just the song.

    ProPresenter caches a deck's parse by name for its whole session, even
    across the file being deleted. Naming on artist+title alone means that when
    a song resolves to different lyrics than last time — a better LRCLIB entry,
    a different release — ProPresenter serves back the old parse and the screen
    shows the previous words. Hashing the slide text makes a changed deck a
    different name, which is the only thing that reliably invalidates it.
    """
    digest = hashlib.sha1(f"{np_.artist}|{np_.name}|{body}".encode()).hexdigest()[:8]
    return f"AutoLyrics - {np_.name} [{digest}]"


class DeckLoader:
    """Fetch timed lyrics for a track and hand ProPresenter a deck of them."""

    def __init__(self, bridge=None, dry_run: bool = False, index_timeout: float = 30.0):
        self.bridge = bridge
        self.dry_run = dry_run
        self.index_timeout = index_timeout
        self.cache: dict[str, Optional[list[LyricSlide]]] = {}
        self.last_deck: Optional[str] = None

    def load(self, np_: NowPlaying) -> Optional[list[LyricSlide]]:
        if np_.key in self.cache:
            return self.cache[np_.key]

        # The exact release duration is what makes the LRCLIB lookup safe —
        # matching on title alone returns the wrong song with total confidence.
        got = fetch(np_.name, np_.duration, artist_hint=np_.artist)
        if not got or not got.synced:
            logger.warning(
                f"no synced lyrics for '{np_.artist} — {np_.name}' "
                f"({np_.duration:.0f}s) — leaving the screen alone"
            )
            self.cache[np_.key] = None
            return None

        slides = to_slides(got, song_duration=np_.duration)
        if not slides:
            self.cache[np_.key] = None
            return None

        if not self.dry_run and self.bridge is not None:
            if not self._publish(np_, slides):
                self.cache[np_.key] = None
                return None

        self.cache[np_.key] = slides
        return slides

    def _publish(self, np_: NowPlaying, slides: list[LyricSlide]) -> bool:
        from .pro_export import export_song

        body = "\n\n".join(s.text for s in slides)
        name = deck_name(np_, body)
        export_song(name, body)
        deadline = time.time() + self.index_timeout
        uuid = None
        while time.time() < deadline:      # ProPresenter indexes a new .pro asynchronously
            uuid = self.bridge.find_presentation(name)
            if uuid:
                break
            time.sleep(0.5)
        if not uuid:
            logger.error(f"ProPresenter never indexed '{name}'")
            return False
        self.bridge.focus_presentation(uuid)
        self.last_deck = name
        return True
