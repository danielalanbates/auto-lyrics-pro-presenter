"""What "a track is playing, here" means, independent of who is playing it.

Both playback sources — Spotify over AppleScript and this Mac's own speakers —
report the same shape, so `TimelineDriver` never learns which one it is following.
"""

from dataclasses import dataclass


@dataclass
class NowPlaying:
    track_id: str
    name: str
    artist: str
    album: str
    duration: float   # seconds
    position: float   # seconds
    playing: bool

    @property
    def key(self) -> str:
        return self.track_id or f"{self.artist}|{self.name}"
