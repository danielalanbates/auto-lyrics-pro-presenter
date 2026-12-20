"""Play the music ourselves, out of this Mac's speakers, and own the clock.

Reading someone else's playhead — Spotify's — costs an AppleScript round trip
per poll, needs an Automation grant, needs the user signed in, and reports a
position quantised to whatever the other app felt like telling us. Playing the
file ourselves removes all four problems at once and replaces the estimate with
arithmetic: we know which sample is at the speaker, because we put it there.

    player = LocalPlayer()
    player.play(probe("song.m4a"))
    player.now_playing().position      # seconds, sample-accurate

The playhead is anchored to the audio device's own DAC clock rather than to
wall time. Wall time drifts against the sound card over a five-minute song, and
a slide cue that is a beat late is exactly the failure this project exists to
avoid.
"""

from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
from loguru import logger

from .now_playing import NowPlaying

AUDIO_SUFFIXES = {".m4a", ".mp3", ".wav", ".aiff", ".aif", ".flac", ".m4b", ".aac", ".ogg"}
SAMPLE_RATE = 44100
CHANNELS = 2
BLOCKSIZE = 1024


class PlaybackError(RuntimeError):
    pass


@dataclass
class Track:
    path: Path
    name: str
    artist: str
    album: str
    duration: float

    @property
    def key(self) -> str:
        return str(self.path)


# --------------------------------------------------------------------- probing


def _ffprobe(path: Path) -> Optional[dict]:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0:
            return json.loads(r.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError, FileNotFoundError):
        pass
    return None


def _mdls(path: Path) -> dict:
    """Spotlight's view of the file — present on every Mac, no dependencies."""
    keys = ["kMDItemTitle", "kMDItemAuthors", "kMDItemAlbum", "kMDItemDurationSeconds"]
    r = subprocess.run(
        ["mdls", *sum([["-name", k] for k in keys], []), "-raw", str(path)],
        capture_output=True, text=True, timeout=20,
    )
    parts = r.stdout.split("\0") if "\0" in r.stdout else r.stdout.splitlines()
    out: dict = {}
    for key, val in zip(keys, parts):
        val = val.strip()
        if val and val != "(null)":
            out[key] = val
    return out


def probe(path: str | Path) -> Track:
    """Read a track's identity and exact duration off the file itself.

    Duration matters more than it looks: LRCLIB is matched on duration, and
    matching on title returns the wrong song with total confidence.
    """
    path = Path(path)
    if not path.exists():
        raise PlaybackError(f"no such file: {path}")

    name = artist = album = ""
    duration = 0.0

    info = _ffprobe(path)
    if info:
        tags = {k.lower(): v for k, v in (info.get("format", {}).get("tags") or {}).items()}
        for stream in info.get("streams", []):
            if stream.get("codec_type") == "audio":
                tags.update({k.lower(): v for k, v in (stream.get("tags") or {}).items()})
        name = tags.get("title", "")
        artist = tags.get("artist", "") or tags.get("album_artist", "")
        album = tags.get("album", "")
        try:
            duration = float(info.get("format", {}).get("duration", 0.0))
        except (TypeError, ValueError):
            duration = 0.0

    if not (name and artist and duration):
        md = _mdls(path)
        name = name or md.get("kMDItemTitle", "")
        artist = artist or md.get("kMDItemAuthors", "")
        album = album or md.get("kMDItemAlbum", "")
        if not duration:
            try:
                duration = float(md.get("kMDItemDurationSeconds", 0.0))
            except (TypeError, ValueError):
                duration = 0.0

    if not name:
        # "07 The Everlasting Muse" -> "The Everlasting Muse": a leading track
        # number is filename bookkeeping, and LRCLIB will not match it.
        stem = path.stem
        head, _, rest = stem.partition(" ")
        name = rest.strip() if head.isdigit() and rest.strip() else stem
    if not artist:
        # .../Artist/Album/07 Track.m4a — the library layout usually knows.
        artist = path.parent.parent.name if path.parent.parent != path.parent else ""

    return Track(path=path, name=name, artist=artist, album=album, duration=duration)


def scan(*roots: str | Path, limit: Optional[int] = None) -> list[Track]:
    """Every playable audio file under these roots, probed."""
    seen: set[Path] = set()
    tracks: list[Track] = []
    for root in roots:
        root = Path(root).expanduser()
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() not in AUDIO_SUFFIXES or p in seen:
                continue
            seen.add(p)
            try:
                tracks.append(probe(p))
            except PlaybackError:
                continue
            if limit and len(tracks) >= limit:
                return tracks
    return tracks


# --------------------------------------------------------------------- decoding


def decode(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Whole file as float32 PCM, (frames, CHANNELS).

    Decoded up front rather than streamed from a pipe: an underrun in the
    callback is a glitch the room hears, and a five-minute song is ~100 MB,
    which this machine will not notice.
    """
    cmd = [
        "ffmpeg", "-v", "quiet", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", str(CHANNELS), "-ar", str(sample_rate), "-",
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise PlaybackError(f"could not decode {path.name}: {r.stderr[-200:].decode(errors='replace')}")
    pcm = np.frombuffer(r.stdout, dtype=np.float32)
    return pcm.reshape(-1, CHANNELS).copy()


# --------------------------------------------------------------------- playback


class LocalPlayer:
    """Plays a track out of the default output device with a known playhead.

    The position is derived from the device's DAC clock: each callback records
    how many frames have been handed over and when they will actually be heard,
    so `position` interpolates against the same clock the speaker is using
    instead of against wall time.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, device: Optional[int | str] = None):
        self.sample_rate = sample_rate
        self.device = device
        self._stream: Optional[sd.OutputStream] = None
        self._audio: Optional[np.ndarray] = None
        self._track: Optional[Track] = None
        self._cursor = 0              # frames handed to the device
        self._anchor_frames = 0       # frames that will have been HEARD at...
        self._anchor_time = 0.0       # ...this point on the stream clock
        self._playing = False
        self._finished = threading.Event()
        self._lock = threading.Lock()

    # -------------------------------------------------------------- internals

    def _callback(self, outdata, frames, time_info, status):
        if status:
            logger.debug(f"audio status: {status}")
        with self._lock:
            audio = self._audio
            start = self._cursor
            if audio is None or start >= len(audio):
                outdata[:] = 0
                self._finished.set()
                raise sd.CallbackStop
            chunk = audio[start:start + frames]
            n = len(chunk)
            outdata[:n] = chunk
            if n < frames:
                outdata[n:] = 0
            self._cursor = start + n
            # The frames in this buffer reach the speaker at outputBufferDacTime;
            # by the END of it, `start + n` frames have been heard.
            self._anchor_frames = start + n
            self._anchor_time = time_info.outputBufferDacTime + n / self.sample_rate
            if n < frames:
                self._finished.set()
                raise sd.CallbackStop

    # ------------------------------------------------------------------- API

    def prepare(self, track: Track) -> None:
        """Decode the track and get the device ready, without making a sound.

        Kept separate from `start` because decoding a five-minute song takes
        long enough to matter: doing it after the timeline has begun would put
        the audio a second or more behind the slides.
        """
        self.stop()
        audio = decode(track.path, self.sample_rate)
        with self._lock:
            self._audio = audio
            self._track = track
            self._cursor = 0
            self._anchor_frames = 0
            self._anchor_time = 0.0
            self._finished.clear()

    def prepare_array(self, audio: np.ndarray, track: Track) -> None:
        """Get an in-memory performance ready, without making a sound.

        The live proving harness plays performances that exist nowhere on disk
        — a song's own audio spliced so the chorus comes round twice, or a
        verse is dropped, or a bar is held — and they have to go out through
        the same DAC-anchored clock a file does, so that `position` means the
        same thing for both and a slide can be scored against the sample that
        actually reached the speaker.

        `audio` is what `decode` produces: float32, (frames, CHANNELS), at this
        player's sample rate. Mono is widened to CHANNELS and other dtypes are
        converted; a different sample rate is the caller's mistake and is not
        guessed at. `track` supplies the name and artist that log lines and
        `now_playing` report; its duration is replaced by the audio's own,
        because a splice changes it.
        """
        self.stop()
        arr = np.asarray(audio)
        if arr.ndim == 1:
            arr = np.repeat(arr[:, None], CHANNELS, axis=1)
        if arr.ndim != 2 or arr.shape[1] != CHANNELS:
            raise PlaybackError(
                f"performance must be (frames, {CHANNELS}), got {arr.shape}")
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        arr = np.ascontiguousarray(arr)
        with self._lock:
            self._audio = arr
            self._track = Track(path=track.path, name=track.name, artist=track.artist,
                                album=track.album,
                                duration=len(arr) / self.sample_rate)
            self._cursor = 0
            self._anchor_frames = 0
            self._anchor_time = 0.0
            self._finished.clear()

    def start(self, at: float = 0.0) -> None:
        """Begin playing a prepared track from `at` seconds in."""
        if self._audio is None or self._track is None:
            raise PlaybackError("nothing prepared")
        with self._lock:
            self._cursor = min(int(max(0.0, at) * self.sample_rate), len(self._audio))
            self._anchor_frames = self._cursor
            self._anchor_time = 0.0
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate, channels=CHANNELS, dtype="float32",
            blocksize=BLOCKSIZE, device=self.device, callback=self._callback,
            finished_callback=self._finished.set,
        )
        self._stream.start()
        self._playing = True
        logger.info(
            f"playing '{self._track.artist} — {self._track.name}' "
            f"({len(self._audio) / self.sample_rate:.0f}s) out of the speakers"
            + (f" from {at:.2f}s" if at else "")
        )

    def play(self, track: Track, start_at: float = 0.0) -> None:
        """Begin playing, blocking only for the decode."""
        self.prepare(track)
        self.start(start_at)

    @property
    def position(self) -> float:
        """Seconds of this track that have actually reached the speaker."""
        with self._lock:
            anchor_frames, anchor_time = self._anchor_frames, self._anchor_time
        pos = anchor_frames / self.sample_rate
        stream = self._stream
        if stream is not None and anchor_time:
            try:
                # How much of that anchor is still sitting in the output buffer.
                ahead = anchor_time - stream.time
            except sd.PortAudioError:
                ahead = 0.0
            if 0.0 < ahead < 5.0:      # a wild value means the clock is unusable
                pos -= ahead
        return max(0.0, pos)

    @property
    def playing(self) -> bool:
        return self._playing and not self._finished.is_set()

    @property
    def track(self) -> Optional[Track]:
        return self._track

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until the track ends. True if it finished."""
        return self._finished.wait(timeout)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except sd.PortAudioError:
                pass
            self._stream = None
        self._playing = False
        with self._lock:
            self._audio = None

    def now_playing(self) -> Optional[NowPlaying]:
        """The shape `TimelineDriver` consumes, backed by our own clock."""
        track = self._track
        if track is None:
            return None
        return NowPlaying(
            track_id=track.key,
            name=track.name,
            artist=track.artist,
            album=track.album,
            duration=track.duration,
            position=self.position,
            playing=self.playing,
        )
