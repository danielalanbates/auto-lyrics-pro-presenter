"""Build a song package: real lyrics on screen, Whisper's mishearing for matching.

One command turns a track name plus its recording into everything the live path
needs:

  1. fetch real lyrics from LRCLIB, with a timestamp on every line
  2. group them into slides and label sections by repetition
  3. transcribe each slide's own audio span to get its matching fingerprint
  4. export a ProPresenter deck carrying the REAL lyrics

The split matters. The engine matches Whisper against Whisper — a fingerprint
of the same audio, garbled the same way — while ProPresenter shows words a
congregation can read. Matching real lyrics against live transcription directly
performs worse, because the reference stops resembling the input.

    python -m src.song_build "Who You Say I Am (Live)"
    python -m src.song_build --all
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from loguru import logger

from .config import AppConfig
from .fingerprint import estimate_offset, fingerprints_from_spans
from .lyrics_source import fetch, to_slides

REPO = Path(__file__).resolve().parent.parent
RECORDINGS = REPO / "tests" / "recordings"
MANIFEST = REPO / "tests" / "live_playlist" / "playlist.json"
SONGS_DIR = REPO / "workspace" / "songs"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60]


@dataclass
class BuiltSlide:
    index: int
    display: str      # real lyrics — what ProPresenter shows
    match: str        # Whisper's rendering — what the engine matches
    section: str
    start_s: float
    end_s: float


@dataclass
class BuiltSong:
    track: str
    artist: str
    duration: float
    offset_s: float = 0.0
    slides: list[BuiltSlide] = field(default_factory=list)

    @property
    def display_lyrics(self) -> str:
        return "\n\n".join(s.display for s in self.slides)

    @property
    def match_lyrics(self) -> str:
        """Deck text for LyricEngine — fingerprint where we have one."""
        return "\n\n".join(s.match or s.display for s in self.slides)

    @property
    def coverage(self) -> float:
        if not self.slides:
            return 0.0
        return sum(1 for s in self.slides if s.match.strip()) / len(self.slides)


def _duration_of(track: str) -> Optional[float]:
    if not MANIFEST.exists():
        return None
    for e in json.loads(MANIFEST.read_text()).get("songs", []):
        if e["track"] == track:
            return float(e.get("duration") or 0)
    return None


def _acoustic_capture(track: str, duration: float) -> Optional[np.ndarray]:
    """Play the recording through the speakers and capture it back off the mic.

    This is the whole ballgame. A fingerprint taken from the stored file is one
    acoustic generation cleaner than anything the live path will ever hear, and
    Whisper garbles the two differently — measured on "Who You Say I Am", the
    same engine and fingerprints scored 16/16 on the stored capture and 2/28 on
    a speakers->mic re-capture of that very file. Fingerprint what we'll hear.
    """
    from tests.harness import SAMPLE_RATE, force_speakers, record, wav_play, wav_stop

    force_speakers()
    played = wav_play(track)
    if played is None:
        logger.error(f"no recording to replay for '{track}'")
        return None
    logger.info(f"capturing {played:.0f}s through speakers -> mic ...")
    try:
        return record(min(played, duration) + 2.0)
    finally:
        wav_stop()


def build(track: str, duration: Optional[float] = None,
          lines_per_slide: int = 2, acoustic: bool = True) -> Optional[BuiltSong]:
    """Fetch lyrics, fingerprint against the recording, return the package.

    `acoustic=True` fingerprints a fresh speakers->mic capture (correct, and
    takes the song's length). `acoustic=False` fingerprints the stored file —
    much faster, but the result only matches audio of that same generation, so
    use it for offline experiments, not for anything that runs live.
    """
    config = AppConfig()
    duration = duration or _duration_of(track)
    if not duration:
        logger.error(f"no duration known for '{track}' — cannot match a release safely")
        return None

    wav = RECORDINGS / f"{slug(track)}.wav"
    if not wav.exists():
        logger.error(f"no recording at {wav}")
        return None

    got = fetch(track, duration)
    if not got:
        return None
    if not got.synced:
        logger.error(
            f"'{track}': LRCLIB has only unsynced lyrics — no timestamps to cut slides on"
        )
        return None

    slides = to_slides(got, lines_per_slide=lines_per_slide, song_duration=duration)

    if acoustic:
        from tests.harness import SAMPLE_RATE

        audio, sr = _acoustic_capture(track, duration), SAMPLE_RATE
        if audio is None:
            return None
    else:
        audio, sr = sf.read(str(wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

    spans = [(s.text, s.section, s.start_s, s.end_s) for s in slides]
    offset = estimate_offset(audio, sr, spans, config.whisper)
    fps = fingerprints_from_spans(audio, sr, spans, config.whisper, offset_s=offset)

    song = BuiltSong(
        track=track, artist=got.artist, duration=duration, offset_s=offset,
        slides=[
            BuiltSlide(f.index, f.display_text, f.match_text, f.section, f.start_s, f.end_s)
            for f in fps
        ],
    )
    logger.info(
        f"built '{track}': {len(song.slides)} slides, "
        f"{song.coverage * 100:.0f}% fingerprinted, offset {offset:+.1f}s"
    )
    return song


def save(song: BuiltSong) -> Path:
    SONGS_DIR.mkdir(parents=True, exist_ok=True)
    path = SONGS_DIR / f"{slug(song.track)}.json"
    path.write_text(json.dumps(asdict(song), indent=1))
    return path


def load(track: str) -> Optional[BuiltSong]:
    path = SONGS_DIR / f"{slug(track)}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    d["slides"] = [BuiltSlide(**s) for s in d["slides"]]
    return BuiltSong(**d)


def export_to_propresenter(song: BuiltSong) -> str:
    """Write a .pro deck holding the REAL lyrics; returns the deck name.

    Content-hashed name: ProPresenter caches a deck's parse by name for the
    whole session, even across file deletion, so edited lyrics need a new name.
    """
    import hashlib

    from .pro_export import export_song

    digest = hashlib.sha1(song.display_lyrics.encode()).hexdigest()[:6]
    name = f"AutoLyrics - {song.track} [{digest}]"
    export_song(name, song.display_lyrics)
    return name


def _main():
    import sys

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}

    if "--all" in flags:
        tracks = [e["track"] for e in json.loads(MANIFEST.read_text())["songs"]]
    elif args:
        tracks = [args[0]]
    else:
        raise SystemExit('usage: python -m src.song_build "Track Name" [--export]')

    ok = 0
    for track in tracks:
        song = build(track, acoustic="--fast" not in flags)
        if not song:
            print(f"SKIP  {track}")
            continue
        save(song)
        ok += 1
        line = f"OK    {track}  {len(song.slides)} slides  {song.coverage*100:3.0f}% fingerprinted"
        if "--export" in flags:
            line += f"  -> {export_to_propresenter(song)}"
        print(line)
    print(f"\n{ok}/{len(tracks)} songs built")


if __name__ == "__main__":
    _main()
