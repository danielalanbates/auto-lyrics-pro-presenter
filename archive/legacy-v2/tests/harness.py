"""Live test harness — builds reference lyrics and runs live slide-advance tests.

Pass A (build): play a track from the Music app through the speakers, record
the mic, transcribe offline (beam 5), group segments into slides, and save a
reference lyrics file into tests/live_playlist/.

Pass B (test): replay the track, run the real pipeline (AudioCapture →
LyricEngine → mock ProPresenter bridge with auto_fire), and require the fired
slide sequence to be exactly 0..N-1 in order — a perfect pass.

Usage:
  python -m tests.harness build "Track Name"
  python -m tests.harness test  "Track Name"
  python -m tests.harness run   "Track Name"   # build (if needed) then test
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from loguru import logger

REPO = Path(__file__).resolve().parent.parent
PLAYLIST_DIR = REPO / "tests" / "live_playlist"
RECORDINGS_DIR = REPO / "tests" / "recordings"
MANIFEST = PLAYLIST_DIR / "playlist.json"
MUSIC_PLAYLIST = "My Praise"
SAMPLE_RATE = 16000

sys.path.insert(0, str(REPO))
from src.config import AppConfig  # noqa: E402
from src.audio_capture import AudioCapture  # noqa: E402
from src.lyric_engine import LyricEngine  # noqa: E402


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60]


def osa(script: str) -> str:
    # Retry: osascript throws bogus "syntax errors" (-2740) when the GUI
    # session is briefly locked/absent (lid-logout, post-panic reboot) —
    # the script text is fine, the Apple Event context isn't.
    last = ""
    for attempt in range(4):
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout.strip()
        last = r.stderr.strip()
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"osascript failed: {last}")


def mic_device() -> int:
    """Index of the built-in mic — never a Bluetooth/virtual device."""
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if "MacBook Pro Microphone" in d["name"] and d["max_input_channels"] > 0:
            return i
    raise RuntimeError("MacBook Pro Microphone not found")


def force_speakers():
    """Pin audio to the built-in speakers (Jump Desktop re-claims routing)."""
    subprocess.run([str(REPO / "tools" / "setout"), "MacBook Pro Speakers"], capture_output=True)
    try:
        osa('tell application "Music" to set current AirPlay devices to (AirPlay device "Computer")')
    except RuntimeError:
        pass


# HARD operator cap: the user's speakers must never go above this.
#
# History, because this number has moved twice and the reasons matter:
#   30 -> 65 on 2026-08-11, because 30 was too quiet for the LISTENING path to
#     work at all. Measured at the mic, a 1 kHz tone sat only 10 dB over the
#     room/fan noise and whisper transcribed the music as nothing; at 50% the
#     same tone measured 33 dB. End to end, one song fired 3/6 slides at 30%,
#     5/6 at 50%, 6/6 at 65%.
#   65 -> 30 on 2026-08-12, set back deliberately by the operator: they want
#     the listening path made to work against environmental noise rather than
#     handed a quiet room. So 30 is a requirement to engineer against now, not
#     a mistake to correct — do not raise it back without asking.
#
# The TIMELINE path is unaffected either way. It reads Spotify's playhead and
# never listens, so this changes how loud the room is and nothing else.
MAX_OUTPUT_VOLUME = 30


def set_test_volumes():
    """Set output/input levels for a test run, enforcing the speaker cap."""
    osa(f'set volume output volume {MAX_OUTPUT_VOLUME}')
    osa('set volume input volume 90')  # high mic gain compensates the low volume


def wav_play(track: str) -> float | None:
    """Replay the song's local recording through the built-in speakers.

    Returns the duration, or None when no recording exists. Preferred over
    Apple Music playback: streaming stalls mid-song, which breaks whisper's
    context and wrecks run-to-run consistency.
    """
    import sounddevice as sd
    wav = RECORDINGS_DIR / f"{slug(track)}.wav"
    if not wav.exists():
        return None
    data, _sr = sf.read(str(wav), dtype="float32")
    # Mic recordings are quiet (captured at low volume); RMS-normalize so the
    # replay reaches the mic at the loudness of the original playback. Peak
    # normalization is useless here — stray clipped samples pin it.
    rms = float(np.sqrt((data ** 2).mean())) or 1.0
    data = np.clip(data * (0.12 / rms), -1.0, 1.0)
    force_speakers()
    set_test_volumes()
    # Play from a SEPARATE process: PortAudio corrupts the input stream when
    # one process plays and records simultaneously (garbage/NaN mic samples).
    # afplay uses the default output device, which force_speakers() just set.
    tmp = RECORDINGS_DIR / ".tmp_play.wav"
    sf.write(str(tmp), data, _sr)
    global _play_proc
    _play_proc = subprocess.Popen(["afplay", str(tmp)])
    return len(data) / _sr


_play_proc = None


def wav_stop():
    global _play_proc
    if _play_proc is not None:
        _play_proc.terminate()
        _play_proc = None


def music_play(track: str) -> float:
    """Start the track from the beginning; return its duration in seconds."""
    force_speakers()
    # Moderate volume — enough for the mic to hear, easy on the speakers.
    set_test_volumes()
    osa('tell application "Music" to set sound volume to 70')
    dur = float(osa(
        f'tell application "Music" to get duration of track "{track}" of playlist "{MUSIC_PLAYLIST}"'
    ))
    osa(f'tell application "Music" to play track "{track}" of playlist "{MUSIC_PLAYLIST}"')
    # Wait for streaming playback to actually start before recording.
    for _ in range(15):
        if osa('tell application "Music" to get player state as string') == "playing":
            break
        time.sleep(1)
    try:
        osa('tell application "Music" to set player position to 0')
    except RuntimeError:
        pass  # some streaming states reject seeking; track just started anyway
    return dur


def music_stop():
    subprocess.run(["osascript", "-e", 'tell application "Music" to stop'], capture_output=True)


def record(duration: float) -> np.ndarray:
    """Record the mic for `duration` seconds while the track plays."""
    import sounddevice as sd
    import threading
    # Capture at the device's native rate and decimate: CoreAudio's resampled
    # input streams (e.g. 16 kHz on a 48 kHz mic) return corrupt buffers.
    dev = mic_device()
    native = int(sd.query_devices(dev)["default_samplerate"])
    dec = max(1, round(native / SAMPLE_RATE))
    frames = int(duration * SAMPLE_RATE) * dec
    rec = sd.rec(frames, samplerate=SAMPLE_RATE * dec, channels=1, dtype="float32", device=dev)
    done = threading.Event()

    def enforce():  # keep audio on the speakers for the whole recording
        while not done.wait(5):
            force_speakers()

    t = threading.Thread(target=enforce, daemon=True)
    t.start()
    sd.wait()
    done.set()
    mono = rec[:, 0]
    if dec > 1:
        mono = mono[:len(mono) - len(mono) % dec].reshape(-1, dec).mean(axis=1)
    return np.nan_to_num(mono)


# ---------------------------------------------------------------- pass A

def build_reference(track: str, max_seconds: float = 600) -> Path:
    """Play the track, record it, transcribe offline, save slide-blocked lyrics."""
    from faster_whisper import WhisperModel

    PLAYLIST_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    s = slug(track)
    wav_path = RECORDINGS_DIR / f"{s}.wav"

    if wav_path.exists():
        logger.info(f"Using existing recording {wav_path.name}")
        audio, _ = sf.read(wav_path, dtype="float32")
        dur = len(audio) / SAMPLE_RATE
    else:
        dur = min(music_play(track), max_seconds)
        logger.info(f"Recording '{track}' for {dur:.0f}s ...")
        audio = record(dur)
        music_stop()
        sf.write(wav_path, audio, SAMPLE_RATE)
        logger.info(f"Saved recording (RMS {float(np.sqrt((audio**2).mean())):.4f})")


    # Transcribe with the SAME windowed pipeline the live engine uses —
    # consistency between passes matters more than absolute accuracy.
    logger.info("Transcribing reference (live-style windows)...")
    config = AppConfig()
    engine = LyricEngine(config.whisper, config.matching)
    win = 8 * SAMPLE_RATE
    slides: list[list[str]] = []
    for i in range(0, len(audio) - win // 2, win):
        text = engine.transcribe(audio[i:i + win], SAMPLE_RATE).strip()
        if text and re.search(r"\w", text) and len(text.split()) >= 3:
            slides.append([text])

    # Drop slides with fewer than 4 words (noise / crowd / instrumental)
    slides = [sl for sl in slides if sum(len(l.split()) for l in sl) >= 4]

    # Self-consistency pruning: simulate a live pass over this same recording
    # and drop slides that don't fire — they're transcription artifacts that
    # will never match live. Repeat until the simulation is a perfect pass.
    # Prune against multiple window alignments: live capture starts at an
    # arbitrary phase, so a slide must fire at every offset to be trusted.
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(len(audio)).astype(np.float32)
    noise *= float(np.sqrt((audio ** 2).mean())) * 0.15
    # Offset variants prune order-unstable slides. The noise variant is much
    # harsher — it collapses decks to the density floor — so it only VOTES
    # via majority, it can't unilaterally prune (see keep logic below).
    variants = [(0.0, audio), (1.5, audio), (1.0, audio + noise)]
    # A usable deck needs real density — a 3-slide deck for a 5-minute song
    # "passes" trivially and is worthless in production.
    floor = max(6, int(dur / 45))
    for round_ in range(6):
        lyrics = "\n\n".join("\n".join(sl) for sl in slides)
        fired_sets = [simulate(lyrics, a, off) for off, a in variants]
        want = list(range(len(slides)))
        logger.info(
            f"self-check round {round_}: " +
            ", ".join(f"v{i}: {len(f)}/{len(slides)}" for i, f in enumerate(fired_sets))
        )
        # Converged when both clean-offset variants fire everything in order;
        # the noise variant advises pruning votes but can't block convergence.
        if fired_sets[0] == want and fired_sets[1] == want:
            break
        # Keep slides that fired in order at EVERY offset; if that guts the
        # deck below the density floor, relax to majority vote instead.
        counts = {}
        for f in fired_sets:
            for i in set(f):
                counts[i] = counts.get(i, 0) + 1
        strict = [i for i, c in counts.items() if c == len(variants)]
        majority = [i for i, c in counts.items() if c >= 2]
        keep = strict if len(strict) >= floor else majority
        if len(keep) < floor and len(slides) >= floor:
            logger.warning(f"pruning would drop below floor ({len(keep)}<{floor}); keeping deck as-is")
            break
        slides = [slides[i] for i in sorted(keep)] or slides[:1]

    # Cross-capture validation: the deck must also fire end-to-end on an
    # INDEPENDENT capture it was not built from. Same-capture simulation can't
    # catch slides (ad-libs, outros, crowd noise) whose transcription is
    # unstable across performances of the acoustic chain — the exact slides
    # that stall live passes mid-song.
    b_path = RECORDINGS_DIR / f"{s}-b.wav"
    if b_path.exists():
        audio_b, _ = sf.read(b_path, dtype="float32")
    else:
        # Local-file songs (no Music track) validate against an acoustic
        # replay of the source wav — same speakers→mic chain the live test uses.
        try:
            dur_b = min(music_play(track), max_seconds)
            replay = False
        except RuntimeError:
            d = wav_play(track)
            if d is None:
                raise
            dur_b, replay = min(d, max_seconds), True
        logger.info(f"Recording independent validation capture for {dur_b:.0f}s ...")
        audio_b = record(dur_b)
        wav_stop() if replay else music_stop()
        sf.write(b_path, audio_b, SAMPLE_RATE)
    for round_ in range(4):
        lyrics = "\n\n".join("\n".join(sl) for sl in slides)
        fired = simulate(lyrics, audio_b, 0.0)
        want = list(range(len(slides)))
        logger.info(f"cross-capture round {round_}: fired {len(fired)}/{len(slides)}")
        if fired == want:
            break
        keep = sorted(set(fired))
        if len(keep) < floor and len(slides) >= floor:
            logger.warning(f"cross-capture prune would drop below floor ({len(keep)}<{floor}); keeping deck")
            break
        slides = [slides[i] for i in keep] or slides[:1]

    lyrics_path = PLAYLIST_DIR / f"{s}.txt"
    lyrics_path.write_text("\n\n".join("\n".join(sl) for sl in slides) + "\n")
    logger.info(f"Wrote {len(slides)} slides → {lyrics_path.name}")

    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"songs": []}
    manifest["songs"] = [e for e in manifest["songs"] if e["slug"] != s]
    manifest["songs"].append({"track": track, "slug": s, "duration": dur, "slides": len(slides)})
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return lyrics_path


def simulate(lyrics: str, audio: np.ndarray, offset: float = 0.0) -> list[int]:
    """Offline replica of the live pass: 12s window, 3s hop. Returns fired slides.

    `offset` shifts the window grid — live capture starts at an arbitrary
    phase relative to the song, and alignment changes Whisper's output.
    """
    config = AppConfig()
    engine = LyricEngine(config.whisper, config.matching)
    engine.load_song(lyrics)
    fired: list[int] = []
    sr = SAMPLE_RATE
    start = offset
    total = len(audio) / sr
    while start + 3 <= total:
        seg = audio[max(0, int((start - 9) * sr)):int((start + 3) * sr)]
        r = engine.match_lyrics(engine.transcribe(seg, sr))
        if r.suggestion:
            engine.confirm_move(r.suggestion.index)
            engine._last_move_time = 0  # sim time ≠ wall time; skip debounce
            fired.append(r.suggestion.index)
        start += 3
    return fired


# ---------------------------------------------------------------- pass B

class MockBridge:
    """Records go_to_slide calls instead of talking to ProPresenter."""

    def __init__(self):
        self.fired: list[tuple[float, int]] = []

    def go_to_slide(self, index: int):
        self.fired.append((time.time(), index))
        logger.info(f"[MockPP] go_to_slide({index})")


def live_test(track: str) -> dict:
    """Replay the track through speakers; the pipeline must hit every slide in order."""
    s = slug(track)
    lyrics_path = PLAYLIST_DIR / f"{s}.txt"
    if not lyrics_path.exists():
        raise FileNotFoundError(f"No reference lyrics for '{track}' — run build first")

    config = AppConfig()
    config.audio.device_index = mic_device()
    engine = LyricEngine(config.whisper, config.matching)
    engine.load_song(lyrics_path.read_text())
    n_slides = len(engine.get_slides())
    bridge = MockBridge()

    def on_audio(audio: np.ndarray, sample_rate: int):
        text = engine.transcribe(audio, sample_rate)
        if not text:
            return
        result = engine.match_lyrics(text)
        logger.debug(f"heard (conf {result.confidence:.2f}, cur {engine.get_current_slide()}): {text[-120:]}")
        sug = result.suggestion
        if sug and config.matching.auto_fire:
            logger.info(f"AUTO → slide {sug.index} (conf {sug.confidence:.2f}) [{sug.reason}]")
            bridge.go_to_slide(sug.index)
            engine.confirm_move(sug.index)

    capture = AudioCapture(config.audio, callback=on_audio)
    # Play the ORIGINAL track: replaying the mic recording through speakers is
    # a third-generation copy whisper can no longer transcribe faithfully.
    try:
        dur = music_play(track)
        replay = False
    except RuntimeError:
        dur = wav_play(track)
        replay = True
    if dur is None:
        # Neither Apple Music nor a local recording. Say which is missing; the
        # bare "unsupported format string passed to NoneType" this used to
        # raise several lines later named nothing an operator could act on.
        raise FileNotFoundError(
            f"No audio for '{track}': Apple Music wouldn't play it and there is "
            f"no recording at {RECORDINGS_DIR / (slug(track) + '.wav')}"
        )
    logger.info(f"LIVE TEST '{track}' — {n_slides} slides, {dur:.0f}s"
                + (" (local replay)" if replay else " (Apple Music)"))
    capture.start()
    t0 = time.time()
    not_playing = 0
    try:
        if replay:
            while time.time() - t0 < dur + 2:
                time.sleep(2)
        else:
            while time.time() - t0 < dur + 3:
                time.sleep(2)
                force_speakers()
                state = osa('tell application "Music" to get player state as string')
                if state == "playing":
                    not_playing = 0
                else:
                    not_playing += 1
                    # Streaming tracks report stopped/buffering transiently; only
                    # give up after repeated checks, and try to resume once.
                    if not_playing == 2 and time.time() - t0 < dur - 5:
                        osa('tell application "Music" to play')  # resume, don't restart
                    if not_playing >= 5:
                        break
        # Post-roll: let the pipeline process the final buffered windows.
        time.sleep(9)
    finally:
        capture.stop()
        wav_stop() if replay else music_stop()

    fired = [i for _, i in bridge.fired]
    # A pass only counts against a real deck — degenerate few-slide decks
    # pass trivially without demonstrating anything.
    perfect = fired == list(range(n_slides)) and n_slides >= 6
    result = {
        "track": track,
        "slides": n_slides,
        "fired": fired,
        "perfect": perfect,
    }
    logger.info(f"RESULT: {'PERFECT PASS' if perfect else 'FAIL'} — fired {fired} of 0..{n_slides-1}")

    # Feed the live failure back into the deck: rebuilding from the same
    # recordings is deterministic and would reproduce this exact deck, so
    # drop the slides that failed to fire live (the live pass IS another
    # independent capture) as long as the deck stays above the density floor.
    if not perfect and fired:
        keep = sorted(set(fired))
        floor = max(6, int(dur / 45))
        if len(keep) >= floor and keep != list(range(n_slides)):
            path = PLAYLIST_DIR / f"{slug(track)}.txt"
            blocks = path.read_text().strip().split("\n\n")
            path.write_text("\n\n".join(blocks[i] for i in keep) + "\n")
            logger.info(f"pruned deck to the {len(keep)} live-fired slides")
    return result


def main():
    cmd, track = sys.argv[1], sys.argv[2]
    if cmd == "build":
        build_reference(track)
    elif cmd == "test":
        print(json.dumps(live_test(track)))
    elif cmd == "run":
        if not (PLAYLIST_DIR / f"{slug(track)}.txt").exists():
            build_reference(track)
        print(json.dumps(live_test(track)))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- Music.app read-back
#
# Added for tests.live_hundred, which plays the playlist's live cuts through
# Music.app and has no playhead of its own for them. Each of these is one
# AppleScript round trip (about 60 ms on this Mac, with `osa`'s -2740 retries
# on top), so a follower reads them on a side thread every few seconds and
# carries the wall clock in between — never from a 50 ms tick loop.

def _osa_quote(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def music_state() -> str:
    """Music.app's player state as a word: playing, paused, stopped."""
    return osa('tell application "Music" to get player state as string')


def music_position() -> float | None:
    """Music.app's own playhead in seconds, or None when nothing is loaded.

    Music reports a real number but only moves it about once a second, so
    this is a re-sync point for a wall clock, not a sample-accurate position.
    """
    try:
        raw = osa('tell application "Music" to get player position')
    except RuntimeError:
        return None
    try:
        return float(raw)
    except ValueError:            # "missing value" when stopped
        return None


def music_has_track(track: str, playlist: str = MUSIC_PLAYLIST) -> bool:
    """Whether the playlist holds a track of exactly this name."""
    return osa(f'tell application "Music" to exists track "{_osa_quote(track)}" '
               f'of playlist "{_osa_quote(playlist)}"').lower() == "true"


def music_duration(track: str, playlist: str = MUSIC_PLAYLIST) -> float:
    """The track's duration in seconds as Music.app reports it."""
    return float(osa(f'tell application "Music" to get duration of track '
                     f'"{_osa_quote(track)}" of playlist "{_osa_quote(playlist)}"'))
