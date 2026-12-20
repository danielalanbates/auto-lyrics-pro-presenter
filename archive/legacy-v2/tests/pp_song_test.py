"""Live test for dual-text songs: real lyrics on screen, fingerprints matched.

Unlike tests/pp_verify.py — which builds its deck FROM the transcript, so the
words on screen are the words being matched — this drives a deck of real
lyrics while the engine matches Whisper's rendering of the same audio. It is
the shape the product actually ships in.

    python -m tests.pp_song_test "Who You Say I Am (Live)"
"""

import json
import sys
import time
from pathlib import Path

from loguru import logger

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.config import AppConfig  # noqa: E402
from src.song_build import build, export_to_propresenter, load, save, slug  # noqa: E402
from tests.harness import force_speakers, mic_device, wav_play, wav_stop  # noqa: E402
from tests.pp_verify import make_bridge  # noqa: E402


def run(track: str) -> dict:
    import numpy as np

    from src.audio_capture import AudioCapture
    from src.lyric_engine import LyricEngine

    song = load(track)
    if song is None:
        logger.info(f"no built package for '{track}' — building it now")
        song = build(track)
        if song is None:
            raise SystemExit(f"could not build '{track}'")
        save(song)

    bridge = make_bridge()
    deck = export_to_propresenter(song)
    uuid = None
    for _ in range(30):  # ProPresenter indexes a new .pro asynchronously
        uuid = bridge.find_presentation(deck)
        if uuid:
            break
        time.sleep(1)
    if not uuid:
        raise SystemExit(f"ProPresenter never indexed '{deck}'")
    bridge.focus_presentation(uuid)

    config = AppConfig()
    config.audio.device_index = mic_device()
    engine = LyricEngine(config.whisper, config.matching)
    # THE POINT: match against fingerprints, display real lyrics.
    engine.load_song(song.match_lyrics)
    n_slides = len(engine.get_slides())
    if n_slides != len(song.slides):
        logger.warning(f"engine has {n_slides} slides, package has {len(song.slides)}")

    fired: list[int] = []
    pp_confirmed: list[int] = []

    def on_audio(audio: np.ndarray, sample_rate: int):
        text = engine.transcribe(audio, sample_rate)
        if not text:
            return
        result = engine.match_lyrics(text)
        sug = result.suggestion
        if not sug or not config.matching.auto_fire:
            return
        shown = song.slides[sug.index].display.replace("\n", " / ")[:44]
        logger.info(
            f"AUTO → slide {sug.index} ({sug.confidence:.2f}) [{sug.reason}]  \"{shown}\""
        )
        bridge.go_to_slide(sug.index)
        engine.confirm_move(sug.index)
        fired.append(sug.index)
        if bridge.verify_slide(sug.index):
            pp_confirmed.append(sug.index)
        else:
            logger.error(f"PP shows {bridge.live_slide_index()}, expected {sug.index}")

    capture = AudioCapture(config.audio, callback=on_audio)
    force_speakers()
    dur = wav_play(track)
    if dur is None:
        raise SystemExit(f"no recording for '{track}'")
    logger.info(f"LIVE SONG TEST '{track}' — {n_slides} slides, {dur:.0f}s")
    capture.start()
    t0 = time.time()
    try:
        while time.time() - t0 < dur + 2:
            time.sleep(2)
        time.sleep(9)
    finally:
        capture.stop()
        wav_stop()

    want = list(range(n_slides))
    in_order = fired == sorted(fired) and len(set(fired)) == len(fired)
    result = {
        "track": track,
        "slides": n_slides,
        "fired": fired,
        "pp_confirmed": pp_confirmed,
        "missed": [i for i in want if i not in fired],
        "in_order": in_order,
        "perfect": fired == want and pp_confirmed == want,
    }
    logger.info(
        f"RESULT: {'PERFECT' if result['perfect'] else 'PARTIAL'} — "
        f"{len(fired)}/{n_slides} fired, {len(pp_confirmed)} PP-confirmed, "
        f"in order={in_order}"
    )
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -m tests.pp_song_test "Track Name"')
    print(json.dumps(run(sys.argv[1]), indent=1))
