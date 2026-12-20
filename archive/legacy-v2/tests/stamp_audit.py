"""Check LRCLIB's timestamps against the singing they claim to describe.

Every other test in this repo measures the slide against the *stamp* — was the
slide up before the time LRCLIB says that word is sung. That is the right
question for the machinery and the wrong question for the room, because it
assumes the stamp is true. If a song's stamps ran a second late, every test
would still pass and every slide would still be late in front of the
congregation.

So this one asks the question the other tests can't: transcribe the audio with
word-level timestamps, find each slide's opening words in the transcript, and
compare when they were actually sung against when LRCLIB said they would be.

    python -m tests.stamp_audit --songs 5

Transcription is done from the file itself, not from a microphone, so nothing
here is degraded by the room — a mismatch means the stamps really are off.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from loguru import logger  # noqa: E402

from src.deck_loader import DeckLoader  # noqa: E402
from src.local_playback import decode, probe  # noqa: E402
from src.now_playing import NowPlaying  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "workspace" / "local-corpus.json"
OUT = ROOT / "workspace" / "stamp-audit.json"
MODEL = "distil-small.en"
WINDOW_S = 12.0        # how far from the stamp we'll look for the words
MIN_MATCH = 0.8        # how much of the opening phrase must be present


def norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def transcribe(path: Path) -> list[tuple[str, float]]:
    """(word, start_seconds) for the whole track, from the file itself."""
    from faster_whisper import WhisperModel

    audio = decode(path, sample_rate=16000)
    mono = audio.mean(axis=1).astype(np.float32)
    model = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=4)
    # No VAD. Silero's speech filter compresses the audio it keeps and the word
    # timestamps come back in *that* timeline, so a line sung at 22.6 s is
    # reported at 0.1 s — which would make LRCLIB's stamps look wildly wrong
    # when the thing measuring them is what is wrong.
    segments, _ = model.transcribe(mono, word_timestamps=True, beam_size=5,
                                   vad_filter=False, condition_on_previous_text=False,
                                   language="en")
    words: list[tuple[str, float]] = []
    for seg in segments:
        for w in (seg.words or []):
            n = norm(w.word)
            if n:
                words.append((n, float(w.start)))
    return words


def locate(phrase: list[str], words: list[tuple[str, float]],
           expect_s: float) -> tuple[float, float] | None:
    """Time at which `phrase` is sung, searched around `expect_s`.

    Returns (observed_start, matched_fraction), or None if the words aren't
    there.

    Two rules keep this honest, and both came from getting it wrong. A
    candidate must begin on the phrase's own first word, not merely contain
    some of it; and among candidates that match equally well the one *closest
    to the stamp* wins, not the earliest. Taking the earliest instead made a
    repeated chorus match a previous occurrence at the edge of the window and
    reported LRCLIB as 19 s early when the stamps were fine.
    """
    if not phrase or not words:
        return None
    candidates: list[tuple[float, float]] = []
    for i, (w, t) in enumerate(words):
        if abs(t - expect_s) > WINDOW_S or w != phrase[0]:
            continue
        window = [x for x, _ in words[i:i + len(phrase) + 3]]
        hits = sum(1 for p in phrase if p in window)
        frac = hits / len(phrase)
        if frac >= MIN_MATCH:
            candidates.append((t, frac))
    if not candidates:
        return None
    best_frac = max(f for _, f in candidates)
    close = [c for c in candidates if c[1] >= best_frac - 1e-9]
    return min(close, key=lambda c: abs(c[0] - expect_s))


def audit(entry: dict) -> dict | None:
    track = probe(entry["path"])
    loader = DeckLoader(None, dry_run=True)
    slides = loader.load(NowPlaying(track.key, track.name, track.artist, track.album,
                                    track.duration, 0.0, False))
    if not slides:
        return None
    logger.info(f"transcribing {track.artist} — {track.name} ({track.duration:.0f}s)")
    words = transcribe(track.path)
    if not words:
        logger.warning("nothing transcribed")
        return None
    logger.info(f"  {len(words)} words transcribed, last at {words[-1][1]:.0f}s")

    deltas: list[float] = []
    checked = 0
    for s in slides:
        phrase = [norm(w) for w in s.text.split("\n")[0].split()[:5]]
        phrase = [p for p in phrase if p]
        got = locate(phrase, words, s.start_s)
        if got is None:
            continue
        checked += 1
        deltas.append(got[0] - s.start_s)

    if not deltas:
        return None
    deltas.sort()
    result = {
        "track": f"{track.artist} — {track.name}",
        "slides": len(slides),
        "matched": checked,
        "median_delta": round(statistics.median(deltas), 3),
        "mean_delta": round(statistics.fmean(deltas), 3),
        "p90_abs": round(sorted(abs(d) for d in deltas)[int(0.9 * len(deltas)) - 1], 3),
        "worst_late": round(max(deltas), 3),     # sung later than stamped
        "worst_early": round(min(deltas), 3),    # sung earlier than stamped
    }
    logger.info(
        f"  {checked}/{len(slides)} openings located; sung vs stamped: "
        f"median {result['median_delta']:+.2f}s, worst early {result['worst_early']:+.2f}s"
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    entries = [e for e in json.loads(CORPUS.read_text()) if e.get("synced")]
    from tests.timeline_playback import choose
    picked = choose(entries, args.songs, seed=args.seed)

    results = [r for r in (audit(e) for e in picked) if r]
    OUT.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 84)
    print(f"{'song':<44}{'matched':>9}{'median':>9}{'p90|Δ|':>9}{'earliest':>10}")
    for r in results:
        print(f"{r['track'][:43]:<44}{r['matched']:>4}/{r['slides']:<4}"
              f"{r['median_delta']:>+9.2f}{r['p90_abs']:>9.2f}{r['worst_early']:>+10.2f}")
    if results:
        meds = [r["median_delta"] for r in results]
        print(f"\nacross {len(results)} songs: median offset "
              f"{statistics.median(meds):+.2f}s "
              f"(negative = sung BEFORE the stamp, i.e. slides would be late)")
    print(f"results → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
