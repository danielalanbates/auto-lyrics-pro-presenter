"""The 3-second question, asked of the sound instead of the words.

`tests/live_flow.py` measures how fast the follower recovers when the band does
something that is not on the record, and the answer it gives for the word route
is tens of seconds. The reason is arithmetic rather than tuning: a reading needs
enough sung lyric to identify a place, then needs transcribing, and two readings
have to agree — eight to ten seconds before the deck can know anything.

This asks the same question of `acoustic_chroma`, which reads position out of
harmony instead of vocabulary and costs about ten milliseconds a window.

Nothing here matches audio against itself. The reference is one microphone
capture of a song and the performance is spliced out of a *different* capture of
it — two separate passes through the speakers, the room and the microphone, at
levels that differ by up to six times. Which capture is used as the reference
matters and is not arbitrary: the quieter one has the worse signal-to-noise, and
using it that way round costs an order of magnitude in accuracy (measured: a
median error of 31.9 s as reference against 0.07 s as query). The louder capture
therefore stands in for the studio recording, which is what a service would
actually have.

There is a second arm, `--corpus N`, and it answers a different question. The
capture pairs test the *acoustics* honestly but only two of them resolve to
lyrics, so they say almost nothing about whether this survives the variety of
ways songs are put together. The corpus arm runs the same measurement over N
songs from the library, using the song's own recording as the reference and a
degraded copy of it as the performance — real room noise from
`workspace/room-noise.wav` at a stated signal-to-noise ratio, which is the part
of the microphone path that actually costs something.

Its limits are worth stating plainly, because it is the weaker of the two: the
performance is the same recording rather than a second pass through a room, so
it tests structure and noise rather than the channel. Read the two arms
together — acoustics from the captures, structure from the corpus.

    python -m tests.chroma_flow
    python -m tests.chroma_flow --corpus 20 --snr 20
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from loguru import logger  # noqa: E402

from src.acoustic_chroma import ChromaLocator, ChromaTracker  # noqa: E402
from src.acoustic_position import JUMP_S  # noqa: E402
from src.deck_loader import DeckLoader  # noqa: E402
from src.listen_driver import CueScheduler  # noqa: E402
from src.now_playing import NowPlaying  # noqa: E402
from src.timeline_driver import build_cues  # noqa: E402

SR = 16000
ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "tests" / "recordings"
OUT = ROOT / "workspace" / "chroma-flow.json"

# What the scheduler is told about how wrong the position might be. Chroma
# readings sit within about a tenth of a second of the truth once they are
# tracking, so this is a fraction of what the word route has to allow for.
UNCERTAINTY_S = 0.2

RECOVERED_S = 1.5
SETTLE_S = 10.0
GOAL_S = 3.0

# Songs with two captures AND lyrics that resolve, so both the position and the
# slide it drives can be scored.
SONGS = [
    ("who-you-say-i-am-live", "Who You Say I Am", "Hillsong Worship", 120.0, 150.0),
    ("holy-ground-feat-melodie-malone-live", "Holy Ground", "Passion", 120.0, 150.0),
]


def with_room(audio: np.ndarray, snr_db: float, seed: int = 5) -> np.ndarray:
    """The song as the microphone would have it: quieter, with the room on it.

    The room is a real capture of this one rather than synthesised hiss, because
    what it does to a chromagram is mostly a matter of where its energy sits and
    a real room puts two thirds of it below 250 Hz.
    """
    noise_p = ROOT / "workspace" / "room-noise.wav"
    if noise_p.exists():
        noise, _ = sf.read(str(noise_p), dtype="float32")
        if noise.ndim > 1:
            noise = noise.mean(axis=1)
        reps = int(np.ceil(len(audio) / len(noise)))
        noise = np.tile(noise, reps)[:len(audio)]
    else:
        noise = np.random.default_rng(seed).standard_normal(len(audio)).astype(np.float32)
    sig_rms = float(np.sqrt((audio.astype(np.float64) ** 2).mean())) or 1e-9
    n_rms = float(np.sqrt((noise.astype(np.float64) ** 2).mean())) or 1e-9
    want = sig_rms / (10 ** (snr_db / 20.0))
    return (audio + noise * (want / n_rms)).astype(np.float32)


def build(audio: np.ndarray, a: float, b: float, mutation: str):
    """Splice a performance containing one unplanned change. Truth is exact."""
    segs, parts, perf = [], [], 0.0

    def add(sa, sb, rate=1.0, chunk=None):
        nonlocal perf
        piece = audio[int(sa * SR):int(sb * SR)] if chunk is None else chunk
        if len(piece) == 0:
            return
        segs.append((perf, len(piece) / SR, sa, rate))
        parts.append(piece)
        perf += len(piece) / SR

    total = len(audio) / SR
    if mutation == "repeat":
        add(0, b); change = perf; add(a, b); add(b, total); resumed = change
    elif mutation == "skip":
        add(0, a); change = perf; add(b, total); resumed = change
    else:
        add(0, a); change = perf
        bar = audio[int(max(0.0, a - 4.0) * SR):int(a * SR)]
        add(a, a, 0.0, np.concatenate([bar] * 3))
        # A hold is the one mutation where the deck cannot be "right" while it
        # is happening, and that is a property of the question rather than of
        # the follower. Ground truth freezes the song at the section start while
        # the band plays the bar BEFORE it, so a follower that correctly reports
        # the held bar is scored as showing the previous slide — for exactly as
        # long as the hold lasts. Measured that way a 12 s hold always cost 12 s
        # or more, whatever the tracker did. What can be asked honestly is how
        # fast the deck catches up once they move on again — so the hold's END
        # is where the clock starts.
        resumed = perf
        add(a, total)

    def song_at(t):
        for ps, d, ss, r in segs:
            if ps <= t < ps + d:
                return ss + r * (t - ps)
        return None

    return np.concatenate(parts), song_at, change, resumed


def follow(loc: ChromaLocator, audio: np.ndarray, song_at, change: float,
           slides, query_s: float, step_s: float, resumed: float = None) -> dict:
    """Drive a deck from chroma readings and score what reached the screen."""
    tracker = ChromaTracker(loc)
    sched = CueScheduler(build_cues(slides))
    shown: list[tuple[float, int]] = []
    f = sched.open(0.0)
    if f:
        shown.append((0.0, f.slide_index))

    samples, costs = [], []
    epoch, last = 0, None
    t = query_s
    while t <= len(audio) / SR:
        seg = audio[int((t - query_s) * SR):int(t * SR)]
        t0 = time.time()
        r = tracker.update(seg, t)
        costs.append(time.time() - t0)
        if r is None:
            t += step_s
            continue

        # The deck is only allowed to move backwards when the position has been
        # RE-ESTABLISHED rather than merely wandered, and the tracker says which
        # is which by moving further in one step than a song can: a place that
        # kept up with the clock is the same place, and one that did not is a
        # new one.
        if last is not None:
            expected = last[1] + (t - last[0])
            if abs(r.song - expected) > JUMP_S:
                epoch += 1
        last = (t, r.song)

        fired = sched.tick(t, r.song, UNCERTAINTY_S, epoch=epoch)
        if fired:
            shown.append((t, fired.slide_index))
        true = song_at(t)
        if true is not None:
            samples.append((t, true, r.song))
        t += step_s

    pre = [e - tr for tt, tr, e in samples if tt < change]
    bias = statistics.median(pre) if pre else 0.0
    after = [(tt, tr, e - bias) for tt, tr, e in samples if tt >= change]

    rec = None
    for pt, true, est in after:
        if abs(est - true) <= RECOVERED_S:
            tail = [x for x in after if pt <= x[0] <= pt + SETTLE_S]
            if all(abs(e - tr) <= RECOVERED_S * 2 for _, tr, e in tail):
                rec = pt - change
                break

    def slide_for(song_t):
        for s in slides:
            if s.start_s <= song_t < max(s.end_s, s.start_s + 0.1):
                return s.index
        return None

    def on_screen(pt):
        cur = None
        for at, idx in shown:
            if at <= pt:
                cur = idx
            else:
                break
        return cur

    from_t = change if resumed is None else resumed
    slide_rec, u = None, from_t
    while u < min(from_t + 60.0, len(audio) / SR):
        true = song_at(u)
        if true is not None:
            want = slide_for(true)
            if want is not None and on_screen(u) == want:
                slide_rec = u - from_t
                break
        u += 0.25

    errs = [abs(e - bias - tr) for _, tr, e in samples]
    return {"recovered_s": None if rec is None else round(rec, 2),
            "slide_recovered_s": None if slide_rec is None else round(slide_rec, 2),
            "median_err_s": round(statistics.median(errs), 3) if errs else None,
            "ms_per_update": round(statistics.median(costs) * 1000, 1),
            "slides_shown": len(shown), "re_anchors": epoch}


def _corpus_arm(args) -> list[dict]:
    """The same measurement over library songs, through a stated SNR."""
    from src.deck_loader import DeckLoader as _DL
    from src.local_playback import probe
    from tests.listen_replay import load_audio, usable_songs

    print(f"\n--- corpus arm: {args.corpus} songs at {args.snr:.0f} dB SNR "
          f"(same recording, degraded — tests structure, not the channel) ---")
    print(f"{'song':>30} {'change':>8} | {'position':>9} {'right slide':>12} | {'med err':>8}")
    print("-" * 76)
    rows, seen = [], 0
    for entry in usable_songs():
        if seen >= args.corpus:
            break
        try:
            track = probe(entry["path"])
            slides = _DL(None, dry_run=True).load(NowPlaying(
                track.key, track.name, track.artist, track.album,
                track.duration, 0.0, False))
            if not slides or len(slides) < 8:
                continue
            audio = load_audio(track.path)
        except Exception:
            continue
        spans = []
        for sl in slides:
            if spans and spans[-1][2] == sl.section:
                spans[-1][1] = sl.end_s
            else:
                spans.append([sl.start_s, sl.end_s, sl.section])
        total = len(audio) / SR
        inner = [x for x in spans if x[0] >= 0.2 * total
                 and min(x[1], total) <= 0.8 * total and min(x[1], total) - x[0] >= 8.0]
        if not inner:
            continue
        a_s, b_s, _ = max(inner, key=lambda x: min(x[1], total) - x[0])
        b_s = min(b_s, total)
        loc = ChromaLocator(audio, SR)
        noisy = with_room(audio, args.snr)
        seen += 1
        for m in ("repeat", "skip", "vamp"):
            perf, song_at, change, resumed = build(noisy, a_s, b_s, m)
            r = follow(loc, perf, song_at, change, slides, args.query, args.step,
                       resumed=resumed)
            r.update(song=track.name, mutation=m, arm="corpus")
            rows.append(r)
            pr = "never" if r["recovered_s"] is None else f"{r['recovered_s']:.2f}s"
            sr_ = "never" if r["slide_recovered_s"] is None else f"{r['slide_recovered_s']:.2f}s"
            print(f"{track.name[:28]:>30} {m:>8} | {pr:>9} {sr_:>12} | "
                  f"{r['median_err_s']:8.3f}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query", type=float, default=1.0)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--corpus", type=int, default=0,
                    help="also run N library songs against a noise-degraded copy")
    ap.add_argument("--snr", type=float, default=20.0,
                    help="signal-to-noise for the corpus arm, in dB")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    rows = []
    print(f"query {args.query}s  step {args.step}s   "
          f"(reference and performance are different room captures)")
    print(f"{'song':>22} {'change':>8} | {'position back':>14} {'right slide':>12} "
          f"| {'med err':>8} {'ms':>5}")
    print("-" * 78)
    for stem, title, artist, a_s, b_s in SONGS:
        ref_p, alt_p = REC / f"{stem}.wav", REC / f"{stem}-b.wav"
        if not (ref_p.exists() and alt_p.exists()):
            continue
        x, _ = sf.read(str(ref_p), dtype="float32")
        y, _ = sf.read(str(alt_p), dtype="float32")
        rx = float(np.sqrt((x.astype(np.float64) ** 2).mean()))
        ry = float(np.sqrt((y.astype(np.float64) ** 2).mean()))
        ref, src = (y, x) if rx < ry else (x, y)
        slides = DeckLoader(None, dry_run=True).load(NowPlaying(
            stem, title, artist, "", len(ref) / SR, 0.0, False))
        if not slides:
            print(f"{title[:20]:>22}  (no trusted lyrics)")
            continue
        loc = ChromaLocator(ref, SR)
        for m in ("repeat", "skip", "vamp"):
            audio, song_at, change, resumed = build(src, a_s, b_s, m)
            r = follow(loc, audio, song_at, change, slides, args.query, args.step,
                       resumed=resumed)
            r.update(song=title, mutation=m)
            rows.append(r)
            pr = "never" if r["recovered_s"] is None else f"{r['recovered_s']:.2f}s"
            sr_ = "never" if r["slide_recovered_s"] is None else f"{r['slide_recovered_s']:.2f}s"
            print(f"{title[:20]:>22} {m:>8} | {pr:>14} {sr_:>12} | "
                  f"{r['median_err_s']:8.3f} {r['ms_per_update']:5.1f}")

    if args.corpus:
        rows += _corpus_arm(args)

    if rows:
        good = [r["slide_recovered_s"] for r in rows if r["slide_recovered_s"] is not None]
        print(f"\n{len(rows)} unplanned changes")
        if good:
            print(f"  right slide back within {GOAL_S:.0f}s : "
                  f"{sum(1 for g in good if g <= GOAL_S)}/{len(rows)}")
            print(f"  median time to right slide   : {statistics.median(good):.2f}s")
            print(f"  worst                        : {max(good):.2f}s")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2))
        print(f"  written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
