"""When the band does something that isn't on the record, how fast do we follow?

Everything else in this repo measures the follower against a recording played
start to finish. A congregation's band does not do that. They go round the
chorus again because the room is singing, they drop the second verse because
the service is running long, and they vamp on the last chord until the pastor
walks up. None of it is in the file, none of it is in LRCLIB's timestamps, and
a follower that only tracks the record will sit on the wrong slide until it
happens to catch up.

So this builds performances that are deliberately not the record — by splicing
the song's own audio — and measures the only thing that matters when the plan
changes:

    how many seconds until the right slide is on the screen again?

Three mutations, chosen because they are what bands actually do:

    repeat   sing a section a second time, immediately
    skip     drop a section entirely
    vamp     hold before a section, playing but not singing

Ground truth is exact, because the performance is assembled here: every second
of it maps to a known second of the song, so "the right slide" is not a matter
of opinion.

    python -m tests.live_flow --songs 3
    python -m tests.live_flow --track Indescribable --mutation repeat --trace
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from loguru import logger  # noqa: E402

from src.acoustic_position import AcousticPosition  # noqa: E402
from src.particle_position import make_estimator  # noqa: E402
from src.config import AppConfig  # noqa: E402
from src.deck_loader import DeckLoader  # noqa: E402
from src.listen_driver import CueScheduler  # noqa: E402
from src.local_playback import probe  # noqa: E402
from src.lyric_engine import LyricEngine  # noqa: E402
from src.now_playing import NowPlaying  # noqa: E402
from src.timeline_driver import build_cues  # noqa: E402
from tests.listen_replay import load_audio, usable_songs  # noqa: E402

SAMPLE_RATE = 16000
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "workspace" / "live-flow.json"

# How close the estimate has to get before we call it recovered.
RECOVERED_S = 1.5
# ...and how long it has to STAY there before we believe it.
#
# This number started at 3 s and that made the vamp measurement worthless. A
# vamp diverges *gradually* — the band holds, the estimate keeps running, and
# the gap opens over the length of the hold — so the estimate is still perfect
# at the instant the change begins. "First sample within 1.5 s of the truth,
# holding for 3 s" is therefore satisfied immediately, and the harness reported
# a vamp the estimator never recovered from at all as "back in 0.0 s" while the
# trace showed it 12 s out and mis-matching wildly for the rest of the song.
#
# A recovery is a claim about where the estimate ENDS UP, so it has to be
# checked over a stretch long enough to contain the divergence it is claiming
# to have survived.
SETTLE_S = 15.0
# A change is "followed" if the right slide is back on screen within this.
GRACE_S = 12.0
# How long after a change the damage is still charged to that change.
AFTERMATH_S = 60.0


# --------------------------------------------------------------------------- #
# building a performance that is not the record
# --------------------------------------------------------------------------- #

@dataclass
class Segment:
    """A stretch of performance time drawn from a stretch of song time."""
    perf_start: float
    dur: float
    song_start: float
    rate: float = 1.0        # 0.0 while vamping: the song does not advance

    def song_at(self, perf_t: float) -> float:
        return self.song_start + self.rate * (perf_t - self.perf_start)


@dataclass
class Performance:
    audio: np.ndarray
    segments: list[Segment]
    changes: list[tuple[float, str]] = field(default_factory=list)  # (perf_t, what)

    @property
    def duration(self) -> float:
        return len(self.audio) / SAMPLE_RATE

    def song_at(self, perf_t: float) -> float | None:
        for s in self.segments:
            if s.perf_start <= perf_t < s.perf_start + s.dur:
                return s.song_at(perf_t)
        return None


def section_spans(slides) -> list[tuple[float, float, str]]:
    """Contiguous runs of slides sharing a section name."""
    out: list[list] = []
    for s in slides:
        if out and out[-1][2] == s.section:
            out[-1][1] = s.end_s
        else:
            out.append([s.start_s, s.end_s, s.section])
    return [tuple(x) for x in out]


def _slice(audio: np.ndarray, a: float, b: float) -> np.ndarray:
    return audio[max(0, int(a * SAMPLE_RATE)):max(0, int(b * SAMPLE_RATE))]


def pick_section(spans: list[tuple[float, float, str]], total: float,
                 how: str) -> tuple[float, float, str] | None:
    """Which section the band does something unplanned with.

    Either way it has to sit in the middle of the song — enough before it to
    have anchored, enough after it to watch the recovery.

    `longest` is the default because the first version took whichever section
    fell in the middle of the list and that turned out to measure a floor
    rather than a policy. On "Indescribable" it picked a 7.6 s verse, and no
    follower can track a 7.6 s repeat: a backward correction needs two readings
    a hop apart plus the transcription that produces them, so the earliest the
    deck can *know* is 8-10 s, by which time the band has already come out of
    it. A band does not repeat 7.6 s of verse anyway — they go round the
    chorus, and the choruses in that song run 19 s. `middle` is kept so the
    floor can still be measured deliberately rather than by accident.
    """
    inner = [s for s in spans
             if s[0] >= 0.2 * total and min(s[1], total) <= 0.8 * total
             and min(s[1], total) - s[0] >= 6.0]
    if not inner:
        return None
    if how == "longest":
        return max(inner, key=lambda s: min(s[1], total) - s[0])
    return inner[len(inner) // 2]


def build(audio: np.ndarray, slides, mutation: str,
          section: str = "longest") -> Performance | None:
    """Assemble a performance containing one unplanned change."""
    spans = section_spans(slides)
    if len(spans) < 4:
        return None
    total = len(audio) / SAMPLE_RATE

    chosen = pick_section(spans, total, section)
    if chosen is None:
        return None
    a, b, label = chosen
    b = min(b, total)

    segs: list[Segment] = []
    parts: list[np.ndarray] = []
    changes: list[tuple[float, str]] = []
    perf = 0.0

    def add(song_a: float, song_b: float, rate: float = 1.0,
            chunk: np.ndarray | None = None):
        nonlocal perf
        piece = _slice(audio, song_a, song_b) if chunk is None else chunk
        dur = len(piece) / SAMPLE_RATE
        if dur <= 0:
            return
        parts.append(piece)
        segs.append(Segment(perf_start=perf, dur=dur, song_start=song_a, rate=rate))
        perf += dur

    if mutation == "repeat":
        add(0.0, b)                                   # everything up to the end
        changes.append((perf, f"repeat of {label}"))
        add(a, b)                                     # ...then sing it again
        add(b, total)
    elif mutation == "skip":
        add(0.0, a)
        changes.append((perf, f"skipped {label}"))
        add(b, total)                                 # jump straight past it
    elif mutation == "vamp":
        add(0.0, a)
        changes.append((perf, "vamp before " + label))
        # Hold on the bar before the section: playing, but the song is not
        # moving on. Taken from the audio just before the downbeat, which is
        # normally instrumental.
        bar = _slice(audio, max(0.0, a - 4.0), a)
        if len(bar) < SAMPLE_RATE:
            return None
        held = np.concatenate([bar] * 3)
        add(a, a, rate=0.0, chunk=held)
        add(a, total)
    else:
        raise ValueError(mutation)

    return Performance(np.concatenate(parts), segs, changes)


# --------------------------------------------------------------------------- #
# following it
# --------------------------------------------------------------------------- #

def follow(perf: Performance, slides, trace: bool = False,  # noqa: C901
           cache: Path | None = None) -> dict:
    """Follow a performance, optionally reusing a stored transcription.

    Transcribing a four-minute performance takes about two and a half minutes,
    which is the wrong price for a question about *policy*: what the estimator
    should conclude from a given set of heard words is settled long before the
    audio changes. So the words — and the latency each window cost, since that
    latency is charged against every fire time — are stored the first time and
    replayed afterwards. The cache is keyed to the performance's duration, so
    editing the splices invalidates it rather than quietly measuring the wrong
    audio.
    """
    config = AppConfig()
    hop, buf = config.audio.chunk_duration, config.audio.buffer_size
    stored: dict = {}
    if cache is not None and cache.exists():
        blob = json.loads(cache.read_text())
        if abs(blob.get("duration", -1) - perf.duration) < 0.05:
            stored = blob.get("windows", {})
    # Loading the model costs seconds and a gigabyte; a full cache hit needs
    # neither, so the engine is built only if some window actually misses.
    engine: LyricEngine | None = None
    heard_now: dict = {}
    pos = make_estimator(slides)
    cues = build_cues(slides)
    sched = CueScheduler(cues)
    pos.seed(0.0)

    shown: list[tuple[float, int]] = []     # (perf_t, slide index on screen)
    f = sched.open(0.0)
    if f:
        shown.append((0.0, f.slide_index))

    samples: list[tuple[float, float, float]] = []   # (perf_t, true, est)
    served = 0.0
    t = hop
    while t <= perf.duration:
        win_start = max(0.0, t - buf)
        key = f"{t:.3f}"
        hit = stored.get(key)
        if hit is not None:
            words = [(w, r) for w, r in hit["words"]]
            ready = t + hit["elapsed"]
        else:
            if engine is None:
                engine = LyricEngine(config.whisper, config.matching)
            seg = perf.audio[max(0, int((t - buf) * SAMPLE_RATE)):int(t * SAMPLE_RATE)]
            t0 = time.time()
            words = engine.transcribe_words(seg, SAMPLE_RATE)
            elapsed = time.time() - t0
            ready = t + elapsed
            heard_now[key] = {"words": [[w, r] for w, r in words],
                              "elapsed": elapsed}

        # Drive slides over the interval this estimate was the current one.
        w = served
        while w < ready:
            if pos.confident(w):
                fired = sched.tick(w, pos.predict(w), pos.uncertainty(w),
                                   epoch=pos.re_anchors)
                if fired:
                    shown.append((w, fired.slide_index))
                    continue
            true = perf.song_at(w)
            est = pos.predict(w)
            if true is not None and est is not None:
                samples.append((w, true, est))
            w += 0.25
        served = ready

        pos.observe([(x, win_start + rel) for x, rel in words])
        t += hop

    if cache is not None and heard_now:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(
            {"duration": perf.duration, "windows": {**stored, **heard_now}}))

    # How long after each change until the estimate is back on the song — and
    # how far out it got in the meantime, which is the part a congregation sees.
    recoveries = []
    for change_t, what in perf.changes:
        after = [s for s in samples if s[0] >= change_t]
        rec = None
        for perf_t, true, est in after:
            if abs(est - true) <= RECOVERED_S:
                # Require it to stay recovered, not merely to pass through the
                # right answer on its way somewhere else.
                tail = [x for x in after if perf_t <= x[0] <= perf_t + SETTLE_S]
                if all(abs(e - tr) <= RECOVERED_S * 2 for _, tr, e in tail):
                    rec = perf_t - change_t
                    break
        window = [x for x in after if x[0] <= change_t + AFTERMATH_S]
        worst = max((abs(e - tr) for _, tr, e in window), default=None)
        recoveries.append({"at": round(change_t, 1), "what": what,
                           "recovered_s": None if rec is None else round(rec, 1),
                           "worst_err_s": None if worst is None else round(worst, 1)})

    # And how long until the right slide was actually on the screen.
    def slide_for(song_t: float) -> int | None:
        for s in slides:
            if s.start_s <= song_t < max(s.end_s, s.start_s + 0.1):
                return s.index
        return None

    def on_screen(perf_t: float) -> int | None:
        cur = None
        for at, idx in shown:
            if at <= perf_t:
                cur = idx
            else:
                break
        return cur

    slide_recovery = []
    for change_t, what in perf.changes:
        got = None
        u = change_t
        while u < min(change_t + 60.0, perf.duration):
            true = perf.song_at(u)
            if true is not None:
                want = slide_for(true)
                if want is not None and on_screen(u) == want:
                    got = u - change_t
                    break
            u += 0.25
        slide_recovery.append(None if got is None else round(got, 1))

    if trace:
        for ch_t, what in perf.changes:
            print(f"    -- around '{what}' at {ch_t:.1f}s (perf_t, true, est, err)")
            near = [x for x in samples if ch_t - 6 <= x[0] <= ch_t + 60]
            for j, (perf_t, true, est) in enumerate(near):
                if j % 8 == 0:
                    print(f"       {perf_t:7.1f}  true {true:7.1f}  est {est:7.1f}"
                          f"  err {est - true:+7.1f}")

    err = [abs(e - tr) for _, tr, e in samples]
    return {
        "changes": recoveries,
        "slide_recovered_s": slide_recovery,
        "median_abs_error": round(statistics.median(err), 2) if err else None,
        "slides_shown": len(shown),
        "duration_s": round(perf.duration, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--songs", type=int, default=3)
    ap.add_argument("--track")
    ap.add_argument("--mutation", choices=["repeat", "skip", "vamp"])
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--debug", type=Path,
                    help="write the estimator's own reasoning to this file")
    ap.add_argument("--no-cache", action="store_true",
                    help="re-transcribe rather than replaying stored words")
    ap.add_argument("--section", choices=["longest", "middle"], default="longest",
                    help="which section the band mutates (default: the longest, "
                         "which is what a band actually repeats)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    if args.debug:
        args.debug.parent.mkdir(parents=True, exist_ok=True)
        args.debug.write_text("")
        logger.add(args.debug, level="DEBUG", format="{message}")

    pool = usable_songs()
    if args.track:
        pool = [r for r in pool if args.track.lower() in r["name"].lower()]
    pool = pool[:args.songs]
    mutations = [args.mutation] if args.mutation else ["repeat", "skip", "vamp"]

    rows = []
    for entry in pool:
        track = probe(entry["path"])
        slides = DeckLoader(None, dry_run=True).load(NowPlaying(
            track.key, track.name, track.artist, track.album,
            track.duration, 0.0, False))
        if not slides or len(slides) < 6:
            continue
        audio = load_audio(track.path)
        print(f"\n=== {track.artist} — {track.name} ===")
        for m in mutations:
            perf = build(audio, slides, m, section=args.section)
            if perf is None:
                print(f"  {m:7} — song has too little structure to mutate")
                continue
            slug = "".join(c if c.isalnum() else "-" for c in track.name).lower()
            cache = (None if args.no_cache else ROOT / "workspace" / "flow-words"
                     / f"{slug}-{args.section}-{m}.json")
            res = follow(perf, slides, trace=args.trace, cache=cache)
            res.update(track=f"{track.artist} — {track.name}", mutation=m)
            rows.append(res)
            for ch, sl in zip(res["changes"], res["slide_recovered_s"]):
                est, worst = ch["recovered_s"], ch["worst_err_s"]
                print(f"  {m:7} at {ch['at']:6.1f}s  {ch['what'][:26]:28} "
                      f"estimate back in {('never' if est is None else f'{est:5.1f}s')}"
                      f"   worst out by "
                      f"{('  -  ' if worst is None else f'{worst:5.1f}s')}"
                      f"   right slide up in "
                      f"{('never' if sl is None else f'{sl:5.1f}s')}")

    if rows:
        ok = [r for r in rows
              for s in r["slide_recovered_s"] if s is not None and s <= GRACE_S]
        tot = sum(len(r["slide_recovered_s"]) for r in rows)
        times = [s for r in rows for s in r["slide_recovered_s"] if s is not None]
        print(f"\n{'=' * 70}")
        print(f"{tot} unplanned changes across {len(rows)} performances")
        print(f"  right slide back within {GRACE_S:.0f}s : {len(ok)}/{tot}")
        if times:
            print(f"  median time to right slide      : {statistics.median(times):.1f}s")
            print(f"  worst                           : {max(times):.1f}s")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2))
        print(f"  written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
