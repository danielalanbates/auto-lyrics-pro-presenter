"""The particle estimator on performances whose truth is known exactly.

Synthetic songs, so every number below is a fact about the estimator and not
about Whisper: words are emitted at the times the lyrics say, under a tempo the
record does not have, with a share of them misheard and a share dropped, and
the band then does the things bands do. Each check states what a real failure
would look like.

    python -m tests.test_particle_position
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("AUTOLYRICS_PARTICLES", "2000")

from src.acoustic_position import AcousticPosition  # noqa: E402
from src.lyrics_source import LyricSlide, _label_sections  # noqa: E402
from src.particle_position import ParticlePosition  # noqa: E402

VERSE1 = ["morning breaks across the valley", "light is spilling on the hills",
          "every creature wakes to praise you", "every heart is being filled"]
CHORUS = ["you are holy you are worthy", "all creation sings your name",
          "you are holy you are worthy", "let the whole earth sing again"]
VERSE2 = ["evening settles on the water", "stars are scattered through the sky",
          "every sorrow finds its answer", "every tear is wiped and dried"]
BRIDGE = ["nothing higher nothing greater", "nothing stronger than your love"]
STRUCTURE = [VERSE1, CHORUS, VERSE2, CHORUS, BRIDGE, BRIDGE, CHORUS]
LINE_S = 3.5


def make_slides() -> list[LyricSlide]:
    slides, t = [], 8.0
    for section in STRUCTURE:
        for i in range(0, len(section), 2):
            lines = section[i:i + 2]
            times = [t + j * LINE_S for j in range(len(lines))]
            slides.append(LyricSlide(index=len(slides), text="\n".join(lines),
                                     start_s=times[0], end_s=t + len(lines) * LINE_S,
                                     line_times=times))
            t += len(lines) * LINE_S
        t += 6.0     # instrumental between sections
    _label_sections(slides)
    return slides


def sung_words(slides, rng: random.Random, rate: float = 1.0, offset: float = 0.0,
               miss: float = 0.25, drop: float = 0.15):
    """(word, wall) pairs of a performance of the record at `rate`, from `offset`."""
    out = []
    for s in slides:
        lines = s.text.split("\n")
        for line, t0 in zip(lines, s.line_times):
            toks = line.split()
            for k, w in enumerate(toks):
                song_t = t0 + k * (LINE_S / len(toks)) * 0.8
                if rng.random() < drop:
                    continue
                if rng.random() < miss:
                    w = rng.choice(["oh", "yeah", "the", "hmm", "of", "we"])
                out.append((song_t, w))
    out.sort()
    return [(w, offset + t / rate) for t, w in out]


def performance(slides, rng, mutation: str | None, rate=0.95):
    """Assemble (word, wall) pairs plus a truth function wall -> song time."""
    words = sung_words(slides, rng, rate=1.0)     # in song time
    spans = []                                      # (song_a, song_b, perf_start, rate)
    secs = []
    for s in slides:
        if secs and secs[-1][2] == s.section:
            secs[-1] = (secs[-1][0], s.end_s, s.section)
        else:
            secs.append((s.start_s, s.end_s, s.section))
    total = slides[-1].end_s + 4
    # the mutated section: the second time the chorus is sung. Repeated text
    # is labelled per slide by _label_sections, so find the chorus by its
    # words rather than by label.
    runs, cur = [], []
    for s in slides:
        if s.text.split("\n")[0] in CHORUS:
            cur.append(s)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    ch = runs[1]
    a, b = ch[0].start_s, ch[-1].end_s
    plan = []
    if mutation == "repeat":
        plan = [(0, b), (a, b), (b, total)]
    elif mutation == "skip":
        plan = [(0, a), (b, total)]
    elif mutation == "vamp":
        plan = [(0, a), ("hold", 14.0), (a, total)]
    else:
        plan = [(0, total)]
    perf = []
    truth = []
    t = 0.0
    change_at = None
    for i, seg in enumerate(plan):
        if i == 1 and mutation:
            change_at = t
        if seg[0] == "hold":
            truth.append((t, t + seg[1], a, 0.0))
            t += seg[1]
            continue
        sa, sb = seg
        dur = (sb - sa) / rate
        truth.append((t, t + dur, sa, rate))
        for w, st in words:
            if sa <= st < sb:
                perf.append((w, t + (st - sa) / rate))
        t += dur
    perf.sort(key=lambda p: p[1])

    def song_at(wall):
        for ta, tb, sa, r in truth:
            if ta <= wall < tb:
                return sa + r * (wall - ta)
        return None
    return perf, song_at, change_at, t


def run(est, perf, total, hop=3.0, buf=12.0):
    """Feed windows the way the live capture does; return (wall, estimate) samples."""
    samples = []
    t = hop
    while t <= total + hop:
        win = [(w, at) for w, at in perf if t - buf <= at < t]
        ready = t + 1.5     # transcription latency
        est.observe(win)
        for q in range(int(ready * 4), int((ready + hop) * 4)):
            wall = q / 4
            if est.confident(wall):
                samples.append((wall, est.predict(wall)))
        t += hop
    return samples


def err_after(samples, song_at, frm, to):
    errs = [abs(e - song_at(w)) for w, e in samples
            if frm <= w < to and song_at(w) is not None and e is not None]
    return errs


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


def main():
    slides = make_slides()
    print(f"song: {len(slides)} slides, sections {[s[2] for s in [(0,0,x) for x in dict.fromkeys(s.section for s in slides)]]}")

    print("\nstraight through, band at 0.95x, 25% misheard, 15% dropped")
    rng = random.Random(1)
    perf, song_at, _, total = performance(slides, rng, None)
    for name, est in (("particle", ParticlePosition(slides, seed=1)), ("words", AcousticPosition(slides))):
        est.seed(0.0)
        samples = run(est, perf, total)
        errs = err_after(samples, song_at, 20, total)
        med = sorted(errs)[len(errs) // 2] if errs else 99
        worst = max(errs) if errs else 99
        print(f"    {name:9} median error {med:.2f}s  worst {worst:.2f}s  samples {len(samples)}")
        if name == "particle":
            check(med < 1.0, "particle cloud tracks a slower band to within a second")
            check(worst < 4.0, "and never wanders more than a few seconds")

    for mutation in ("repeat", "skip", "vamp"):
        print(f"\nthe band does a {mutation}")
        rng = random.Random(2)
        perf, song_at, change_at, total = performance(slides, rng, mutation)
        for name, est in (("particle", ParticlePosition(slides, seed=2)), ("words", AcousticPosition(slides))):
            est.seed(0.0)
            samples = run(est, perf, total)
            rec = None
            for w, e in samples:
                if w < change_at:
                    continue
                truth = song_at(w)
                if truth is None:
                    continue
                if abs(e - truth) <= 2.0:
                    tail = [(x, y) for x, y in samples if w <= x <= w + 12 and song_at(x) is not None]
                    if all(abs(y - song_at(x)) <= 3.0 for x, y in tail):
                        rec = w - change_at
                        break
            after = err_after(samples, song_at, change_at + 25, total)
            late_med = sorted(after)[len(after) // 2] if after else 99
            print(f"    {name:9} back within 2s after {('never' if rec is None else f'{rec:.1f}s')};"
                  f" median error 25s+ after the change {late_med:.2f}s")
            if name == "particle":
                check(rec is not None and rec <= 12.0, f"particle cloud follows a {mutation} within 12 s")

    print("\nall particle estimator tests passed")


if __name__ == "__main__":
    main()
