"""Unplanned changes: the band does not play the order the deck has.

A recording is cut at slide boundaries and re-assembled into a different
performance (skip a verse, repeat the chorus, go back to an earlier section,
vamp the last line). The deck stays as written. The follower has to notice and
put the right slide up. Scored per transition, in performance order.

    splice_test.py DATA MODEL NAME --scenario skip|repeat|back|vamp [--source vocals|mix]
    splice_test.py DATA MODEL NAME --list

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from autolyrics import model as models  # noqa: E402
from autolyrics.aligner import AlignerConfig  # noqa: E402
from autolyrics.emitter import Emitter  # noqa: E402
from autolyrics.features import SR  # noqa: E402
from autolyrics.follower import Follower, FollowerConfig  # noqa: E402
from evalkit import cached_hops, load_truth, vocab_of  # noqa: E402

FADE = int(0.05 * SR)
LATE_SEQ = 0.5          # a normal advance may be this late
LATE_JUMP = 4.0         # an unplanned move is "recovered" within this


def slide_spans(truth):
    """(first word, end word) of every slide in the original recording."""
    spans = {}
    for w, s in enumerate(truth.slide_of_word):
        a, b = spans.get(s, (w, w))
        spans[s] = (min(a, w), max(b, w + 1))
    return spans


def scenarios(truth):
    """name -> list of (first slide, last slide) runs, in the order they are played."""
    n = len(truth.song.slides)
    sec = [s.section for s in truth.song.slides]

    def first_of(name, after=0):
        return next(i for i in range(after, n) if sec[i] == name)

    def last_of_run(i):
        while i + 1 < n and sec[i + 1] == sec[i]:
            i += 1
        return i

    chorus = next(s for s in sec if s.startswith("Chorus"))
    c0 = first_of(chorus)
    c1 = last_of_run(c0)
    after_c = c1 + 1
    v_first = 0
    v_end = last_of_run(0)
    skip_to = first_of(chorus)
    return {
        # the band goes straight from the first verse to the chorus
        "skip": [(0, v_end), (skip_to, n - 1)],
        # the chorus is sung one extra time
        "repeat": [(0, c1), (c0, c1), (after_c, n - 1)],
        # from late in the song the band jumps back to the first chorus
        "back": [(0, n - 5), (c0, c1), (n - 4, n - 1)],
        # the last two slides are vamped once more
        "vamp": [(0, n - 1), (n - 2, n - 1)],
    }


def splice(truth, audio, runs):
    """New audio, and the performance as [(slide, first onset, penultimate onset, last onset)]."""
    spans = slide_spans(truth)
    on = truth.onsets
    out, perf, t_out = [], [], 0.0
    for a, b in runs:
        w0 = spans[a][0]
        w1 = spans[b][1]                     # first word after the run
        start = on[w0] - 0.5 if w0 else 0.0
        stop = (on[w1] - 0.5) if w1 < len(on) else len(audio) / SR
        stop = max(stop, on[w1 - 1] + 1.0)
        i0, i1 = int(max(0, start) * SR), int(min(stop, len(audio) / SR) * SR)
        seg = audio[i0:i1].copy()
        if out:
            seg[:FADE] *= np.linspace(0, 1, FADE)
            out[-1][-FADE:] *= np.linspace(1, 0, FADE)
        out.append(seg)
        shift = t_out - max(start, 0.0)
        for s in range(a, b + 1):
            f, e = spans[s]
            perf.append((s, on[f] + shift, on[max(f, e - 2)] + shift, on[e - 1] + shift))
        t_out += (i1 - i0) / SR
    return np.concatenate(out), perf


def score(perf, changes, tail_s: float):
    res = {"ok": 0, "late": 0, "recovered": 0, "early": 0, "missed": 0, "total": 0,
           "spurious": 0, "detail": []}
    used = set()
    for (s0, f0, p0, l0), (s1, f1, p1, l1) in zip(perf, perf[1:]):
        res["total"] += 1
        seq = s1 == s0 + 1
        deadline = max(f1, p0) + (LATE_SEQ if seq else LATE_SEQ)
        c = [(abs(x.time - p0), j) for j, x in enumerate(changes)
             if x.slide == s1 and j not in used and p0 - 6 <= x.time <= f1 + 12]
        if not c:
            res["missed"] += 1
            res["detail"].append(("missed", s0, s1, round(p0, 1), None, "seq" if seq else "jump"))
            continue
        _, j = min(c)
        used.add(j)
        x = changes[j]
        late = x.time - deadline
        kind = "early" if x.time < p0 - 0.2 else "ok" if late <= 0 else (
            "late" if seq or late > LATE_JUMP - LATE_SEQ else "recovered")
        res[kind] += 1
        res["detail"].append((kind, s0, s1, round(p0, 1), round(x.time - p0, 2), "seq" if seq else "jump"))
    res["spurious"] = len(changes) - len(used)
    # time on the right slide
    ordered = sorted(changes, key=lambda c: c.time)
    ci, shown, seen, words = 0, perf[0][0], 0, 0
    for k, (s, f, p, l) in enumerate(perf):
        nxt = perf[k + 1][0] if k + 1 < len(perf) else None
        for t in (f, (f + l) / 2, l):
            while ci < len(ordered) and ordered[ci].time <= t + 0.1:
                shown = ordered[ci].slide
                ci += 1
            words += 1
            seen += shown == s or (t == l and shown == nxt)
    res["on_screen"] = seen / max(words, 1)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("model")
    ap.add_argument("name")
    ap.add_argument("--scenario", default="repeat")
    ap.add_argument("--source", default="vocals", choices=["mix", "vocals"])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    data = Path(a.data)
    stem = next(p.stem for p in sorted((data / "mp3").glob("*.mp3")) if a.name.lower() in p.stem.lower())
    truth = load_truth(data, stem, source=a.source)
    plans = scenarios(truth)
    if a.list:
        for k, v in plans.items():
            print(k, v)
        return 0
    audio, perf = splice(truth, truth.decode(), plans[a.scenario])
    fcfg, acfg = FollowerConfig(), AlignerConfig()
    for kv in a.set:
        k, v = kv.split("=")
        side, field = k.split(".")
        cfg = fcfg if side == "follower" else acfg
        setattr(cfg, field, type(getattr(cfg, field))(float(v)))
    # model output for this performance is cached, so settings can be compared cheaply
    fol = Follower(truth.song, vocab_of(a.model), fcfg, acfg)
    changes = []
    frames = cached_hops(Path(a.cache), a.model, f"splice-{a.scenario}-{a.source}-{stem}",
                         lambda: np.concatenate([audio, np.zeros(0, dtype=np.float32)]), 6.0, 0.4, 0.32)
    for now, fin, prov in frames:
        changes += fol.update(now, fin, prov)
    r = score(perf, changes, 2.0)
    print(f"{stem} | {a.scenario} | {a.source}: ok {r['ok']}/{r['total']}  recovered {r['recovered']}  "
          f"late {r['late']}  early {r['early']}  missed {r['missed']}  spurious {r['spurious']}  "
          f"on screen {r['on_screen']:.0%}")
    for d in r["detail"]:
        if d[0] != "ok" or d[5] == "jump":
            print("   ", d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
