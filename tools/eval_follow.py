"""Follow each test song live (from file) and score every slide change.

A change from slide A to slide B is **ok** when it happens after the
second-to-last word of A has started and no later than 0.5 s after the first
word of B. Earlier is *early*, later is *late*, never is *missed*. Every other
change on the screen is counted as *spurious*.

    python tools/eval_follow.py DATA_DIR MODEL_DIR [--songs N] [--only NAME]
        [--set follower.advance=0.4] [--set aligner.floor=1e-3] [-v]

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evalkit import cached_hops, load_truth, vocab_of  # noqa: E402

from autolyrics.aligner import AlignerConfig  # noqa: E402
from autolyrics.follower import Follower, FollowerConfig  # noqa: E402
from autolyrics.timing import GapModel  # noqa: E402
from autolyrics.text import words  # noqa: E402

EARLY_TOL = 0.2        # plus the configured lead: a slide asked to go early is not early
LATE_TOL = 0.5


def follow(follower: Follower, frames) -> list:
    changes = []
    for now, final, prov in frames:
        changes += follower.update(now, final, prov)
    return changes


def score(truth, follower, changes) -> dict:
    early_tol = EARLY_TOL + follower.cfg.lead_s
    song, onsets = truth.song, truth.onsets
    m = follower.map
    out = {"ok": 0, "early": 0, "late": 0, "missed": 0, "spurious": 0, "total": 0,
           "lag": [], "detail": [], "cross": []}
    used = set()
    sung = follower.sung
    for a, b in zip(sung, sung[1:]):
        first_a, end_a = m.slide_words[a]
        pen = onsets[max(first_a, end_a - 2)]
        last = onsets[end_a - 1]
        nxt = onsets[m.slide_words[b][0]]
        deadline = max(nxt, pen) + LATE_TOL
        out["total"] += 1
        cands = [(abs(c.time - last), j, c) for j, c in enumerate(changes)
                 if c.slide == b and j not in used and pen - 6 <= c.time <= nxt + 6]
        if not cands:
            out["missed"] += 1
            out["detail"].append(("missed", a, b, round(float(pen), 2), None))
            continue
        _, j, c = min(cands)
        used.add(j)
        if c.time < pen - early_tol:
            kind = "early"
        elif c.time > deadline:
            kind = "late"
        else:
            kind = "ok"
        out[kind] += 1
        out["lag"].append(float(c.time - last))
        if song.slides[a].section != song.slides[b].section:
            # how long the next section's words sat on screen before they were sung
            out["cross"].append((round(float(nxt - last), 2), round(float(nxt - c.time), 2), kind))
        out["detail"].append((kind, a, b, round(float(pen), 2), round(float(c.time - pen), 2)))
    out["spurious"] = len(changes) - len(used)
    # are the words being sung on the screen?
    shown, ci, seen = sung[0], 0, 0
    ordered = sorted(changes, key=lambda c: c.time)
    for w, t in enumerate(onsets):
        while ci < len(ordered) and ordered[ci].time <= t + 0.1:
            shown = ordered[ci].slide
            ci += 1
        s = truth.slide_of_word[w]
        is_last = w == m.slide_words[s][1] - 1
        nxt = next((x for x in sung if x > s), None)
        seen += shown == s or (is_last and shown == nxt)
    out["words_on_screen"] = seen / len(onsets)
    return out


def run_one(job) -> dict:
    data, model_dir, stem, cache, acoustic, fcfg, acfg, source = job
    truth = load_truth(Path(data), stem, source=source)
    fcfg = dict(fcfg)
    passes = int(fcfg.pop("passes", 1))
    vocab = vocab_of(model_dir)

    def frames():
        return cached_hops(Path(cache), model_dir, f"{source}-{stem}", truth.decode, *acoustic)

    gaps = GapModel(None) if passes > 1 else None
    for _ in range(passes - 1):
        # rehearse: the section gaps heard on earlier passes are known on the last one
        f = Follower(truth.song, vocab, FollowerConfig(**fcfg), AlignerConfig(**acfg), gaps)
        follow(f, frames())
        f.learn()
    follower = Follower(truth.song, vocab, FollowerConfig(**fcfg), AlignerConfig(**acfg), gaps)
    changes = follow(follower, frames())
    r = score(truth, follower, changes)
    r["song"] = stem
    return r


def summarise(rows: list[dict], verbose: bool = False) -> dict:
    keys = ("ok", "early", "late", "missed", "spurious", "total")
    tot = {k: sum(r[k] for r in rows) for k in keys}
    lag = np.array([x for r in rows for x in r["lag"]])
    tot["accuracy"] = tot["ok"] / max(1, tot["total"])
    tot["words_on_screen"] = float(np.mean([r["words_on_screen"] for r in rows]))
    tot["perfect_songs"] = sum(r["ok"] == r["total"] and not r["spurious"] for r in rows)
    tot["songs"] = len(rows)
    wide = [x for r in rows for g, e, k in r["cross"] if g >= 3.0 for x in [e]]
    tot["gap_transitions"] = len(wide)
    if wide:
        tot["gap_exposure_median"] = float(np.median(wide))
    if len(lag):
        tot["lag_median"] = float(np.median(lag))
        tot["lag_p10"], tot["lag_p90"] = (float(x) for x in np.percentile(lag, [10, 90]))
    return tot


def show(rows, verbose=False):
    for r in sorted(rows, key=lambda r: r["ok"] / max(1, r["total"])):
        print(f"  {r['song'][:36]:36} ok {r['ok']:3}/{r['total']:<3} early {r['early']:2} "
              f"late {r['late']:2} missed {r['missed']:2} spurious {r['spurious']:2} "
              f"words {r['words_on_screen']:4.0%}")
        if verbose:
            for d in r["detail"]:
                if d[0] != "ok":
                    print("       ", d)
    t = summarise(rows)
    print(f"ACCURACY {t['accuracy']:.1%}  ({t['ok']}/{t['total']}; early {t['early']}, "
          f"late {t['late']}, missed {t['missed']}, spurious {t['spurious']})  "
          f"words on screen {t['words_on_screen']:.1%}  perfect songs "
          f"{t['perfect_songs']}/{t['songs']}  lag after last-word onset: median "
          f"{t.get('lag_median', 0):+.2f}s [{t.get('lag_p10', 0):+.2f}, {t.get('lag_p90', 0):+.2f}]")
    if t.get("gap_transitions"):
        print(f"section hand-offs with a gap of 3 s or more: {t['gap_transitions']}; the next section's words "
              f"were on screen a median {t['gap_exposure_median']:.1f} s before being sung")


def parse_sets(sets):
    fcfg, acfg = {}, {}
    for s in sets or []:
        k, v = s.split("=")
        group, key = k.split(".")
        val = float(v)
        if key in ("jump_hold", "back_hold"):
            val = int(val)
        (fcfg if group == "follower" else acfg)[key] = val
    return fcfg, acfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("model")
    ap.add_argument("--songs", type=int)
    ap.add_argument("--only")
    ap.add_argument("--window", type=float, default=6.0)
    ap.add_argument("--margin", type=float, default=0.4)
    ap.add_argument("--hop", type=float, default=0.32)
    ap.add_argument("--set", action="append")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--source", default="mix", choices=["mix", "vocals"])
    ap.add_argument("--json")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    data = Path(a.data)
    cache = a.cache or str(data.parent / "cache")
    stems = sorted(p.stem for p in (data / "mp3").glob("*.mp3"))
    if a.source == "vocals":
        stems = [s for s in stems if (data / "vocals" / f"{s}.flac").exists()]
    if a.only:
        keys = a.only.lower().split(",")
        stems = [s for s in stems if any(k in s.lower() for k in keys)]
    stems = stems[: a.songs]
    fcfg, acfg = parse_sets(a.set)
    jobs = [(str(data), a.model, s, cache, (a.window, a.margin, a.hop), fcfg, acfg, a.source) for s in stems]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(run_one, jobs))
    else:
        rows = [run_one(j) for j in jobs]
    show(rows, a.v)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
