"""One table: both estimators over every cached performance.

Tuning an estimator against one song teaches it that song. This runs the word
route and the particle cloud over everything that has a transcription cache on
disk — the cover captures (studio lyrics, live band) and the spliced
performances (repeat / skip / vamp) — and prints one line per case and one
total, so a change is judged on all of it at once and costs seconds.

    python -m tests.bench_estimators
    python -m tests.bench_estimators --only particle --covers
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def cover_cases():
    from tests import cover_replay as cr
    manifest = json.loads(cr.PLAYLIST.read_text())
    cached = list(cr.CACHE.glob("*.json")) if cr.CACHE.exists() else []
    out = []
    for row in manifest["songs"]:
        slug = row["slug"]
        if not (cr.RECORDINGS / f"{slug}.wav").exists():
            continue
        if not any(slug[:30] in c.name for c in cached):
            continue
        out.append(slug)
    return out


def run_cover(slug: str, estimator: str, model: str, hop: float, buf: float):
    from tests import cover_replay as cr
    os.environ["AUTOLYRICS_ESTIMATOR"] = estimator
    case = cr.mic_case(slug)
    if not case:
        return None
    name, deck_name, perf, deck, audio = case
    import hashlib, re
    key = hashlib.sha1(name.encode()).hexdigest()[:8] + "-" + re.sub(r"[^a-z0-9]+", "-", name.lower())[:40]
    windows = cr.hear(audio, key, model, hop, buf, use_cache=True)
    charged = cr.MODEL_LATENCY_S.get(model)
    if charged:
        windows = [cr.Window(w.t, w.start, w.words, charged) for w in windows]
    shown, est, pos = cr.follow(deck, windows, len(audio) / cr.SAMPLE_RATE)
    res = cr.score(name, deck_name, perf, deck, shown, windows, est)
    res.re_anchors = pos.re_anchors
    return res.summary()


def run_flow(track: str, estimator: str):
    from tests import live_flow as lf
    from tests.listen_replay import usable_songs, load_audio
    from src.deck_loader import DeckLoader
    from src.local_playback import probe
    from src.now_playing import NowPlaying
    os.environ["AUTOLYRICS_ESTIMATOR"] = estimator
    pool = [r for r in usable_songs() if track.lower() in r["name"].lower()]
    if not pool:
        return []
    tr = probe(pool[0]["path"])
    slides = DeckLoader(None, dry_run=True).load(NowPlaying(
        tr.key, tr.name, tr.artist, tr.album, tr.duration, 0.0, False))
    audio = load_audio(tr.path)
    rows = []
    for m in ("repeat", "skip", "vamp"):
        perf = lf.build(audio, slides, m, section="longest")
        if perf is None:
            continue
        slug = "".join(c if c.isalnum() else "-" for c in tr.name).lower()
        cache = ROOT / "workspace" / "flow-words" / f"{slug}-longest-{m}.json"
        if not cache.exists():
            continue
        res = lf.follow(perf, slides, cache=cache)
        rows.append((m, res["slide_recovered_s"][0], res["changes"][0]["worst_err_s"],
                     res["median_abs_error"]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=["words", "particle"])
    ap.add_argument("--covers", action="store_true", help="covers only")
    ap.add_argument("--flows", action="store_true", help="spliced performances only")
    ap.add_argument("--model", default="distil-small.en")
    ap.add_argument("--hop", type=float, default=3.0)
    ap.add_argument("--buffer", type=float, default=12.0)
    args = ap.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    ests = [args.only] if args.only else ["words", "particle"]
    if not args.flows:
        print("\nCOVERS — studio lyrics on the deck, the live cut in the room")
        print(f"  {'case':42} {'est':8} {'on time':>9} {'wrong%':>7} {'lead':>6} {'reanch':>6}")
        totals = {e: [0, 0, 0.0, 0.0] for e in ests}
        for slug in cover_cases():
            for e in ests:
                s = run_cover(slug, e, args.model, args.hop, args.buffer)
                if not s:
                    continue
                totals[e][0] += s["on_time"]; totals[e][1] += s["scored"]
                print(f"  {slug[:42]:42} {e:8} {s['on_time']:>4}/{s['scored']:<4} {s['wrong_pct']!s:>7} "
                      f"{s['median_lead']!s:>6} {s['re_anchors']:>6}")
        for e in ests:
            on, n = totals[e][0], totals[e][1]
            print(f"  {'TOTAL':42} {e:8} {on:>4}/{n:<4} {100 * on / max(1, n):5.1f}%")
    if not args.covers:
        print("\nSPLICED — the band repeats / skips / vamps (right slide back, worst error)")
        flows = sorted({p.name.rsplit("-longest-", 1)[0] for p in (ROOT / "workspace" / "flow-words").glob("*.json")})
        for e in ests:
            allrec = []
            for slug in flows:
                rows = run_flow(slug.replace("-", " "), e)
                for m, rec, worst, med in rows:
                    allrec.append(rec)
                    print(f"  {slug[:30]:30} {m:7} {e:8} back in {('never' if rec is None else f'{rec:5.1f}s'):>7}"
                          f"  worst {worst!s:>6}s  median err {med!s:>5}s")
            got = [r for r in allrec if r is not None]
            print(f"  {'TOTAL':30} {'':7} {e:8} within 12 s: {sum(1 for r in got if r <= 12)}/{len(allrec)}"
                  f"  median {statistics.median(got) if got else '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
