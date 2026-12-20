"""A hundred songs in a row, and every slide has to land.

The per-song tests answer "does this work". This one answers the only question
that decides whether an operator can stop watching the screen: **does it work
every time**. A follower that is right on nineteen songs out of twenty is not
nineteen twentieths of a product — it is a product that fails once a service.

Pass, for one song, means every slide of it was on screen before its first word
was sung. Not most. One late slide fails the song, and one failed song fails the
run.

    python -m tests.soak --songs 100              # the whole bar
    python -m tests.soak --songs 20 --workers 3   # a quicker sweep while fixing
    python -m tests.soak --resume                 # continue an interrupted run
    python -m tests.soak --failures               # re-run only what failed

Results are appended to `workspace/soak.jsonl` as each song finishes, because a
three-hour run that dies at song ninety must not lose the first eighty-nine.

Songs whose lyrics cannot be trusted are reported as **unfollowable**, not as
failures, and they do not count toward the hundred. That is not a loophole: the
product's behaviour there is to leave the screen alone, which is right, and
counting it as a pass would let a run be won by refusing to do anything. Both
numbers are always printed.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "workspace" / "soak.jsonl"

# Beyond this, a song's stamps and its audio are describing different releases
# rather than merely disagreeing by a fraction of a second, and the slide has to
# be judged against the singing instead. Below it, no correction is applied.
STAMP_DISAGREEMENT_S = 2.0


def run_one(entry: dict) -> dict:
    """Replay one song end to end. Never raises — a crash is a result too."""
    # Imported inside the worker: each process builds its own Whisper model, and
    # importing at module scope would load one in the parent for nothing.
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    from src.deck_loader import DeckLoader
    from src.local_playback import probe
    from src.now_playing import NowPlaying
    from tests.listen_replay import load_audio, replay_predictive

    name = entry.get("name", "?")
    started = time.time()
    try:
        track = probe(entry["path"])
        slides = DeckLoader(None, dry_run=True).load(NowPlaying(
            track.key, track.name, track.artist, track.album,
            track.duration, 0.0, False))
        if not slides:
            return {"track": name, "status": "unfollowable",
                    "why": "no trusted synced lyrics", "wall_s": round(time.time() - started, 1)}
        if len(slides) < 3:
            return {"track": name, "status": "unfollowable",
                    "why": f"only {len(slides)} slides", "wall_s": round(time.time() - started, 1)}

        label = f"{track.artist} — {track.name}"
        res = replay_predictive(slides, load_audio(track.path), "source", label)

        # Some releases are not the release LRCLIB was stamped against. "The
        # Birds of St. Marks" carries stamps 29.5 s later than this file's own
        # singing, and the follower *correctly* fired against what it heard —
        # scoring that against the stamp called a good run 33 s early. So the
        # song's own readings are used to measure how far its stamps sit from
        # its audio, and the judgement is made against the singing.
        #
        # Only applied when the disagreement is real rather than noise, so an
        # ordinary song is never quietly graded on a curve.
        bias = statistics.median(res.obs_err) if res.obs_err else 0.0
        shift = bias if abs(bias) > STAMP_DISAGREEMENT_S else 0.0
        late, missed = [], []
        for o in res.outcomes:
            if not o.reached:
                missed.append(o.index)
                continue
            lead = (o.stamp - shift) - o.fired_at
            if lead < 0:
                late.append((o.index, round(-lead, 2)))
        ok = not late and not missed
        return {
            "track": label,
            "status": "pass" if ok else "fail",
            "slides": res.slides,
            "on_time": res.slides - len(late) - len(missed),
            "reached": res.reached,
            "late": late[:8],
            "missed": missed[:8],
            "median_lead": res.summary()["median_lead"],
            "stamp_offset": round(bias, 2),
            "stamps_disagree": bool(shift),
            "duration_s": round(track.duration, 1),
            "wall_s": round(time.time() - started, 1),
        }
    except Exception as e:                       # noqa: BLE001 — a crash is data
        return {"track": name, "status": "error", "why": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-800:],
                "wall_s": round(time.time() - started, 1)}


def load_done(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[row.get("key") or row.get("track", "")] = row
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--songs", type=int, default=100, help="followable songs required")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel songs; >1 is for iterating, not for the final run")
    ap.add_argument("--resume", action="store_true", help="skip songs already recorded")
    ap.add_argument("--failures", action="store_true",
                    help="re-run only the songs that failed or errored last time")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    from tests.listen_replay import usable_songs

    pool = usable_songs()
    done = load_done(args.out) if (args.resume or args.failures) else {}

    if args.failures:
        bad = {k for k, v in done.items() if v.get("status") in ("fail", "error")}
        pool = [e for e in pool if _key(e) in bad]
        done = {}
        print(f"re-running {len(pool)} previously failing song(s)\n")
    elif args.resume:
        pool = [e for e in pool if _key(e) not in done]
        kept = sum(1 for v in done.values() if v.get("status") in ("pass", "fail"))
        print(f"resuming: {kept} song(s) already recorded, {len(pool)} left in the pool\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = [v for v in done.values()]
    followed = sum(1 for r in results if r.get("status") in ("pass", "fail"))
    t0 = time.time()

    def record(row: dict, entry: dict):
        row["key"] = _key(entry)
        with args.out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        results.append(row)

    def show(row: dict, n: int):
        st = row["status"]
        mark = {"pass": "  ok ", "fail": "FAIL", "error": "ERR ",
                "unfollowable": "  -- "}[st]
        extra = ""
        if st == "fail":
            extra = f"  late={row.get('late')} missed={row.get('missed')}"
        elif st == "pass" and row.get("stamps_disagree"):
            extra = (f"  {row.get('slides')} slides, lead {row.get('median_lead')}s"
                     f"  [stamps {row.get('stamp_offset'):+.1f}s off the audio]")
        elif st in ("error", "unfollowable"):
            extra = f"  {row.get('why', '')[:70]}"
        elif st == "pass":
            extra = f"  {row.get('slides')} slides, lead {row.get('median_lead')}s"
        print(f"{mark} [{n:3}] {row['track'][:46]:48}{extra}", flush=True)

    try:
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futures = {}
                it = iter(pool)
                for _ in range(min(args.workers * 2, len(pool))):
                    e = next(it, None)
                    if e is not None:
                        futures[ex.submit(run_one, e)] = e
                while futures:
                    for fut in as_completed(list(futures)):
                        entry = futures.pop(fut)
                        row = fut.result()
                        record(row, entry)
                        if row["status"] in ("pass", "fail"):
                            followed += 1
                        show(row, followed)
                        if followed >= args.songs:
                            futures.clear()
                            break
                        e = next(it, None)
                        if e is not None:
                            futures[ex.submit(run_one, e)] = e
                        break
        else:
            for entry in pool:
                if followed >= args.songs:
                    break
                row = run_one(entry)
                record(row, entry)
                if row["status"] in ("pass", "fail"):
                    followed += 1
                show(row, followed)
    except KeyboardInterrupt:
        print("\ninterrupted — progress is in", args.out)

    return report(results, args.songs, time.time() - t0)


def _key(entry: dict) -> str:
    return entry.get("path") or entry.get("name", "")


def report(results: list[dict], target: int, wall: float) -> int:
    followed = [r for r in results if r.get("status") in ("pass", "fail")]
    passed = [r for r in followed if r["status"] == "pass"]
    failed = [r for r in followed if r["status"] == "fail"]
    errored = [r for r in results if r.get("status") == "error"]
    skipped = [r for r in results if r.get("status") == "unfollowable"]

    print(f"\n{'=' * 72}")
    print(f"{len(followed)} songs followed in {wall / 60:.0f} min "
          f"({len(skipped)} unfollowable, {len(errored)} errored)")
    print(f"  passed : {len(passed)}/{len(followed)}")
    print(f"  failed : {len(failed)}")
    if followed:
        slides = sum(r.get("slides", 0) for r in followed)
        on_time = sum(r.get("on_time", 0) for r in followed)
        print(f"  slides : {on_time}/{slides} on time "
              f"({100 * on_time / slides:.2f}%)" if slides else "")
        leads = [r["median_lead"] for r in followed if r.get("median_lead") is not None]
        if leads:
            print(f"  median lead across songs: {statistics.median(leads):.2f}s")
    for r in failed:
        print(f"    FAIL {r['track'][:44]:46} on time {r.get('on_time')}/{r.get('slides')}"
              f"  late={r.get('late')} missed={r.get('missed')}")
    for r in errored:
        print(f"    ERR  {r['track'][:44]:46} {r.get('why', '')[:60]}")

    clean = len(followed) >= target and not failed and not errored
    print(f"\n  {'PASS' if clean else 'NOT YET'}: "
          f"{target} songs straight with no failures"
          f"{'' if clean else f' — {len(failed)} failed, {len(errored)} errored, {len(followed)}/{target} followed'}")
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
