"""Replay a saved microphone capture through the harmony tracker, offline.

`tests.live_hundred --save-capture` keeps what the microphone heard for every
case under workspace/captures, with the capture-clock offset of playhead 0 in
the row. This runs the same `ChromaTracker` the follower runs — a four-second
buffer, the newest second as the query, a reading every quarter second —
over that audio against the case's own reference, and reports what the room
actually gave it: how many readings cleared the bar, the longest stretch
without one, and the position error against the true playhead while it did.

    python -m tests.capture_replay --rows workspace/hundred-smoke.jsonl
    python -m tests.capture_replay --rows workspace/hundred.jsonl --only iris --trace
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from loguru import logger  # noqa: E402

from src.acoustic_chroma import ChromaLocator, ChromaTracker  # noqa: E402
from src.follow_listen import (  # noqa: E402
    CHROMA_BUFFER_S, CHROMA_MIN_Z, CHROMA_QUERY_S, CHROMA_STEP_S)
from tests import pool as pool_mod  # noqa: E402
from tests.live_hundred import SAMPLE_RATE_16K, realise  # noqa: E402


def replay(case: dict, capture: np.ndarray, offset: float, trace: bool = False,
           query_s: float = CHROMA_QUERY_S, step_s: float = CHROMA_STEP_S,
           min_z: float = CHROMA_MIN_Z, decay_s: Optional[float] = None,
           reference: Optional[np.ndarray] = None) -> dict:
    """Run the tracker over a capture the way the follower would; errors are in SONG time."""
    r = realise(case, want_audio=True, want_player_audio=False)
    # The harmony reference is the RECORD, never the spliced performance.
    ref = reference if reference is not None else r.reference
    loc = ChromaLocator(ref, SAMPLE_RATE_16K)
    tracker = ChromaTracker(loc, decay_s=decay_s) if decay_s else ChromaTracker(loc)
    sr = SAMPLE_RATE_16K
    step, query = int(step_s * sr), int(query_s * sr)
    readings, ok, errs, gaps = 0, 0, [], []
    last_ok = None
    t = int(CHROMA_BUFFER_S * sr)
    while t <= len(capture):
        seg = capture[t - query:t]
        wall = t / sr
        rd = tracker.update(seg, wall)
        readings += 1
        truth = r.song_time(wall - offset)
        if rd is not None and rd.z >= min_z:
            ok += 1
            if 0 <= truth <= r.duration:
                errs.append(rd.song - truth)
            if last_ok is not None:
                gaps.append(wall - last_ok)
            last_ok = wall
            if trace and readings % 4 == 0:
                print(f"   {truth:7.1f}s  song {rd.song:7.1f}  err {rd.song - truth:+6.2f}  z {rd.z:5.1f}")
        elif trace and readings % 8 == 0:
            print(f"   {truth:7.1f}s  --- {'no reading' if rd is None else f'z {rd.z:4.1f} at {rd.song:6.1f}'}")
        t += step
    errs_abs = sorted(abs(e) for e in errs)
    return {
        "readings": readings, "over_bar": ok, "over_bar_pct": round(100 * ok / max(1, readings), 1),
        "longest_gap_s": round(max(gaps), 1) if gaps else None,
        "err_median": round(statistics.median(errs), 3) if errs else None,
        "err_p90_abs": round(errs_abs[int(0.9 * (len(errs_abs) - 1))], 3) if errs_abs else None,
        "err_worst": round(max(errs, key=abs), 3) if errs else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--query", type=float, default=CHROMA_QUERY_S, help="seconds of audio per reading")
    ap.add_argument("--step", type=float, default=CHROMA_STEP_S)
    ap.add_argument("--min-z", type=float, default=CHROMA_MIN_Z)
    ap.add_argument("--decay", type=float, default=None, help="tracker belief decay (s)")
    ap.add_argument("--follow", action="store_true",
                    help="run the whole follower over each capture and score it like the live run")
    args = ap.parse_args()
    logger.remove()
    import soundfile as sf
    pool = pool_mod.load_pool()
    cases = {c["id"]: c for c in pool["cases"]}
    if args.follow:
        return main_follow(args, cases)
    for line in args.rows.read_text().splitlines():
        row = json.loads(line)
        if args.only and not any(o in row["id"] for o in args.only):
            continue
        cap = row.get("capture")
        if not cap or not Path(cap).exists() or row.get("capture_offset_s") is None:
            print(f"{row['id']}: no capture saved")
            continue
        if row["kind"] in ("cover", "band"):
            print(f"{row['id']}: no harmony reference for a {row['kind']} case")
            continue
        if "n" in row and cases.get(row["id"]) is None:
            print(f"{row['id']}: not in the current pool")
            continue
        audio, sr = sf.read(cap, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        assert sr == SAMPLE_RATE_16K, sr
        print(f"\n{row['id']}  ({row.get('status')}, {row.get('right')}/{row.get('scored')} lines)")
        res = replay(cases[row["id"]], audio, float(row["capture_offset_s"]), trace=args.trace,
                     query_s=args.query, step_s=args.step, min_z=args.min_z, decay_s=args.decay)
        print("   " + "  ".join(f"{k} {v}" for k, v in res.items()))
    return 0



# --------------------------------------------------------------------------- #
# the whole follower, offline, scored like the live run
# --------------------------------------------------------------------------- #

def follow_capture(case: dict, capture: np.ndarray, offset: float, trace: bool = False) -> dict:
    """Run `ListenFollower` over a capture on a fake clock and score it.

    The clock is capture time; the playhead is capture time minus the
    recorded offset; the bridge remembers what it was told, when. What comes
    out is the same STRICT / RECOVERY verdict the live run gives — so a
    change to the follower's policy can be judged against every saved
    capture in a minute instead of an afternoon of speakers.
    """
    from src.config import AppConfig
    from src.follow_listen import CHROMA_BUFFER_S, CHROMA_STEP_S, ListenFollower
    from src.section_timing import TimingModel, song_key
    from tests.live_hundred import FakeBridge, score_case, passes

    r = realise(case, want_audio=True, want_player_audio=False)
    sr = SAMPLE_RATE_16K
    clock = {"t": 0.0}
    bridge = FakeBridge(clock=lambda: clock["t"] - offset)
    bridge.focus_presentation("replay")
    config = AppConfig()
    config.audio.chunk_duration = CHROMA_STEP_S
    config.audio.buffer_size = CHROMA_BUFFER_S
    model = TimingModel(path=str(Path("workspace") / "replay-timing.json"))
    follower = ListenFollower(bridge, r.deck, case["title"],
                              song_id=song_key(case["artist"], case["title"]),
                              config=config, model=model, capture_latency=0.0, confirm=False,
                              position_fn=lambda: clock["t"] - offset, reference=r.reference,
                              clock=lambda: clock["t"], probe_overrides=False, learn=False)
    follower.open_deck()
    step, buf = int(CHROMA_STEP_S * sr), int(CHROMA_BUFFER_S * sr)
    t = step
    while t <= len(capture):
        clock["t"] = t / sr
        window = np.zeros(buf, dtype=np.float32)
        chunk = capture[max(0, t - buf):t]
        window[-len(chunk):] = chunk
        follower.on_audio(window, sr)
        follower.tick()
        t += step
    # The deck was opened on slide 0 before the playhead started (negative
    # time); it is up from playhead 0. Everything else keeps its own time.
    opened = [int(i) for p, i in bridge.shown if p < 0]
    shown = [(0.0, opened[-1] if opened else 0)] + [(float(p), int(i)) for p, i in bridge.shown if p >= 0]
    sc = score_case(r.deck, r.truth, shown, r.changes)
    summary = sc.summary()
    row = {"strict": sc.strict, "recovery": sc.recovery, "changes": r.changes}
    summary["pass"] = passes(row)
    summary["re_anchors"] = follower.re_anchors
    if trace:
        for v in sc.wrong:
            print(f"      wrong {v.t:7.1f}s wanted {v.wanted} shown {v.shown}  {v.text[:40]}")
    return summary


def main_follow(args, pool_cases: dict) -> int:
    import soundfile as sf
    total = ok = 0
    for line in args.rows.read_text().splitlines():
        row = json.loads(line)
        if args.only and not any(o in row["id"] for o in args.only):
            continue
        if row["kind"] in ("cover", "band"):
            continue
        cap = row.get("capture")
        if not cap or not Path(cap).exists() or row.get("capture_offset_s") is None:
            continue
        audio, sr = sf.read(cap, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        s = follow_capture(pool_cases[row["id"]], audio, float(row["capture_offset_s"]), trace=args.trace)
        total += 1
        ok += 1 if s["pass"] else 0
        recs = "; ".join(f"{x['what'][:18]} back in {x['recovered_s']}s" for x in s.get("recoveries", []))
        print(f"   {row['id'][:40]:40} {'PASS' if s['pass'] else 'FAIL'} {s['right']}/{s['scored']}  "
              f"lead {s['median_lead']} delay {s['median_delay']} never_up {s['never_up']} "
              f"re_anchors {s['re_anchors']}  {recs}")
    print(f"   {ok}/{total} pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
