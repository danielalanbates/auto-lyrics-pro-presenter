"""The real thing: songs out the speakers, into the microphone, driving ProPresenter.

Every other test in this repo can be fooled, each in its own way. The offline
replay hands the pipeline a clean decode of the file; `harness.simulate` scores
Whisper against a deck built from Whisper. Neither one puts air between the
speaker and the microphone, and air is where the listening path actually lives —
along with the fan, the room, and the operator's 30 % volume cap.

So this test plays real songs out loud at that volume, listens on the built-in
microphone, and moves slides in real ProPresenter. Nothing is mocked. Two
independent judgements are recorded per slide:

  * **on time** — was the slide up before its first word was sung? Playback is
    ours, so the true playhead is known to the sample and the score is not the
    estimator grading its own homework.
  * **confirmed** — did ProPresenter report showing that slide afterwards?
    Sending a trigger and the congregation seeing a slide are separate claims.

    python -m tests.live_listen --songs 4
    python -m tests.live_listen --track Volcano --confirm

Songs are picked spread across genre, length and artist: eight tracks off one
album share a vocal mix and pass or fail together.
"""

from __future__ import annotations

import _thread
import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger  # noqa: E402

from src.config import AppConfig  # noqa: E402
from src.follow_listen import PREROLL_S, follow  # noqa: E402
from src.local_playback import PlaybackError, probe  # noqa: E402
from src.propresenter_bridge import ProPresenterBridge  # noqa: E402
from src.section_timing import TimingModel  # noqa: E402
from tests.harness import MAX_OUTPUT_VOLUME, force_speakers, set_test_volumes  # noqa: E402
from tests.listen_replay import usable_songs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "workspace" / "live-listen-results.json"


class _Cutoff(threading.Timer):
    """Ends a song early by delivering Ctrl-C to the main thread on time.

    `follow` has no early-exit argument, and it must not be fooled with a
    shortened Track: the deck is resolved on the track's exact duration, so
    trimming that would load a different song's lyrics. What `follow` does
    have is a KeyboardInterrupt handler that stops the player, releases the
    microphone and still returns the score — so a timer delivers exactly that
    to the main thread once the song has played for --max-seconds. The
    pre-roll is added because the music does not start until it has passed.
    """

    def __init__(self, seconds: float):
        super().__init__(seconds, self._fire)
        self.daemon = True
        self.fired = False

    def _fire(self):
        self.fired = True
        _thread.interrupt_main()


def _truncate(res: dict, max_seconds: float) -> dict:
    """Score only the slides whose words fell before the cutoff.

    Everything after it was never played, so counting it as missed would
    fail every smoke run on purpose.
    """
    rows = [r for r in res.get("rows", []) if r[1] <= max_seconds]
    late = [-r[3] for r in rows if r[2] is not None and r[3] < 0]
    res["rows"] = rows
    res["slides"] = len(rows)
    res["reached"] = sum(1 for r in rows if r[2] is not None)
    res["on_time"] = sum(1 for r in rows if r[2] is not None and r[3] >= 0)
    res["worst_late"] = round(max(late), 2) if late else 0.0
    res["truncated_at_s"] = max_seconds
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--songs", type=int, default=4)
    ap.add_argument("--track", help="run one track by name substring")
    ap.add_argument("--confirm", action="store_true",
                    help="read each fired slide back from ProPresenter")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="stop each song this many seconds in (for a quick smoke run)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="INFO")

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    if not bridge.connect():
        print("ProPresenter unreachable — Settings → Network → Enable Network")
        return 2

    force_speakers()
    set_test_volumes()
    print(f"speakers pinned, output volume {MAX_OUTPUT_VOLUME}%\n")

    pool = usable_songs()
    if args.track:
        pool = [r for r in pool if args.track.lower() in r["name"].lower()]
        if not pool:
            print(f"no corpus song matching '{args.track}'")
            return 1
    pool = pool[:args.songs]

    # One model across the run, so the per-section leads learned on song one are
    # in place for song four — which is how a real service works.
    model = TimingModel()
    results = []
    for entry in pool:
        try:
            track = probe(entry["path"])
        except PlaybackError as e:
            print(f"skip {entry['name']}: {e}")
            continue
        print(f"\n=== {track.artist} — {track.name} "
              f"({track.duration:.0f}s) — playing out loud ===")
        t0 = time.time()
        cutoff = _Cutoff(PREROLL_S + args.max_seconds) if args.max_seconds > 0 else None
        if cutoff:
            cutoff.start()
        try:
            res = follow(track, bridge, play=True, verify=True,
                         confirm=args.confirm, model=model)
        except PlaybackError as e:
            print(f"  skipped: {e}")
            continue
        except KeyboardInterrupt:
            # `follow` swallows the cutoff's interrupt itself; one that reaches
            # here landed outside its loop, or came from a person.
            if not (cutoff and cutoff.fired):
                print("\ninterrupted")
                break
            print("  cut off outside the follow loop — no score for this song")
            continue
        finally:
            if cutoff:
                cutoff.cancel()
        if cutoff and cutoff.fired:
            res = _truncate(res, args.max_seconds)
            print(f"  stopped at {args.max_seconds:.0f}s by --max-seconds")
        res["wall_s"] = round(time.time() - t0, 1)
        results.append(res)
        rows = res.get("rows", [])
        print(f"  on time {res.get('on_time', 0)}/{res['slides']}   "
              f"reached {res.get('reached', 0)}/{res['slides']}   "
              f"worst late {res.get('worst_late', 0)}s   "
              f"position error {res.get('position_error_median', '?')}s   "
              f"re-anchors {res['re_anchors']}")
        if args.confirm:
            print(f"  ProPresenter confirmed {res['pp_confirmed']} slide(s); "
                  f"unconfirmed {res['pp_unconfirmed']}")
        for idx, stamp, got, lead in rows:
            if got is None or lead < 0:
                flag = "MISS" if got is None else "LATE"
                when = f"{got:7.1f}s" if got is not None else "  never"
                print(f"    {flag} slide {idx:<3} word {stamp:7.1f}s  up {when}")

    if not results:
        print("\nnothing ran")
        return 1

    slides = sum(r["slides"] for r in results)
    on_time = sum(r.get("on_time", 0) for r in results)
    reached = sum(r.get("reached", 0) for r in results)
    errs = [r["position_error_median"] for r in results if "position_error_median" in r]
    print(f"\n{'=' * 68}")
    print(f"{len(results)} songs played out loud, {slides} slides")
    print(f"  reached  : {reached}/{slides} ({100 * reached / slides:.1f}%)")
    print(f"  on time  : {on_time}/{slides} ({100 * on_time / slides:.1f}%)")
    if errs:
        print(f"  position estimate error, median of medians: "
              f"{statistics.median(errs):+.2f}s")
    if args.confirm:
        conf = sum(r["pp_confirmed"] for r in results)
        print(f"  ProPresenter confirmed: {conf} slide trigger(s)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str))
    print(f"  written  : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
