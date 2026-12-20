"""Play real songs out loud and judge the only question the room cares about.

Every slide is scored on one thing: **was it live on the screen before its
first word was sung?** Nothing analytical can answer that — it folds in the
decode, the sync between the audio device and ProPresenter's timeline clock,
ProPresenter's own scheduler, and whatever else the Mac was doing.

    python -m tests.timeline_playback --songs 8            # a varied selection
    python -m tests.timeline_playback --songs 8 --seed 3   # a different one
    python -m tests.timeline_playback --song "Amsterdam"   # one by name

Songs come from `workspace/local-corpus.json` (build it with
`python -m tests.local_corpus`), and the selection deliberately spreads across
genre, length and slide count rather than taking the first N.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger  # noqa: E402

from src.autolyrics import run_track  # noqa: E402
from src.config import AppConfig  # noqa: E402
from src.local_playback import LocalPlayer, probe  # noqa: E402
from src.propresenter_bridge import ProPresenterBridge  # noqa: E402
from src.section_timing import TimingModel  # noqa: E402
from src.timeline_deck import Report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "workspace" / "local-corpus.json"
RESULTS = ROOT / "workspace" / "timeline-playback-results.json"


def load_corpus() -> list[dict]:
    """Songs with usable synced lyrics, one entry per song.

    The library holds the same track in more than one place — a compilation and
    an album, iCloud and local — and testing the same song three times looks
    like three passes while proving one.
    """
    if not CORPUS.exists():
        raise SystemExit(f"no corpus at {CORPUS} — run: python -m tests.local_corpus")
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for e in json.loads(CORPUS.read_text()):
        if not e.get("synced"):
            continue
        key = (e["artist"].strip().lower(), e["name"].strip().lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out


def choose(entries: list[dict], n: int, seed: int = 0) -> list[dict]:
    """A spread across genre, length and slide count — not simply the first N.

    Testing eight tracks off one album proves the album works. Buckets first,
    then one at random from each, so a pass means the varied case passed.
    """
    rng = random.Random(seed)
    buckets: dict[tuple, list[dict]] = {}
    for e in entries:
        key = (
            (e.get("genre") or "?").split("/")[0].strip().lower(),
            e["duration"] // 60,              # minute band
            min(e["slides"] // 10, 3),        # slide-count band
        )
        buckets.setdefault(key, []).append(e)
    keys = sorted(buckets)
    rng.shuffle(keys)
    picked: list[dict] = []
    artists: set[str] = set()
    while keys and len(picked) < n:
        for k in list(keys):
            if len(picked) >= n:
                break
            group = buckets[k]
            # Prefer an artist not already in the set: three tracks off one
            # album share an engineer, a loudness and a lyric style, and pass
            # or fail together.
            fresh = [e for e in group if e["artist"].lower() not in artists]
            pool = fresh or group
            choice = pool[rng.randrange(len(pool))]
            group.remove(choice)
            picked.append(choice)
            artists.add(choice["artist"].lower())
            if not group:
                keys.remove(k)
    return picked


def judge(r: Report) -> tuple[bool, str]:
    """Pass only if every slide fired, in order, before its own first word."""
    if not r.completed:
        return False, "did not complete"
    if len(r.fired) != r.slides:
        missing = [i for i in range(r.slides) if i not in r.fired]
        return False, f"{len(r.fired)}/{r.slides} slides, missing {missing[:6]}"
    late = r.late()
    if late:
        worst = max(r.fired[i] - r.lyric_times[i] for i in late)
        return False, f"{len(late)} slide(s) late, worst {worst:.2f}s: {late[:6]}"
    order = [i for i, _ in sorted(r.fired.items(), key=lambda kv: kv[1])]
    if order != sorted(order):
        return False, "out of order"
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--song", type=str, default=None, help="substring of one song's name")
    args = ap.parse_args()

    entries = load_corpus()
    if args.song:
        picked = [e for e in entries if args.song.lower() in e["name"].lower()][: args.songs]
    else:
        picked = choose(entries, args.songs, seed=args.seed)
    if not picked:
        raise SystemExit("nothing to play")

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    if not bridge.connect():
        raise SystemExit("ProPresenter unreachable — Settings → Network → Enable Network")

    model = TimingModel()
    player = LocalPlayer()
    results = []
    logger.info(f"playing {len(picked)} songs out loud "
                f"(~{sum(e['duration'] for e in picked) / 60:.0f} minutes)")

    try:
        for i, e in enumerate(picked, 1):
            track = probe(e["path"])
            logger.info(f"[{i}/{len(picked)}] {track.artist} — {track.name} "
                        f"({track.duration:.0f}s, {e['slides']} slides, {e.get('genre', '?')})")
            report = run_track(track, bridge, model, player)
            if not isinstance(report, Report):
                results.append({"track": f"{track.artist} — {track.name}",
                                "pass": False, "why": "no deck / no lyrics"})
                continue
            ok, why = judge(report)
            leads = report.leads()
            results.append({
                "track": report.track,
                "genre": e.get("genre", ""),
                "duration": e["duration"],
                "slides": report.slides,
                "fired": len(report.fired),
                "pass": ok,
                "why": why,
                "median_lead": round(sorted(leads)[len(leads) // 2], 3) if leads else None,
                "min_lead": round(min(leads), 3) if leads else None,
                "sync_offset_ms": round(report.sync_offset * 1000, 1),
                "max_drift_ms": round(report.max_drift * 1000, 1),
                "late": report.late(),
            })
            logger.info(f"    {'PASS' if ok else 'FAIL ' + why}")
    except KeyboardInterrupt:
        logger.info("stopped")
    finally:
        player.stop()

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 88)
    for r in results:
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['track'][:40]:<40} "
              f"{r.get('fired', 0):>3}/{r.get('slides', 0):<3} "
              f"lead med {str(r.get('median_lead')):>6}s min {str(r.get('min_lead')):>6}s "
              f"sync {r.get('sync_offset_ms', 0):>+6.0f}ms drift {r.get('max_drift_ms', 0):>5.0f}ms"
              + (f"  {r['why']}" if r.get("why") else ""))
    passed = sum(1 for r in results if r["pass"])
    print(f"\n{passed}/{len(results)} songs perfect — every slide live before its first word")
    print(f"results → {RESULTS}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
