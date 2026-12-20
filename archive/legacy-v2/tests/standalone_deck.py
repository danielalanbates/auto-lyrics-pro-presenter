"""Prove the deck advances itself with AutoLyrics not in the loop.

The point of baking the timeline into the `.pro` file is that afterwards
nothing of ours has to be running. This test is the evidence for that claim:
it builds a deck, then plays *ProPresenter's own timeline* and watches the
slides change, with no player, no driver, and no trigger being sent — the only
API calls are `timeline/play` (which a human would do by pressing play in
ProPresenter) and read-back, which is the measurement, not the mechanism.

    python -m tests.standalone_deck                 # a song from the corpus
    python -m tests.standalone_deck --song Volcano

A pass means: every slide fired, in order, at the time the deck said it would.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger  # noqa: E402

from src.config import AppConfig  # noqa: E402
from src.deck_loader import DeckLoader  # noqa: E402
from src.local_playback import probe  # noqa: E402
from src.now_playing import NowPlaying  # noqa: E402
from src.propresenter_bridge import ProPresenterBridge  # noqa: E402
from src.section_timing import TimingModel  # noqa: E402
from src.timeline_deck import TimelineDeck  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "workspace" / "local-corpus.json"
TOLERANCE_S = 0.30      # how far from its baked time a cue may fire


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", type=str, default=None)
    ap.add_argument("--speed-limit", type=float, default=90.0,
                    help="stop watching after this many seconds of timeline")
    args = ap.parse_args()

    entries = [e for e in json.loads(CORPUS.read_text()) if e.get("synced")]
    if args.song:
        entries = [e for e in entries if args.song.lower() in e["name"].lower()]
    if not entries:
        raise SystemExit("no matching song in the corpus")
    entry = entries[0]

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    if not bridge.connect():
        raise SystemExit("ProPresenter unreachable")

    track = probe(entry["path"])
    loader = DeckLoader(None, dry_run=True)
    slides = loader.load(NowPlaying(track.key, track.name, track.artist, track.album,
                                    track.duration, 0.0, False))
    if not slides:
        raise SystemExit("no timed lyrics for that song")

    deck = TimelineDeck(bridge, TimingModel(), learn=False)
    if not deck.prepare(track, slides):
        raise SystemExit("deck did not reach ProPresenter")

    baked = [0.0] + [t + deck.lead_in for t in deck.cue_times[1:]]
    logger.info(f"playing ProPresenter's own timeline for '{track.name}' — "
                f"nothing else is running")

    bridge.timeline(deck.uuid, "rewind")
    bridge.timeline(deck.uuid, "play")

    # `active/timeline` describes whichever presentation is active, and until
    # our first cue fires that is still the last song — sitting paused at its
    # own end. Judging from that clock reads as "the timeline is already 272
    # seconds in" and every cue looks missed. Wait for a running clock first.
    t0 = time.time()
    while time.time() - t0 < 10:
        running, t_pp = bridge.timeline_state()
        if running:
            break
        time.sleep(0.05)
    else:
        raise SystemExit("ProPresenter's timeline never started running")

    seen: dict[int, float] = {}
    while True:
        running, t_pp = bridge.timeline_state()
        uid, live = bridge.live_slide()
        if uid and live is not None and uid.lower() == deck.uuid.lower() and live not in seen:
            seen[live] = t_pp
        if not running and seen:
            break
        if t_pp > args.speed_limit or time.time() - t0 > args.speed_limit + 30:
            break
        time.sleep(0.05)
    bridge.timeline(deck.uuid, "pause")

    within = [i for i in range(len(baked)) if i in seen and baked[i] <= args.speed_limit]
    print(f"\n{track.artist} — {track.name}: watched the first "
          f"{args.speed_limit:.0f}s of ProPresenter's timeline\n")
    print(f"{'slide':>6}{'baked':>10}{'fired':>10}{'error':>10}")
    errors = []
    ok = True
    for i in within:
        err = seen[i] - baked[i]
        errors.append(err)
        flag = "" if abs(err) <= TOLERANCE_S else "  <-- OFF"
        if flag:
            ok = False
        print(f"{i:>6}{baked[i]:>10.2f}{seen[i]:>10.2f}{err:>+10.2f}{flag}")

    expected = [i for i, t in enumerate(baked) if t <= args.speed_limit]
    missing = [i for i in expected if i not in seen]
    if missing:
        ok = False
        print(f"\nnever fired: {missing}")
    if errors:
        print(f"\nworst error {max(abs(e) for e in errors):.2f}s over "
              f"{len(errors)} cues, tolerance {TOLERANCE_S:.2f}s")
    print("\n" + ("PASS — the deck advances itself" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
