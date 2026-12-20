"""End to end through the real ProPresenter, with no sound at all.

A test song's lyrics become a deck (sections + arrangement), the deck is imported
into the running ProPresenter, and the recording is fed to AutoLyrics as if it
were a microphone. Every slide change AutoLyrics decides is sent over
ProPresenter's network API and read back, so this measures the whole chain:
recognition, decision, the API call and ProPresenter's own response time.

    live_test.py DATA MODEL_DIR NAME [--source vocals|mix] [--realtime]

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from autolyrics import deck, model as models  # noqa: E402
from autolyrics.engine import Event, Session  # noqa: E402
from autolyrics.audio import FileSource  # noqa: E402
from autolyrics.propresenter import ProPresenter, ProPresenterError  # noqa: E402
from autolyrics.follower import FollowerConfig  # noqa: E402
from autolyrics.aligner import AlignerConfig  # noqa: E402
from evalkit import load_truth  # noqa: E402
from eval_follow import score  # noqa: E402


def find_deck(pp: ProPresenter, name: str, wait: float = 60.0) -> str:
    t0 = time.monotonic()
    while time.monotonic() - t0 < wait:
        for uuid, title in pp.library():
            if uuid and title.startswith(name):
                try:
                    if pp.song(uuid).slides:
                        return uuid
                except ProPresenterError:
                    pass            # still being imported
        time.sleep(1.0)
    raise ProPresenterError(f"{name!r} never appeared in ProPresenter's library")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("model")
    ap.add_argument("name", help="part of the test song's file name")
    ap.add_argument("--source", default="mix", choices=["mix", "vocals"])
    ap.add_argument("--realtime", action="store_true", help="play on the recording's own clock")
    ap.add_argument("--decks", default=str(HERE.parent.parent / "testdecks"))
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()

    data = Path(a.data)
    stem = next(p.stem for p in sorted((data / "mp3").glob("*.mp3")) if a.name.lower() in p.stem.lower())
    truth = load_truth(data, stem, source=a.source)
    sections, arrangement = deck.sections_of(truth.song)
    name = deck.deck_name("AutoLyrics Test " + stem[:24], sections, arrangement)
    Path(a.decks).mkdir(exist_ok=True)

    pp = ProPresenter()
    print("ProPresenter:", pp.connect(), "port", pp.port)
    path = deck.write(name, sections, arrangement, a.decks)
    deck.import_into_propresenter(path)
    uuid = find_deck(pp, name)
    song = pp.song(uuid)
    same = [s.text for s in song.slides] == [s.text for s in truth.song.slides]
    print(f"deck {name!r}: {len(song.slides)} slides in ProPresenter, "
          f"{len(truth.song.slides)} expected, text identical: {same}")
    if not same:
        return 1
    for s, t in zip(song.slides, truth.song.slides):
        s.section = t.section

    fcfg, acfg = FollowerConfig(), AlignerConfig()
    for kv in a.set:
        k, v = kv.split("=")
        side, field = k.split(".")
        setattr(fcfg if side == "follower" else acfg, field, type(getattr(fcfg if side == "follower" else acfg, field))(float(v)))

    mdl = models.load(a.model, threads=2)
    audio = truth.decode()
    latencies: list[float] = []
    sent: list[tuple[float, int]] = []

    def on_event(e: Event) -> None:
        if e.kind == "slide":
            idx = song.slides[e.slide].pp_index
            seen = pp.wait_for(uuid, idx, timeout=3.0)
            latencies.append(seen if seen is not None else float("nan"))
            sent.append((e.audio_time, e.slide))
        elif e.kind == "error":
            print("  error:", e.message)

    session = Session(song, mdl, pp, None, fcfg, acfg, on_event)
    pp.trigger(uuid, 0)
    pp.wait_for(uuid, 0)
    session.start(0)
    t0 = time.monotonic()
    for _, block in FileSource(audio, realtime=a.realtime).blocks():
        session.feed(block)
    took = time.monotonic() - t0

    res = score(truth, session.follower, session.changes)
    lat = np.array([x for x in latencies if x == x])
    print(f"followed {len(audio) / 16000:.0f} s of audio in {took:.0f} s "
          f"({'real time' if a.realtime else 'accelerated'}), no sound output")
    print(f"slide changes: ok {res['ok']}/{res['total']}  early {res['early']}  "
          f"late {res['late']}  missed {res['missed']}  spurious {res['spurious']}  "
          f"words on screen {res['words_on_screen']:.0%}")
    if len(lat):
        print(f"trigger -> ProPresenter reports it live: median {np.median(lat) * 1000:.0f} ms, "
              f"max {lat.max() * 1000:.0f} ms over {len(lat)} changes "
              f"({len(latencies) - len(lat)} not confirmed)")
    live = pp.live()
    print("ProPresenter now showing index:", live.index if live else None,
          "| AutoLyrics believes slide:", song.slides[session.shown].pp_index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
