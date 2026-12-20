"""Command line: ``python -m autolyrics <command>``.

    follow      listen and drive ProPresenter (microphone, or a recording with --file)
    devices     list the audio inputs
    status      is ProPresenter reachable, and what is on screen
    deck        turn a lyric sheet into a ProPresenter deck
    gaps        list, set or clear how long each section hand-off waits
    app         the menu-bar app

Nothing here ever plays sound: only input devices are opened.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import argparse
import sys
import time

from . import __version__


def _pp():
    from .propresenter import ProPresenter, ProPresenterError

    pp = ProPresenter()
    try:
        print("ProPresenter:", pp.connect(), f"(port {pp.port})")
    except ProPresenterError as e:
        raise SystemExit(str(e))
    return pp


def cmd_devices(a) -> int:
    from .audio import MicSource

    for i, name in MicSource.inputs():
        print(f"{i:3}  {name}")
    return 0


def cmd_status(a) -> int:
    pp = _pp()
    live = pp.live()
    print("on screen:", f"{live.name} (slide {live.index})" if live and live.index is not None else "nothing")
    from . import fetch

    print("speech model:", "installed" if fetch.present() else "not downloaded yet", "-", fetch.model_dir())
    return 0


def cmd_follow(a) -> int:
    from . import fetch, model as models
    from .audio import FileSource, MicSource, decode_file
    from .engine import Event, Runner
    from .follower import FollowerConfig
    from .timing import GapModel

    pp = _pp()
    print("loading the speech model ...")
    mdl = models.load(fetch.ensure(lambda n, f: print(f"  downloading {n}: {f:4.0%}", end="\r")), threads=2)
    if a.file:
        source = FileSource(decode_file(a.file), realtime=not a.fast)
        print(f"following {a.file} (no sound is played)")
    else:
        source = MicSource(a.device)
        print(f"listening to: {source.name}")

    def show(e: Event) -> None:
        stamp = time.strftime("%H:%M:%S")
        if e.kind == "slide":
            print(f"{stamp}  slide {e.slide}  ({e.message})")
        elif e.kind in ("song", "resync", "error"):
            print(f"{stamp}  {e.kind}: {e.message or ''} {'' if e.slide is None else e.slide}")

    cfg = FollowerConfig(lead_s=a.lead)
    runner = Runner(mdl, pp, source, GapModel() if a.learn_gaps else None, cfg, on_event=show)
    live = pp.live()
    if live and live.uuid:
        runner.follow(live.uuid, live.index or 0)
    else:
        print("waiting for a presentation to go live in ProPresenter ...")
    try:
        runner.run()
    except KeyboardInterrupt:
        runner.stop()
    return 0


def cmd_deck(a) -> int:
    from .deck import build_from_sheet, import_into_propresenter, write
    from pathlib import Path

    text = Path(a.sheet).read_text()
    name, sections, arrangement = build_from_sheet(a.name or Path(a.sheet).stem, text)
    out = write(name, sections, arrangement, a.out)
    print("wrote", out)
    if a.import_:
        import_into_propresenter(out)
        print("handed to ProPresenter")
    return 0


def cmd_gaps(a) -> int:
    from .timing import GapModel

    g = GapModel()
    if a.action == "list":
        rows = g.rows()
        if not rows:
            print("nothing learned yet (turn on Learn Section Gaps and run a song to its end)")
        for song, x, y, told, learned, n in rows:
            use = f"told {told:g} s" if told is not None else f"learned {learned:.1f} s from {n}"
            print(f"{song}: {x} -> {y}: {use}")
        return 0
    if a.action == "set":
        if not (a.song and a.from_ and a.to and a.seconds is not None):
            raise SystemExit('usage: autolyrics gaps set "Song" "Chorus 1" "Bridge 2" 2.0')
        g.set(a.song, a.from_, a.to, a.seconds)
        print(f"{a.song}: {a.from_} -> {a.to}: the next section is not needed until {a.seconds:g} s after the last word")
        return 0
    if a.action == "clear":
        g.set(a.song, a.from_, a.to, None)
        print("cleared what you told it (what it learned stays)")
        return 0
    return 1


def cmd_app(a) -> int:
    from .app import main

    return main()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="autolyrics", description="ProPresenter that follows the band.")
    ap.add_argument("--version", action="version", version=f"AutoLyrics {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices", help="list audio inputs").set_defaults(fn=cmd_devices)
    sub.add_parser("status", help="check ProPresenter").set_defaults(fn=cmd_status)
    f = sub.add_parser("follow", help="follow the band and advance slides")
    f.add_argument("--device", help="input device number or name (default: system input)")
    f.add_argument("--file", help="follow a recording instead of the microphone (silent)")
    f.add_argument("--fast", action="store_true", help="with --file: do not wait for real time")
    f.add_argument("--lead", type=float, default=0.0,
                   help="seconds to change early (ProPresenter's transition time)")
    f.add_argument("--learn-gaps", action="store_true", help="learn how long each section hand-off takes")
    f.set_defaults(fn=cmd_follow)
    d = sub.add_parser("deck", help="make a ProPresenter deck from a lyric sheet")
    d.add_argument("sheet", help="text file: [Verse 1] style headers, blank line between slides")
    d.add_argument("--name")
    d.add_argument("--out", default=".")
    d.add_argument("--import", dest="import_", action="store_true", help="open it in ProPresenter")
    d.set_defaults(fn=cmd_deck)
    g = sub.add_parser("gaps", help="show or set how long each section hand-off waits")
    g.add_argument("action", choices=["list", "set", "clear"])
    g.add_argument("song", nargs="?")
    g.add_argument("from_", nargs="?", metavar="from_section")
    g.add_argument("to", nargs="?", metavar="to_section")
    g.add_argument("seconds", nargs="?", type=float)
    g.set_defaults(fn=cmd_gaps)
    sub.add_parser("app", help="menu-bar app").set_defaults(fn=cmd_app)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
