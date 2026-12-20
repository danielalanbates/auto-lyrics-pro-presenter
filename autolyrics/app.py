"""The menu-bar app.

ProPresenter has no plugin interface for third-party code, so AutoLyrics is a
companion: it lives in the menu bar, listens to an *input* device, and drives
ProPresenter through its own network API. It never opens an output device.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import logging
import queue
import subprocess
import threading
import time
from pathlib import Path

import rumps

from . import __version__, fetch
from .engine import Event, Runner
from .follower import FollowerConfig
from .propresenter import ProPresenter, ProPresenterError
from .timing import GapModel

LOG = Path.home() / "Library/Logs/AutoLyrics/autolyrics.log"
ICON = Path(__file__).resolve().parent / "assets" / "menubar.png"
LEADS = [0.0, 0.3, 0.6, 1.0]


def _log() -> logging.Logger:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("autolyrics")
    if not log.handlers:
        h = logging.FileHandler(LOG)
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


class AutoLyricsApp(rumps.App):
    def __init__(self):
        icon = str(ICON) if ICON.exists() else None
        super().__init__("AutoLyrics", title=None if icon else "AL", icon=icon, template=True, quit_button=None)
        self.log = _log()
        self.events: queue.Queue[Event] = queue.Queue()
        self.pp = ProPresenter()
        self.runner: Runner | None = None
        self.thread: threading.Thread | None = None
        self.device: int | None = None
        self.device_name = "System input"
        self.lead = 0.0
        self.learn = True
        self.gaps = GapModel()
        self.model = None
        self.song = ""
        self.slide = ""

        self.status = rumps.MenuItem("Stopped")
        self.toggle = rumps.MenuItem("Start Listening", callback=self.on_toggle)
        self.input_menu = rumps.MenuItem("Input")
        self.lead_menu = rumps.MenuItem("Change Early By")
        self.learn_item = rumps.MenuItem("Learn Section Gaps", callback=self.on_learn)
        self.learn_item.state = 1
        self.file_item = rumps.MenuItem("Follow a Recording (Silent)...", callback=self.on_file)
        self.menu = [self.status, None, self.toggle, self.input_menu, self.lead_menu, self.learn_item,
                     self.file_item, None, rumps.MenuItem("Open Log", callback=self.on_log),
                     rumps.MenuItem(f"About AutoLyrics {__version__}", callback=self.on_about),
                     rumps.MenuItem("Quit", callback=self.on_quit)]
        for s in LEADS:
            item = rumps.MenuItem(f"{s:g} s" if s else "Off", callback=self.on_lead)
            item._lead = s
            item.state = int(s == self.lead)
            self.lead_menu.add(item)
        self.refresh_inputs()
        self.timer = rumps.Timer(self.drain, 0.4)
        self.timer.start()

    # -- menu actions ------------------------------------------------------------
    def refresh_inputs(self) -> None:
        from .audio import MicSource

        if len(self.input_menu):
            self.input_menu.clear()
        default = rumps.MenuItem("System input", callback=self.on_input)
        default._dev = None
        default.state = int(self.device is None)
        self.input_menu.add(default)
        try:
            for i, name in MicSource.inputs():
                item = rumps.MenuItem(name, callback=self.on_input)
                item._dev = i
                item.state = int(self.device == i)
                self.input_menu.add(item)
        except Exception as e:  # PortAudio not available
            self.log.info("input list failed: %s", e)

    def on_input(self, item) -> None:
        self.device, self.device_name = item._dev, item.title
        for it in self.input_menu.values():
            it.state = int(it is item)
        if self.runner:
            self.stop()
            self.start()

    def on_lead(self, item) -> None:
        self.lead = item._lead
        for it in self.lead_menu.values():
            it.state = int(it is item)
        if self.runner and self.runner.session:
            self.runner.session.follower.cfg.lead_s = self.lead

    def on_learn(self, item) -> None:
        item.state = int(not item.state)
        self.learn = bool(item.state)
        if self.runner:
            self.runner.gaps = self.gaps if self.learn else None

    def on_toggle(self, _) -> None:
        self.stop() if self.runner else self.start()

    def on_file(self, _) -> None:
        script = 'POSIX path of (choose file with prompt "Choose a recording to follow (nothing is played)")'
        out = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            self.start(file=out.stdout.strip())

    def on_log(self, _) -> None:
        subprocess.run(["open", "-R", str(LOG)])

    def on_about(self, _) -> None:
        rumps.alert("AutoLyrics", f"Version {__version__}\nListens to the band and advances ProPresenter.\n"
                    "It never plays sound.\n\nbatesai.org  |  help@batesai.org")

    def on_quit(self, _) -> None:
        self.stop()
        rumps.quit_application()

    # -- running -----------------------------------------------------------------
    def start(self, file: str | None = None) -> None:
        if self.runner:
            self.stop()
        self.set_status("Starting ...")
        threading.Thread(target=self._boot, args=(file,), daemon=True).start()

    def _boot(self, file: str | None) -> None:
        try:
            self.pp.connect()
        except ProPresenterError as e:
            self.events.put(Event("error", str(e)))
            return
        try:
            if self.model is None:
                from . import model as models

                self.events.put(Event("status", "Loading the speech model ..."))
                folder = fetch.ensure(lambda n, f: self.events.put(
                    Event("status", f"Downloading speech model {f:.0%}")))
                self.model = models.load(folder, threads=2)
            if file:
                from .audio import FileSource, decode_file

                source = FileSource(decode_file(file), realtime=True)
            else:
                from .audio import MicSource

                source = MicSource(self.device)
            runner = Runner(self.model, self.pp, source, self.gaps if self.learn else None,
                            FollowerConfig(lead_s=self.lead), on_event=self.events.put)
            self.runner = runner
            live = self.pp.live()
            if live and live.uuid:
                runner.follow(live.uuid, live.index or 0)
            self.events.put(Event("status", "Listening" if not file else "Following a recording"))
            self.thread = threading.Thread(target=self._run, args=(runner,), daemon=True)
            self.thread.start()
        except Exception as e:
            self.log.exception("start failed")
            self.runner = None
            self.events.put(Event("error", str(e)))

    def _run(self, runner: Runner) -> None:
        try:
            runner.run()
        except Exception as e:
            self.log.exception("run failed")
            self.events.put(Event("error", str(e)))
        finally:
            if self.runner is runner:
                self.runner = None
                self.events.put(Event("status", "Stopped"))

    def stop(self) -> None:
        r, self.runner = self.runner, None
        if r:
            r.stop()
        self.song = self.slide = ""
        self.set_status("Stopped")

    # -- display -----------------------------------------------------------------
    def set_status(self, text: str) -> None:
        self.status.title = text
        self.toggle.title = "Stop Listening" if self.runner else "Start Listening"

    def drain(self, _) -> None:
        changed = False
        while True:
            try:
                e = self.events.get_nowait()
            except queue.Empty:
                break
            self.log.info("%s %s %s", e.kind, e.message, "" if e.slide is None else e.slide)
            changed = True
            if e.kind == "song":
                self.song, self.slide = e.message, ""
            elif e.kind in ("slide", "resync") and e.slide is not None:
                s = self.runner.session if self.runner else None
                total = len(s.song.slides) if s else 0
                self.slide = f"slide {e.slide + 1} of {total}"
            elif e.kind == "error":
                self.set_status("Problem: " + e.message[:70])
                continue
            elif e.kind == "status":
                self.set_status(e.message)
                continue
        if changed and self.runner:
            what = f"{self.song} - {self.slide}" if self.song else "Waiting for a song to go live"
            self.set_status("Listening: " + what)
        elif changed:
            self.toggle.title = "Start Listening"


def main() -> int:
    AutoLyricsApp().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
