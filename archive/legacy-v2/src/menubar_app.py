# Copyright (c) 2026 Daniel Bates, BatesAI (https://batesai.org). All rights reserved. See LICENSE.
"""AutoLyrics as a menu-bar app — the closest thing to a ProPresenter extension.

ProPresenter has no plugin SDK. Renewed Vision ships a public network API and
exactly one first-party plugin (Elgato Stream Deck); every third-party
integration is an external app driving that API. So this is the honest shape:
a small app that sits in the menu bar and drives ProPresenter, one of three
ways, chosen from its menu:

    Follow Spotify                  reads Spotify's playhead over AppleScript
                                    and fires slides over the API (path B)
    Follow the room (microphone)    listens to the band and follows whatever
                                    presentation is ACTIVE in ProPresenter,
                                    by running  src.follow_listen --pp "<name>"
                                    as a child process (path C, listen-only)
    Play a file (baked timeline)…   picks an audio file, bakes its deck, plays
                                    it and starts ProPresenter's own timeline
                                    (path A) — src.autolyrics as a child

For the operator it behaves like an extension — pick a mode and watch. Nothing
needs signing in for the room or file modes; ProPresenter 21.3 in demo mode is
enough. Works from a terminal too:

    python -m src.menubar_app

The two path A / C modes run as child processes rather than in-process for one
reason: both own audio devices (an OutputStream, an InputStream) and the
listening path loads a ~1 GB Whisper model. A crash or a stuck CoreAudio call
in either would take the menu-bar item with it; as a child it just exits, the
app reports it, and the operator can start again. The child's output is
tailed into workspace/logs/menubar.log.
"""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import rumps
from loguru import logger

from . import __version__
from .config import AppConfig
from .deck_loader import DeckLoader
from .propresenter_bridge import ProPresenterBridge
from .spotify_source import SpotifyError, is_running, launch, now_playing
from .timeline_driver import TimelineDriver

REPO = Path(__file__).resolve().parent.parent
LOG = REPO / "workspace" / "logs" / "menubar.log"

# Written by `tools/build_app.py --install`; read by the .app launcher when its
# baked-in checkout path has moved, and here for the optional start-up mode.
APP_SUPPORT = Path.home() / "Library" / "Application Support" / "AutoLyrics"
APP_JSON = APP_SUPPORT / "app.json"

# Menu-bar glyphs. One constant base glyph so the operator always finds the
# item in the same place, plus a one-character state suffix — the menu bar
# gives a status item about two characters before it starts truncating.
IDLE = "♪"          # connected, nothing running
FOLLOWING = "♪▶"    # Spotify: slides moving with the playhead
LISTENING = "♪●"    # microphone open, following the room
PLAYING = "♪♫"      # playing a file against a baked timeline
TROUBLE = "♪!"      # something needs the operator (grant, ProPresenter, child died)

MODE_IDLE, MODE_SPOTIFY, MODE_ROOM, MODE_FILE = "idle", "spotify", "room", "file"

# Grace after SIGINT before SIGTERM. src.follow_listen and src.autolyrics
# both catch KeyboardInterrupt, stop the player in a `finally` and print their
# per-slide summary; on this machine that takes well under a second, and 3 s
# also covers a Whisper window that is mid-transcription (3.47 s worst case
# measured for a 12 s window, but the interrupt lands between windows in
# practice). After SIGTERM, 2 s more, then SIGKILL so a wedged CoreAudio call
# can never leave a zombie holding the microphone.
CHILD_GRACE_S = 3.0
CHILD_TERM_S = 2.0

LOGIN_ITEM = "AutoLyrics"

# What a child's log line looks like (loguru's default sink format), so the
# menu can show the message without the timestamp and module noise.
_LOGURU_LINE = re.compile(r"^\S+ \S+ \| (\w+)\s*\| [^-]*- (.*)$")
_TRIGGER = re.compile(r"PP trigger(?: \(active\))?: slide (\d+)")


def _osa(script: str, timeout: float = 15) -> str:
    r = subprocess.run(["osascript", "-e", script], capture_output=True,
                       text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "osascript failed").strip()[:160])
    return r.stdout.strip()


def app_bundle() -> Optional[Path]:
    """The .app we were launched from, if we were launched from one.

    tools/build_app.py's launcher exports this. Running `python -m
    src.menubar_app` in a terminal has no bundle, and registering *that* as a
    login item would start a Python process the operator can neither see nor
    quit.
    """
    path = os.environ.get("AUTOLYRICS_APP")
    return Path(path) if path and Path(path).exists() else None


def app_json() -> dict:
    """The per-machine app config (paths, optional start-up mode). Never fatal."""
    try:
        return json.loads(APP_JSON.read_text())
    except (OSError, ValueError):
        return {}


def login_item_enabled() -> bool:
    try:
        names = _osa('tell application "System Events" to get the name of every login item')
    except (RuntimeError, subprocess.TimeoutExpired):
        return False
    return LOGIN_ITEM in [n.strip() for n in names.split(",")]


def active_presentation_name(bridge: ProPresenterBridge) -> Optional[str]:
    """Name of the presentation ProPresenter currently has active.

    GET /v1/presentation/active answers {"presentation": {"id": {"uuid", "name",
    "index"}, "groups": [...]}}; the name is what src.follow_listen --pp wants,
    because the operator clicked the song by name and the deck on disk is
    found by name. Returns None when nothing is active (fresh launch, or the
    operator cleared to a look with no presentation).
    """
    data = bridge.get_status()
    pres = (data or {}).get("presentation") or {}
    ident = pres.get("id") or {}
    name = ident.get("name")
    return name.strip() if isinstance(name, str) and name.strip() else None


class Child:
    """One AutoLyrics command running as a child process, output tailed.

    Not `exec`, not a thread: the follower owns audio devices and a Whisper
    model, and this process owns the only thing the operator can see.
    """

    def __init__(self, tag: str, argv: list[str],
                 on_line: Callable[[str], None],
                 on_exit: Callable[[int, list[str]], None]):
        self.tag = tag
        self.argv = argv
        self._on_line = on_line
        self._on_exit = on_exit
        self.proc: Optional[subprocess.Popen] = None
        self.tail: list[str] = []
        self.stopping = False

    def start(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(
            self.argv, cwd=str(REPO), env=env, text=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        logger.info(f"[{self.tag}] started pid {self.proc.pid}: {' '.join(self.argv)}")
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        assert self.proc and self.proc.stdout
        for raw in self.proc.stdout:
            line = raw.rstrip("\n")
            if not line:
                continue
            logger.info(f"[{self.tag}] {line}")
            self.tail = (self.tail + [line])[-40:]
            try:
                self._on_line(line)
            except Exception as e:  # never let a display bug kill the pump
                logger.warning(f"[{self.tag}] on_line failed: {e}")
        rc = self.proc.wait()
        logger.info(f"[{self.tag}] exited {rc}")
        self._on_exit(rc, self.tail)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if not self.alive():
            return
        self.stopping = True
        assert self.proc
        for sig, wait in ((signal.SIGINT, CHILD_GRACE_S), (signal.SIGTERM, CHILD_TERM_S)):
            try:
                self.proc.send_signal(sig)
                self.proc.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue
            except ProcessLookupError:
                return
        self.proc.kill()


class AutoLyricsApp(rumps.App):
    def __init__(self):
        super().__init__("AutoLyrics", title=IDLE, quit_button=None)
        self._mode = MODE_IDLE
        self._status = "starting…"
        self._detail = ""
        self._timing = f"AutoLyrics {__version__}"
        self._login_on = False
        self._driver: Optional[TimelineDriver] = None
        self._bridge: Optional[ProPresenterBridge] = None
        self._child: Optional[Child] = None
        self._lock = threading.Lock()

        self.item_status = rumps.MenuItem("starting…", callback=None)
        self.item_detail = rumps.MenuItem("", callback=None)
        self.item_timing = rumps.MenuItem(self._timing, callback=None)
        self.item_spotify = rumps.MenuItem("Follow Spotify", callback=self.start_spotify)
        self.item_room = rumps.MenuItem("Follow the room (microphone)", callback=self.start_room)
        self.item_file = rumps.MenuItem("Play a file (baked timeline)…", callback=self.play_file)
        self.item_stop = rumps.MenuItem("Stop", callback=self.stop)
        self.item_login = rumps.MenuItem("Start at login", callback=self.toggle_login)
        self.menu = [
            self.item_status,
            self.item_detail,
            self.item_timing,
            None,
            self.item_spotify,
            self.item_room,
            self.item_file,
            self.item_stop,
            None,
            self.item_login,
            rumps.MenuItem("View log (Console)", callback=self.view_log),
            rumps.MenuItem("Open log folder", callback=self.open_log_folder),
            None,
            rumps.MenuItem("Quit", callback=self.quit),
        ]

        threading.Thread(target=self._worker, daemon=True).start()

    # ------------------------------------------------------------------ ui

    def _set(self, status: str, detail: str = "", icon: Optional[str] = None,
             timing: Optional[str] = None):
        with self._lock:
            self._status, self._detail = status, detail
            if timing is not None:
                self._timing = timing
            if icon:
                self.title = icon

    @rumps.timer(1)
    def _refresh(self, _):
        with self._lock:
            self.item_status.title = self._status
            self.item_detail.title = self._detail
            self.item_timing.title = self._timing
            mode = self._mode
        self.item_spotify.state = 1 if mode == MODE_SPOTIFY else 0
        self.item_room.state = 1 if mode == MODE_ROOM else 0
        self.item_file.state = 1 if mode == MODE_FILE else 0
        self.item_stop.title = "Stop" if mode == MODE_IDLE else {
            MODE_SPOTIFY: "Stop following Spotify",
            MODE_ROOM: "Stop listening",
            MODE_FILE: "Stop playing",
        }[mode]
        self.item_login.state = 1 if self._login_on else 0

    @rumps.timer(30)
    def _refresh_login(self, _):
        # Off the main thread. Asking System Events about login items is an
        # AppleScript round trip, and the first one can sit on an Automation
        # consent dialog for its full timeout — on rumps' run loop that freezes
        # the menu-bar item, so the operator's only view of AutoLyrics is a
        # status icon that hasn't drawn yet.
        threading.Thread(target=self._read_login_state, daemon=True).start()

    def _read_login_state(self):
        self._login_on = login_item_enabled()

    def toggle_login(self, _):
        bundle = app_bundle()
        if bundle is None:
            rumps.alert(
                "Start at login",
                "Only available when AutoLyrics runs as an app.\n\n"
                "Build it with:\n    .venv/bin/python tools/build_app.py --install",
            )
            return
        try:
            if login_item_enabled():
                _osa(f'tell application "System Events" to delete login item "{LOGIN_ITEM}"')
            else:
                _osa(
                    'tell application "System Events" to make login item at end '
                    f'with properties {{path:"{bundle}", hidden:false}}'
                )
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            # Editing login items needs Automation access to System Events, and
            # the first attempt is what triggers the prompt.
            rumps.alert("Start at login", f"macOS refused: {e}\n\n"
                        "System Settings → Privacy & Security → Automation.")
        threading.Thread(target=self._read_login_state, daemon=True).start()

    def view_log(self, _):
        # Console.app is the log viewer macOS already has: live tail, search,
        # and it follows the file as the children write to it.
        LOG.parent.mkdir(parents=True, exist_ok=True)
        LOG.touch(exist_ok=True)
        subprocess.Popen(["open", "-a", "Console", str(LOG)])

    def open_log_folder(self, _):
        LOG.parent.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["open", str(LOG.parent)])

    def quit(self, _):
        self._stop_child()
        rumps.quit_application()

    # --------------------------------------------------------------- modes

    def _switch(self, mode: str) -> bool:
        """Leave the current mode. False if the operator must wait."""
        with self._lock:
            current = self._mode
        if current == mode:
            return False
        if current in (MODE_ROOM, MODE_FILE):
            self._stop_child()
        with self._lock:
            self._mode = MODE_IDLE
        return True

    def _stop_child(self):
        child = self._child
        if child is not None:
            child.stop()
            self._child = None

    def stop(self, _):
        self._switch(MODE_IDLE)
        self._set("idle — pick a mode", "", IDLE)

    def start_spotify(self, _):
        if not self._switch(MODE_SPOTIFY):
            return
        if self._bridge is None:
            self._set("ProPresenter unreachable", "Settings → Network → Enable Network", TROUBLE)
            return
        if self._driver is None:
            self._driver = TimelineDriver(self._bridge, DeckLoader(self._bridge).load)
        with self._lock:
            self._mode = MODE_SPOTIFY
        self._set("following Spotify…", "", IDLE)
        if not is_running():
            self._set("launching Spotify…", "", IDLE)
            try:
                launch()
            except SpotifyError as e:
                self._set("Spotify unavailable", str(e)[:60], TROUBLE)

    def start_room(self, _):
        """Follow the room: src.follow_listen --pp "<active presentation>"."""
        if not self._switch(MODE_ROOM):
            return
        threading.Thread(target=self._start_room, daemon=True).start()

    def _start_room(self):
        bridge = self._bridge
        if bridge is None or not bridge.connect():
            self._set("ProPresenter unreachable", "Settings → Network → Enable Network", TROUBLE)
            return
        name = active_presentation_name(bridge)
        if not name:
            self._set("no active presentation", "click the song's deck in ProPresenter first", TROUBLE)
            rumps.alert("Follow the room",
                        "ProPresenter has no active presentation.\n\n"
                        "Click the song's deck (any slide) in ProPresenter, then choose "
                        "Follow the room again. AutoLyrics follows whatever is active.")
            return
        with self._lock:
            self._mode = MODE_ROOM
        self._set(f"listening: {name}", "opening the microphone…", LISTENING)
        argv = [sys.executable, "-m", "src.follow_listen", "--pp", name]
        self._child = Child("room", argv, self._on_child_line,
                            lambda rc, tail: self._on_child_exit(MODE_ROOM, name, rc, tail))
        self._child.start()

    def play_file(self, _):
        """Play a file: choose it, then src.autolyrics <file> as a child."""
        if not self._switch(MODE_FILE):
            return
        threading.Thread(target=self._play_file, daemon=True).start()

    def _play_file(self):
        try:
            path = _osa(
                'POSIX path of (choose file with prompt "Play a file — AutoLyrics bakes the '
                'deck, plays the music and starts ProPresenter\'s timeline" '
                'of type {"public.audio"})',
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            return
        except RuntimeError as e:
            if "-128" in str(e):      # user cancelled the dialog
                return
            self._set("file chooser failed", str(e)[:70], TROUBLE)
            return
        if not path:
            return
        with self._lock:
            self._mode = MODE_FILE
        name = Path(path).name
        self._set(f"playing: {name}", "baking the deck…", PLAYING)
        argv = [sys.executable, "-m", "src.autolyrics", path]
        self._child = Child("file", argv, self._on_child_line,
                            lambda rc, tail: self._on_child_exit(MODE_FILE, name, rc, tail))
        self._child.start()

    def _on_child_line(self, line: str):
        m = _LOGURU_LINE.match(line)
        msg = m.group(2) if m else line
        level = m.group(1) if m else "INFO"
        t = _TRIGGER.search(msg)
        with self._lock:
            mode = self._mode
        icon = LISTENING if mode == MODE_ROOM else PLAYING
        if t:
            self._set(self._status, f"slide {int(t.group(1)) + 1}", icon)
        elif level in ("ERROR", "CRITICAL"):
            self._set(self._status, msg[:80], TROUBLE)
        else:
            self._set(self._status, msg[:80], icon)

    def _on_child_exit(self, mode: str, name: str, rc: int, tail: list[str]):
        child, self._child = self._child, None
        stopped = child is not None and child.stopping
        with self._lock:
            self._mode = MODE_IDLE
        if stopped or rc == 0:
            self._set("idle — pick a mode", f"finished: {name}", IDLE)
            return
        text = "\n".join(tail)
        # The --pp flag (follow a presentation already in ProPresenter, no
        # --play file) is what makes the room mode listen-only. If this
        # checkout predates it, argparse exits 2 with exactly this wording —
        # say what is missing rather than "exited 2".
        if mode == MODE_ROOM and "unrecognized arguments" in text and "--pp" in text:
            self._set("listen-only mode not available", "src.follow_listen has no --pp flag", TROUBLE)
            rumps.alert("Follow the room",
                        "This checkout's src.follow_listen does not accept --pp, so it cannot "
                        "follow a presentation without a file to play.\n\n"
                        "Update the checkout (the flag was added alongside the listen-only "
                        "path) or run it by hand:\n"
                        "    .venv/bin/python -m src.follow_listen --play song.m4a")
            return
        last = next((ln for ln in reversed(tail) if ln.strip()), "")
        m = _LOGURU_LINE.match(last)
        self._set(f"{'listening' if mode == MODE_ROOM else 'playing'} stopped (exit {rc})",
                  (m.group(2) if m else last)[:80], TROUBLE)

    # -------------------------------------------------------------- worker

    def _connect(self) -> bool:
        config = AppConfig()
        self._bridge = ProPresenterBridge(config.propresenter)
        if not self._bridge.connect():
            self._bridge = None
            self._set("ProPresenter unreachable",
                      "Settings → Network → Enable Network", TROUBLE)
            return False
        return True

    def _worker(self):
        LOG.parent.mkdir(parents=True, exist_ok=True)
        logger.add(str(LOG), rotation="2 MB", retention=3)
        logger.info(f"AutoLyrics {__version__} menu-bar app, pid {os.getpid()}, "
                    f"python {sys.executable}, bundle {app_bundle()}")

        while not self._connect():
            time.sleep(10)
        self._set("idle — pick a mode", "ProPresenter connected", IDLE)

        # Optional start-up mode: AUTOLYRICS_MODE=spotify (env) or {"mode":
        # "spotify"} in app.json restores the pre-2.1 behaviour of following
        # Spotify as soon as the app opens. The room and file modes are never
        # auto-started — one opens the microphone, the other a file dialog.
        wanted = os.environ.get("AUTOLYRICS_MODE") or app_json().get("mode")
        if wanted == MODE_SPOTIFY:
            self.start_spotify(None)

        last_slide = -1
        while True:
            with self._lock:
                mode = self._mode
            if mode != MODE_SPOTIFY:
                time.sleep(0.5)
                continue
            try:
                np_ = now_playing()
            except SpotifyError as e:
                # The Automation grant is the usual cause and it is a one-time
                # click, so say exactly that rather than a generic error.
                self._set("Spotify not responding", str(e)[:70], TROUBLE)
                time.sleep(3)
                continue

            if np_ is None:
                self._set("nothing playing", "press play in Spotify", IDLE)
                time.sleep(1)
                continue

            driver = self._driver
            assert driver is not None
            try:
                driver.tick(np_)
            except Exception as e:
                logger.warning(f"tick failed: {e}")

            cur = driver._current
            cues = driver._cues
            if cues:
                if cur != last_slide:
                    last_slide = cur
                model = driver.model
                learned = len(model.describe(driver._song_id))
                self._set(
                    f"{np_.artist} — {np_.name}",
                    f"slide {max(0, cur) + 1} of {len(cues)}"
                    + (f"   ·   PP {driver.latency.value*1000:.0f}ms"
                       if driver.latency.samples else ""),
                    FOLLOWING if np_.playing else IDLE,
                    timing=(
                        f"timing: {learned} learned hand-off"
                        f"{'s' if learned != 1 else ''}"
                        f"   ·   {model.word_rate(driver._song_id):.1f} words/s"
                    ) if learned else "timing: learning this song…",
                )
            else:
                self._set(f"{np_.artist} — {np_.name}", "no timed lyrics — screen left alone",
                          IDLE)
            time.sleep(driver.poll_s)


def main():
    AutoLyricsApp().run()


if __name__ == "__main__":
    main()
