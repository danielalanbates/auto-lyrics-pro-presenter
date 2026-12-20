"""One listening session: sound in, slide changes out.

A ``Session`` follows one song. A ``Runner`` keeps a session going for whatever
presentation ProPresenter has on screen, switches when the operator moves to
another song and re-syncs when the operator clicks a slide themselves.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .emitter import Emitter
from .follower import Change, Follower, FollowerConfig
from .aligner import AlignerConfig
from .propresenter import ProPresenter, ProPresenterError
from .song import Song
from .timing import GapModel


@dataclass
class Event:
    kind: str                   # "slide", "song", "resync", "status", "error"
    message: str = ""
    slide: int | None = None
    audio_time: float = 0.0
    wall_time: float = field(default_factory=time.time)


class Session:
    """Feeds audio to the follower and sends its decisions to ProPresenter."""

    def __init__(self, song: Song, model, pp: ProPresenter | None = None,
                 gaps: GapModel | None = None,
                 follower_config: FollowerConfig | None = None,
                 aligner_config: AlignerConfig | None = None,
                 on_event: Callable[[Event], None] | None = None,
                 window_s: float = 6.0, margin_s: float = 0.4, hop_s: float = 0.32):
        self.song = song
        self.pp = pp
        self.on_event = on_event or (lambda e: None)
        self.follower = Follower(song, model.vocab, follower_config,
                                 aligner_config or AlignerConfig(), gaps)
        self.emitter = Emitter(model, window_s, margin_s, hop_s)
        self.changes: list[Change] = []
        self.last_sent: int | None = None
        self.sent_at = 0.0                  # monotonic time of our last trigger
        self.now = 0.0
        self._lock = threading.Lock()

    def start(self, slide: int = 0) -> None:
        self.follower.reset(slide)
        self.emitter.reset()

    def feed(self, audio: np.ndarray) -> list[Change]:
        out: list[Change] = []
        for now, final, prov in self.emitter.push(audio):
            self.now = now
            with self._lock:
                changes = self.follower.update(now, final, prov)
            for c in changes:
                self._send(c)
            out += changes
        self.changes += out
        return out

    def _send(self, c: Change) -> None:
        index = self.song.slides[c.slide].pp_index
        self.last_sent = c.slide
        self.sent_at = time.monotonic()
        if self.pp is not None and self.song.uuid:
            try:
                self.pp.trigger(self.song.uuid, index)
            except ProPresenterError as e:
                self.on_event(Event("error", str(e), c.slide, c.time))
                return
        self.on_event(Event("slide", c.reason, c.slide, c.time))

    def finish(self) -> int:
        """The song is over: learn the section gaps from what was sung. Returns how many."""
        n = self.follower.learn()
        if n:
            self.on_event(Event("status", f"Learned {n} section gap{'s' if n != 1 else ''} for {self.song.name}"))
        return n

    def resync(self, slide: int) -> None:
        """The operator chose ``slide``: take their word for where we are."""
        with self._lock:
            self.follower.seed(slide)
        self.last_sent = slide
        self.on_event(Event("resync", "operator", slide, self.now))

    @property
    def shown(self) -> int:
        return self.follower.shown


class Runner:
    """Follow whatever ProPresenter is showing, listening on a source."""

    def __init__(self, model, pp: ProPresenter, source, gaps: GapModel | None = None,
                 follower_config: FollowerConfig | None = None,
                 on_event: Callable[[Event], None] | None = None,
                 poll_s: float = 0.5, settle_s: float = 2.0):
        self.model, self.pp, self.source = model, pp, source
        self.gaps = gaps
        self.cfg = follower_config
        self.on_event = on_event or (lambda e: None)
        self.poll_s = poll_s
        self.settle_s = settle_s
        self.session: Session | None = None
        self.paused = False
        self._stop = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._live_uuid = ""

    # -- control -----------------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()
        if hasattr(self.source, "stop"):
            self.source.stop()
        if self.session is not None:
            try:
                self.session.finish()
            except Exception:
                pass            # learning is a bonus; never let it break shutting down

    def follow(self, uuid: str, slide: int = 0) -> None:
        song = self.pp.song(uuid)
        if not any(s.text.strip() for s in song.slides):
            raise ProPresenterError(f"{song.name} has no lyrics to follow")
        if self.session is not None:
            self.session.finish()
        self.session = Session(song, self.model, self.pp, self.gaps, self.cfg,
                               on_event=self.on_event)
        self.session.start(slide)
        self._live_uuid = uuid
        self.on_event(Event("song", song.name))

    # -- loops -------------------------------------------------------------------
    def _poll(self) -> None:
        """Notice the operator: a different song, or a slide we did not send."""
        while not self._stop.is_set():
            time.sleep(self.poll_s)
            try:
                live = self.pp.live()
            except ProPresenterError:
                continue
            if not live or live.index is None:
                continue
            s = self.session
            if s is None or live.uuid != s.song.uuid:
                if live.uuid and live.uuid != self._live_uuid or s is None:
                    try:
                        self.follow(live.uuid, live.index)
                    except ProPresenterError as e:
                        self.on_event(Event("error", str(e)))
                        self._live_uuid = live.uuid
                continue
            if time.monotonic() - s.sent_at < self.settle_s:
                continue            # ProPresenter may still be reporting the slide before ours
            slide = next((i for i, sl in enumerate(s.song.slides) if sl.pp_index == live.index), None)
            if slide is not None and slide != s.last_sent and slide != s.shown:
                s.resync(slide)

    def run(self) -> None:
        self._poll_thread = threading.Thread(target=self._poll, daemon=True)
        self._poll_thread.start()
        for _, block in self.source.blocks():
            if self._stop.is_set():
                break
            s = self.session
            if s is not None and not self.paused:
                s.feed(block)
        if self.session is not None and not self._stop.is_set():
            self.session.finish()           # a recording ran out: that is the end of the song
        self._stop.set()


def follow_file(song: Song, model, samples: np.ndarray, pp: ProPresenter | None = None,
                gaps: GapModel | None = None, follower_config: FollowerConfig | None = None,
                aligner_config: AlignerConfig | None = None, realtime: bool = False,
                on_event=None) -> Session:
    """Run one recording through a session (the test and demo entry point)."""
    from .audio import FileSource

    s = Session(song, model, pp, gaps, follower_config, aligner_config, on_event)
    s.start(0)
    for _, block in FileSource(samples, realtime=realtime).blocks():
        s.feed(block)
    return s
