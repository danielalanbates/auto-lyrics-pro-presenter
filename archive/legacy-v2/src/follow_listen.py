"""AutoLyrics following a room, not a file: microphone in, ProPresenter out.

    python -m src.follow_listen --pp "GREAT THINGS"                 # the deck open in ProPresenter
    python -m src.follow_listen --pro "Worship Songs/GREAT THINGS.pro"   # a deck on disk
    python -m src.follow_listen --pro X.pro --lyrics "Phil Wickham - Great Things"
    python -m src.follow_listen --pro X.pro --lrc great-things.lrc  # your own stamps
    python -m src.follow_listen --pro X.pro --reference studio.m4a  # follow the harmony
    python -m src.follow_listen --pro X.pro --dry-run               # plan; drive nothing
    python -m src.follow_listen --play song.m4a [--chroma] --verify  # the verify path

This is the path Sunday actually needs. A band has no playhead: there is no file
to read a position from, no Spotify to ask, nothing but sound in the air. The
only signal is what the room is singing, arriving through the built-in
microphone over the speakers, the drums and the congregation.

What makes it work is refusing to decide slide-by-slide. The old engine asked
"should I advance?" every three seconds, and could not answer in time — a window
has to close and be transcribed first, so the earliest possible reaction to a
word is about 4.6 s after it is sung, while 16.6 % of real slide hand-offs are
closer together than that. Measured against real lyrics it put 1 slide of 22 up
on time.

So the microphone is used for one thing only: *where in the song are we*. That
question tolerates a late answer, because once it is answered every remaining
timestamp is known and slides can be fired ahead of their words by the same
`build_cues` arithmetic the file-playhead path uses. Latency stops being a
deadline and becomes lag on an estimate.

**The deck is the church's, not ours.** `--pp` and `--pro` follow a real
ProPresenter presentation — title slide, blank spacers, groups named "Verse 1"
and "Chorus" — with the studio release's LRCLIB timestamps aligned onto it by
`deck_timing`. The follower triggers ProPresenter's own slide indices, never
puts a blank or the title up, and learns its hand-off leads against the group
names, so a re-arranged deck keeps what it learned.

`--play` exists because the listening path can only be trusted after it has been
watched doing the real thing: the song goes out of this Mac's speakers at the
operator's volume, comes back in through its microphone, and drives real slides
in real ProPresenter. Nothing is stubbed, and `--verify` scores every slide
against ProPresenter's own report of what it is showing.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from loguru import logger

from .acoustic_chroma import ChromaLocator, ChromaTracker
from .acoustic_position import (
    JUMP_S, AcousticPosition, OnsetDetector, onset_level)
from .audio_capture import AudioCapture
from .config import AppConfig
from .deck_loader import DeckLoader
from .listen_driver import CueScheduler
from .local_playback import LocalPlayer, PlaybackError, Track, decode, probe
from .now_playing import NowPlaying
from .propresenter_bridge import ProPresenterBridge
from .section_timing import TimingModel, song_key, transitions_for
from .timeline_driver import Cue, LatencyMeter, build_cues

# How often the firing loop looks at the clock. The estimate it reads is
# arithmetic, not a round trip, so this can be cheap and fast.
TICK_S = 0.05

# CoreAudio hands us a buffer some time after the air moved. Every word's wall
# clock is therefore late by roughly this much, and since position is inferred
# from those wall clocks, an uncorrected capture latency makes the estimate
# think the song is *earlier* than it is — which shows up as every slide firing
# a little late. Measured on this machine with `--verify`, which knows the true
# playhead and can report the bias directly.
DEFAULT_CAPTURE_LATENCY_S = 0.25

# Granularity of the search for the downbeat.
ONSET_BLOCK_S = 0.1

# The onset detector learns the room's level from what it hears first, so it has
# to hear the room before it hears the band. Without this the very first buffer
# already contains music, that becomes the "floor", and no rise is ever found —
# which is exactly how the first live run failed. Listening starts before the
# music in a service anyway; this only makes the test match it.
PREROLL_S = 6.0

# --- following the harmony instead of the words --------------------------- #

# How much microphone a chroma reading is made from. Long enough to say
# something, short enough that a change is not diluted by what came before it:
# after the band does something new, this is most of how long it takes to notice.
# Measured on the captures of smoke 2 (three songs, ~3,000 readings through
# the room at 30 %): one second of audio clears the z bar 75–80 % of the time
# with gaps of 5–8 s; two and a half seconds clears it 94–99 % with gaps of
# 1–2 s, at the same accuracy (p90 error 0.27–0.49 s either way).
CHROMA_QUERY_S = 2.5

# How often a reading is taken. A reading costs about seven milliseconds, so the
# limit is not compute — it is that CoreAudio has to deliver a block that often,
# and the capture hop is set to match.
CHROMA_STEP_S = 0.25

# The buffer that whisper wants is twelve seconds and the buffer chroma wants is
# one, so in chroma mode the capture is asked for small blocks instead of large
# ones. Whisper is not run at all in that mode; at four blocks a second it could
# not keep up, and the whole point is that it does not have to.
CHROMA_BUFFER_S = 4

# How confident a reading has to be before it is allowed to move slides. The
# peak has to stand this far above the rest of the score curve, in units of the
# curve's own spread. Before the music starts there is nothing to match and the
# curve is flat, which is what this keeps off the screen.
# 3.5 with the longer query, from the same sweep (4.0 was set for one-second
# queries, whose peaks are lower). Readings on room noise are kept out by the
# onset gate, not by this bar.
CHROMA_MIN_Z = 3.5

# With no fresh reading for this long the estimate is given up. It was six
# seconds — readings arrive four times a second, so a gap that size looked like
# something wrong rather than a band between lines. Played out loud, "Iris"
# went 48 s without a reading over the bar (a sparse verse through a room at
# 30 %), the position was dropped, and two slides never went up. A recording
# does not change tempo while the harmony is quiet, so the position coasts on
# the clock instead, with its uncertainty growing, and only gives up here.
STALE_CHROMA_S = 45.0
# How much less sure the coasting position is per second without a reading.
CHROMA_COAST_UNCERTAINTY_PER_S = 0.01
# Before the first position is believed, this many readings in a row must
# agree to within this tolerance of one clock.
CHROMA_SETTLE_READINGS = 4
CHROMA_SETTLE_TOL_S = 1.5

# What the scheduler is told the position might be out by. Measured at 0.01 to
# 0.2 s while tracking, so this is a fraction of what the word route allows.
CHROMA_UNCERTAINTY_S = 0.2

# --- the operator, and ProPresenter's own delay --------------------------- #

# How often to ask ProPresenter what it is actually showing. The same numbers
# the Spotify driver settled on: often enough to notice an operator taking over
# within a beat, rarely enough not to add meaningful HTTP load to the loop.
PROBE_EVERY_S = 1.0

# How long after our own trigger to disbelieve a mismatched read-back.
# ProPresenter's read-back is a status API that usually answers in ~230 ms but
# has been measured taking over two seconds; reading that lag as a human
# taking over would stand us off and swallow the next cues.
SETTLE_S = 2.5

# How long to leave the screen alone after the operator touches it. Whatever
# they meant, the one thing that must not happen is the software dragging the
# screen back and the two of them fighting over it in front of the room.
RESPECT_S = 6.0

# The confirm worker waits this long for ProPresenter to report a slide before
# giving up on it. Read-back is usually ~230 ms; >2 s has been seen, and a
# sample past 2 s is thrown away by `observe_latency` anyway.
CONFIRM_TIMEOUT_S = 3.0
CONFIRM_POLL_S = 0.1

# A position estimate older than this is not used to date an operator's move:
# the estimator has gone quiet, and a lead inferred against a coasting clock
# would teach the model a number nobody chose.
ESTIMATE_STALE_S = 6.0


# A position source, for a follower that neither transcribes nor correlates:
# given the wall clock, (song seconds, uncertainty seconds, epoch) or None.
PositionSource = Callable[[float], Optional[tuple[float, float, int]]]


@dataclass
class DeckPlan:
    """Everything the follower needs to know about one deck, resolved."""
    name: str                       # the presentation's name in ProPresenter
    title: str                      # "Artist — Title", for the model's records
    song_id: str                    # section_timing.song_key(...)
    slides: list                    # cue-able LyricSlides, index 0..k-1
    deck_indices: Optional[list[int]] = None   # ProPresenter trigger index per slide
    presentation_uuid: Optional[str] = None
    duration: float = 0.0
    all_slides: Optional[list] = None          # every deck slide, blanks included

    def pp_index(self, i: int) -> int:
        return self.deck_indices[i] if self.deck_indices else i


class ListenFollower:
    """Drives ProPresenter from an acoustic estimate of the song position."""

    def __init__(self, bridge, slides, track_name: str, song_id: str = "",
                 config: Optional[AppConfig] = None,
                 model: Optional[TimingModel] = None,
                 capture_latency: float = DEFAULT_CAPTURE_LATENCY_S,
                 learn: bool = True, confirm: bool = False,
                 position_fn=None, reference: Optional[np.ndarray] = None,
                 *, deck_indices: Optional[list[int]] = None,
                 presentation_uuid: Optional[str] = None,
                 position_source: Optional[PositionSource] = None,
                 engine=None, clock: Optional[Callable[[], float]] = None,
                 probe_overrides: bool = True, title: str = ""):
        self.config = config or AppConfig()
        self.bridge = bridge
        self.model = model if model is not None else TimingModel()
        self.learn = learn
        self.song_id = song_id
        self.title = title or track_name
        self.clock = clock or time.time
        self.slides = slides
        self.presentation_uuid = presentation_uuid
        self.probe_overrides = probe_overrides
        self.position_source = position_source

        # Following the harmony, when there is a recording to follow it against.
        # The words are then not consulted at all: they cost three and a half
        # seconds a reading against seven milliseconds, and measured on the same
        # six spliced performances they put the right slide back within three
        # seconds once, where this does it six times out of six.
        self.chroma: Optional[ChromaTracker] = None
        if reference is not None and len(reference):
            self.chroma = ChromaTracker(
                ChromaLocator(reference, self.config.audio.sample_rate))
        self._chroma_at: Optional[tuple[float, float]] = None   # (wall, song)
        self._epoch = 0
        self.chroma_readings = 0
        self.chroma_rejected = 0
        self.last_chroma = None
        self._settle: list[tuple[float, float]] = []

        # Whisper is a gigabyte and several seconds to load, and on a 16 GB
        # machine sharing itself with ProPresenter it is the thing that swaps.
        # It is loaded only for the route that uses it — not under chroma, not
        # when something else supplies the position.
        self.engine = None
        self.pos: Optional[AcousticPosition] = None
        # Both routes wait for the music to start. The harmony tracker asked
        # about a silent room answers with a place and a z that sometimes
        # clears the bar (measured: z 3.5–4.4 on the count-in of "Iris", which
        # put slide 1 and then slide 7 on the screen before a note was played).
        self.onset: Optional[OnsetDetector] = OnsetDetector()
        if self.chroma is None and position_source is None:
            from .lyric_engine import LyricEngine
            from .particle_position import make_estimator
            self.engine = engine or LyricEngine(self.config.whisper, self.config.matching)
            # Whisper is told the song's words before it hears any of them.
            self.engine.prime("\n".join(s.text for s in slides))
            # The same estimator the replays and the dry run use
            # (AUTOLYRICS_ESTIMATOR), so a number measured offline is a
            # number about the thing that runs on Sunday.
            self.pos = make_estimator(slides, duration=slides[-1].end_s if slides else 0.0)

        # ProPresenter's own trigger→visible delay, seeded from what previous
        # runs measured so the first song of a service is timed like the last
        # one was, then refined by every confirmed slide of this one.
        self.latency = LatencyMeter(
            seed=self.model.latency.mean if self.model.latency.n else 0.15)
        self._built_shift = self.latency.value
        # Planned with the model whether or not we learn: `learn` gates what is
        # written back, not which cue rule runs, so a `--no-learn` service
        # shows the same slides at the same moments as a learning one.
        cues = build_cues(slides, pp_latency=self._built_shift, model=self.model,
                          song_id=song_id, title=self.title)
        # The cue list the scheduler walks carries ProPresenter's indices —
        # blanks and the title slide are not in `slides`, so position i in the
        # deck the follower thinks in is deck index deck_indices[i].
        self.cues = [Cue(deck_indices[c.slide_index] if deck_indices else c.slide_index,
                         c.fire_at, c.section, c.display, earliest=c.earliest) for c in cues]
        self._cue_pos = {c.slide_index: i for i, c in enumerate(self.cues)}
        self.trs = transitions_for(slides, self.model.word_rate(song_id))
        self.sched = CueScheduler(self.cues)
        self.capture_latency = capture_latency
        self.fired: list[tuple[float, int]] = []
        # The true playhead when each slide went up, when something authoritative
        # can supply it. Scoring against `wall - started` instead would fold the
        # decode that `LocalPlayer.play` blocks for into every lead and report
        # slides as later than they were.
        self.position_fn = position_fn
        self.fired_pos: list[tuple[float, int]] = []
        self.confirm = confirm
        self.confirmed = 0
        self.unconfirmed: list[int] = []
        self.unmeasured = 0
        self._lock = threading.Lock()
        self._busy = False

        # What is on the screen and how it got there.
        self._current: Optional[int] = None      # ProPresenter index we last saw/set
        self._last_fire_t = 0.0
        self._last_probe = 0.0
        self._respect_until = 0.0
        self._last_est: Optional[tuple[float, float]] = None   # (wall, song)
        self._fired_set: set[int] = set()        # cue positions we fired
        self._overridden: set[int] = set()       # cue positions the operator chose
        self.overrides = 0

        # Confirmation happens on its own thread. "We sent the command" and
        # "the congregation saw the slide" are different claims and only the
        # second matters, but waiting for ProPresenter to admit it blocks the
        # 50 ms loop for up to a second — measured, that cost the *next* cue
        # its lead. So the loop hands off (index, when) and carries on.
        self._confirm_q: "queue.Queue[Optional[tuple[int, float]]]" = queue.Queue()
        self._confirm_thread: Optional[threading.Thread] = None
        if self.confirm:
            self._confirm_thread = threading.Thread(
                target=self._confirm_loop, name="pp-confirm", daemon=True)
            self._confirm_thread.start()

    # ------------------------------------------------------------- listening

    def on_audio(self, buffer: np.ndarray, sample_rate: int):
        """A fresh rolling window from the microphone."""
        if self.position_source is not None:
            return
        # Transcription is slower than the hop. Dropping a window is correct and
        # cheap here — position is an estimate that the next window refines, not
        # a decision that has to be made now — whereas queueing them would make
        # every observation progressively staler than the clock it is paired to.
        with self._lock:
            if self._busy:
                return
            self._busy = True
        try:
            ends_at = self.clock() - self.capture_latency

            if self.chroma is not None:
                self._hear_harmony(buffer, sample_rate, ends_at)
                return

            # Find the downbeat before anyone sings. Deliberately NOT told when
            # playback started, even when we are the ones playing it: a band
            # will never tell us either, and a test that is handed the answer
            # does not test the thing that has to work on Sunday.
            #
            # Scanned in short blocks rather than judging the hop as a whole.
            # A 3 s hop can only say "the music started somewhere in here",
            # which places the downbeat up to a hop late and drags every cue
            # after it by the same amount.
            hop = self.config.audio.chunk_duration
            newest = buffer[-int(hop * sample_rate):]
            block = max(1, int(ONSET_BLOCK_S * sample_rate))
            for i in range(0, len(newest) - block + 1, block):
                seg = newest[i:i + block]
                at = ends_at - (len(newest) - (i + block)) / sample_rate
                if self.onset.feed(onset_level(seg), at) is not None:
                    self.pos.seed(self.onset.onset)
                    break

            words = self.engine.transcribe_words(buffer, sample_rate)
            if not words:
                return
            starts_at = ends_at - len(buffer) / sample_rate
            obs = self.pos.observe([(w, starts_at + rel) for w, rel in words])
            if obs:
                logger.debug("position {:.1f}s  ({} words, weight {:.1f})",
                             obs.song, obs.matched, obs.weight)
        finally:
            with self._lock:
                self._busy = False

    def _hear_harmony(self, buffer: np.ndarray, sample_rate: int, ends_at: float):
        """One chroma reading from the newest second of microphone."""
        want = int(CHROMA_QUERY_S * sample_rate)
        seg = buffer[-want:] if len(buffer) >= want else buffer
        if self.onset is not None and self.onset.onset is None:
            # Not until the room has risen above its own floor for a beat.
            block = max(1, int(ONSET_BLOCK_S * sample_rate))
            newest = buffer[-int(self.config.audio.chunk_duration * sample_rate):]
            for i in range(0, len(newest) - block + 1, block):
                at = ends_at - (len(newest) - (i + block)) / sample_rate
                if self.onset.feed(onset_level(newest[i:i + block]), at) is not None:
                    logger.info("music started at {:.1f}s on the wall clock", self.onset.onset)
                    break
            if self.onset.onset is None:
                return
        r = self.chroma.update(seg, ends_at)
        self.chroma_readings += 1
        self.last_chroma = r
        if r is None or r.z < CHROMA_MIN_Z:
            self.chroma_rejected += 1
            if r is not None and self.chroma_rejected % 8 == 1:
                logger.debug("harmony reading below the bar: song {:.1f}s z {:.1f} rival {:.1f}",
                             r.song, r.z, r.rival_gap)
            return
        logger.debug("harmony: song {:.1f}s z {:.1f} rival {:.1f}", r.song, r.z, r.rival_gap)
        # The tracker's first readings after the music starts come from a
        # belief one window old; a place is believed only once a few
        # readings in a row have agreed on it (offline, the cold first
        # reading put slide 1 up during the first line of three songs).
        if self._chroma_at is None:
            self._settle.append((ends_at, r.song))
            self._settle = self._settle[-CHROMA_SETTLE_READINGS:]
            if len(self._settle) < CHROMA_SETTLE_READINGS:
                return
            w0, s0 = self._settle[0]
            if any(abs(s - (s0 + (w - w0))) > CHROMA_SETTLE_TOL_S for w, s in self._settle):
                return
        # A position that failed to keep up with the clock is a new position,
        # not the old one drifting — which is the one moment the deck is allowed
        # to move backwards. Same signal the word route publishes as a re-anchor.
        if self._chroma_at is not None:
            wall, song = self._chroma_at
            if abs(r.song - (song + (ends_at - wall))) > JUMP_S:
                self._epoch += 1
                logger.info("position re-established at {:.1f}s", r.song)
        self._chroma_at = (ends_at, r.song)

    def _harmony_position(self, now: float) -> Optional[float]:
        """Song time now, carried forward from the last reading.

        The harmony goes quiet in an intro, a breakdown, a bar of drums — and
        a reading under the bar is dropped, not wrong. The position coasts on
        the clock through that, with an uncertainty that grows with the
        silence, and is only given up after `STALE_CHROMA_S`. Measured live
        on "Iris": the old six-second limit dropped the position through a
        verse and two slides never went up at all.
        """
        if self._chroma_at is None:
            return None
        wall, song = self._chroma_at
        age = now - wall
        if age > STALE_CHROMA_S:
            return None
        return song + age

    def _harmony_uncertainty(self, now: float) -> float:
        """How unsure the coasting harmony position is: grows with the silence."""
        if self._chroma_at is None:
            return CHROMA_UNCERTAINTY_S
        return CHROMA_UNCERTAINTY_S + CHROMA_COAST_UNCERTAINTY_PER_S * max(0.0, now - self._chroma_at[0])

    def _estimate(self, now: float) -> Optional[tuple[float, float, int]]:
        """(song seconds, uncertainty, epoch) from whichever route is running."""
        if self.position_source is not None:
            return self.position_source(now)
        if self.chroma is not None:
            song = self._harmony_position(now)
            return None if song is None else (song, self._harmony_uncertainty(now), self._epoch)
        if not self.pos.confident(now):
            return None
        # A clock seeded from the downbeat assumes the performance starts where
        # the record does. A band's intro is its own length: on "Freedom" the
        # live cut sings verse one 12 s later than the studio, and the seeded
        # clock put slide 2 up before a word of slide 1 had been sung. Until a
        # word has placed us, the opening slide stays and nothing else fires.
        if getattr(self.pos, "provisional", False):
            return None
        return (self.pos.predict(now), self.pos.uncertainty(now), self.pos.re_anchors)

    def _song_now(self, now: float) -> Optional[float]:
        """The last estimate carried forward, for dating what the operator did."""
        if self._last_est is None:
            return None
        wall, song = self._last_est
        if now - wall > ESTIMATE_STALE_S:
            return None
        return song + (now - wall)

    # --------------------------------------------------------------- driving

    def open_deck(self):
        """Put the first slide up as the deck goes live."""
        f = self.sched.open(self.clock())
        if f:
            self._fire(f, opened=True)
            logger.info("slide {} (deck opened)", f.slide_index)

    def _remaining(self) -> bool:
        return self.sched.next_cue < len(self.cues)

    def tick(self) -> bool:
        """One pass of the firing loop. False once every cue has fired."""
        now = self.clock()
        if self.probe_overrides:
            self._check_override(now)
        if now < self._respect_until:
            return self._remaining()
        est = self._estimate(now)
        if est is None:
            return self._remaining()
        song_t, uncertainty, epoch = est
        self._last_est = (now, song_t)
        f = self.sched.tick(now, song_t, uncertainty, epoch=epoch)
        if f:
            self._fire(f)
            logger.info("slide {} @ song {:.1f}s{}{}", f.slide_index, f.song_t,
                        f" (skipped {f.skipped})" if f.skipped else "",
                        " (rewound)" if f.rewound else "")
        return self._remaining()

    def _fire(self, f, opened: bool = False) -> None:
        self.bridge.go_to_slide(f.slide_index)
        t0 = self.clock()
        self.fired.append((f.at, f.slide_index))
        if self.position_fn is not None:
            self.fired_pos.append((0.0 if opened else self.position_fn(), f.slide_index))
        pos = self._cue_pos.get(f.slide_index)
        if pos is not None:
            self._fired_set.add(pos)
        self._current = f.slide_index
        self._last_fire_t = t0
        if self.confirm:
            self._confirm_q.put((f.slide_index, t0))

    # ------------------------------------------------------------- confirming

    def _confirm_loop(self) -> None:
        while True:
            item = self._confirm_q.get()
            if item is None:
                return
            # If the loop has fired again since, the older slide is already
            # gone from the screen: its read-back would measure the wait, not
            # ProPresenter. Skip to the newest and count the rest as unmeasured.
            while True:
                try:
                    newer = self._confirm_q.get_nowait()
                except queue.Empty:
                    break
                if newer is None:
                    self._confirm_q.put(None)
                    break
                self.unmeasured += 1
                item = newer
            index, t0 = item
            if self._wait_live(index):
                elapsed = self.clock() - t0
                self.confirmed += 1
                self.latency.observe(elapsed)
                if self.learn:
                    self.model.observe_latency(elapsed)
            else:
                self.unconfirmed.append(index)
                logger.warning("ProPresenter did not report slide {}", index)

    def _wait_live(self, index: int) -> bool:
        """Poll ProPresenter until it shows `index` on OUR deck, or give up.

        On real time, not `self.clock`: the deadline is about a stalled API,
        and a test that owns the clock must still be able to time out.
        """
        deadline = time.monotonic() + CONFIRM_TIMEOUT_S
        live_slide = getattr(self.bridge, "live_slide", None)
        while True:
            if live_slide is not None:
                uuid, live = live_slide()
                same_deck = (not self.presentation_uuid or not uuid
                             or uuid.lower() == self.presentation_uuid.lower())
                if live == index and same_deck:
                    return True
            elif self.bridge.verify_slide(index, retries=1, delay=0.0):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(CONFIRM_POLL_S)

    # -------------------------------------------------------------- operator

    def _check_override(self, now: float) -> None:
        """Notice the operator moving a slide themselves, and learn from it.

        The read-back is compared against OUR presentation's uuid first:
        ProPresenter keeps reporting the last deck it showed, deleted decks
        included, so an index alone can belong to something nobody is looking
        at. A slide on another deck is not an override, it is someone else's
        business.

        Only a single step forward onto the cue we had not fired yet is read as
        a timing correction worth learning from. A backward move or a
        multi-slide jump is navigation — somebody finding their place — and
        inferring a lead from it would poison the model with a number nobody
        intended. A move onto a blank or the title slide is the operator
        clearing the screen, and is respected but never learned.
        """
        if now - self._last_probe < PROBE_EVERY_S:
            return
        self._last_probe = now
        # Before the first fire the live index still belongs to whatever was on
        # screen beforehand, and means nothing about this song.
        if self._current is None:
            return
        if now - self._last_fire_t < SETTLE_S:
            return
        # A bridge with no read-back (a stub in a test, a driver that only
        # sends) cannot report an operator's move; there is nothing to notice.
        read = getattr(self.bridge, "live_slide", None)
        if read is None:
            return
        uuid, live = read()
        if live is None:
            return
        if self.presentation_uuid and uuid and uuid.lower() != self.presentation_uuid.lower():
            return
        if live == self._current:
            return

        song_t = self._song_now(now)
        was = self._current
        pos = self._cue_pos.get(live)
        cur_pos = self._cue_pos.get(was)
        self._current = live
        self._respect_until = now + RESPECT_S
        self.overrides += 1
        if pos is None:
            logger.info("operator showed slide {} (no cue: blank or title) — standing off", live)
            return
        step_forward = (cur_pos is not None and pos == cur_pos + 1
                        and pos not in self._fired_set)
        self._overridden.add(pos)
        self._fired_set.add(pos)
        self.sched.acknowledge(pos)
        tr = self.trs[pos] if 0 < pos < len(self.trs) else None
        if not (self.learn and step_forward and tr is not None and song_t is not None):
            logger.info("operator moved to slide {} — standing off", live)
            return
        logger.info("operator advanced to slide {} at ~{:.1f}s (we planned {:.1f}s) — learning",
                    live, song_t, self.cues[pos].fire_at)
        self.model.observe_override(self.song_id, tr, song_t, title=self.title)

    # ----------------------------------------------------------------- close

    def finish(self, completed: Optional[bool] = None) -> None:
        """Stop the confirm worker and bank what the play taught us.

        Clean plays are banked only for a play that reached its last cue: a
        song stopped halfway teaches nothing about the hand-offs it never
        made, and a test run interrupted by Ctrl-C must not weigh on Sunday.
        Latency samples were banked as they were measured and are kept.
        """
        if completed is None:
            completed = not self._remaining()
        if self._confirm_thread is not None:
            self._confirm_q.put(None)
            self._confirm_thread.join(timeout=CONFIRM_TIMEOUT_S + 1.0)
            self._confirm_thread = None
        if self.learn and completed and self.song_id:
            for pos in sorted(self._fired_set - self._overridden):
                if pos == 0 or pos >= len(self.trs):
                    continue
                tr = self.trs[pos]
                if tr is None:
                    continue
                # The lead we actually used, which nobody corrected — measured
                # back in the model's own frame by adding the mechanical shift
                # on again, or the model ratchets toward MAX_LEAD over a few
                # services (the Spotify driver learned this the hard way).
                self.model.observe_clean_play(
                    self.song_id, tr,
                    tr.incoming_start_s - self.cues[pos].fire_at - self._built_shift,
                    title=self.title)
        if self.learn:
            self.model.save()

    @property
    def anchored(self) -> bool:
        if self.pos is not None:
            return self.pos.anchored
        if self.chroma is not None:
            return self._chroma_at is not None
        return self._last_est is not None

    @property
    def re_anchors(self) -> int:
        if self.pos is not None:
            return self.pos.re_anchors
        return self._epoch


# --------------------------------------------------------------------------- #
# running one song
# --------------------------------------------------------------------------- #

def _slides_for(track: Track, bridge) -> list:
    loader = DeckLoader(bridge)
    return loader.load(NowPlaying(track.key, track.name, track.artist, track.album,
                                  track.duration, 0.0, False)) or []


def _mono(pcm: np.ndarray) -> np.ndarray:
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    return pcm.astype(np.float32)


def run_follow(plan: DeckPlan, bridge, play_track: Optional[Track] = None,
               verify: bool = False, capture_latency: float = DEFAULT_CAPTURE_LATENCY_S,
               confirm: bool = False, model: Optional[TimingModel] = None,
               reference: Optional[np.ndarray] = None, learn: bool = True,
               max_seconds: Optional[float] = None) -> dict:
    """Listen (optionally while playing a track) and drive ProPresenter.

    Without a track this runs until the last cue has fired, `max_seconds`
    pass, or Ctrl-C. With one, until the track ends.
    """
    config = AppConfig()
    if reference is not None:
        # Small blocks, often. Whisper wanted twelve seconds every three; this
        # wants one second four times a second, and the capture hop is what
        # decides how often a reading can happen at all.
        config.audio.chunk_duration = CHROMA_STEP_S
        config.audio.buffer_size = CHROMA_BUFFER_S
    model = model if model is not None else TimingModel()
    player = LocalPlayer() if play_track else None
    follower = ListenFollower(
        bridge, plan.slides, plan.name, song_id=plan.song_id, config=config,
        model=model, capture_latency=capture_latency, confirm=confirm,
        position_fn=(lambda: player.position) if player else None,
        reference=reference, deck_indices=plan.deck_indices,
        presentation_uuid=plan.presentation_uuid, learn=learn, title=plan.title)
    learned_before = len(model.describe(plan.song_id))
    logger.info("following '{}': {} cues, PP latency {:.0f}ms{}",
                plan.name, len(follower.cues), follower.latency.value * 1000,
                f", {learned_before} learned hand-offs" if learned_before else "")

    capture = AudioCapture(config.audio, callback=follower.on_audio)
    capture.start()
    follower.open_deck()
    started = time.time()
    # When we are the ones playing the song we know the true playhead, so the
    # estimator can be scored directly rather than only through the slides it
    # moved. This is how capture latency gets measured instead of guessed: a
    # constant bias here is the microphone path's delay, nothing else.
    drift: list[float] = []
    next_sample = 0.0
    completed = False
    try:
        if player:
            # Decode first, then give the microphone a few seconds of the room
            # on its own, so the downbeat has a floor to rise above.
            player.prepare(play_track)
            quiet_until = time.time() + PREROLL_S
            while time.time() < quiet_until:
                time.sleep(TICK_S)
            player.start(0.0)
        # Measured from now, not from `started` — the pre-roll sits in between
        # and would otherwise be taken out of the end of the song.
        if player:
            deadline = time.time() + play_track.duration + 20
        else:
            deadline = time.time() + (max_seconds if max_seconds else 3 * 3600)
        while time.time() < deadline:
            if player and not player.playing:
                break
            if not follower.tick():
                # Every cue has fired. With a player, keep the song going out
                # but stop driving; without one there is nothing left to do.
                completed = True
                if not player:
                    break
            now = time.time()
            if player and follower.pos is not None and now >= next_sample:
                next_sample = now + 2.0
                est = follower.pos.predict(now)
                if est is not None and follower.pos.confident(now):
                    drift.append(est - player.now_playing().position)
            time.sleep(TICK_S)
    except KeyboardInterrupt:
        logger.info("stopped")
    finally:
        if player:
            player.stop()
        capture.stop()
        follower.finish(completed=completed)

    result = {
        "track": plan.title,
        "slides": len(plan.slides),
        "fired": len(follower.fired),
        "completed": completed,
        "anchored": follower.anchored,
        "re_anchors": follower.re_anchors,
        "pp_confirmed": follower.confirmed,
        "pp_unconfirmed": follower.unconfirmed,
        "pp_latency_ms": round(follower.latency.value * 1000),
        "pp_latency_samples": follower.latency.samples,
        "overrides": follower.overrides,
        "learned": len(model.describe(plan.song_id)),
    }
    if drift:
        drift.sort()
        mid = drift[len(drift) // 2]
        result["position_error_median"] = round(mid, 3)
        result["position_error_worst"] = round(max(drift, key=abs), 3)
        result["position_samples"] = len(drift)
    if verify and player is not None:
        result.update(_score(follower, plan, started))
    return result


def follow(track: Track, bridge, play: bool = False, verify: bool = False,
           capture_latency: float = DEFAULT_CAPTURE_LATENCY_S,
           confirm: bool = False, model: Optional[TimingModel] = None,
           chroma: bool = False) -> dict:
    """The verify path: a local file's own LRCLIB deck, played and followed."""
    slides = _slides_for(track, bridge)
    if not slides:
        raise PlaybackError(f"no synced lyrics for {track.name}")
    reference = None
    if chroma:
        # The reference is the recording the deck's timestamps came from, which
        # is the same file the lyrics were resolved against — so wanting this
        # costs nothing that was not already needed.
        reference = _mono(decode(track.path, sample_rate=AppConfig().audio.sample_rate))
    plan = DeckPlan(name=track.name, title=f"{track.artist} — {track.name}",
                    song_id=song_key(track.artist, track.name), slides=slides,
                    presentation_uuid=getattr(bridge, "presentation_uuid", None),
                    duration=track.duration)
    return run_follow(plan, bridge, play_track=track if play else None, verify=verify,
                      capture_latency=capture_latency, confirm=confirm, model=model,
                      reference=reference)


def _score(follower: ListenFollower, plan: DeckPlan, started: float) -> dict:
    """Was each slide up before its first word? Judged against the real playhead.

    The position recorded at each trigger comes from `LocalPlayer.position`,
    which is derived from the output device's own clock — not from our estimate.
    That is what makes this a score and not the estimator marking its own work.
    """
    first: dict[int, float] = {}
    for at, idx in follower.fired_pos:
        first.setdefault(idx, at)
    rows, on_time, late = [], 0, []
    for s in plan.slides:
        got = first.get(plan.pp_index(s.index))
        if got is None:
            rows.append((plan.pp_index(s.index), s.start_s, None, None))
            continue
        lead = s.start_s - got
        rows.append((plan.pp_index(s.index), s.start_s, got, lead))
        if lead >= 0:
            on_time += 1
        else:
            late.append(-lead)
    return {
        "on_time": on_time,
        "reached": sum(1 for r in rows if r[2] is not None),
        "worst_late": round(max(late), 2) if late else 0.0,
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# a church deck
# --------------------------------------------------------------------------- #

LRCLIB_CACHE = str(Path(__file__).resolve().parents[1] / "workspace" / "lrclib-cache")


def _split_artist_title(spec: str) -> tuple[str, str]:
    for sep in (" — ", " - ", " – "):
        if sep in spec:
            a, t = spec.split(sep, 1)
            return a.strip(), t.strip()
    return "", spec.strip()


def plan_deck(args, bridge, pp_ok: bool) -> Optional[DeckPlan]:
    """Read the deck (from ProPresenter or disk), resolve lyrics, time it."""
    from . import pp_song_source as pps
    from .deck_timing import (
        align_deck, cueable, deck_cues, deck_from_pp, deck_from_pro, deck_title,
        describe_plan, doc_ccli_artist, doc_ccli_title, resolve_deck)
    from .lyrics_source import load_lrc
    from .pro_reader import read_pro

    uuid: Optional[str] = None
    ccli_title = ccli_artist = ""
    if args.pp:
        if not pp_ok:
            logger.error("--pp needs ProPresenter running with Network enabled")
            return None
        uuid = pps.find_song_exact(bridge, args.pp) or pps.find_song(bridge, args.pp)
        if not uuid:
            logger.error(f"ProPresenter has no presentation matching '{args.pp}'")
            return None
        song = pps.load_song(bridge, uuid)
        if not song or not song.slides:
            logger.error("could not read that presentation's slides")
            return None
        deck, name = deck_from_pp(song), song.name
    else:
        path = Path(args.pro).expanduser()
        doc = read_pro(path)
        deck, name = deck_from_pro(doc), path.stem
        ccli_title, ccli_artist = doc_ccli_title(path), doc_ccli_artist(path)
        if pp_ok:
            uuid = pps.ensure_presentation(bridge, path)
            if uuid:
                song = pps.load_song(bridge, uuid)
                if song and song.slides:
                    # ProPresenter's order is what its trigger indices mean, so
                    # its read-back wins over the disk order if they disagree.
                    pp_deck = deck_from_pp(song)
                    same = (len(pp_deck) == len(deck) and all(
                        " ".join(a.split()) == " ".join(b.split()) and ga == gb
                        for (a, ga), (b, gb) in zip(pp_deck, deck)))
                    if not same:
                        logger.warning("ProPresenter reads '{}' back differently from the "
                                       "file ({} vs {} slides) — following ProPresenter's order",
                                       name, len(pp_deck), len(deck))
                        deck = pp_deck
                    else:
                        logger.info("ProPresenter's read of '{}' matches the file: {} slides",
                                    name, len(deck))
            elif not args.dry_run:
                return None

    if args.lrc:
        al = align_deck(deck, load_lrc(args.lrc), name)
    else:
        artist, title = _split_artist_title(args.lyrics) if args.lyrics else (ccli_artist, ccli_title or deck_title(name))
        al = resolve_deck(deck, name, title=title, artist=artist, cache_dir=LRCLIB_CACHE)
    if al is None:
        logger.error("no synced lyrics for this deck — pass --lyrics \"Artist - Title\" or --lrc file")
        return None
    if not al.resolved:
        logger.error("those lyrics do not fit this deck: {}/{} lines stamped ({:.0f}%)",
                     al.matched_lines, al.total_lines, 100 * al.coverage)
        return None

    cs = cueable(al.slides)
    plan = DeckPlan(name=name, title=f"{al.lyrics.artist} — {al.lyrics.track}",
                    song_id=song_key(al.lyrics.artist, al.lyrics.track), slides=cs,
                    deck_indices=[s.deck_index for s in cs], presentation_uuid=uuid,
                    duration=al.lyrics.duration, all_slides=al.slides)
    model = TimingModel(autosave=False)
    shift = model.latency.mean if model.latency.n else 0.15
    cues = deck_cues(al.slides, model=model, song_id=plan.song_id, title=plan.title, pp_latency=shift)
    print(f"\n{name}  ->  {al.lyrics.artist} — {al.lyrics.track} [{al.lyrics.album}] "
          f"{al.lyrics.duration:.0f}s  (lrclib {al.lyrics.lrclib_id})")
    print(f"{al.matched_lines}/{al.total_lines} deck lines stamped ({100 * al.coverage:.0f}%); "
          f"{len(cs)} cues of {len(al.slides)} slides; PP latency {shift * 1000:.0f}ms; "
          f"presentation {uuid or '(not in ProPresenter)'}\n")
    print(f"  {'idx':>4} {'group':<12}  {'first':>7}  {'fire':>7}  stamps")
    for line in describe_plan(al, cues):
        print(line)
    print()
    return plan


def main_deck(args) -> int:
    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    pp_ok = bridge.connect()
    if not pp_ok and not args.dry_run:
        logger.error("ProPresenter unreachable — Settings → Network → Enable Network")
        return 2

    plan = plan_deck(args, bridge, pp_ok)
    if plan is None:
        return 1
    if args.dry_run:
        print("dry run: nothing driven")
        return 0

    reference = None
    ref_path = args.reference or (args.play if args.chroma else None)
    if ref_path:
        reference = _mono(decode(Path(ref_path).expanduser(), sample_rate=config.audio.sample_rate))
    elif args.chroma:
        logger.error("--chroma needs a recording to follow: --reference file (or --play)")
        return 1
    track = None
    if args.play:
        try:
            track = probe(Path(args.play).expanduser())
        except PlaybackError as e:
            logger.error(str(e))
            return 1
    if plan.presentation_uuid:
        bridge.focus_presentation(plan.presentation_uuid)
    res = run_follow(plan, bridge, play_track=track, verify=args.verify and track is not None,
                     capture_latency=args.capture_latency, confirm=not args.no_confirm,
                     reference=reference, learn=not args.no_learn,
                     max_seconds=args.max_seconds)
    _print_result(res)
    return 0


def _print_result(res: dict) -> None:
    for k, v in res.items():
        if k != "rows":
            print(f"{k}: {v}")
    if "rows" in res:
        print()
        for idx, stamp, got, lead in res["rows"]:
            when = f"{got:7.1f}s" if got is not None else "  never"
            leads = f"{lead:+6.2f}s" if lead is not None else "      -"
            flag = "ok " if (lead is not None and lead >= 0) else (
                "LATE" if got is not None else "MISS")
            print(f"  {flag} slide {idx:<3} word {stamp:7.1f}s  up {when}  lead {leads}")


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="follow_listen", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("track", nargs="?", help="song title to follow (legacy; needs --play)")
    ap.add_argument("--pp", metavar="NAME", help="follow this presentation in ProPresenter")
    ap.add_argument("--pro", metavar="FILE.pro", help="follow this deck from disk "
                    "(imported into ProPresenter's Default library if it is not there)")
    ap.add_argument("--lyrics", metavar='"Artist - Title"',
                    help="studio lyrics to search LRCLIB for (default: from the deck's name and CCLI fields)")
    ap.add_argument("--lrc", metavar="FILE.lrc", help="synced lyrics from a file instead of LRCLIB")
    ap.add_argument("--reference", metavar="AUDIO", help="a recording to follow the harmony against (chroma)")
    ap.add_argument("--play", help="audio file to play out the speakers while listening")
    ap.add_argument("--verify", action="store_true", help="score slides against the playhead (with --play)")
    ap.add_argument("--confirm", action="store_true",
                    help="read each fired slide back from ProPresenter (legacy path; on by default for decks)")
    ap.add_argument("--no-confirm", action="store_true",
                    help="do not read slides back (no PP latency learning)")
    ap.add_argument("--no-learn", action="store_true", help="plan with the model but write nothing back")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    ap.add_argument("--max-seconds", type=float, default=None, help="give up listening after this long")
    ap.add_argument("--capture-latency", type=float, default=DEFAULT_CAPTURE_LATENCY_S)
    ap.add_argument("--chroma", action="store_true",
                    help="follow the harmony against the recording instead of "
                         "transcribing the words (much faster to react)")
    args = ap.parse_args(argv)

    if args.pp and args.pro:
        ap.error("--pp and --pro are alternatives")
    if args.pp or args.pro:
        return main_deck(args)

    if not args.play and not args.track:
        ap.error("give --pp / --pro a deck to follow, or --play a file")

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    if not bridge.connect():
        logger.error("ProPresenter unreachable — Settings → Network → Enable Network")
        return 2

    try:
        track = probe(Path(args.play).expanduser()) if args.play else None
    except PlaybackError as e:
        logger.error(str(e))
        return 1
    if track is None:
        logger.error("following by title alone needs the deck: use --pp \"Name\" or "
                     "--pro file.pro (or --play a file for the verify path)")
        return 1

    res = follow(track, bridge, play=bool(args.play), verify=args.verify,
                 capture_latency=args.capture_latency,
                 confirm=args.confirm and not args.no_confirm, chroma=args.chroma)
    _print_result(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
