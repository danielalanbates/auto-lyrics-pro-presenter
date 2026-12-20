"""Bake the timing into the deck and let ProPresenter do the advancing.

The other paths in this repo keep an external process in the loop for every
slide: notice the cue, send a trigger, wait for the transition, read it back.
That works, and it costs a measured ~230 ms of ProPresenter transition plus
whatever the poll loop was late by, on every slide, forever.

A ProPresenter document can carry its own **timeline** — `(trigger_time,
cue_id)` pairs and a duration, run by ProPresenter's own scheduler. Writing the
lyric timings in there moves the advancing inside ProPresenter. The deck it
loads already knows when every slide is due, so during the song there is
nothing to be fast enough, nothing to be running, and nothing to fail: measured
cue error is under 100 ms, most of which is the measurement itself.

That leaves exactly one thing to get right — starting the music and the
timeline together — instead of getting it right once per slide.

    deck = TimelineDeck(bridge, model)
    deck.prepare(track, slides)          # export, index, focus
    deck.run(player)                     # sync, play, watch

The audio is started against ProPresenter's own clock rather than the other way
round, because the timeline always starts from zero and cannot be seeked. Cues
are therefore baked with a lead-in: the timeline is started, its clock is read,
and the music begins at the instant that clock reaches the lead-in.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

from .local_playback import LocalPlayer, Track
from .lyrics_source import LyricSlide
from .now_playing import NowPlaying
from .section_timing import TimingModel, song_key, transitions_for
from .timeline_driver import build_cues

# How long the timeline runs before the music starts. It absorbs ProPresenter's
# own start latency and gives the first slide time to be on screen before the
# track does anything, and it is the only slack in the sync.
LEAD_IN_S = 3.0
# Measured cost of asking for sound and getting it: an OutputStream reaches the
# speaker about this long after start(). Subtracted so the music lands on the
# timeline rather than just after it. Re-measured every run (see `offset`).
STREAM_START_S = 0.038
# How often to compare the two clocks and check nobody has taken over.
WATCH_EVERY_S = 0.5
# How often to ask ProPresenter which slide is live. This is measurement, not
# control — the deck advances itself either way — so it is cheap to be precise.
PROBE_EVERY_S = 0.1
# How far past the lead-in a just-started timeline may legitimately read. Beyond
# this the clock belongs to something else and must not be synced against.
MAX_START_CLOCK_S = 5.0


@dataclass
class Report:
    """What actually happened, for the harness and for the operator."""

    track: str = ""
    slides: int = 0
    cue_times: list[float] = field(default_factory=list)
    lyric_times: list[float] = field(default_factory=list)
    fired: dict[int, float] = field(default_factory=dict)   # slide -> audio position
    sync_offset: float = 0.0        # audio position minus timeline position, at start
    drift: list[float] = field(default_factory=list)
    overridden: bool = False
    completed: bool = False

    @property
    def max_drift(self) -> float:
        return max((abs(d) for d in self.drift), default=0.0)

    def leads(self) -> list[float]:
        """How early each slide was live, against its own first sung word."""
        return [
            self.lyric_times[i] - pos
            for i, pos in sorted(self.fired.items())
            if i < len(self.lyric_times)
        ]

    def late(self) -> list[int]:
        """Slides that were not on screen before their first word."""
        return [
            i for i, pos in sorted(self.fired.items())
            if i < len(self.lyric_times) and pos > self.lyric_times[i]
        ]


class TimelineDeck:
    """Export a self-advancing deck, then keep the music in step with it."""

    def __init__(self, bridge, model: Optional[TimingModel] = None,
                 lead_in: float = LEAD_IN_S, learn: bool = True,
                 respect_operator: bool = True):
        self.bridge = bridge
        self.model = model if model is not None else TimingModel()
        self.lead_in = lead_in
        self.learn = learn
        self.respect_operator = respect_operator
        self.uuid: Optional[str] = None
        self.cue_times: list[float] = []       # in track time
        self.slides: list[LyricSlide] = []
        self._song_id = ""
        self._title = ""
        self._trs: list = []

    # --------------------------------------------------------------- prepare

    def prepare(self, track: Track, slides: list[LyricSlide],
                index_timeout: float = 30.0) -> bool:
        """Build the deck with its timeline and wait for ProPresenter to see it."""
        from .deck_loader import deck_name
        from .pro_export import export_song

        self.slides = slides
        self._song_id = song_key(track.artist, track.name)
        self._title = f"{track.artist} — {track.name}"

        # The same cue arithmetic the live driver uses — second-to-last word,
        # learned per-section leads, minimum display time — but with no
        # mechanical latency to subtract, because nothing mechanical happens:
        # ProPresenter fires these itself off its own clock.
        cues = build_cues(
            slides, pp_latency=0.0, model=self.model,
            song_id=self._song_id, title=track.name,
        )
        self.cue_times = [c.fire_at for c in cues]
        self._trs = transitions_for(slides, self.model.word_rate(self._song_id))

        # Shifted into timeline time, where zero is the start of the lead-in.
        baked = [t + self.lead_in for t in self.cue_times]
        if baked:
            # Slide one goes up as the timeline starts, through the lead-in, so
            # the screen is never blank while the room waits for the music.
            baked[0] = 0.0

        np_ = NowPlaying(track.key, track.name, track.artist, track.album,
                         track.duration, 0.0, False)
        body = "\n\n".join(s.text for s in slides)
        name = deck_name(np_, body)
        export_song(name, body, cue_times=baked,
                    duration=track.duration + self.lead_in + 5.0)

        deadline = time.time() + index_timeout
        while time.time() < deadline:
            uid = self.bridge.find_presentation(name)
            if uid:
                self.uuid = uid
                self.bridge.focus_presentation(uid)
                logger.info(
                    f"deck '{name}' ready: {len(slides)} slides, "
                    f"timeline {baked[-1]:.0f}s, lead-in {self.lead_in:.0f}s"
                )
                return True
            time.sleep(0.5)
        logger.error(f"ProPresenter never indexed '{name}'")
        return False

    # ------------------------------------------------------------------ sync

    def _quiet_other_timelines(self) -> None:
        """Stop a timeline belonging to some other presentation.

        `active/timeline` describes whichever presentation is active, and there
        is no way to ask for ours by name. If a previous song's timeline is
        still running — a crash, a kill, an operator — its clock is what we
        would read, and starting the music against it is catastrophic rather
        than merely wrong: a clock reading 184 s starts the song 181 s in.
        """
        uuid, _ = self.bridge.live_slide()
        if uuid and self.uuid and uuid.lower() != self.uuid.lower():
            running, t_pp = self.bridge.timeline_state()
            if running:
                logger.warning(
                    f"another presentation's timeline is running at {t_pp:.0f}s — pausing it"
                )
                self.bridge.timeline(uuid, "pause")
                self.bridge.timeline(uuid, "rewind")

    def _timeline_epoch(self, samples: int = 3, wait_s: float = 5.0) -> Optional[float]:
        """Wall-clock time at which ProPresenter's timeline read zero.

        The clock is only meaningful once *our* timeline is the running one.
        Read too eagerly and the answer describes whatever presentation was
        active a moment ago — a stopped timeline sitting at 0.0, or worse, a
        live one halfway through the last song — and the music gets started
        against a zero that never happened.
        """
        deadline = time.time() + wait_s
        ours = False
        while time.time() < deadline:
            running, _ = self.bridge.timeline_state()
            uuid, _idx = self.bridge.live_slide()
            ours = bool(uuid and self.uuid and uuid.lower() == self.uuid.lower())
            if running and ours:
                break
            time.sleep(0.05)
        else:
            logger.warning(
                "ProPresenter never reported our timeline running"
                + ("" if ours else " (a different presentation is active)")
            )

        epochs: list[float] = []
        for _ in range(samples):
            t_pp, rtt = self.bridge.timeline_now()
            if t_pp is None:
                continue
            # A freshly started timeline cannot legitimately be this far in.
            # Believing one that is means starting the music minutes deep.
            if t_pp > self.lead_in + MAX_START_CLOCK_S:
                logger.error(
                    f"ProPresenter's timeline reads {t_pp:.0f}s just after starting — "
                    f"that clock belongs to something else"
                )
                return None
            epochs.append(time.time() - t_pp)
            time.sleep(0.05)
        if not epochs:
            return None
        # The median survives one slow round trip; a mean would not.
        return statistics.median(epochs)

    def start(self, player: LocalPlayer, track: Track) -> Optional[Report]:
        """Start the timeline, then drop the music onto it."""
        if not self.uuid:
            return None
        report = Report(track=self._title, slides=len(self.slides),
                        cue_times=list(self.cue_times),
                        lyric_times=[s.start_s for s in self.slides])

        player.prepare(track)          # decode first: it takes about a second

        epoch = None
        for attempt in (1, 2):
            self._quiet_other_timelines()
            self.bridge.timeline(self.uuid, "rewind")
            self.bridge.timeline(self.uuid, "play")
            epoch = self._timeline_epoch()
            if epoch is not None:
                break
            logger.warning(f"timeline start {attempt} gave no usable clock — retrying")
            self.bridge.timeline(self.uuid, "pause")
            self.bridge.timeline(self.uuid, "rewind")
            time.sleep(0.5)
        if epoch is None:
            logger.error("could not read ProPresenter's timeline clock — not playing")
            return None

        # Start the music at the instant the timeline reaches the lead-in.
        target = epoch + self.lead_in - STREAM_START_S
        while time.time() < target:
            time.sleep(min(0.002, max(0.0, target - time.time())))
        # If the lead-in has already gone — a slow decode, a stalled API call —
        # don't start the song at zero against a timeline that has moved on.
        # Start it from where the timeline already is, so they stay in step.
        start_at = max(0.0, (time.time() + STREAM_START_S) - (epoch + self.lead_in))
        if start_at > 0.05:
            logger.warning(f"lead-in overrun — starting the music at {start_at:.2f}s")
        player.start(start_at)

        time.sleep(0.6)                # let both clocks settle, then measure
        t_pp, _ = self.bridge.timeline_now()
        if t_pp is not None:
            report.sync_offset = player.position - (t_pp - self.lead_in)
            logger.info(
                f"sync: music is {report.sync_offset * 1000:+.0f} ms "
                f"against ProPresenter's timeline"
            )
        return report

    # ----------------------------------------------------------------- watch

    def run(self, player: LocalPlayer, track: Track) -> Optional[Report]:
        """Play the track with ProPresenter advancing itself, and watch."""
        report = self.start(player, track)
        if report is None:
            player.stop()
            return None

        seen: dict[int, float] = {}
        last_drift = 0.0
        try:
            while player.playing:
                now = time.time()
                # Read-back is what dates every slide, so it runs fast: the
                # question this whole project answers is whether a slide was up
                # *before its first word*, and half-second resolution cannot
                # tell the difference between winning and losing that race.
                pos = player.position
                deck_uuid, live = self.bridge.live_slide()
                # A slide index from some other presentation says nothing about
                # this song — ProPresenter goes on reporting the last deck it
                # showed, even one whose file is long gone.
                if not deck_uuid or not self.uuid or deck_uuid.lower() != self.uuid.lower():
                    live = None
                if live is not None and live not in seen:
                    seen[live] = pos

                if now - last_drift >= WATCH_EVERY_S:
                    last_drift = now
                    t_pp, _ = self.bridge.timeline_now()
                    if t_pp is not None:
                        report.drift.append(pos - (t_pp - self.lead_in) - report.sync_offset)
                    # Which slide the baked timeline should have put up by now.
                    expected = max(
                        (i for i, t in enumerate(self.cue_times) if t <= pos), default=0
                    )
                    if self.respect_operator and live is not None:
                        stand_off, learn = self._override_decision(live, expected, pos)
                        if learn:
                            self._learn_from(live, pos)
                        if stand_off:
                            logger.info(
                                f"operator moved to slide {live} (timeline was at "
                                f"{expected}) — pausing the timeline"
                            )
                            self.bridge.timeline(self.uuid, "pause")
                            report.overridden = True
                            break
                time.sleep(PROBE_EVERY_S)
            report.completed = not report.overridden
        except KeyboardInterrupt:
            self.bridge.timeline(self.uuid, "pause")
            raise
        finally:
            player.stop()
            if not report.overridden:
                self.bridge.timeline(self.uuid, "pause")

        report.fired = seen
        self._bank(report)
        return report

    # ----------------------------------------------------------------- learn

    # How much earlier than its own cue a slide must appear before we believe a
    # human put it there. ProPresenter's scheduler fires within ~0.1 s and the
    # two clocks drift by about as much, so anything under this is us.
    OPERATOR_MARGIN_S = 0.75

    def _override_decision(self, live: int, expected: int, pos: float) -> tuple[bool, bool]:
        """(stand off, learn from it) for the slide ProPresenter is showing.

        The subtlety that matters: `expected` is our arithmetic on the audio
        clock and ProPresenter fires on its own, so around every cue boundary
        the two disagree by exactly one slide for a moment. Treating that as a
        human taking over pauses the timeline and stops the song dead — which
        is precisely what happened when this test was `live != expected`.

        So a single slide of skew is ignored. What is not ignored is a step
        forward that arrives well before its cue was due (a person, and a
        timing correction worth learning), or a jump of more than one slide (a
        person navigating, worth standing off for but not worth learning from).
        """
        if live == expected:
            return False, False
        if self._is_operator_step(live, expected, pos):
            return True, True
        return abs(live - expected) > 1, False

    def _is_operator_step(self, live: int, expected: int, pos: float) -> bool:
        """Did a person advance this slide, or did the timeline just fire it?

        In baked mode the timeline is what normally changes slides, so an
        override is only legible as "the slide moved on before its cue was
        anywhere near due". A backward move or a multi-slide jump is somebody
        finding their place, not a timing correction, and inferring a lead from
        it would poison the model with a number nobody intended.
        """
        if live != expected + 1 or live >= len(self.cue_times):
            return False
        return self.cue_times[live] - pos > self.OPERATOR_MARGIN_S

    def _learn_from(self, live: int, pos: float) -> None:
        """Record an operator's correction against that section hand-off."""
        if not (self.learn and self._song_id and 0 < live < len(self._trs)):
            return
        tr = self._trs[live]
        if tr is None:
            return
        logger.info(
            f"operator advanced to slide {live} at {pos:.1f}s "
            f"(we planned {self.cue_times[live]:.1f}s) — learning"
        )
        self.model.observe_override(self._song_id, tr, pos, title=self._title)
        self.model.save()

    def _bank(self, report: Report) -> None:
        """Bank what a clean play taught us about this song's hand-offs."""
        if not (self.learn and self._song_id and report.completed):
            return
        for i in sorted(report.fired):
            if i == 0 or i >= len(self._trs) or i >= len(self.cue_times):
                continue
            tr = self._trs[i]
            if tr is None:
                continue
            # Nothing mechanical was subtracted when baking, so the lead we
            # planned is the lead we got — no shift to add back.
            self.model.observe_clean_play(
                self._song_id, tr,
                tr.incoming_start_s - self.cue_times[i],
                title=self._title,
            )
        self.model.save()
