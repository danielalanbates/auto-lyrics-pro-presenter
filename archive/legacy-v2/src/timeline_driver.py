"""Fire ProPresenter slides off Spotify's playhead.

For recorded playback this replaces listening entirely. Spotify says which
track is playing and where the playhead is; LRCLIB says when every lyric line
is sung. The slide change is then arithmetic, not inference — no transcription,
no acoustic degradation, no confidence threshold, and no failure mode where a
noisy intro leaves the screen blank for a whole song.

It also answers the timing requirements exactly rather than approximately:

  * **fire on the second-to-last word** — that word lies inside the slide's
    final line, so we locate it with the song's own sung word rate rather than
    interpolating across the slide's whole span (which trails into the
    instrumental after the singing stops).
  * **transition delay** — measured, not guessed: ProPresenter reports the live
    slide index back, so trigger→confirm time is observable, every cue is pulled
    forward by the running average, and the average persists across runs.
  * **time before the next slide is needed** — a lead learned per section
    transition (see `section_timing`), so a bridge that isn't wanted until two
    seconds after the chorus ends stops appearing through the whole break.

The microphone engine still owns the live-band case, where no playhead exists.
"""

import time
from dataclasses import dataclass
from typing import Callable, Optional

from loguru import logger

from .lyrics_source import LyricSlide
from .section_timing import (
    MIN_LEAD,
    TimingModel,
    estimate_word_rate,
    song_key,
    transitions_for,
)

DEFAULT_LEAD = 0.35        # land the slide just BEFORE the word, not on it
DEFAULT_MIN_DISPLAY = 1.2  # never flash a slide shorter than this
# A slide is never needed much before its first word. Without this cap, a slide
# whose predecessor trails into a long instrumental fires absurdly early — the
# second-to-last word of a line held over a 40-second bridge is still 40 seconds
# from the next lyric, and the congregation would read the wrong slide for most
# of the break. With a TimingModel this fixed cap is replaced by a per-section
# lead that starts from the incoming slide's own length and then learns.
DEFAULT_MAX_LEAD = 2.5
# How far into the outgoing slide's final line a hand-off may land at the very
# earliest (or half the window to the next slide's first word, if less). A
# slide is judged at the instant of each line's first word, so the next slide
# may not be visible AT that instant, and an estimate a few tenths of a second
# ahead of the song must not push it over that edge either.
EARLIEST_GRACE_S = 0.6


@dataclass
class Cue:
    slide_index: int
    fire_at: float       # seconds into the track
    section: str
    display: str
    # The moment before which this slide must NOT go up, however early a
    # follower would like to be: the first word of the outgoing slide's final
    # line, plus a hair. Firing before it wipes that line while the room is
    # still singing it — which is the failure the second-to-last-word rule
    # exists to prevent, and which an uncertainty margin reintroduced from
    # the other side (measured: 10 of 46 lines of "Iris" lost that way, the
    # next slide landing 0.2 s before the outgoing line began). The baked
    # timeline fires at `fire_at` exactly and never needs this; a follower
    # working from an estimate does.
    earliest: float = 0.0


def _word_count(line: str) -> int:
    return max(1, len(line.split()))


def build_cues(
    slides: list[LyricSlide],
    pp_latency: float = 0.0,
    lead: float = DEFAULT_LEAD,
    words_from_end: int = 2,
    min_display: float = DEFAULT_MIN_DISPLAY,
    max_lead: float = DEFAULT_MAX_LEAD,
    model: Optional[TimingModel] = None,
    song_id: str = "",
    title: str = "",
) -> list[Cue]:
    """When each slide should be triggered, in track time.

    Slide i is fired while slide i-1's final line is still being sung — at its
    second-to-last word — then pulled earlier by ProPresenter's own transition
    latency so the change LANDS on time rather than starting then.

    Without a `model` this uses a fixed cap on how early a slide may appear.
    With one, that cap becomes a per-section-transition lead that adapts.
    """
    # Work entirely in track time first, then shift once at the end. Comparing
    # an unshifted candidate against an already-shifted neighbour silently ate
    # `shift` out of every spacing decision and produced sub-second flashes.
    raw: list[float] = []

    rate = estimate_word_rate(slides) if model else 0.0
    trs = transitions_for(slides, rate) if model else []
    if model and song_id:
        model.observe_word_rate(song_id, rate, title)

    for i, slide in enumerate(slides):
        if i == 0:
            # The first slide has nothing to displace and nothing to be early
            # for, so put it up as the track starts rather than a beat before
            # the first word. Firing it at its own timestamp made it the one
            # slide that was reliably LATE: there is no preceding cue to absorb
            # the poll interval, so the whole round trip lands after the singer.
            # The intro is exactly when a congregation wants to see line one.
            fire = 0.0 if model else slide.start_s
        else:
            prev = slides[i - 1]
            last_line = prev.text.split("\n")[-1]
            words = _word_count(last_line)
            if model:
                # The final line runs from its own timestamp to this slide's
                # first word — but across an instrumental that span is mostly
                # silence, and walking it linearly puts the second-to-last word
                # somewhere in the break. Clamp the span to how long these words
                # actually take to sing at this song's rate. For an ordinary
                # hand-off the span is already the shorter of the two, so this
                # reduces exactly to the plain interpolation.
                span = max(0.0, slide.start_s - prev.last_line_start)
                sung = min(span, words / rate) if rate else span
                frac = max(0.0, (words - words_from_end) / words)
                base = min(prev.last_line_start + frac * sung, slide.start_s)
                want = model.lead_for(song_id, trs[i])
                # However much reading time the incoming slide would like, it
                # cannot have more than the gap plus the couple of words the
                # second-to-last-word rule allows us to encroach by. Otherwise a
                # wordy slide arriving after a short gap wipes the outgoing line
                # while it is still being sung — which is the failure the whole
                # second-to-last-word rule exists to avoid.
                want = min(want, trs[i].gap_s + words_from_end / rate)
                # The later of "the second-to-last word has been sung" and "this
                # slide now needs to be readable". In a tight hand-off the word
                # rule wins; across an instrumental the lead does.
                fire = max(base, slide.start_s - want)
                fire = min(fire, slide.start_s - MIN_LEAD)
            else:
                # The final line runs from its own timestamp until this slide's
                # first word; walk (words-N)/words of the way along it.
                span = max(0.0, slide.start_s - prev.last_line_start)
                frac = max(0.0, (words - words_from_end) / words)
                fire = prev.last_line_start + frac * span
                fire = min(fire, slide.start_s)          # never later than the word itself
                fire = max(fire, slide.start_s - max_lead)   # nor needlessly early
            # Never a flash — unless the lyrics themselves are that tight, in
            # which case holding the slide longer would show it late instead.
            room = slide.start_s - raw[-1]
            if room >= min_display:
                fire = max(fire, raw[-1] + min_display)
                if model:
                    # The push must not eat the lead: a slide 0.06 s before its
                    # word is on time by arithmetic and late by the time
                    # ProPresenter has drawn it. A flash shorter than
                    # `min_display` is the lesser harm.
                    fire = min(fire, slide.start_s - MIN_LEAD)
        raw.append(fire)

    # With a model the lead already places the slide before the word, so only
    # ProPresenter's own latency is taken off; without one, the fixed nudge is.
    shift = pp_latency + (0.0 if model else lead)
    out = []
    for i, (t, s) in enumerate(zip(raw, slides)):
        earliest = 0.0
        if i > 0:
            # Not before the outgoing final line has begun — in track time, so
            # `shift` (which pulls the trigger earlier to land on time) is
            # taken off it as well: the change may LAND once the line is under
            # way, not be sent as it starts. The grace is bounded by half the
            # window between that line's first word and this slide's, so a
            # one-word final line 1.4 s before the next slide is aimed at the
            # middle of its window rather than at an edge an estimate that is
            # a few tenths out would fall off.
            t_out = slides[i - 1].last_line_start
            window = max(0.0, s.start_s - t_out)
            earliest = max(0.0, t_out + min(EARLIEST_GRACE_S, 0.5 * window) - shift)
        out.append(Cue(i, max(0.0, t - shift), s.section, s.text.replace("\n", " / "),
                       earliest=earliest))
    return out


class LatencyMeter:
    """Running estimate of ProPresenter's trigger→live delay."""

    def __init__(self, alpha: float = 0.3, seed: float = 0.15):
        self.value = seed
        self.alpha = alpha
        self.samples = 0

    def observe(self, seconds: float) -> None:
        # Ignore absurd samples: a stalled HTTP round-trip is not the
        # presentation's transition time and would poison the average.
        if not (0.0 <= seconds <= 2.0):
            return
        self.value = (1 - self.alpha) * self.value + self.alpha * seconds
        self.samples += 1


class TimelineDriver:
    """Follow Spotify and drive ProPresenter along a song's lyric timeline."""

    # How often to ask ProPresenter what it is actually showing, in seconds.
    # Often enough to notice an operator taking over within a beat, rarely
    # enough not to add meaningful HTTP load to the poll loop.
    PROBE_EVERY = 1.0
    # How long to leave the screen alone after the operator touches it.
    RESPECT_S = 6.0
    # How long after our own trigger to disbelieve a mismatched read-back.
    SETTLE_S = 2.5

    def __init__(self, bridge, load_song: Callable[[object], Optional[list[LyricSlide]]],
                 poll_s: float = 0.2, model: Optional[TimingModel] = None,
                 learn: bool = True, probe_overrides: bool = True):
        self.bridge = bridge
        self.load_song = load_song
        self.poll_s = poll_s
        self.model = model if model is not None else TimingModel()
        self.learn = learn
        # Watching for an operator taking over only makes sense against a real
        # playhead. A harness that steps the position itself is the only thing
        # moving slides, and probing on wall-clock time there just adds noise.
        self.probe_overrides = probe_overrides
        # Seed the in-memory meter from what previous runs measured, so the
        # first song of a service is timed as well as the last one was.
        self.latency = LatencyMeter(
            seed=self.model.latency.mean if self.model.latency.n else 0.15
        )
        # The other half of "late": by the time a poll tells us a cue is due,
        # the playhead has already passed it. Seeded from previous runs so the
        # first song of a service is timed as well as the last one was.
        self.overshoot = LatencyMeter(
            seed=self.model.overshoot.mean if self.model.overshoot.n else 0.0
        )
        # Where the playhead was at the last poll, and when that was — enough to
        # estimate the live position without another AppleScript round trip.
        self._last_position = 0.0
        self._last_position_t = 0.0
        self._last_trigger_t = 0.0
        self._built_shift = 0.0
        self._track_key: Optional[str] = None
        self._pending_key: Optional[str] = None
        self._pending_hits = 0
        self._song_id: str = ""
        self._title: str = ""
        self._cues: list[Cue] = []
        self._trs: list = []
        self._fired: set[int] = set()
        self._overridden: set[int] = set()
        self._current = -1
        self._last_probe = 0.0
        self._last_fire_t = 0.0
        self._respect_until = 0.0

    # ------------------------------------------------------------------ song

    def _on_new_track(self, np_) -> None:
        self._finish_track()
        self._track_key = np_.key
        self._song_id = song_key(np_.artist, np_.name)
        self._title = f"{np_.artist} — {np_.name}"
        self._cues, self._fired, self._overridden, self._current = [], set(), set(), -1
        self._respect_until = 0.0
        slides = self.load_song(np_)
        if not slides:
            logger.warning(f"no timed lyrics for '{self._title}' — idle")
            self._trs = []
            return
        # Both delays between deciding and the slide being visible: the poll
        # loop noticing late, and ProPresenter's own transition.
        self._built_shift = self.latency.value + self.overshoot.value
        self._cues = build_cues(
            slides,
            pp_latency=self._built_shift,
            model=self.model,
            song_id=self._song_id,
            title=self._title,
        )
        self._trs = transitions_for(slides, self.model.word_rate(self._song_id))
        learned = self.model.describe(self._song_id)
        logger.info(
            f"following '{self._title}': {len(self._cues)} cues, "
            f"first at {self._cues[0].fire_at:.1f}s, "
            f"PP latency {self.latency.value * 1000:.0f}ms"
            + (f", {len(learned)} learned transitions" if learned else "")
        )

    def _finish_track(self) -> None:
        """Bank what the finished song taught us."""
        if not (self.learn and self._song_id and self._cues):
            return
        for i in sorted(self._fired):
            if i == 0 or i in self._overridden or i >= len(self._trs):
                continue
            tr = self._trs[i]
            if tr is None:
                continue
            # The lead we actually used, which nobody corrected — measured back
            # in the model's own frame by adding the mechanical shift on again.
            # Feeding the shifted cue time in instead makes this a ratchet: the
            # model learns lead+shift, plans lead+shift next time, observes
            # lead+2*shift, and every gapped transition creeps toward MAX_LEAD
            # over a few services.
            self.model.observe_clean_play(
                self._song_id, tr,
                tr.incoming_start_s - self._cues[i].fire_at - self._built_shift,
                title=self._title,
            )
        self.model.save()
        # Both a track change and shutting the driver down bank the song, and a
        # final song hits each once. Clearing the id makes the second call a
        # no-op rather than counting the same play twice.
        self._song_id = ""

    # ----------------------------------------------------------------- slide

    def _target_for(self, position: float) -> int:
        """Last cue due at this position — so a seek lands correctly."""
        target = -1
        for cue in self._cues:
            if cue.fire_at <= position:
                target = cue.slide_index
            else:
                break
        return target

    def _fire(self, index: int) -> None:
        cue = self._cues[index]
        t0 = time.time()
        self.bridge.go_to_slide(index)
        # When the change was actually commanded, as distinct from when
        # ProPresenter got round to admitting it. Read-back is a status API and
        # occasionally takes seconds; the screen does not wait for it, and
        # conflating the two makes ProPresenter's slow answer look like a late
        # slide.
        self._last_trigger_t = time.time()
        confirmed = self.bridge.verify_slide(index)
        elapsed = time.time() - t0
        self.latency.observe(elapsed)
        if self.learn:
            self.model.observe_latency(elapsed)
        self._current = index
        self._fired.add(index)
        self._last_fire_t = time.time()
        logger.info(
            f"slide {index:>3} @ {cue.fire_at:6.1f}s  [{cue.section}]  "
            f"{'ok' if confirmed else 'NOT CONFIRMED'}  \"{cue.display[:44]}\""
        )
        if not confirmed:
            logger.error(f"ProPresenter reports {self.bridge.live_slide_index()}")

    # ------------------------------------------------------------- overrides

    def _check_override(self, position: float) -> None:
        """Notice the operator moving a slide themselves, and learn from it.

        Only a single step forward onto a cue we had not fired yet is read as a
        timing correction. A backward move or a multi-slide jump is navigation —
        somebody finding their place — and inferring a lead from it would poison
        the model with a number nobody intended.

        Either way we stop driving for a few seconds. Whatever they meant, the
        one thing that must not happen is the software immediately dragging the
        screen back and the two of them fighting over it in front of the room.
        """
        if not self.probe_overrides:
            return
        now = time.time()
        if now - self._last_probe < self.PROBE_EVERY:
            return
        self._last_probe = now
        # Before the first fire the live index still belongs to whatever was on
        # screen beforehand, and means nothing about this song.
        if self._current < 0:
            return
        # Give ProPresenter a moment to catch up after we drive it. Its
        # read-back is a status API that usually answers in ~230ms but has been
        # measured taking over two seconds; reading that lag as a human taking
        # over would stand us off for six seconds and swallow the next cues —
        # a slow API turning into slides that never appear.
        if now - self._last_fire_t < self.SETTLE_S:
            return
        live = self.bridge.live_slide_index()
        if live is None or live == self._current:
            return

        step_forward = live == self._current + 1 and live not in self._fired
        self._current = live
        self._overridden.add(live)
        # Everything already due has effectively happened; without this the
        # driver fires the whole backlog the moment it resumes.
        self._fired |= {c.slide_index for c in self._cues if c.fire_at <= position}
        self._fired.add(live)
        self._respect_until = position + self.RESPECT_S

        if not (self.learn and step_forward and 0 < live < len(self._trs)):
            logger.info(f"operator moved to slide {live} — standing off")
            return
        tr = self._trs[live]
        if tr is None:
            return
        planned = self._cues[live].fire_at if live < len(self._cues) else position
        logger.info(
            f"operator advanced to slide {live} at {position:.1f}s "
            f"(we planned {planned:.1f}s) — learning"
        )
        self.model.observe_override(self._song_id, tr, position, title=self._title)

    # ------------------------------------------------------------------ loop

    def tick(self, np_) -> None:
        if np_ is None:
            return
        if np_.key != self._track_key:
            # An AppleScript read landing mid-transition reports a track we are
            # not actually on. Acting on one costs a full reload — LRCLIB, deck
            # export, and waiting on ProPresenter to index it — in the middle of
            # a song. Wait for two polls to agree; at 0.2s that costs nothing.
            # The very first track has nothing to lose and loads immediately.
            if self._track_key is not None:
                if np_.key != self._pending_key:
                    self._pending_key, self._pending_hits = np_.key, 1
                    return
                self._pending_hits += 1
                if self._pending_hits < 2:
                    return
            self._pending_key, self._pending_hits = None, 0
            self._on_new_track(np_)
            return
        self._pending_key, self._pending_hits = None, 0
        if not self._cues or not np_.playing:
            return

        self._last_position, self._last_position_t = np_.position, time.time()
        self._check_override(np_.position)
        if np_.position < self._respect_until:
            return  # the operator has the screen; don't fight them for it

        target = self._target_for(np_.position)
        if target < 0 or target == self._current:
            return
        if target < self._current:
            # Seeked backwards (or the song restarted): re-arm everything after
            # the new position so replays fire again.
            self._fired = {i for i in self._fired if self._cues[i].fire_at <= np_.position}
            logger.info(f"seek back to {np_.position:.1f}s — re-arming from slide {target}")
        # Jump straight to the target rather than walking every intermediate
        # slide: after a seek the operator wants the right slide, not a flicker.
        if target not in self._fired or target != self._current:
            # How far past the cue the playhead already was when we noticed.
            # Only a cue reached in the ordinary way measures the poll loop; a
            # seek lands arbitrarily far past its cue and would poison this.
            if self.learn and target == self._current + 1:
                self.model.observe_overshoot(np_.position - self._cues[target].fire_at)
                self.overshoot.observe(np_.position - self._cues[target].fire_at)
            self._fire(target)

    def run(self, now_playing: Callable[[], object], stop_after: Optional[float] = None) -> None:
        t0 = time.time()
        try:
            while stop_after is None or time.time() - t0 < stop_after:
                try:
                    self.tick(now_playing())
                except Exception as e:  # a driver must not die on one bad poll
                    logger.warning(f"tick failed: {e}")
                time.sleep(self.poll_s)
        finally:
            self._finish_track()
