"""Where in the song are we, judged from what the room is singing.

The listening path used to ask the wrong question. Every three seconds it asked
"should I advance?", which cannot be answered in time: the window has to close
and be transcribed before the answer exists, so the earliest possible reaction
to a word is `hop + transcribe` after it was sung — about 4.6 s on this machine.
Measured against real decks, 16.6 % of slide hand-offs are closer together than
that, and on a dense song like "Indescribable" the reactive matcher put 1 slide
of 22 up on time. No amount of scoring or threshold work fixes that, because at
the moment the decision is needed the information does not exist yet.

This module asks the question that *can* be answered late and still be useful:

    where in the song are we?

Position is a thing you can know retroactively. Once known, every remaining
timestamp is already known too, so slides can be fired *ahead* of their words by
the same arithmetic the file-playhead path uses — which measures under 100 ms.
Latency stops being a deadline and becomes a lag on an estimate.

How the estimate is made
------------------------
faster-whisper is asked for word-level timestamps, so every heard word carries
an exact wall clock time. The song's own lyrics carry LRCLIB timestamps. Align
the two and each matched word yields one estimate of the offset between song
time and wall time:

    offset = song_time(word) - wall_time(word)

A window gives ten to thirty such estimates. Their median is robust to the
mondegreens Whisper produces over a band ("awestruck" -> "our stroke"), because
a misheard word simply fails to match and contributes nothing.

Repeated sections are the hard case: a chorus phrase matches four places in the
song with equal force. The fix is a prior — search near where we already think
we are, and only widen to the whole song when we have no anchor or the local
search fails. That is the same rule `tests/stamp_audit.locate` arrived at, for
the same reason.

A live band is not a recording: it plays slower or faster than the release, and
that difference accumulates. So position is modelled as a line, not a constant

    song_time = rate * wall_time + offset

with `rate` fitted over recent observations and clamped hard — a band drifts a
few percent, and anything past that is a bad fit, not a fast band.
"""

from __future__ import annotations

import os
import re
import statistics
from bisect import bisect_left
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

from loguru import logger

from .lyrics_source import LyricSlide

# --------------------------------------------------------------------------- #
# policy
# --------------------------------------------------------------------------- #

# How far back and forward of the predicted position to look for the words we
# just heard. This should describe what the buffer can actually contain, and it
# used to be far looser than that: 22 s back for a 12 s window, which let a
# repeated hook match a copy of itself 17.6 s earlier. In "Figure It Out" that
# threw the estimate into the past, the anchor reset, and the scheduler went
# blind through three slides that were never shown at all.
#
# The window holds `buffer_size` seconds ending at the prediction point, so
# honest bounds are that span plus a little slack for the estimate's own error.
# Forward slack is smaller: words that have not been sung yet cannot be in it.
LOCAL_BACK_S = 16.0
LOCAL_FWD_S = 5.0

# A single window's estimate is accepted as an observation only if this many of
# its words aligned. Below it the "match" is function words landing by chance.
MIN_MATCHED_WORDS = 4

# Position is read from matched words no older than this. It sets how fast an
# unplanned change can be followed: with a 12 s buffer and a whole-window
# median, the estimate describes the middle of the buffer and takes a full
# buffer to notice a band doing something new. Reading only the freshest words
# cuts that to about this span plus the hop.
RECENT_SPAN_S = 5.0
# ...unless that leaves too few words to be worth trusting, in which case the
# whole window is used and the answer is simply older.
MIN_RECENT_WORDS = 3

# Matched words are worth what they tell you about *position*, which is not the
# same as how many there are. "You are amazing, God" is sung six times in
# Indescribable, so hearing it locates you in one of six places and therefore
# nowhere. Each matched run is weighted by 1/(times that run occurs in the song).
#
# This weight gates *moving* the anchor, not *refining* it, and the difference
# matters in both directions. Two windows once heard only that tag, both matched
# the earlier chorus, agreed with each other, satisfied the re-anchor rule, and
# threw the estimate 15 s into the past — so a jump has to be argued for with
# distinctive words. But requiring distinctiveness of *every* observation was
# worse: songs that repeat a whole verse ("Your Love Oh Lord" sings its verse
# twice) had good, correct readings thrown away, the estimator starved, and it
# coasted off the song — 11 of 17 slides ever reached. Once a prior exists it
# has already chosen which copy we are near, and a small correction consistent
# with it needs no pedigree.
MIN_MATCHED_WEIGHT = 2.5
# Moving the anchor a long way is a much stronger claim than nudging it, and
# needs correspondingly distinctive words behind it.
REANCHOR_MIN_WEIGHT = 5.0
# What a FORWARD jump has to be worth, summed over the readings behind it.
#
# Zero, and the zero is measured rather than assumed. A forward correction
# cannot ask much of vocabulary — a church song repeats its chorus, so the words
# available to argue with are common ones — and that was the original reason for
# charging nothing. The reason it is still nothing is that raising it buys
# nothing: swept against a spliced skipped chorus and a spliced repeated chorus
# at 0, 2, 3, 4, 5, 6, 8 and 12, every value up to 6 is identical, and 8 and
# above only make the skip worse (21.3 s -> 27.3 s -> 43.6 s to recover) while
# the repeat stays unrecovered at every single setting.
#
# It is kept as a named constant, at the value the sweep chose, so that the next
# person to wonder whether forward jumps are too cheap can see that the question
# was asked with numbers. What goes wrong on a repeated chorus is not the price
# of a forward jump; see the note on ambiguity in the README.
REANCHOR_FWD_MIN_WEIGHT = 0.0
# Backwards is a stronger claim — but only sometimes, and getting this wrong in
# the safe-looking direction would break the actual use case.
#
# "A recording cannot rewind" is true and beside the point: this exists for a
# live band, and a band going round the chorus one more time IS a backward move
# in the song's own time. It is also the single most common thing they do. So a
# blanket demand for near-unique words to move backwards would refuse exactly
# the case that matters, because a repeated chorus is the *least* unique text
# there is.
#
# The words cannot tell a real repeat from a mis-match — they are identical.
# The structure can. A band looping back lands on the START of a section, having
# just finished a section of the same name. A hook mis-matching an earlier copy
# of itself lands mid-section at an arbitrary offset. So repeats are judged on
# ordinary evidence and everything else backwards has to argue much harder.
REANCHOR_BACK_MIN_WEIGHT = 10.0
# How near a section boundary a jump has to land to read as a repeat.
REPEAT_START_TOL_S = 4.0
REPEAT_END_TOL_S = 8.0
# ...and how closely a backward jump has to match a section's length.
#
# Landing near a section START only reads as a repeat if we notice immediately,
# and we never do: a backward correction needs two readings a hop apart plus the
# transcription that produced them, so by the time the jump is measured the band
# is already 8-10 s into the section they went back to. A 4 s tolerance on the
# landing point is therefore *guaranteed* to be missed by any repeat of a
# section longer than a few seconds — which is every repeat that matters. On a
# 19.3 s chorus it misfired exactly that way, the correction was demanded to
# clear the 10.0 bar meant for arbitrary backward jumps, and the deck never
# recovered at all.
#
# The size of the jump does not have this problem. A band going back to the top
# of the section they just sang is behind by the length of that section, and
# they stay behind by exactly that much however late we notice.
REPEAT_LEN_TOL_S = 4.0
# ...and only if those words agree with each other. A window straddling a wide
# search that matched two different sections produces a bimodal offset set whose
# median is meaningless; spread catches that.
MAX_OFFSET_SPREAD_S = 3.5

# Observations older than this stop informing the fit: a live band's tempo now
# tells you more about the next chorus than its tempo four minutes ago.
FIT_WINDOW_S = 75.0
MIN_FIT_OBS = 4
# A band drifts. A band does not play at 1.3x.
RATE_MIN, RATE_MAX = 0.90, 1.10

# Consecutive agreeing observations before we will drive slides from the
# estimate. One good window can be a coincidence in a song with four choruses.
ANCHOR_OBS = 2
# Two observations agree if their implied positions are within this.
AGREE_S = 2.0

# With no fresh observation for this long the estimate is coasting on a clock
# and nothing else, and we stop driving slides from it.
#
# This number was 45 s and that was wrong, in a way only a long run showed. An
# instrumental break is exactly when no words are matching *and* exactly when
# the next slide still has to appear: "What Are You Doing New Year's Eve?" runs
# 15-22 s between slides, "Silent Night" 17.9 s, and in songs like those the
# gate closed mid-song and simply stopped advancing — three slides never shown
# at all, and elsewhere a slide 11 s late when a word finally matched and firing
# resumed. Four of the first 44 songs in a soak failed this way and no other.
#
# Coasting is much safer than that gate implied, because the rate is clamped to
# within 10 % and `uncertainty()` already widens the firing margin the longer we
# go unheard. So the gate is now a backstop against a song that never matched at
# all, not a limit on how long an instrumental may be.
STALE_S = 150.0

# A clock seeded from the downbeat has heard no words yet *by definition*, and
# an intro is allowed to be long: "Say My Name" does not reach a matchable
# lyric until 45.7 s. Ageing that clock on the ordinary schedule expired it at
# exactly 45.0 s, the screen froze between the opening slides, and the next
# slide arrived four seconds after its first word. The seed is exact at the top
# of a song, so it is given room — but not unlimited room, because a seed that
# has still matched nothing after two minutes is a seed that was wrong.
PROVISIONAL_STALE_S = 120.0

# However unsure the estimate says it is, a slide is never put up more than this
# far ahead of its cue. Past about a second the congregation is reading the next
# line while still singing the current one, which is its own failure: at a 2 s
# cap the median lead across the corpus reached 5 s.
MAX_UNCERTAINTY_S = float(os.getenv("AUTOLYRICS_MAX_UNCERTAINTY", "1.0"))

# A correction larger than this is treated as a re-anchor (the band jumped, or
# we were wrong) rather than as drift to be smoothed.
JUMP_S = 6.0

# faster-whisper dates a sung word's onset about half a second BEFORE the
# LRCLIB stamp of the same word — the stamps are tapped by a person (late),
# the onsets come off attention (early). Measured on four songs, 2,500 matched
# words, first-of-line words only so no interpolation is in it: +0.54, +0.48,
# +0.50 and +0.87 s. Left uncorrected it puts the whole estimate ahead of the
# LRCLIB clock the cues are planned on, and slides land before the outgoing
# line has begun. Applied to every heard time before alignment.
WORD_ONSET_BIAS_S = float(os.getenv("AUTOLYRICS_WORD_ONSET_BIAS", "0.5"))
# How long a jump candidate waits for corroboration before it is forgotten.
#
# This was 12 s, which is roughly the buffer, and that reasoning was wrong: it
# treated a stale hypothesis as a risk when a stale hypothesis is actually the
# *safer* kind. Corroboration is not "two readings said the same number", it is
# "a hypothesis kept its own clock" — the second reading has to land where the
# first one's position would have travelled to by then. Two spurious readings
# can easily agree three seconds apart; agreeing to within two seconds after
# half a minute of independent drift is a far longer coincidence. So waiting
# longer makes the evidence stronger, not weaker.
#
# It has to be long enough to span a dry spell, because that is exactly when it
# is needed. Measured on a skipped verse, two readings agreed on the correction
# and then no further jump-sized reading arrived for 28 s — the estimate spent
# that half minute reinforcing an anchor it had already been told was wrong.
JUMP_CANDIDATE_TTL_S = 40.0
# How many rival hypotheses are kept. More than a handful means the readings are
# noise, and the oldest is the one least likely to still be true.
MAX_JUMP_CANDIDATES = 4
# How much wall clock a hypothesis has to span before it may be acted on.
#
# Summing weight across readings is only sound if the readings are independent,
# and two of them taken half a second apart are not: the buffer is 12 s wide and
# hops 3 s, so windows that close within a second of each other are very nearly
# the same audio transcribed twice. Without this, "Say My Name" re-anchored 8.4 s
# backwards on a pair of readings weighing 1.9 and 1.6 — each correctly refused
# on its own against a 2.5 bar, and summing to 3.5 across a span of *minus* six
# tenths of a second. It had gone 30 slides for 30 before that and three after.
#
# One hop is the honest unit of new information, and this sits just under it so
# that consecutive windows still count while simultaneous ones cannot.
JUMP_MIN_SPAN_S = 2.0
# Agreeing readings needed to accept a jump. Forwards asks for one more, since
# it is allowed to proceed without distinctive words at all.
JUMP_RUN_FORWARD = 3
JUMP_RUN_BACK = 2


def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


# --------------------------------------------------------------------------- #
# where a song begins
# --------------------------------------------------------------------------- #

def onset_level(seg) -> float:
    """How much *music-like* energy is in this block.

    Deliberately not plain RMS. The loudest thing in the room is usually the
    laptop's own fans — driven, of all things, by the transcription this program
    is running — and fan noise is nearly all low frequency. Measured here: a
    quiet room reads 0.00422 broadband but 0.00110 through this filter, so three
    quarters of the "room" is rumble that no music has to compete with.

    That distinction decides whether the song is found at all. With the fans up
    and the speakers at the operator's 30 %, a broadband detector **never** sees
    the music rise above the room and the opening slides are simply lost; the
    same audio through this filter is found. A first difference is a crude
    +6 dB/octave high pass, which is all this needs and costs nothing.
    """
    import numpy as _np
    if len(seg) < 2:
        return 0.0
    d = _np.diff(_np.asarray(seg, dtype=_np.float64))
    return float(_np.sqrt(_np.mean(d * d)))


class OnsetDetector:
    """Notices the moment music starts, before anybody has sung a word.

    Word-based localization cannot help at the top of a song: the first slide
    hand-off often falls before enough singing exists to place us. Jingle Bells
    puts its second line at 12.0 s, and the first window able to hear anything
    closes at 12.0 s and is transcribed by 13.7 s — so those slides were missed
    every time, not for want of accuracy but for want of information.

    There is one signal available earlier, and LRCLIB's timestamps are measured
    from it: the music starting. This watches the level against the room's own
    floor and reports when it lifts. That seeds a provisional clock, which the
    first real word observation then replaces.

    The floor is learned from the quietest thing heard so far rather than
    assumed, because a hall with a fan and a hall without one differ by more
    than any constant would survive.
    """

    # Music has to be clearly above the room, not merely above it: a cough or a
    # chair should not start the song.
    RISE = 4.0
    # ...and it has to stay up. One transient is not a downbeat.
    HOLD_S = 0.7

    def __init__(self):
        self.floor: Optional[float] = None
        self._above_since: Optional[float] = None
        self.onset: Optional[float] = None

    def feed(self, rms: float, wall: float) -> Optional[float]:
        """Level of the newest audio and the wall clock it ends at."""
        if self.onset is not None:
            return self.onset
        if rms < 1e-6:
            # Digital silence — a buffer not yet filled, a replay's padding —
            # not a room. A microphone never reads exactly nothing.
            return None
        if self.floor is None:
            self.floor = max(rms, 1e-5)
            return None
        if rms > self.floor * self.RISE:
            if self._above_since is None:
                self._above_since = wall
            elif wall - self._above_since >= self.HOLD_S:
                self.onset = self._above_since
                logger.debug("music onset at {:.2f}s (floor {:.5f})", self.onset, self.floor)
            return self.onset
        self._above_since = None
        # Only ever revise the floor downwards: a loud song must not slowly
        # teach the detector that loud is normal and stop noticing the next one.
        self.floor = min(self.floor, max(rms, 1e-5))
        return None


# --------------------------------------------------------------------------- #
# the song as a sequence of timed words
# --------------------------------------------------------------------------- #

@dataclass
class WordTimeline:
    """Every lyric word in order, each with the song time it is sung at.

    Line start times are exact (LRCLIB stamps them); word times inside a line
    are interpolated across the line's own span. That interpolation is wrong by
    a fraction of a second per word, which does not matter here: offsets are
    taken as a median over many words, and the error is symmetric within a line.

    The span a line is interpolated across is clamped to how long its words
    actually take to sing. Lines before an instrumental otherwise stretch across
    the whole break and drag their last words minutes late.
    """

    words: list[str] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    # index into `words` where each slide's text begins
    slide_starts: list[int] = field(default_factory=list)

    @classmethod
    def build(cls, slides: list[LyricSlide]) -> "WordTimeline":
        tl = cls()
        rate = _word_rate(slides)
        for slide in slides:
            tl.slide_starts.append(len(tl.words))
            lines = [l for l in slide.text.split("\n") if l.strip()]
            times = list(slide.line_times) or [slide.start_s]
            for j, line in enumerate(lines):
                start = times[j] if j < len(times) else slide.start_s
                if j + 1 < len(times):
                    end = times[j + 1]
                else:
                    end = slide.end_s if slide.end_s > start else start + 3.0
                toks = [_norm(w) for w in line.split()]
                toks = [t for t in toks if t]
                if not toks:
                    continue
                # Clamp: a line that ends a section is stamped against the start
                # of the *next* section, which may be an instrumental away.
                span = max(0.05, end - start)
                span = min(span, len(toks) / rate) if rate else span
                step = span / len(toks)
                for k, tok in enumerate(toks):
                    tl.words.append(tok)
                    tl.times.append(start + k * step)
        return tl

    def __len__(self) -> int:
        return len(self.words)

    def region(self, lo_s: float, hi_s: float) -> tuple[int, int]:
        """Index range covering song times [lo_s, hi_s]."""
        lo = bisect_left(self.times, lo_s)
        hi = bisect_left(self.times, hi_s)
        return max(0, lo), min(len(self.words), max(hi, lo + 1))


def _word_rate(slides: list[LyricSlide]) -> float:
    """Sung words per second, from the song's own densest stretches."""
    rates: list[float] = []
    for s in slides:
        lines = [l for l in s.text.split("\n") if l.strip()]
        times = list(s.line_times)
        for j in range(len(lines) - 1):
            if j + 1 >= len(times):
                break
            span = times[j + 1] - times[j]
            n = len(lines[j].split())
            if 0.4 < span < 12 and n:
                rates.append(n / span)
    if not rates:
        return 2.6
    # Median of the plausible ones; a stretch that straddles a break reads as an
    # absurdly slow rate and would drag the estimate down.
    return max(1.2, min(6.0, statistics.median(rates)))


# --------------------------------------------------------------------------- #
# the estimator
# --------------------------------------------------------------------------- #

@dataclass
class Observation:
    wall: float      # wall clock at the middle of the matched words
    song: float      # song time those words are stamped at
    matched: int
    spread: float
    weight: float = 0.0   # how distinctive the matched words were


class AcousticPosition:
    """Rolling estimate of song time from heard words.

    Feed it `observe(words)` where words are (text, wall_time) pairs from a
    transcription window. Ask it `predict(wall_time)` for where the song is now,
    and `confident` for whether that answer should be allowed to drive slides.
    """

    def __init__(self, slides: list[LyricSlide], duration: float = 0.0,
                 min_jump_span_s: float = JUMP_MIN_SPAN_S):
        # How far apart readings have to be before they count as independent.
        # It belongs to whatever produced them rather than to this class: two
        # transcription windows a second apart are the same audio heard twice,
        # and so are two chroma windows a second apart if the chroma window is a
        # second long. The rule is the same either way — readings are
        # independent once they stop overlapping — but the number is not.
        self.min_jump_span_s = min_jump_span_s
        self.timeline = WordTimeline.build(slides)
        # Contiguous runs of slides sharing a section name: one entry per time
        # the song visits that section. Sections are named by repetition rather
        # than by position (see `_label_sections`), so "chorus" is whatever came
        # back — which is what makes a live repeat recognisable at all.
        self._sections: list[tuple[float, float, str]] = []
        for s in slides:
            if self._sections and self._sections[-1][2] == s.section:
                a, _, lab = self._sections[-1]
                self._sections[-1] = (a, s.end_s, lab)
            else:
                self._sections.append((s.start_s, s.end_s, s.section))
        self.duration = duration or (slides[-1].end_s if slides else 0.0)
        self._obs: list[Observation] = []
        self._rate = 1.0
        self._offset: Optional[float] = None
        self._anchor_hits = 0
        self._last_obs_wall = 0.0
        self._ngram_cache: dict[tuple[str, ...], int] = {}
        self._provisional = False
        # Rival explanations of where the band actually is, each a run of
        # readings that have agreed with one another over time.
        self._jump_cands: list[list[Observation]] = []
        self.re_anchors = 0

    # ----------------------------------------------------------------- state

    def seed(self, onset_wall: float):
        """Start a provisional clock from the moment the music began.

        This is a guess, not a fix: it assumes the track starts when the sound
        does, which is true of a recording and roughly true of a band counting
        in. It exists so the opening slides can fire at all, and the first real
        word observation overwrites it outright rather than being averaged with
        it — a guess should never get a vote once evidence arrives.
        """
        if self._offset is not None:
            return
        self._offset = -onset_wall
        self._rate = 1.0
        self._provisional = True
        self._anchor_hits = ANCHOR_OBS
        self._last_obs_wall = onset_wall
        logger.debug("provisional clock seeded at wall {:.2f}s", onset_wall)

    @property
    def provisional(self) -> bool:
        return self._provisional

    @property
    def anchored(self) -> bool:
        return self._offset is not None and self._anchor_hits >= ANCHOR_OBS

    def confident(self, wall: float) -> bool:
        if not self.anchored:
            return False
        limit = PROVISIONAL_STALE_S if self._provisional else STALE_S
        return (wall - self._last_obs_wall) < limit

    @property
    def rate(self) -> float:
        return self._rate

    def uncertainty(self, wall: float) -> float:
        """Roughly how wrong the position estimate could be right now, in seconds.

        Not decoration: it is what the firing margin is spent from. A slide must
        be up *before* its word, so the cost of being early is nothing and the
        cost of being late is the whole product — which means the right amount
        to fire early by is however unsure we currently are, not a constant.

        Three things make the estimate unsure, and they are the three that were
        observed putting slides late:

          * **Youth.** The first seconds of a song are fitted from one or two
            observations, or from a seeded downbeat with no words behind it yet.
          * **Disagreement.** How far recent observations sat from the line
            fitted through them — a song being heard cleanly has residuals of a
            few hundred milliseconds, a song being guessed at has seconds.
          * **Coasting.** Through an instrumental there is nothing to correct
            against, and a rate that is off by a percent quietly accumulates.
        """
        if self._offset is None:
            return 0.0
        coasting = max(0.0, wall - self._last_obs_wall) * (1.0 - RATE_MIN) / 2
        if self._provisional:
            # An exact-by-construction clock, but built on the assumption that
            # the song starts when the sound does. Worth a slide's grace.
            return min(MAX_UNCERTAINTY_S, 0.6 + coasting)
        if len(self._obs) < MIN_FIT_OBS:
            return min(MAX_UNCERTAINTY_S, 0.9 + coasting)
        resid = [abs(o.song - (self._rate * o.wall + self._offset)) for o in self._obs]
        resid.sort()
        typical = resid[len(resid) // 2]
        return min(MAX_UNCERTAINTY_S, typical + coasting)

    def predict(self, wall: float) -> Optional[float]:
        """Song time at this wall clock, or None if we have never anchored."""
        if self._offset is None:
            return None
        return self._rate * wall + self._offset

    # ------------------------------------------------------------- observing

    def observe(self, heard: list[tuple[str, float]]) -> Optional[Observation]:
        """Align heard (word, wall_time) pairs to the lyrics and update.

        Returns the accepted observation, or None when the window told us
        nothing — which is the normal outcome over an instrumental.
        """
        toks = [(_norm(w), t + WORD_ONSET_BIAS_S) for w, t in heard]
        toks = [(w, t) for w, t in toks if w]
        if len(toks) < MIN_MATCHED_WORDS:
            return None

        prior = self.predict(toks[-1][1]) if self._offset is not None else None
        obs = self._align(toks, prior)
        if obs is None:
            # Local search failed: the band went somewhere we were not looking.
            # Search the whole song, but choose between the places it could be
            # by *structure*, not by which copy comes first in the file.
            obs = self._align_anywhere(toks, prior)
        if obs is None:
            return None

        self._accept(obs)
        return obs

    def relocate(self, song: float, wall: float) -> None:
        """Put the song at `song` as of `wall`, on evidence from outside this policy.

        The words on the screen have been matched to the words in the air
        (`listen_driver.WordsOnScreen`); that is not a reading to be argued
        with by the jump rules — it is where the song is. The rate is kept,
        the fit and every rival hypothesis are dropped, and the re-anchor
        count moves so the scheduler follows the deck back or forward.
        """
        self._offset = song - self._rate * wall
        self._provisional = False
        self._obs = [Observation(wall=wall, song=song, matched=MIN_MATCHED_WORDS,
                                 spread=0.0, weight=REANCHOR_MIN_WEIGHT)]
        self._jump_cands = []
        self._anchor_hits = ANCHOR_OBS
        self._last_obs_wall = max(self._last_obs_wall, wall)
        self.re_anchors += 1
        logger.info("relocated by the words on the screen: song {:.1f}s", song)

    def observe_reading(self, song: float, wall: float, weight: float,
                        spread: float = 0.0, matched: int = MIN_MATCHED_WORDS
                        ) -> Optional[Observation]:
        """Take a position reading from somewhere other than the words.

        The whole apparatus below — anchoring, fitting a rate, holding rival
        explanations of a jump until one of them has been argued for — is about
        what to *do* with a stream of noisy position readings, and none of it
        cares that the readings came from transcribed lyrics. `acoustic_chroma`
        produces the same thing from harmony, roughly forty times faster and
        without needing anybody to sing a recognisable word, so it comes in
        here rather than growing a second copy of the same policy.
        """
        obs = Observation(wall=wall, song=song, matched=matched,
                          spread=spread, weight=weight)
        self._accept(obs)
        return obs

    def _align(self, toks: list[tuple[str, float]],
               prior: Optional[float]) -> Optional[Observation]:
        """Best alignment of heard words against the lyrics, near `prior`."""
        if prior is None:
            lo, hi = 0, len(self.timeline)
        else:
            lo, hi = self.timeline.region(prior - LOCAL_BACK_S, prior + LOCAL_FWD_S)
        if hi - lo < MIN_MATCHED_WORDS:
            return None
        return self._align_range(toks, lo, hi)

    def _align_range(self, toks: list[tuple[str, float]], lo: int,
                     hi: int) -> Optional[Observation]:
        """Align the heard words against one stretch of the song's words."""
        if hi - lo < MIN_MATCHED_WORDS:
            return None

        heard_words = [w for w, _ in toks]
        song_words = self.timeline.words[lo:hi]

        sm = SequenceMatcher(None, heard_words, song_words, autojunk=False)
        pairs: list[tuple[float, float]] = []   # (wall, song)
        weight = 0.0
        for a, b, size in sm.get_matching_blocks():
            if not size:
                continue
            # A one-word block is noise: "the" lands anywhere. Two or more in a
            # row is a phrase, and phrases are what carry position.
            if size < 2:
                continue
            # What this run is worth: a run that occurs once in the song pins
            # the position; one that occurs six times splits its vote six ways.
            weight += size / self._occurrences(tuple(song_words[b:b + size]))
            for k in range(size):
                wall = toks[a + k][1]
                song = self.timeline.times[lo + b + k]
                pairs.append((wall, song))

        if len(pairs) < MIN_MATCHED_WORDS:
            return None

        # Read the position from the FRESHEST words, not from all of them.
        #
        # The buffer is 12 s wide and the median across it describes the middle
        # of that span, which is where the band was six seconds ago. That is
        # fine while nothing changes and badly wrong the moment something does:
        # a window straddling an unplanned repeat holds nine seconds of the old
        # flow and three of the new, the old material outvotes the new, and the
        # estimate keeps reporting a place the band has already left. Only when
        # the window has rolled entirely past the change does it catch up —
        # which makes the response time the whole buffer, not the hop.
        #
        # So the offset comes from the last few seconds of matched words. Older
        # ones still earn their keep: they carry the weight that decides whether
        # this reading is distinctive enough to move the anchor at all.
        pairs.sort(key=lambda p: p[0])
        newest = pairs[-1][0]
        recent = [p for p in pairs if p[0] >= newest - RECENT_SPAN_S]
        if len(recent) < MIN_RECENT_WORDS:
            recent = pairs

        offsets = [s - w for w, s in recent]
        med = statistics.median(offsets)
        spread = statistics.median([abs(o - med) for o in offsets]) * 2

        # Disagreement across the whole window is not noise to be discarded, it
        # is the signature of the flow changing mid-window. Discarding it was
        # the old behaviour and it threw away the only evidence that a band had
        # jumped. The recent words are believed; the disagreement is reported as
        # uncertainty so the firing margin widens until it settles.
        all_off = [s - w for w, s in pairs]
        straddle = abs(statistics.median(all_off) - med)
        if spread > MAX_OFFSET_SPREAD_S:
            return None

        wall_ref = statistics.median([w for w, _ in recent])
        return Observation(wall=wall_ref, song=wall_ref + med,
                           matched=len(pairs), spread=max(spread, straddle),
                           weight=weight)

    def _align_anywhere(self, toks: list[tuple[str, float]],
                        prior: Optional[float]) -> Optional[Observation]:
        """Find these words anywhere in the song, preferring the nearest copy.

        A chorus is the same words in three places, so "where is this text"
        has three right answers and only one of them is where the band is.
        Handing the question to SequenceMatcher over the whole song returns the
        *earliest* copy, which is how a repeated chorus once anchored 56 s
        behind the singers and stayed there: every later window matched the
        same wrong copy just as well, so nothing ever contradicted it.

        Each section of the song is therefore tried as its own candidate, and
        the best-matching one wins — with ties broken by closeness to where we
        already thought we were. That is the rule `tests/stamp_audit.locate`
        arrived at for the same reason, applied to candidates rather than to
        the search window.
        """
        spans = self._sections or [(0.0, self.duration or 1e9, "")]
        best: Optional[tuple[float, float, Observation]] = None
        for (a, b, _lab) in spans:
            lo, hi = self.timeline.region(a - 1.0, b + 1.0)
            if hi - lo < MIN_MATCHED_WORDS:
                continue
            cand = self._align_range(toks, lo, hi)
            if cand is None:
                continue
            distance = abs(cand.song - prior) if prior is not None else 0.0
            key = (-cand.weight, distance)
            if best is None or key < (-best[2].weight, best[1]):
                best = (cand.weight, distance, cand)
        if best is not None:
            return best[2]
        # Nothing sectional matched; fall back to the whole song at once.
        return self._align_range(toks, 0, len(self.timeline))

    def _occurrences(self, ngram: tuple[str, ...]) -> int:
        """How many times this exact word run appears in the whole song."""
        cached = self._ngram_cache.get(ngram)
        if cached is not None:
            return cached
        words = self.timeline.words
        n = len(ngram)
        count = 0
        first = ngram[0]
        for i in range(len(words) - n + 1):
            if words[i] == first and tuple(words[i:i + n]) == ngram:
                count += 1
        count = max(1, count)
        self._ngram_cache[ngram] = count
        return count

    def _accept(self, obs: Observation):
        self._last_obs_wall = max(self._last_obs_wall, obs.wall)

        if self._offset is None or self._provisional:
            # With nothing to constrain it, the first anchor is the one reading
            # that has to stand on its own words. A repeated tag would place us
            # in any of the places it is sung, so it does not get to choose.
            if obs.weight < MIN_MATCHED_WEIGHT:
                return
            self._provisional = False
            self._offset = obs.song - self._rate * obs.wall
            # Normally an anchor waits for a second window to agree with it,
            # because one good window can be a coincidence in a song with four
            # choruses. A genuinely distinctive phrase is not that coincidence,
            # and waiting for confirmation costs a whole hop of a song that has
            # already started — which is how a live run reached slide 4 before
            # showing anything, having skipped three. Words this rare get to
            # start the song on their own.
            self._anchor_hits = ANCHOR_OBS if obs.weight >= REANCHOR_MIN_WEIGHT else 1
            self._obs.append(obs)
            logger.debug("first anchor: song {:.1f}s ({} words)", obs.song, obs.matched)
            return

        # Explicitly against None: a predicted position of exactly 0.0 is a real
        # answer at the top of a song, and `or` would swallow it and report no
        # error at all.
        predicted = self.predict(obs.wall)
        if predicted is None:
            predicted = obs.song
        error = obs.song - predicted

        logger.debug("obs song={:.1f} pred={:.1f} err={:+.1f} w={:.1f} spread={:.1f}",
                     obs.song, predicted, error, obs.weight, obs.spread)
        if abs(error) > JUMP_S:
            # Not drift. Either the band jumped a section or our anchor was
            # wrong; both are re-anchors, and smoothing across one would crawl
            # toward the truth for a minute while the screen showed the wrong
            # verse. Demand a second agreeing window before acting, so a single
            # chorus mis-hit cannot throw us across the song.
            cand_ok = self._pending_jump(obs)
            logger.debug("  jump path: back={} repeat={} pending_ok={}",
                         predicted is not None and obs.song < predicted,
                         self._looks_like_repeat(predicted, obs.song) if predicted else None,
                         cand_ok)
            if cand_ok:
                logger.info("re-anchor: {:+.1f}s -> song {:.1f}s", error, obs.song)
                self._obs = [obs]
                self._rate = 1.0
                self._offset = obs.song - obs.wall
                # Confident immediately, rather than waiting for two more
                # windows to agree. A re-anchor is not a guess that needs
                # confirming — it has already been argued for by a run of
                # readings that kept their own clock and cleared a weight bar,
                # which is strictly more evidence than the `ANCHOR_OBS` rule
                # asks of an ordinary anchor. Demanding confirmation on top
                # blinded the follower for the several seconds right after it
                # finally worked out where the band was, which is exactly when
                # the screen is most wrong and most needs to move: on a
                # measured repeat the deck was left on the wrong slide for the
                # whole of that gap and never did catch up.
                self._anchor_hits = ANCHOR_OBS
                self.re_anchors += 1
                # Every hypothesis was an explanation of a position we have
                # just left. None of them describes anything now.
                self._jump_cands = []
            return

        self._obs.append(obs)
        self._obs = [o for o in self._obs if obs.wall - o.wall <= FIT_WINDOW_S]
        if abs(error) <= AGREE_S:
            self._anchor_hits = min(self._anchor_hits + 1, 10)
        self._fit()

    def _pending_jump(self, obs: Observation) -> bool:
        """Has a run of readings agreed that we are somewhere else entirely?

        Two kinds of evidence can carry a jump, and which one is required
        depends on the direction, because the directions fail differently.

        **Forwards** — the band cut a verse, or we fell behind. Vocabulary
        cannot be asked for here: a church song repeats its chorus, so every
        matched run is common and its weight is small. Measured on a skipped
        verse in "Indescribable", every reading after the cut correctly said
        +7.6 s and every one weighed 0.4-3.3 against a 5.0 bar, so the
        correction was refused indefinitely and the estimate never recovered.
        What is asked for instead is *agreement over time*: three consecutive
        readings that keep advancing at a normal rate from the same new place.

        **Backwards** — either a band going round again, or a hook matching an
        earlier copy of itself. These look identical in the words and are told
        apart by structure, so a repeat needs ordinary distinctiveness and
        anything else backwards needs a great deal.

        Rival explanations are kept side by side rather than as a single run,
        because a run is destroyed by anything that disagrees with it — and the
        things that disagree are mostly readings this method has already decided
        not to believe. On a skipped verse, two readings had agreed that the
        song was 8 s further on than we thought, one more would have acted on
        it, and a single mis-hit weighing 0.4 against a 2.5 bar cleared them
        both. It was refused as evidence and accepted as counter-evidence, which
        is not a coherent position for the same number to hold. Now a reading
        that cannot carry a jump simply does not join one.
        """
        predicted = self.predict(obs.wall)
        going_back = predicted is not None and obs.song < predicted
        if going_back:
            repeat = self._looks_like_repeat(predicted, obs.song)
            need_weight = MIN_MATCHED_WEIGHT if repeat else REANCHOR_BACK_MIN_WEIGHT
            need_run = JUMP_RUN_BACK
        else:
            need_weight = REANCHOR_FWD_MIN_WEIGHT
            need_run = JUMP_RUN_FORWARD

        self._jump_cands = [c for c in self._jump_cands
                            if obs.wall - c[-1].wall <= JUMP_CANDIDATE_TTL_S]

        for cand in self._jump_cands:
            # Has this hypothesis kept its own time? The band's fitted rate is
            # used rather than a flat clock, because over the half minute this
            # is now allowed to span, a band running 5 % slow would otherwise
            # drift out of agreement with itself.
            expected = cand[-1].song + self._rate * (obs.wall - cand[-1].wall)
            if abs(obs.song - expected) <= AGREE_S:
                cand.append(obs)
                break
        else:
            cand = [obs]
            self._jump_cands.append(cand)
            if len(self._jump_cands) > MAX_JUMP_CANDIDATES:
                self._jump_cands.pop(0)

        # Distinctiveness is asked of the HYPOTHESIS, not of each reading.
        #
        # Demanding it of every reading refused the commonest thing a band does.
        # Measured on a vamp — the band holding before a section while the
        # estimate ran on without them — the correct 12 s correction was offered
        # seven times and refused seven times, because a held chorus is the
        # least distinctive text in the song and every single reading weighed
        # 1.3 to 2.7 against a 2.5 bar. The estimate never recovered and spent
        # the rest of the song mis-matching by up to a minute.
        #
        # Summing is not the same as counting, and that is the whole point. Two
        # readings of the same six-times tag sum to about one and a third, which
        # clears nothing — the failure this bar exists to prevent stays
        # prevented. Six readings drawn from six different stretches of lyric,
        # all agreeing with a hypothesis that kept its own clock across half a
        # minute, sum to something that has genuinely been argued for.
        # ...and the readings have to be far enough apart to be worth summing.
        # Two windows a second apart are the same audio heard twice, and adding
        # their weights together counts one piece of evidence as two.
        total = sum(o.weight for o in cand)
        span = max(o.wall for o in cand) - min(o.wall for o in cand)
        ok = (len(cand) >= need_run and total >= need_weight
              and span >= self.min_jump_span_s)
        logger.debug("  hypothesis song {:.1f}: {} reading(s), weight {:.1f}"
                     "/{:.1f}, over {:.1f}s -> {}", cand[-1].song, len(cand),
                     total, need_weight, span, "act" if ok else "hold")
        return ok

    def _looks_like_repeat(self, from_song: float, to_song: float) -> bool:
        """Does this backward move look like a band going round again?

        Two conditions, both structural. The move has to LAND on the start of a
        section — a band loops back to the top of the chorus, not into the
        middle of its third line. And it has to LEAVE from a section of the same
        name, because what they are repeating is the thing they just sang.

        A hook mis-matching an earlier copy of itself satisfies neither: it
        lands wherever that copy happens to sit, from wherever we happened to be.

        That rule only recognises a repeat at the instant it happens, though,
        and a repeat is never measured at the instant it happens. So there is a
        second reading of the same structural fact, in a form that does not
        decay: however long it takes to notice, a band that went back to the top
        of the section they had just finished is behind by the length of that
        section — no more, no less, because both they and the estimate have been
        moving forward at the same rate ever since. A hook matching an earlier
        copy of itself is behind by the distance between two copies, which is a
        verse and a chorus, not a chorus.
        """
        if not self._sections:
            return False
        dest = next((lab for (a, _b, lab) in self._sections
                     if abs(to_song - a) <= REPEAT_START_TOL_S), None)
        if dest is not None and any(
                lab == dest and a - REPEAT_END_TOL_S <= from_song <= b + REPEAT_END_TOL_S
                for (a, b, lab) in self._sections):
            return True

        behind = from_song - to_song
        return any(a - REPEAT_START_TOL_S <= to_song <= b
                   and abs(behind - (b - a)) <= REPEAT_LEN_TOL_S
                   for (a, b, _lab) in self._sections)

    def _fit(self):
        """Refit rate and offset over the recent observations."""
        if len(self._obs) < MIN_FIT_OBS:
            # Not enough to argue about tempo: hold the rate and slide the
            # offset toward the newest observation.
            last = self._obs[-1]
            self._offset = last.song - self._rate * last.wall
            return

        # Theil-Sen: the median pairwise slope. One bad observation cannot bend
        # it, which least squares cannot promise on a chorus mis-hit.
        slopes: list[float] = []
        n = len(self._obs)
        for i in range(n):
            for j in range(i + 1, n):
                dw = self._obs[j].wall - self._obs[i].wall
                if dw > 3.0:
                    slopes.append((self._obs[j].song - self._obs[i].song) / dw)
        if slopes:
            self._rate = max(RATE_MIN, min(RATE_MAX, statistics.median(slopes)))
        self._offset = statistics.median(
            [o.song - self._rate * o.wall for o in self._obs]
        )
