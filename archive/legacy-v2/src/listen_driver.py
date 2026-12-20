"""Turning an estimated song position into slide changes.

The cue list says when each slide should go up, in track time. The acoustic
estimator says what track time it is. This is the small piece between them, and
it lives in its own module so the live follower and the replay harness cannot
quietly disagree about firing rules — the measurement is worthless if the thing
measured is not the thing that runs.

Three rules, each of which cost a measurable number of late slides to learn:

  * **Fire on an estimate, with margin.** The position estimate carries a few
    hundred milliseconds of noise. A cue fired the instant the estimate reaches
    it is late exactly whenever the estimate happens to lag, which is half the
    time. Slides must be up *before* the word, so the margin is spent early.

  * **Show the first slide immediately.** Slide one has nothing to displace and
    the screen is otherwise blank. Waiting for an acoustic anchor means waiting
    for the singer, which puts the opening line up after it is sung.

  * **Skip only what is genuinely stale.** When the estimate jumps forward,
    several cues come due at once. Flashing through them shows the congregation
    four slides in a second, but dropping them all is worse — those are words
    somebody still has to sing. A cue is skipped only when the one after it was
    already due a full display ago.

  * **Follow the song backwards.** A band going round the chorus again is the
    single most common thing they do, and it moves the song *backwards* in its
    own time. A scheduler that only walks forward simply stops: every cue it
    has already fired is behind it, so nothing is due until the repeat catches
    back up to where the deck was parked. Measured on a spliced repeat, the
    estimator re-anchored 8.6 s after the change and the right slide still took
    17.5 s to appear — the whole length of the repeated section, spent showing
    words nobody was singing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Optional

from loguru import logger

from .timeline_driver import Cue, DEFAULT_MIN_DISPLAY

# Spent early, because early is recoverable and late is not: a slide up sooner
# costs nothing a congregation can perceive, and a slide up late is the failure
# the whole project exists to avoid.
#
# The size of it is set by a bias that cannot be measured at runtime. Every
# acoustic reading pairs a word's clock with LRCLIB's stamp for it, so it
# inherits both Whisper's timestamping and however that song's stamps sit
# against its actual singing. Measured across eight songs that error is not
# noise around zero but a per-song constant, from -0.84 s to +1.23 s, and the
# line fitted through the readings folds it into the offset where nothing can
# see it. A song biased negative then fires every cue late by that much.
#
# Widening the margin is safe in a way that is worth stating: it shifts every
# cue earlier by the *same* amount, so the spacing between slides is untouched
# and no slide can be flashed. What it does cost is the outgoing line: a slide
# replaced too early takes words off the screen that are still being sung, and
# at 0.9 s plus a 2 s uncertainty allowance the median lead reached 5 s, which
# is its own failure. Swept against the corpus, 0.7 s with uncertainty capped
# at 1 s was the smallest pair that put every slide of every song up in time.
# Overridable so the right value can be swept against the corpus rather than
# argued about: AUTOLYRICS_FIRE_MARGIN=0.6 python -m tests.listen_replay ...
FIRE_MARGIN_S = float(os.getenv("AUTOLYRICS_FIRE_MARGIN", "0.7"))

# If more than this many cues come due at once, the estimate moved rather than
# the song, and everything but the destination is a flash.
BURST = 2

@dataclass
class Fired:
    slide_index: int
    at: float            # wall clock
    song_t: float        # estimated track time when it fired
    skipped: int = 0     # cues collapsed into this one
    rewound: bool = False  # the song went back, and the deck followed it


class CueScheduler:
    """Walks a cue list against an estimated track position."""

    def __init__(self, cues: list[Cue], margin: float = FIRE_MARGIN_S,
                 first_slide_immediately: bool = True,
                 min_display: float = DEFAULT_MIN_DISPLAY):
        self.cues = cues
        self.margin = margin
        self.min_display = min_display
        self.next_cue = 0
        self._opened = not first_slide_immediately
        # Which cue is on the screen right now. `next_cue` cannot answer that:
        # after a burst it has walked past several, and the question a rewind
        # has to ask is what the congregation is currently looking at.
        self.showing: Optional[int] = None
        # How many times the estimator had re-established position last time we
        # looked. A change means the song is somewhere new, not merely somewhere
        # slightly different.
        self._epoch = 0

    def open(self, wall: float) -> Optional[Fired]:
        """Deck is up: show its first slide without waiting to hear anything."""
        if self._opened or not self.cues:
            return None
        self._opened = True
        cue = self.cues[0]
        self.next_cue = 1
        self.showing = 0
        return Fired(slide_index=cue.slide_index, at=wall, song_t=0.0)

    def _due_index(self, song_t: float, margin: float) -> Optional[int]:
        """The last cue that has come due at `song_t`, or None if none has."""
        found = None
        for i, cue in enumerate(self.cues):
            if cue.fire_at - margin <= song_t:
                found = i
            else:
                break
        return found

    def tick(self, wall: float, song_t: Optional[float],
             uncertainty: float = 0.0, epoch: int = 0) -> Optional[Fired]:
        """Advance to `song_t`. Returns a slide to show, or None.

        `uncertainty` is how wrong the position estimate believes it might be;
        it is added to the fixed margin, so a shaky estimate buys itself room
        and a settled one stops giving it away.

        `epoch` is the estimator's re-anchor count. When it changes the song is
        somewhere new rather than somewhere slightly different, and that is the
        one moment the deck is allowed to move backwards.
        """
        if song_t is None:
            return None

        margin = self.margin + max(0.0, uncertainty)

        # The estimator has just re-established position. If that put the song
        # behind the slide on the screen, follow it back: a band going round the
        # chorus again would otherwise be watched from wherever the deck had
        # walked to, for the whole length of the repeat.
        #
        # Knowing a real move from the estimate merely wandering was first
        # attempted as a threshold — go back far enough, in seconds, and the
        # deck follows — and measured on a real repeat it never fired once. It
        # watched the wrong quantity: the ESTIMATE had moved back 7.3 s, but the
        # deck had only walked as far as a cue 1.7 s ahead of the new position,
        # so the distance the deck had to travel was always the smaller of the
        # two, and any threshold coarse enough to ignore wander was far too
        # coarse to catch this. `epoch` is the signal that was actually wanted:
        # wander is smoothed into the estimator's fit and never moves the
        # position by more than `JUMP_S`, so it never increments the count, and
        # a wandering estimate cannot walk the deck backwards however close to a
        # cue boundary it wanders.
        if epoch != self._epoch:
            self._epoch = epoch
            want = self._due_index(song_t, margin)
            if want is None:
                want = 0
            if self.showing is not None and want < self.showing:
                logger.info("position re-established behind the deck — "
                            "returning to slide {}", self.cues[want].slide_index)
                self.showing = want
                self.next_cue = want + 1
                return Fired(slide_index=self.cues[want].slide_index,
                             at=wall, song_t=song_t, rewound=True)

        if self.next_cue >= len(self.cues):
            return None
        nxt = self.cues[self.next_cue]
        # Early by the margin — but never before the outgoing line has begun.
        # The margin buys room for an unsure estimate; that room is not the
        # outgoing slide's to give.
        if song_t < max(nxt.fire_at - margin, nxt.earliest):
            return None

        # Several cues can be due at once after the estimate jumps forward. Only
        # skip the ones whose moment has genuinely passed: a cue is stale when
        # the cue *after* it was itself due a full display ago, meaning showing
        # it now would put it on screen and take it away again immediately.
        # Skipping on "two are due" alone silently dropped slides the room still
        # needed — 2 of 26 never appeared in Jingle Bells, whose slides are 4.1 s
        # apart and so routinely come due in pairs.
        target = self.next_cue
        while (target + 1 < len(self.cues)
               and song_t >= self.cues[target + 1].fire_at + self.min_display):
            target += 1
        skipped = target - self.next_cue
        if skipped >= BURST:
            logger.info(
                "position moved {}s worth of cues at once — showing slide {} "
                "and skipping {} on the way",
                round(song_t - self.cues[self.next_cue].fire_at, 1),
                self.cues[target].slide_index, skipped,
            )
        self.next_cue = target + 1
        self.showing = target
        return Fired(slide_index=self.cues[target].slide_index, at=wall,
                     song_t=song_t, skipped=skipped)

    def acknowledge(self, cue_index: int) -> None:
        """Someone else put cue `cue_index` on the screen: catch up to it.

        An operator stepping ahead of us is the usual reason. The scheduler
        must then neither re-fire the slides they stepped over nor put their
        slide up a second time, so `next_cue` moves past it. A move *backwards*
        leaves `next_cue` alone: whether the song itself went back is the
        estimator's call (a re-anchor, and the rewind rule in `tick`), not the
        screen's — but `showing` follows the screen either way, because the
        rewind rule asks what the congregation is looking at.
        """
        self.showing = cue_index
        if cue_index >= self.next_cue:
            self.next_cue = cue_index + 1

    def remaining(self) -> Iterable[Cue]:
        return self.cues[self.next_cue:]


# --------------------------------------------------------------------------- #
# the words on the screen
# --------------------------------------------------------------------------- #

# A window's heard words have to match a slide's words this well — matched
# words in runs of two or more — before the screen is changed on their say-so,
# and the slide on the screen has to match less than half as well. Below this
# a chorus tag heard over a verse would flip the deck about.
WORDS_MIN_MATCH = 5
# Only the newest stretch of the window is asked about: the buffer is twelve
# seconds wide and the band has moved on from its start.
WORDS_RECENT_S = 7.0
# What a correction is worth to the estimator, per window. Two windows in a
# row carry a backward jump past the estimator's own bar.
WORDS_READING_WEIGHT = 6.0
# After the words have put a slide up, the scheduler leaves the screen alone
# for this long — the same respect an operator's move gets — unless the
# estimator re-establishes position meanwhile.
WORDS_RESPECT_S = 6.0


# MEASURED DEAD END (2026-08-25), off unless AUTOLYRICS_WORDS_ON_SCREEN=1.
# Three variants were scored on the cached covers and band against the plain
# estimator (43/65, 47/56, 36/60, 54/55; band 33/33):
#   relocate the estimator to the matched copy      42, 48, 42, 32
#   ...only when the copy is far from its position  42, 47, 41, 27
#   fix the screen only, respect window, relocate
#   only with no position at all                     44, 43, 24, 49; band 30
# 17 of 20 corrections on WYSIA were right at the instant they fired and the
# song still lost lines: the screen is meant to run ahead of the words, so a
# window's words are a poor witness against the slide on screen, and on a
# deck whose chorus sits on eight slides the copy to relocate to is a coin
# toss. The estimator is the better witness. Kept for the record.
WORDS_ON_SCREEN = os.getenv("AUTOLYRICS_WORDS_ON_SCREEN", "0") == "1"


class WordsOnScreen:
    """Put up the slide whose words are being sung when the estimate is wrong.

    The position estimate follows the record's order; a band that sings a tag
    six times where the record sings it twice runs the deck to the end and
    leaves it there (Freedom, 6 of 21 misses; Glory Honor Power, 25 of 27).
    A person at the keyboard does the obvious thing: shows the slide with the
    words in the air. This does that, from the window's transcription. See
    WORDS_ON_SCREEN above for why it is off.
    """

    def __init__(self, slides):
        from .acoustic_position import _norm, _word_rate
        self.slides = slides
        self.rate = _word_rate(slides)
        self.words: list[list[str]] = []
        self.word_song: list[list[float]] = []       # song time of each slide word
        for s in slides:
            toks, times = [], []
            lines = [l for l in s.text.split("\n") if l.strip()]
            lts = list(s.line_times) or [s.start_s]
            for j, line in enumerate(lines):
                start = lts[j] if j < len(lts) else s.start_s
                ws = [w for w in (_norm(x) for x in line.split()) if w]
                for k, w in enumerate(ws):
                    toks.append(w)
                    times.append(start + k / self.rate)
            self.words.append(toks)
            self.word_song.append(times)
        self._norm = _norm

    def score(self, heard: list[str], idx: int) -> tuple[int, Optional[int], Optional[int]]:
        """(matched words, heard index, slide word index) of the last matched pair."""
        from difflib import SequenceMatcher
        sm = SequenceMatcher(None, heard, self.words[idx], autojunk=False)
        total, last = 0, None
        for a, b, size in sm.get_matching_blocks():
            if size >= 2:
                total += size
                last = (a + size - 1, b + size - 1)
        return total, (last[0] if last else None), (last[1] if last else None)

    def best(self, heard: list[str], current: Optional[int]) -> Optional[tuple[int, int, int, int]]:
        """(slide, score, heard index, slide word index) — nearest copy among ties."""
        best = None
        for i in range(len(self.slides)):
            sc, a, b = self.score(heard, i)
            if sc < WORDS_MIN_MATCH:
                continue
            dist = abs(i - current) if current is not None else 0
            key = (-sc, dist)
            if best is None or key < best[0]:
                best = (key, i, sc, a, b)
        return None if best is None else best[1:]

    def correction(self, heard_words: list[tuple[str, float]],
                   shown: list[tuple[float, int]], predicted: Optional[float],
                   now: float) -> Optional[tuple[int, float, float, bool]]:
        """(slide to show, song, wall, relocate?) — or None when the screen was right.

        `heard_words` are (word, wall time); `shown` is the deck's own history
        of (wall, slide); `predicted` the estimator's song time now. The screen
        is meant to run AHEAD of the words, so the question is not whether the
        slide on screen now carries them but whether the slide that was on
        screen WHEN THEY WERE SUNG did — the same question the room asks.
        Among text-equal copies the one nearest the estimator's own position
        is taken, and the estimator is only relocated when even that copy is
        far from where it believes the song is.
        """
        recent = [(self._norm(w), t) for w, t in heard_words if now - t <= WORDS_RECENT_S]
        recent = [(w, t) for w, t in recent if w]
        if len(recent) < WORDS_MIN_MATCH:
            return None
        heard = [w for w, _ in recent]
        scores = []
        for i in range(len(self.slides)):
            sc, a, b = self.score(heard, i)
            if sc >= WORDS_MIN_MATCH:
                scores.append((sc, i, a, b))
        if not scores:
            return None
        top = max(sc for sc, _, _, _ in scores)
        cands = [(sc, i, a, b) for sc, i, a, b in scores if sc >= top - 1]
        # what was on the screen while these words were being sung
        t_last = recent[max(a for _, _, a, _ in cands if a is not None)][1] if any(
            a is not None for _, _, a, _ in cands) else now
        on_screen_then = None
        for at, idx in shown:
            if at <= t_last:
                on_screen_then = idx
            else:
                break
        if on_screen_then is not None:
            then_sc, _, _ = self.score(heard, on_screen_then)
            if then_sc * 2 >= top:
                return None                  # the screen was carrying the words
        # the copy nearest where the estimator thinks the song is
        def dist(i):
            return abs(self.slides[i].start_s - predicted) if predicted is not None else 0.0
        sc, idx, a, b = min(cands, key=lambda c: (dist(c[1]), -c[0]))
        song = self.word_song[idx][b] if b is not None else self.slides[idx].start_s
        wall = recent[a][1] if a is not None else now
        # Only a follower with no position at all is relocated by the words:
        # on a song whose chorus sits on eight slides, choosing the copy is a
        # coin toss, and a confident estimator is a better witness than the
        # words are (measured: relocating cost Who You Say I Am 54 -> 27).
        return idx, song, wall, predicted is None
