"""Where in the song are we — carried as a cloud of hypotheses, not one number.

`acoustic_position` fits a line through heard words and then argues, with a
stack of hand-tuned rules, about when a reading is allowed to move that line:
jump candidates, distinctiveness bars, repeat-shaped structure tests, spans,
TTLs. Every rule encodes a real failure, and together they follow a recording
well. What they cannot do is hold two answers at once. A chorus sung four
times is four places in the song, and a follower that has to commit to one of
them before the words distinguish them is guessing — the README's "verbatim
repeat is not followed" is exactly that guess going wrong.

This module keeps the ambiguity instead. A few thousand particles each carry a
song position and a tempo; each transcription window scores every particle by
how well the words heard fit the lyrics at the place the particle says we are;
the particles that fit multiply and the ones that don't die out. Two copies of
a chorus keep two clusters alive until a word that only one copy has arrives,
and then the other cluster dies on its own — no tie-break to write.

The things a band does are *moves in the prior*, not exceptions in the code:

  * **repeat** — a particle reaching the end of a section may go back to the
    start of it;
  * **skip** — or jump past the next section;
  * **vamp** — or stop advancing for a while and resume;
  * **anything** — a small stream of particles is always seeded at the start
    of every section, so a band that goes somewhere no rule anticipated is
    found the same way a band that follows the record is.

Each has a probability, and those probabilities are the only policy. They say
how much evidence a change needs before it is believed, and they are stated as
rates a band actually exhibits rather than as thresholds on a score.

Scoring is done on a grid over song time, once per window, and read off for
each particle: for every heard word the lyrics are searched for that word, a
kernel is placed at each occurrence (shifted by how long before the window's
end the word was heard), and adjacent heard words that also sit adjacent in
the lyrics earn a sharper, heavier kernel. A misheard word is a floor on the
likelihood, not a veto.

The interface is `AcousticPosition`'s — `seed`, `observe`, `predict`,
`confident`, `uncertainty`, `re_anchors` — so the scheduler and every replay
harness can run either estimator over the same audio and the two can be
measured against each other rather than argued about.
"""

from __future__ import annotations

import os
import re
from bisect import bisect_left
from dataclasses import dataclass
from typing import Optional

import numpy as np
from loguru import logger

from .acoustic_position import WORD_ONSET_BIAS_S, Observation, WordTimeline, _norm
from .lyrics_source import LyricSlide

# --------------------------------------------------------------------------- #
# policy — what a band does, as rates
# --------------------------------------------------------------------------- #

N_PARTICLES = int(os.getenv("AUTOLYRICS_PARTICLES", "3000"))

# Song time is tracked on this grid for scoring. Finer than the kernels below,
# coarser than anything the words can resolve.
GRID_S = 0.1

# How far a heard word may sit from the lyric's interpolated time for the
# word and still count as "there". Line stamps are exact; words inside a line
# are interpolated at the song's median rate, which is wrong by a fraction of a
# second per word, and Whisper's own word timing adds a few hundred ms.
WORD_SIGMA_S = 1.2
# Two adjacent heard words that are adjacent in the lyrics too. Much stronger
# evidence — "the" lands anywhere, "the highest" lands in one or two places —
# so it earns a tighter kernel and more weight.
BIGRAM_SIGMA_S = 0.9
BIGRAM_WEIGHT = 2.0
UNIGRAM_WEIGHT = 0.6

# The likelihood floor for a word that fits nowhere near the particle. Whisper
# mishears sung words constantly ("awestruck" -> "our stroke"), so a word that
# does not fit is weak evidence against a place, not proof.
MISS_FLOOR = 0.25

# Words that occur more than this many times in the song say little about
# position on their own and are scored only through bigrams.
MAX_UNIGRAM_OCCURRENCES = 12

# Tempering: a window's log-likelihood is divided by this before it reweights
# the particles. Words within a window are not independent evidence — a
# mis-transcribed phrase is several wrong words in a row — and untempered
# likelihoods let one bad window annihilate a correct cluster.
TEMPER = 2.0
# ...and capped, for the same reason.
MAX_WINDOW_LOGLIK = 6.0

# Tempo: a band drifts, a band does not play at 1.3x. Wider than the word
# route's clamp because a live band's PHRASING inside a section varies more
# than its tempo — the same lines sung over a longer intro read as a slow rate.
RATE_MIN, RATE_MAX = 0.75, 1.25
RATE_WALK = 0.02          # per sqrt(second)
POS_WALK = 0.15           # seconds per sqrt(second) of position jitter

# Structural moves, as probabilities per section boundary crossed. A repeat
# goes back to the top of the section just finished; sections exist at two
# granularities (see `_structure`), and either may be what the band repeats.
P_REPEAT = 0.12
P_SKIP = 0.06
# ...per second, anywhere (a band can go back to the bridge from the outro):
P_JUMP_ANYWHERE = 0.004
# Vamping: enter a hold at this rate per second, much more likely right at a
# section boundary; leave it at this rate per second.
P_HOLD_PER_S = 0.01
P_HOLD_AT_BOUNDARY = 0.25
P_RELEASE_PER_S = 0.20
# Fraction of the cloud re-seeded at section starts every window, so nothing is
# ever unreachable. Measured on a synthetic repeat: at 3 % the cluster that
# turned out to be right had died in resampling and took 38 s to regrow from
# explorers; at 6 % it is back within a window or two.
EXPLORER_FRACTION = 0.06
# ...each carrying this fraction of an average particle's weight.
EXPLORER_WEIGHT = 0.15

# When the effective sample size falls below this share of the cloud, resample.
# Low on purpose: resampling is where minority hypotheses die, and a chorus
# that could be either of two copies must keep both alive until the words after
# it decide.
RESAMPLE_ESS = 0.3

# Reporting. The answer is the heaviest cluster of particles; `confident` needs
# that cluster to carry this much of the total weight...
# Below the word route's bar, because two word-identical places (chorus two
# repeated, or the bridge skipped straight into chorus three) legitimately
# split the cloud, and refusing to drive slides while they do would freeze the
# screen on exactly the right words.
MIN_CLUSTER_MASS = 0.4
CLUSTER_HALF_WIDTH_S = 3.0
# ...and to have been fed recently. Long instrumentals are real (see the note
# on STALE_S in acoustic_position), so this is a backstop, not a limit.
STALE_S = 150.0
PROVISIONAL_STALE_S = 120.0

# A reported position that moved more than this from where the last report
# would have travelled to is a relocation, which is the one moment the deck is
# allowed to move backwards. Same meaning as `acoustic_position.JUMP_S`.
JUMP_S = 6.0

# However unsure the cloud is, a slide is never put up more than this early.
MAX_UNCERTAINTY_S = float(os.getenv("AUTOLYRICS_MAX_UNCERTAINTY", "1.0"))

# A window's words overlap the previous window's by buffer minus hop. Only
# words newer than the last window's end (less a little slack) are scored, so
# the same sound is not counted as evidence twice.
OVERLAP_SLACK_S = 0.3

# Minimum matched words before a window is allowed to touch the weights at all.
MIN_WORDS = 3


# --------------------------------------------------------------------------- #
# the lyrics as things to look up
# --------------------------------------------------------------------------- #

class LyricIndex:
    """Where every word, and every adjacent pair of words, is sung."""

    def __init__(self, timeline: WordTimeline):
        self.words = timeline.words
        self.times = np.asarray(timeline.times, dtype=np.float64)
        self.uni: dict[str, np.ndarray] = {}
        self.bi: dict[tuple[str, str], np.ndarray] = {}
        uni: dict[str, list[float]] = {}
        bi: dict[tuple[str, str], list[float]] = {}
        for i, w in enumerate(self.words):
            uni.setdefault(w, []).append(float(self.times[i]))
            if i + 1 < len(self.words):
                bi.setdefault((w, self.words[i + 1]), []).append(float(self.times[i]))
        self.uni = {k: np.asarray(v) for k, v in uni.items()}
        self.bi = {k: np.asarray(v) for k, v in bi.items()}


# --------------------------------------------------------------------------- #
# the estimator
# --------------------------------------------------------------------------- #

class ParticlePosition:
    """Rolling estimate of song time, as a particle cloud."""

    def __init__(self, slides: list[LyricSlide], duration: float = 0.0,
                 n: int = N_PARTICLES, seed: int = 0):
        self.timeline = WordTimeline.build(slides)
        self.index = LyricIndex(self.timeline)
        self._sections: list[tuple[float, float, str]] = []
        for s in slides:
            if self._sections and self._sections[-1][2] == s.section:
                a, _, lab = self._sections[-1]
                self._sections[-1] = (a, s.end_s, lab)
            else:
                self._sections.append((s.start_s, s.end_s, s.section))
        self.duration = duration or (slides[-1].end_s if slides else 0.0)
        if self.timeline.times:
            self.duration = max(self.duration, self.timeline.times[-1] + 5.0)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.grid = np.arange(0.0, self.duration + GRID_S, GRID_S)
        self.sec_starts = np.asarray([a for a, _, _ in self._sections] or [0.0])
        self.sec_ends = np.asarray([b for _, b, _ in self._sections] or [self.duration])
        # Coarser structure: runs of sections of the same FAMILY. LRCLIB-derived
        # labels split a chorus into "section a" + "section b" and a verse into
        # "verse 3" + "verse 4"; a band repeats the chorus, not its second half.
        # ProPresenter groups ("Chorus", "Bridge 2") mostly already are blocks.
        # A block boundary falls where the label family changes (verse ->
        # section), where a repeated-material letter fails to increase (a b |
        # a b: the cycle started again; c | c: the same slide sung twice), or
        # across an instrumental of a few seconds.
        blocks: list[tuple[float, float]] = []
        fam_prev, letter_prev, end_prev = None, None, None
        for a, b, lab in self._sections:
            lab = lab.strip().lower()
            m = re.match(r"^(section)\s+([a-z])$", lab)
            fam = m.group(1) if m else re.sub(r"[\s\d]+$", "", lab) or "?"
            letter = m.group(2) if m else None
            new_block = (not blocks or fam != fam_prev
                         or (letter is not None and letter_prev is not None and letter <= letter_prev)
                         or (end_prev is not None and a - end_prev >= 3.0))
            if new_block:
                blocks.append((a, b))
            else:
                blocks[-1] = (blocks[-1][0], b)
            fam_prev, letter_prev, end_prev = fam, letter, b
        self.blk_starts = np.asarray([a for a, _ in blocks] or [0.0])
        self.blk_ends = np.asarray([b for _, b in blocks] or [self.duration])

        self.pos = np.zeros(0)
        self.rate = np.zeros(0)
        self.hold = np.zeros(0, dtype=bool)
        self.w = np.zeros(0)
        self._t: Optional[float] = None          # wall clock the cloud describes
        self._last_scored_end: float = -1e9      # newest word wall time scored
        self._last_obs_wall: float = 0.0
        self._provisional = False
        self._seeded = False
        self._report: Optional[tuple[float, float, float]] = None   # (wall, song, rate)
        self._mass = 0.0
        self._spread = 0.0
        self.re_anchors = 0
        self._anchor_hits = 0

    # ----------------------------------------------------------------- state

    def _init_cloud(self, song: float, spread: float, wall: float):
        self.pos = np.clip(song + self.rng.normal(0.0, spread, self.n), 0.0, self.duration)
        self.rate = np.clip(1.0 + self.rng.normal(0.0, 0.03, self.n), RATE_MIN, RATE_MAX)
        self.hold = np.zeros(self.n, dtype=bool)
        self.w = np.full(self.n, 1.0 / self.n)
        self._t = wall

    def seed(self, onset_wall: float):
        """The music started: assume the song did too, until the words say otherwise."""
        if self._seeded:
            return
        self._init_cloud(0.0, 0.5, onset_wall)
        self._seeded = True
        self._provisional = True
        self._last_obs_wall = onset_wall
        self._report = (onset_wall, 0.0, 1.0)
        self._mass = 1.0
        self._anchor_hits = 2
        logger.debug("particle cloud seeded at song 0 (wall {:.2f})", onset_wall)

    @property
    def provisional(self) -> bool:
        return self._provisional

    @property
    def anchored(self) -> bool:
        return self._report is not None and self._anchor_hits >= 2

    def confident(self, wall: float) -> bool:
        if not self.anchored:
            return False
        limit = PROVISIONAL_STALE_S if self._provisional else STALE_S
        return (wall - self._last_obs_wall) < limit and self._mass >= MIN_CLUSTER_MASS

    @property
    def rate_estimate(self) -> float:
        return self._report[2] if self._report else 1.0

    def predict(self, wall: float) -> Optional[float]:
        if self._report is None:
            return None
        t0, song, rate = self._report
        return song + rate * (wall - t0)

    def uncertainty(self, wall: float) -> float:
        if self._report is None:
            return 0.0
        # A band's phrasing drifts from the record's by more than its tempo
        # does, so time since the last word is charged at a higher rate than the
        # word route's tempo clamp implies.
        coasting = max(0.0, wall - self._last_obs_wall) * 0.12
        base = 0.6 if self._provisional else self._spread
        return min(MAX_UNCERTAINTY_S, base + coasting)

    # ------------------------------------------------------------ predicting

    def _advance(self, to_wall: float):
        """Carry the cloud forward to `to_wall` through the band's possible moves."""
        if self._t is None:
            return
        dt = to_wall - self._t
        if dt <= 0:
            return
        self._t = to_wall
        n = self.n
        sq = np.sqrt(dt)
        # tempo random walk
        self.rate = np.clip(self.rate + self.rng.normal(0.0, RATE_WALK * sq, n), RATE_MIN, RATE_MAX)
        # holds: enter and leave
        enter = self.rng.random(n) < P_HOLD_PER_S * dt
        leave = self.rng.random(n) < P_RELEASE_PER_S * dt
        self.hold = (self.hold & ~leave) | (enter & ~self.hold)
        before = self.pos.copy()
        moving = ~self.hold
        self.pos = self.pos + np.where(moving, self.rate * dt, 0.0) + self.rng.normal(0.0, POS_WALK * sq, n)
        # Structure crossed during this step. Repeats and skips are moves
        # between BLOCKS — the chorus, not its second half: measured on a
        # synthetic repeat, section-level repeats sent a sixth of the cloud to
        # the top of the chorus's second slide, where nothing was being sung,
        # and left "repeat chorus 2" tied with "skip to chorus 3" (the same
        # words) so the cloud chose by coin toss and took 38 s to put the
        # bridge back. Holds happen at every section boundary, block or not.
        starts, ends = self.blk_starts, self.blk_ends
        i_end = np.searchsorted(ends, before, side="right")
        crossed = (i_end < len(ends)) & (self.pos >= ends[np.minimum(i_end, len(ends) - 1)]) & moving
        if crossed.any():
            idx = np.nonzero(crossed)[0]
            r = self.rng.random(idx.size)
            sec = i_end[idx]
            overshoot = self.pos[idx] - ends[sec]
            rep = r < P_REPEAT
            self.pos[idx[rep]] = starts[sec[rep]] + overshoot[rep]
            # A skip lands at the END of the skipped block, not the start of
            # the one after: the instrumental between them is still played.
            # Measured on a synthetic skip over a chorus with a 6 s break after
            # it, landing at the next block's start put the skip particles 5 s
            # ahead of the band and nothing matched them.
            sk = (r >= P_REPEAT) & (r < P_REPEAT + P_SKIP)
            target = np.minimum(sec[sk] + 1, len(ends) - 1)
            self.pos[idx[sk]] = ends[target] + overshoot[sk]
        s_ends = self.sec_ends
        j_end = np.searchsorted(s_ends, before, side="right")
        s_crossed = (j_end < len(s_ends)) & (self.pos >= s_ends[np.minimum(j_end, len(s_ends) - 1)]) & moving
        if s_crossed.any():
            idx = np.nonzero(s_crossed)[0]
            hv = self.rng.random(idx.size) < P_HOLD_AT_BOUNDARY
            self.hold[idx[hv]] = True
            self.pos[idx[hv]] = s_ends[j_end[idx[hv]]]
        # jump anywhere
        jump = self.rng.random(n) < P_JUMP_ANYWHERE * dt
        if jump.any():
            k = self.rng.integers(0, len(self.sec_starts), int(jump.sum()))
            self.pos[jump] = self.sec_starts[k] + self.rng.random(int(jump.sum())) * 2.0
        self.pos = np.clip(self.pos, 0.0, self.duration)

    # ------------------------------------------------------------- observing

    def _landscape(self, heard: list[tuple[str, float]], t_end: float) -> Optional[np.ndarray]:
        """Log-likelihood of each grid position being where the song is at `t_end`."""
        idx = self.index
        grid = self.grid
        total = np.zeros_like(grid)
        scored = 0
        toks = [(w, t) for w, t in heard]
        for i, (w, t) in enumerate(toks):
            shift = t_end - t          # the word was heard this long before now
            best = np.zeros_like(grid)
            weight = 0.0
            # bigram with the next heard word
            if i + 1 < len(toks):
                occ = idx.bi.get((w, toks[i + 1][0]))
                if occ is not None:
                    centres = occ + shift
                    k = _kernel(grid, centres, BIGRAM_SIGMA_S)
                    best = np.maximum(best, k)
                    weight = BIGRAM_WEIGHT
            occ = idx.uni.get(w)
            if occ is not None and occ.size <= MAX_UNIGRAM_OCCURRENCES:
                centres = occ + shift
                k = _kernel(grid, centres, WORD_SIGMA_S)
                best = np.maximum(best, k * (UNIGRAM_WEIGHT / BIGRAM_WEIGHT) if weight else k)
                weight = max(weight, UNIGRAM_WEIGHT)
            if weight == 0.0:
                continue
            scored += 1
            total += weight * np.log((1.0 - MISS_FLOOR) * best + MISS_FLOOR)
        if scored < MIN_WORDS:
            return None
        # A likelihood is only meaningful relative to its best; centre so that
        # the floor at a place with no matches is negative and the best is 0.
        total = total - total.max()
        total = np.maximum(total / TEMPER, -MAX_WINDOW_LOGLIK)
        return total

    def observe(self, heard: list[tuple[str, float]]) -> Optional[Observation]:
        """Fold in a transcription window: (word, wall_time) pairs."""
        toks = [(_norm(w), t + WORD_ONSET_BIAS_S) for w, t in heard]
        toks = [(w, t) for w, t in toks if w]
        if not toks:
            return None
        t_end = max(t for _, t in toks)
        fresh = [(w, t) for w, t in toks if t > self._last_scored_end - OVERLAP_SLACK_S]
        if len(fresh) < MIN_WORDS:
            return None
        if not self._seeded:
            # Nothing has told us the song started; let the words place us
            # anywhere, with the cloud spread over the whole song.
            self._init_cloud(self.duration / 2, self.duration, t_end)
            self.pos = self.rng.random(self.n) * self.duration
            self._seeded = True
            self._provisional = False
        land = self._landscape(fresh, t_end)
        if land is None:
            return None
        self._last_scored_end = t_end
        self._advance(t_end)
        # explorers: a little of the cloud at every section start, carrying
        # little weight. They took the target particles' weight at first, and
        # six per cent of the mass re-seeded at chorus copies every window
        # compounded: three word-identical copies of a chorus split the cloud
        # 0.38 / 0.30 / 0.22 and the follower went blind on the right words.
        # A jump to somewhere unforeseen is improbable a priori; the evidence
        # for it multiplies from a small stake, which is what makes it a jump.
        # Half of them at section starts, where a band that changes the plan
        # usually lands; half spread over the whole song, because by the time
        # the change is heard the band is several seconds past the start and
        # a particle seeded at the top of the section no longer matches.
        n_exp = int(EXPLORER_FRACTION * self.n)
        if n_exp:
            tgt = self.rng.choice(self.n, n_exp, replace=False)
            half = n_exp // 2
            k = self.rng.integers(0, len(self.sec_starts), half)
            self.pos[tgt[:half]] = self.sec_starts[k] + self.rng.random(half) * 1.5
            self.pos[tgt[half:]] = self.rng.random(n_exp - half) * self.duration
            self.rate[tgt] = 1.0
            self.hold[tgt] = False
            self.w[tgt] = EXPLORER_WEIGHT / self.n
            self.w /= self.w.sum()
        # reweight
        cells = np.clip((self.pos / GRID_S).astype(int), 0, land.size - 1)
        logw = np.log(np.maximum(self.w, 1e-300)) + land[cells]
        logw -= logw.max()
        self.w = np.exp(logw)
        self.w /= self.w.sum()
        # resample when degenerate
        ess = 1.0 / np.sum(self.w ** 2)
        if ess < RESAMPLE_ESS * self.n:
            self._resample()
        obs = self._report_from_cloud(t_end, matched=len(fresh))
        self._provisional = False
        self._last_obs_wall = t_end
        return obs

    def _resample(self):
        positions = (self.rng.random() + np.arange(self.n)) / self.n
        cum = np.cumsum(self.w)
        cum[-1] = 1.0
        idx = np.searchsorted(cum, positions)
        self.pos = self.pos[idx] + self.rng.normal(0.0, 0.05, self.n)
        self.rate = self.rate[idx]
        self.hold = self.hold[idx]
        self.w = np.full(self.n, 1.0 / self.n)

    def _report_from_cloud(self, wall: float, matched: int) -> Optional[Observation]:
        """The heaviest cluster is the answer; its mass is how sure we are."""
        cells = np.clip((self.pos / GRID_S).astype(int), 0, self.grid.size - 1)
        hist = np.bincount(cells, weights=self.w, minlength=self.grid.size)
        # smooth with a box the width of a cluster
        half = int(CLUSTER_HALF_WIDTH_S / GRID_S)
        kern = np.ones(2 * half + 1)
        mass = np.convolve(hist, kern, mode="same")
        centre = int(np.argmax(mass))
        song_c = centre * GRID_S
        inside = np.abs(self.pos - song_c) <= CLUSTER_HALF_WIDTH_S
        m = float(self.w[inside].sum())
        if m <= 0:
            return None
        song = float(np.sum(self.w[inside] * self.pos[inside]) / m)
        wi, hi = self.w[inside], self.hold[inside]
        holding = float(wi[hi].sum() / m)
        moving_w = wi[~hi].sum()
        # The cluster's tempo, from the particles that are moving. A cluster
        # that is mostly holding reports rate 0: the song is not advancing.
        if holding > 0.5 or moving_w <= 0:
            rate = 0.0
        else:
            rate = float(np.sum(wi[~hi] * self.rate[inside][~hi]) / moving_w)
            rate = max(RATE_MIN, min(RATE_MAX, rate))
        spread = float(np.sqrt(np.sum(wi * (self.pos[inside] - song) ** 2) / m))
        # relocation?
        if self._report is not None:
            t0, s0, r0 = self._report
            expected = s0 + r0 * (wall - t0)
            if abs(song - expected) > JUMP_S and m >= MIN_CLUSTER_MASS:
                self.re_anchors += 1
                logger.info("position re-established: {:.1f}s -> {:.1f}s (mass {:.2f})",
                            expected, song, m)
        if m >= MIN_CLUSTER_MASS:
            self._anchor_hits = min(self._anchor_hits + 1, 10)
        self._report = (wall, song, rate)
        self._mass = m
        self._spread = spread
        logger.debug("cloud: song {:.1f}s rate {:.2f} mass {:.2f} spread {:.2f} ({} words)",
                     song, self._report[2], m, spread, matched)
        return Observation(wall=wall, song=song, matched=matched, spread=spread, weight=m * 10)

    def clusters(self, k: int = 3) -> list[tuple[float, float]]:
        """The `k` heaviest clusters as (song, mass) — for traces and tests."""
        if not len(self.pos):
            return []
        cells = np.clip((self.pos / GRID_S).astype(int), 0, self.grid.size - 1)
        hist = np.bincount(cells, weights=self.w, minlength=self.grid.size)
        half = int(CLUSTER_HALF_WIDTH_S / GRID_S)
        mass = np.convolve(hist, np.ones(2 * half + 1), mode="same")
        out = []
        taken = np.zeros_like(mass, dtype=bool)
        for _ in range(k):
            m = np.where(taken, -1.0, mass)
            c = int(np.argmax(m))
            if m[c] <= 0:
                break
            out.append((c * GRID_S, float(m[c])))
            taken[max(0, c - 2 * half):c + 2 * half + 1] = True
        return out

    # ------------------------------------------------------- other readings

    def relocate(self, song: float, wall: float) -> None:
        """Collapse the cloud onto `song` as of `wall` (see AcousticPosition.relocate)."""
        self._init_cloud(song, 1.0, wall)
        self._seeded = True
        self._provisional = False
        self._report = (wall, song, 1.0)
        self._anchor_hits = 10
        self._last_obs_wall = wall
        self.re_anchors += 1
        logger.info("relocated by the words on the screen: song {:.1f}s", song)

    def observe_reading(self, song: float, wall: float, weight: float,
                        spread: float = 0.0, matched: int = MIN_WORDS) -> Optional[Observation]:
        """A position reading from somewhere other than the words (chroma)."""
        if not self._seeded:
            self._init_cloud(song, max(spread, 1.0), wall)
            self._seeded = True
        self._advance(wall)
        sigma = max(0.5, spread or 1.0)
        land = -0.5 * ((self.grid - song) / sigma) ** 2
        land = np.maximum(land * min(1.0, weight / 5.0), -MAX_WINDOW_LOGLIK)
        cells = np.clip((self.pos / GRID_S).astype(int), 0, land.size - 1)
        logw = np.log(np.maximum(self.w, 1e-300)) + land[cells]
        logw -= logw.max()
        self.w = np.exp(logw)
        self.w /= self.w.sum()
        if 1.0 / np.sum(self.w ** 2) < RESAMPLE_ESS * self.n:
            self._resample()
        obs = self._report_from_cloud(wall, matched=matched)
        self._provisional = False
        self._last_obs_wall = wall
        return obs


def _kernel(grid: np.ndarray, centres: np.ndarray, sigma: float) -> np.ndarray:
    """max over centres of exp(-(grid - c)^2 / 2 sigma^2), computed locally."""
    out = np.zeros_like(grid)
    reach = int(3 * sigma / GRID_S) + 1
    for c in centres:
        k = int(round(c / GRID_S))
        lo, hi = max(0, k - reach), min(grid.size, k + reach + 1)
        if hi <= lo:
            continue
        seg = grid[lo:hi]
        out[lo:hi] = np.maximum(out[lo:hi], np.exp(-0.5 * ((seg - c) / sigma) ** 2))
    return out


# --------------------------------------------------------------------------- #
# choosing an estimator
# --------------------------------------------------------------------------- #

def make_estimator(slides: list[LyricSlide], duration: float = 0.0, kind: Optional[str] = None):
    """`AcousticPosition` or `ParticlePosition`, by `AUTOLYRICS_ESTIMATOR`.

    Both estimators expose the same surface, so every harness can be run with
    either and the two compared on identical audio — which is the only honest
    way to replace one with the other.
    """
    kind = (kind or os.getenv("AUTOLYRICS_ESTIMATOR", "words")).lower()
    if kind in ("particle", "particles", "cloud"):
        return ParticlePosition(slides, duration=duration)
    from .acoustic_position import AcousticPosition
    return AcousticPosition(slides, duration=duration)
