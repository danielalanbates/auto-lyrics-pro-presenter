"""Decide which slide should be on screen.

The rule asked for: move on as soon as the second-to-last word of the slide has
been sung. Unplanned moves (a repeat, a skip, going back to the chorus) are
followed once the belief has clearly and persistently moved there.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .aligner import Aligner, AlignerConfig
from .model import FRAME_S
from .offline import first_frames
from .song import Song, build_token_map


MAX_HISTORY = 12.5 * 60 * 20            # frames kept for learning: twenty minutes


@dataclass
class FollowerConfig:
    advance: float = 0.5        # belief needed to move to the next slide
    local: float = 0.0          # >0: advance when this share of the belief *nearby* has
                                # passed the trigger word (ignores smeared far-away belief)
    local_floor: float = 0.12   # ... and at least this much of all belief has
    jump: float = 0.85          # belief needed to jump somewhere else
    jump_hold: int = 3          # ... for this many hops in a row
    back_hold: int = 5          # going backwards needs longer
    lead_s: float = 0.0         # fire this much before the second-to-last word ends
                                # (ProPresenter's transition time, recognition delay)
    delay_lead_s: float = 1.0   # held transitions: show the slide this long before it is needed
    min_gap_s: float = 1.5      # a section hand-off with a gap shorter than this is not held


@dataclass
class Change:
    slide: int
    time: float
    reason: str                 # "next", "jump", "held", "manual"


class Follower:
    def __init__(self, song: Song, vocab, config: FollowerConfig | None = None,
                 aligner_config: AlignerConfig | None = None, gaps=None):
        self.cfg = config or FollowerConfig()
        self.song = song
        self.map = build_token_map(song, vocab.index)
        self.aligner = Aligner(self.map, vocab.blank,
                               [s.section for s in song.slides], aligner_config)
        self.gaps = gaps                    # timing.GapModel or None
        m = self.map
        n = len(song.slides)
        self.sung = [i for i in range(n) if m.slide_words[i][1] > m.slide_words[i][0]]
        self.first_tok = {}
        self.last_tok = {}
        self.trigger_word = {}
        for i in self.sung:
            a, b = m.slide_words[i]
            self.first_tok[i] = m.word_first[a]
            self.last_tok[i] = m.word_last[b - 1]
            self.trigger_word[i] = max(a, b - 2)
        self.reset()

    # -- state -----------------------------------------------------------------
    def reset(self, slide: int = 0) -> None:
        """Start (or restart after an operator's click) at ``slide``."""
        k = self._sung_at_or_after(slide)
        self.aligner.reset(self.first_tok[self.sung[k]])
        self.shown = slide
        self.pos = k                # index into self.sung of the slide on screen
        self._candidate = None
        self._count = 0
        self._held = None           # (target k, trigger time, gap)
        self._end_time = None
        self._history: list[np.ndarray] = []     # final frames, for learning once the song is over
        self._frames_kept = 0
        self.jumped = False                 # the band left the written order: nothing to learn from
        self._track = deque(maxlen=64)      # (time, most likely token) for the singing rate
        self._rate = 4.0                    # tokens per second, learned as we go

    def seed(self, slide: int) -> None:
        """The operator put ``slide`` on screen: believe the singing is somewhere in it."""
        k = self._sung_at_or_after(slide)
        i = self.sung[k]
        self.aligner.seed(self.first_tok[i], self.last_tok[i])
        self.shown, self.pos = slide, k
        self._candidate, self._count, self._held = None, 0, None

    def _sung_at_or_after(self, slide: int) -> int:
        for k, i in enumerate(self.sung):
            if i >= slide:
                return k
        return len(self.sung) - 1

    # -- per hop ---------------------------------------------------------------
    def update(self, now: float, final: np.ndarray, provisional: np.ndarray) -> list[Change]:
        al = self.aligner
        al.run(final)
        if self.gaps is not None and self._frames_kept < MAX_HISTORY and len(final):
            self._history.append(final.astype(np.float16))
            self._frames_kept += len(final)
        if len(provisional):
            snap = al.snapshot()
            al.run(provisional)
            dist = al.reached_distribution()
            al.restore(snap)
        else:
            dist = al.reached_distribution()
        self.cum = np.r_[0.0, np.cumsum(dist)]
        self._learn_rate(now, dist)
        changes: list[Change] = []
        if self._held is not None:
            self._release_held(now, changes)
        else:
            while self._advance(now, changes):
                pass
        self._consider_jump(now, changes)
        return changes

    def mass(self, lo: int, hi: int) -> float:
        """P(the latest token reached is between lo and hi inclusive)."""
        if hi < lo:
            return 0.0
        return float(self.cum[hi + 2] - self.cum[lo + 1])

    def _learn_rate(self, now: float, dist: np.ndarray) -> None:
        tok = int(np.argmax(dist)) - 1
        if tok < 0:
            return
        self._track.append((now, tok))
        old = [(t, k) for t, k in self._track if now - t >= 4.0]
        if old and self._track[-1][1] > old[-1][1]:
            t0, k0 = old[-1]
            rate = (self._track[-1][1] - k0) / max(now - t0, 1e-6)
            self._rate = float(np.clip(0.8 * self._rate + 0.2 * rate, 1.5, 8.0))

    def _trigger_token(self, k: int) -> int:
        i = self.sung[k]
        w = self.trigger_word[i]
        tok = self.map.word_last[w]
        if self.cfg.lead_s > 0:
            tok -= int(round(self._rate * self.cfg.lead_s))
        return max(tok, self.first_tok[i])

    def _advance(self, now: float, changes: list[Change]) -> bool:
        k = self.pos
        if k >= len(self.sung):
            return False
        i = self.sung[k]
        end = (self.last_tok[self.sung[k + 1]] if k + 1 < len(self.sung)
               else self.last_tok[i])
        target = self.mass(self._trigger_token(k), end)
        if self.cfg.local > 0:
            lo = self.first_tok[self.sung[max(k - 1, 0)]]
            hi = self.last_tok[self.sung[min(k + 2, len(self.sung) - 1)]]
            near = self.mass(lo, hi)
            if not (target >= self.cfg.local_floor and near > 0 and target / near >= self.cfg.local):
                return False
        elif target < self.cfg.advance:
            return False
        if k + 1 >= len(self.sung):
            return False
        gap = self._gap(i, self.sung[k + 1])
        if gap is not None and gap >= self.cfg.min_gap_s:
            self._held = (k + 1, now, gap)
            self._end_time = None
            self._release_held(now, changes)
            return False
        self._show(k + 1, now, "next", changes)
        return True

    def _gap(self, a: int, b: int):
        if self.gaps is None:
            return None
        sa, sb = self.song.slides[a].section, self.song.slides[b].section
        if sa == sb:
            return None
        return self.gaps.expected(self.song.name, sa, sb)

    def _release_held(self, now: float, changes: list[Change]) -> None:
        k, _, gap = self._held
        prev = self.sung[k - 1]
        nxt = self.sung[k]
        # the next section has started: no more waiting
        if self.mass(self.first_tok[nxt], self.last_tok[nxt]) >= self.cfg.advance:
            self._held = None
            self._show(k, now, "held", changes)
            return
        # the last word of the section is done once the belief has reached it or gone past it
        if self._end_time is None and self.mass(
                self.last_tok[prev], self.last_tok[nxt]) >= self.cfg.advance:
            self._end_time = now
        if self._end_time is not None and now >= (
                self._end_time + gap - self.cfg.delay_lead_s - self.cfg.lead_s):
            self._held = None
            self._show(k, now, "held", changes)

    def learn(self) -> int:
        """Once the song is over: align the whole recording and remember each section gap.

        Returns the number of hand-offs learned. Does nothing if the band left the written
        order (the plan is then not what was played) or the song was not followed to the end.
        """
        if self.gaps is None or self.jumped or not self._history or self.pos < len(self.sung) - 1:
            return 0
        m = self.map
        emit = np.concatenate(self._history).astype(np.float32)
        if len(emit) < 1.2 * len(m.tokens):
            return 0
        at = first_frames(emit, m.tokens, self.aligner.blank) * FRAME_S    # when each token is sung
        learned = 0
        for a, b in zip(self.sung, self.sung[1:]):
            sa, sb = self.song.slides[a].section, self.song.slides[b].section
            if sa == sb:
                continue
            # from the last word of one section to the first word of the next
            gap = float(at[m.word_first[m.slide_words[b][0]]] - at[m.word_last[m.slide_words[a][1] - 1]])
            self.gaps.observe(self.song.name, sa, sb, gap)
            learned += 1
        self._history, self._frames_kept = [], 0
        return learned

    def _consider_jump(self, now: float, changes: list[Change]) -> None:
        cfg = self.cfg
        best, best_mass = None, 0.0
        for k, i in enumerate(self.sung):
            lo, hi = self.first_tok[i], self.last_tok[i]
            if k == self.pos - 1:
                # We leave a slide before its last word is done, so belief resting
                # on its end is normal. Only a *restart* of it is a repeat.
                hi = lo + (hi - lo) // 2
            m = self.mass(lo, hi)
            if m > best_mass:
                best, best_mass = k, m
        # where the singing legitimately is: the slide on screen or the one about to be entered
        near = {self.pos, self.pos + 1}
        if self._held is not None:
            near = {self.pos, self._held[0]}
        if best is None or best_mass < cfg.jump or best in near:
            self._candidate, self._count = None, 0
            return
        if best == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = best, 1
        need = cfg.back_hold if best < self.pos else cfg.jump_hold
        if self._count < need:
            return
        self._held = None
        self._candidate, self._count = None, 0
        past = self.mass(self._trigger_token(best), self.last_tok[self.sung[best]])
        if past > 0.5 * best_mass and best + 1 < len(self.sung):
            best += 1
        self._show(best, now, "jump", changes)

    def _show(self, k: int, now: float, reason: str, changes: list[Change]) -> None:
        self.pos = k
        self.shown = self.sung[k]
        if reason == "jump":
            self.jumped = True
        changes.append(Change(self.shown, now, reason))

    def current_word(self) -> int:
        """Most likely word number reached, -1 before the first."""
        d = np.diff(self.cum)
        t = int(np.argmax(d)) - 1
        return -1 if t < 0 else self.map.token_word[t]
