"""Online "where in the lyrics are we?" tracker.

A hidden Markov model over the song's token sequence, fed one acoustic frame at
a time. The states are the CTC topology (blank, token, blank, token, ...), so
the model's frame probabilities plug straight in. Extra, unlikely transitions
let the belief move to the start of any slide or line, which is how a repeated
chorus, a skipped verse or a tag is followed.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import FRAME_S
from .song import TokenMap


@dataclass
class AlignerConfig:
    floor: float = 5e-2         # most forgiving emission floor (loud, clearly sung frames)
    floor_min: float = 1e-4     # floor when the model hears nothing: no drifting in silence
    floor_gain: float = 0.3     # floor = floor_min + gain * (1 - P(blank)), capped at floor
    filler: float = 0.02        # non-lyric sound absorbed between slides
    jump_slide: float = 1e-6    # per-frame probability of restarting at a slide
    jump_line: float = 2e-7     # ... at a line
    jump_section: float = 4e-6  # ... at the first slide of a section
    leak: float = 3e-3          # per-frame chance of skipping ahead over words nobody hears
    leak_span: int = 40         # ... by up to this many tokens
    act_ref: float = 0.12       # smoothed "how much is being sung" at which drift is fully on
    act_tau: float = 0.3        # ... smoothed over this many seconds (short: drift must stop at once)
    advance: float = 1.0        # weight of moving to the next token
    stay: float = 0.6           # weight of holding the current token: <1 is time pressure,
                                # so waiting for a word nobody can hear is not free
    viterbi: float = 0.0        # 0 = sum paths, 1 = best path only
    temperature: float = 1.0    # >1 flattens an over-confident model


class Aligner:
    def __init__(self, tmap: TokenMap, blank: int, sections: list[str],
                 config: AlignerConfig | None = None):
        self.cfg = config or AlignerConfig()
        self.map = tmap
        n = tmap.n
        if n == 0:
            raise ValueError("song has no sung words")
        self.blank = blank
        tok = np.asarray(tmap.tokens, dtype=np.int64)
        self.tok = tok
        self.same = np.r_[True, tok[1:] == tok[:-1]]    # needs a blank between
        # Token each state has reached: S_k -> k, B_k -> k-1.
        self.reached = np.empty(2 * n + 1, dtype=np.int64)
        self.reached[1::2] = np.arange(n)
        self.reached[0::2] = np.arange(n + 1) - 1

        slide_starts = [tmap.word_first[a] for a, b in tmap.slide_words if b > a]
        self.slide_blank = np.zeros(n + 1, dtype=bool)
        self.slide_blank[slide_starts] = True
        self.slide_blank[n] = True

        jump = np.zeros(n + 1)
        for t in tmap.line_starts:
            jump[t] = self.cfg.jump_line
        prev = None
        for s, (a, b) in enumerate(tmap.slide_words):
            if b <= a:
                continue
            section = sections[s] if s < len(sections) else ""
            jump[tmap.word_first[a]] = (
                self.cfg.jump_section if section != prev else self.cfg.jump_slide)
            prev = section
        self.jump = jump
        self.reset()

    def reset(self, token: int = 0) -> None:
        """Start over, believing we are just before ``token``."""
        n = self.map.n
        self.blank_p = np.zeros(n + 1)
        self.tok_p = np.zeros(n)
        self.act = 0.0
        token = max(0, min(int(token), n))
        self.blank_p[token] = 1.0

    def seed(self, token_lo: int, token_hi: int) -> None:
        """Believe we are somewhere in ``[token_lo, token_hi]`` (an operator's click)."""
        n = self.map.n
        lo, hi = max(0, token_lo), min(n, max(token_lo, token_hi))
        self.blank_p = np.zeros(n + 1)
        self.tok_p = np.zeros(n)
        self.blank_p[lo:hi + 1] = 1.0
        self.tok_p[lo:hi] = 1.0
        total = self.blank_p.sum() + self.tok_p.sum()
        self.blank_p /= total
        self.tok_p /= total

    def step(self, frame_logp: np.ndarray) -> None:
        """Advance the belief by one acoustic frame (log-probabilities)."""
        cfg = self.cfg
        p = np.exp(frame_logp / cfg.temperature)
        p_blank = float(p[self.blank])
        # Forgive a mis-heard word only where something is being sung. In silence
        # or an instrumental a generous floor lets the belief drift forward word
        # by word, so by the time the singing starts it is already lost.
        floor = min(cfg.floor, cfg.floor_min + cfg.floor_gain * (1.0 - p_blank))
        # Time pressure and skipping ahead only make sense while someone is singing.
        # In a silence or an instrumental break they would walk the belief into the
        # next verse, so they are scaled by a smoothed measure of sound that is not blank.
        self.act += (1.0 - p_blank - self.act) * (FRAME_S / cfg.act_tau)
        g = min(1.0, max(0.0, self.act / cfg.act_ref))
        stay = 1.0 - (1.0 - cfg.stay) * g
        emit_tok = np.maximum(p[self.tok], floor)
        emit_blank = np.full(self.map.n + 1, max(p_blank, floor))
        emit_blank[self.slide_blank] = max(p_blank + cfg.filler * (1.0 - p_blank), floor)

        b, t = self.blank_p, self.tok_p
        from_prev_tok = np.zeros_like(b)
        from_prev_tok[1:] = t
        from_blank = b[:-1]
        direct = np.zeros_like(t)
        direct[1:] = t[:-1]
        direct[self.same] = 0.0

        summed_tok = stay * t + cfg.advance * (from_blank + direct)
        summed_blank = stay * b + cfg.advance * from_prev_tok
        if cfg.viterbi:
            best_tok = np.maximum(stay * t, cfg.advance * np.maximum(from_blank, direct))
            best_blank = np.maximum(stay * b, cfg.advance * from_prev_tok)
            new_tok = (1 - cfg.viterbi) * summed_tok + cfg.viterbi * best_tok
            new_blank = (1 - cfg.viterbi) * summed_blank + cfg.viterbi * best_blank
        else:
            new_tok, new_blank = summed_tok, summed_blank

        total = new_tok.sum() + new_blank.sum()
        new_blank = new_blank + total * self.jump
        if cfg.leak > 0 and g > 0:
            # Mass may skip ahead 2..span+1 positions: a garbled phrase, an ad-lib or a
            # word the model never hears must not strand the belief behind the singer.
            n = self.map.n
            at = new_blank.copy()
            at[:n] += new_tok
            c = np.cumsum(at)
            span = int(cfg.leak_span)
            ahead = np.zeros_like(at)
            hi = c[: n + 1 - 2]                       # sources 0..j-2
            lo = np.r_[np.zeros(span), c][: len(hi)]  # sources < j-span-1
            ahead[2:] = hi - lo
            new_blank = new_blank + (g * cfg.leak / span) * ahead

        new_tok = new_tok * emit_tok
        new_blank = new_blank * emit_blank
        norm = new_tok.sum() + new_blank.sum()
        if not np.isfinite(norm) or norm <= 0:
            return
        self.tok_p = new_tok / norm
        self.blank_p = new_blank / norm

    def run(self, frames: np.ndarray) -> None:
        for f in frames:
            self.step(f)

    def snapshot(self):
        return self.blank_p.copy(), self.tok_p.copy(), self.act

    def restore(self, snap) -> None:
        self.blank_p, self.tok_p, self.act = snap[0].copy(), snap[1].copy(), snap[2]

    def reached_distribution(self) -> np.ndarray:
        """Probability that the latest token reached is k, for k = -1 .. n-1.

        Element 0 is "nothing sung yet", element k+1 is token k.
        """
        out = self.blank_p.copy()       # B_k reached token k-1 -> element k
        out[1:] += self.tok_p           # S_k reached token k   -> element k+1
        return out
