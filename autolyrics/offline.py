"""Hindsight: align a whole performance after the fact.

Online tracking has to decide with no future. Once a song is over there is a
future for everything in it, and forced alignment of the recorded frames places
words to within a second for 17 of 20 test songs. AutoLyrics uses that to
*learn* the gaps between sections, which the next performance then uses to
hold slides until they are needed.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import numpy as np

from .model import FRAME_S


def first_frames(emit: np.ndarray, tokens: list[int], blank: int) -> np.ndarray:
    """CTC forced alignment: the frame at which each token is first entered.

    ``emit`` is (T, vocab) log-probabilities. Needs T of at least the token count.
    """
    n = len(tokens)
    s = 2 * n + 1
    lab = np.full(s, blank, dtype=np.int64)
    lab[1::2] = tokens
    skip_ok = np.zeros(s, dtype=bool)
    skip_ok[3::2] = np.asarray(tokens[1:]) != np.asarray(tokens[:-1])
    neg = -1e30
    v = np.full(s, neg)
    v[0] = emit[0, blank]
    v[1] = emit[0, tokens[0]]
    back = np.zeros((len(emit), s), dtype=np.int8)
    cols = np.arange(s)
    for t in range(1, len(emit)):
        c = np.stack([v, np.r_[neg, v[:-1]], np.where(skip_ok, np.r_[neg, neg, v[:-2]], neg)])
        k = c.argmax(axis=0)
        back[t] = k
        v = c[k, cols] + emit[t, lab]
    state = s - 1 if v[s - 1] > v[s - 2] else s - 2
    first = np.zeros(n, dtype=np.int64)
    for t in range(len(emit) - 1, -1, -1):
        if state % 2 == 1:
            first[state // 2] = t
        state -= int(back[t, state])
    return first


def word_onsets(emit: np.ndarray, word_first_token: list[int], tokens: list[int],
                blank: int) -> np.ndarray:
    """Seconds at which each word starts, by forced alignment."""
    first = first_frames(emit, tokens, blank)
    idx = np.minimum(np.asarray(word_first_token), len(tokens) - 1)
    return first[idx] * FRAME_S
