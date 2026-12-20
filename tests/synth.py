"""Synthetic acoustics for tests: a tiny vocabulary and frames that "sing" a song."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autolyrics.model import Vocabulary  # noqa: E402
from autolyrics.song import Slide, Song  # noqa: E402
from autolyrics.text import tokenize, words  # noqa: E402

LETTERS = "abcdefghijklmnopqrstuvwxyz'"
PIECES = ["<unk>"] + [c for c in LETTERS] + ["▁" + c for c in LETTERS] + ["<blk>"]


def vocab() -> Vocabulary:
    return Vocabulary(PIECES)


def song(*slides, sections=None, name="Test") -> Song:
    secs = sections or [""] * len(slides)
    return Song(name, [Slide(t, s, i) for i, (t, s) in enumerate(zip(slides, secs))])


def blank_frames(v, n, p=0.97):
    out = np.full((n, v.size), np.log((1 - p) / (v.size - 1)), dtype=np.float32)
    out[:, v.blank] = np.log(p)
    return out


def sing(v, text, per_word=0.5, noise=False, rng=None):
    """Frames for one stretch of lyrics: each token one 80 ms frame, then blanks."""
    frames = []
    for w in words(text):
        toks = tokenize(w, v.index)
        n_frames = max(int(round(per_word / 0.08)), 2 * len(toks))
        f = blank_frames(v, n_frames)
        for k, t in enumerate(toks):
            f[2 * k, :] = np.log(0.01 / (v.size - 1))
            f[2 * k, t] = np.log(0.95)
        frames.append(f)
    return np.concatenate(frames) if frames else blank_frames(v, 0)


def hops(frames, per_hop=4):
    """Hand frames over the way the emitter does: (time, final, provisional)."""
    for i in range(0, len(frames), per_hop):
        chunk = frames[i:i + per_hop]
        yield (i + len(chunk)) * 0.08, chunk, frames[:0]
