"""Shared test material: songs with hand-timed words, fed to the live pipeline.

No sound is ever played: audio files are decoded and pushed into the same
``Emitter`` the application feeds from the microphone, and the clock is the
audio's own.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from autolyrics import model as models  # noqa: E402
from autolyrics.emitter import Emitter  # noqa: E402
from autolyrics.features import SR  # noqa: E402
from autolyrics.song import Slide, Song  # noqa: E402
from autolyrics.text import words  # noqa: E402
from bench_models import decode  # noqa: E402


@dataclass
class TruthSong:
    stem: str
    song: Song
    onsets: np.ndarray          # true start of every word, in performance order
    slide_of_word: list[int]
    audio: Path
    source: str = "mix"

    def decode(self) -> np.ndarray:
        if self.source == "vocals":
            return decode(self.audio.parent.parent / "vocals" / (self.audio.stem + ".flac"))
        return decode(self.audio)


def load_truth(data: Path, stem: str, lines_per_slide: int = 2, source: str = "mix") -> TruthSong:
    """Slides of two lines inside each stanza, the way a church deck is built."""
    raw = (data / "lyrics" / f"{stem}.txt").read_text()
    stanzas, cur = [], []
    for line in raw.split("\n") + [""]:
        if words(line):
            cur.append(line.strip())
        elif cur:
            stanzas.append(cur)
            cur = []
    keys = [" ".join(w for l in s for w in words(l)) for s in stanzas]
    names, verse, seen = [], 0, {}
    for k in keys:
        if keys.count(k) > 1:
            names.append(seen.setdefault(k, "Chorus" + (f" {len(seen) + 1}" if seen else "")))
        else:
            verse += 1
            names.append(f"Verse {verse}")
    slides, slide_of_word = [], []
    for name, stanza in zip(names, stanzas):
        for i in range(0, len(stanza), lines_per_slide):
            block = stanza[i:i + lines_per_slide]
            slide_of_word += [len(slides)] * sum(len(words(l)) for l in block)
            slides.append(Slide("\n".join(block), name, len(slides)))
    with open(data / "words" / f"{stem}.csv") as f:
        onsets = np.array([float(r["word_start"]) for r in csv.DictReader(f)])
    assert len(onsets) == len(slide_of_word), stem
    return TruthSong(stem, Song(stem, slides), onsets, slide_of_word,
                     data / "mp3" / f"{stem}.mp3", source)


def hops(model, audio: np.ndarray, window: float, margin: float, hop: float):
    emitter = Emitter(model, window_s=window, margin_s=margin, hop_s=hop)
    # a moment of room before and after, as there is in any live service
    audio = np.concatenate([audio, np.zeros(SR * 2, dtype=np.float32)])
    step = SR // 10
    for i in range(0, len(audio), step):
        yield from emitter.push(audio[i:i + step])


def cached_hops(cache: Path, model_dir: str, key: str, audio_fn, window: float,
                margin: float, hop: float):
    """Frames for one performance, computed once per acoustic setting."""
    tag = f"{Path(model_dir).name}-w{window}-m{margin}-h{hop}"
    path = cache / tag / f"{hashlib.sha1(key.encode()).hexdigest()[:10]}-{key[:60]}.npz"
    if path.exists():
        z = np.load(path)
        fi, pi = 0, 0
        for now, nf, np_ in zip(z["now"], z["nf"], z["np"]):
            yield (float(now), z["final"][fi:fi + nf].astype(np.float32),
                   z["prov"][pi:pi + np_].astype(np.float32))
            fi, pi = fi + nf, pi + np_
        return
    model = models.load(model_dir, threads=4)
    now, nf, npr, fin, prov = [], [], [], [], []
    for t, f, p in hops(model, audio_fn(), window, margin, hop):
        now.append(t)
        nf.append(len(f))
        npr.append(len(p))
        fin.append(f.astype(np.float16))
        prov.append(p.astype(np.float16))
        yield t, f, p
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, now=np.array(now), nf=np.array(nf), np=np.array(npr),
             final=np.concatenate(fin), prov=np.concatenate(prov))
    tmp.rename(path)


def vocab_of(model_dir: str):
    return models.Vocabulary(models._read_vocab(Path(model_dir)))
