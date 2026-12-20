"""Which acoustic model lines sung lyrics up best?

Offline forced alignment (Viterbi) of each song's full lyric sheet against its
audio, scored against hand-made word onsets (JamendoLyrics). This measures the
model alone, with no streaming or follower logic involved.

    python tools/bench_models.py DATA_DIR MODEL_DIR [MODEL_DIR ...]

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autolyrics import model as models  # noqa: E402
from autolyrics.text import tokenize, words  # noqa: E402


def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def emissions(m, audio: np.ndarray, window: float = 20.0, edge: float = 3.0) -> np.ndarray:
    if m.streaming:
        return m.logprobs(audio)
    fr = models.FRAME_S
    keep = window - 2 * edge
    total = int(len(audio) / 16000 / fr)
    out = np.full((total, m.vocab.size), np.log(1e-10), dtype=np.float32)
    start = 0.0
    while start * 1.0 < len(audio) / 16000:
        a = max(0.0, start - edge)
        chunk = audio[int(a * 16000): int((a + window) * 16000)]
        lp = m.logprobs(chunk)
        i0 = int(round(start / fr))
        off = int(round((start - a) / fr))
        n = min(int(round(keep / fr)), total - i0, len(lp) - off)
        if n > 0:
            out[i0:i0 + n] = lp[off:off + n]
        start += keep
    return out


def viterbi(emit: np.ndarray, tokens: list[int], blank: int) -> np.ndarray:
    """Frame at which each token is first entered."""
    n = len(tokens)
    s = 2 * n + 1
    lab = np.full(s, blank, dtype=np.int64)
    lab[1::2] = tokens
    skip_ok = np.zeros(s, dtype=bool)
    skip_ok[3::2] = np.array(tokens[1:]) != np.array(tokens[:-1])
    v = np.full(s, -1e30)
    v[0] = emit[0, blank]
    v[1] = emit[0, tokens[0]]
    back = np.zeros((len(emit), s), dtype=np.int8)
    for t in range(1, len(emit)):
        c = np.stack([v, np.r_[-1e30, v[:-1]], np.where(skip_ok, np.r_[-1e30, -1e30, v[:-2]], -1e30)])
        k = c.argmax(axis=0)
        back[t] = k
        v = c[k, np.arange(s)] + emit[t, lab]
    state = s - 1 if v[s - 1] > v[s - 2] else s - 2
    first = np.zeros(n, dtype=np.int64)
    for t in range(len(emit) - 1, -1, -1):
        if state % 2 == 1:
            first[state // 2] = t
        state -= int(back[t, state])
    return first


def load_song(data: Path, stem: str):
    lines = [words(l) for l in (data / "lyrics" / f"{stem}.txt").read_text().splitlines()]
    lines = [l for l in lines if l]
    flat = [w for l in lines for w in l]
    with open(data / "words" / f"{stem}.csv") as f:
        onsets = [float(r["word_start"]) for r in csv.DictReader(f)]
    assert len(onsets) == len(flat), stem
    return lines, flat, np.array(onsets)


def main() -> int:
    data = Path(sys.argv[1])
    stems = sorted(p.stem for p in (data / "mp3").glob("*.mp3"))
    if "--only" in sys.argv:
        keys = sys.argv[sys.argv.index("--only") + 1].lower().split(",")
        stems = [s for s in stems if any(k in s.lower() for k in keys)]
    if "--source" in sys.argv:
        pass
    if "--songs" in sys.argv:
        stems = stems[: int(sys.argv[sys.argv.index("--songs") + 1])]
    dirs = [a for a in sys.argv[2:] if Path(a).is_dir() and not a.startswith("--")]
    for d in dirs:
        m = models.load(d, threads=4)
        rows, audio_s, spent = [], 0.0, 0.0
        for stem in stems:
            _, flat, truth = load_song(data, stem)
            audio = decode(data / "mp3" / f"{stem}.mp3")
            t0 = time.time()
            emit = emissions(m, audio)
            spent += time.time() - t0
            audio_s += len(audio) / 16000
            toks, starts = [], []
            for w in flat:
                t = tokenize(w, m.vocab.index)
                starts.append(len(toks))
                toks.extend(t)
            first = viterbi(emit, toks, m.vocab.blank)
            est = first[np.minimum(starts, len(toks) - 1)] * models.FRAME_S
            err = est - truth
            rows.append({"song": stem, "median_abs": float(np.median(np.abs(err))),
                         "within_0.3": float(np.mean(np.abs(err) <= 0.3)),
                         "within_1": float(np.mean(np.abs(err) <= 1.0)),
                         "bias": float(np.median(err))})
            r = rows[-1]
            print(f"  {stem[:38]:38} med {r['median_abs']:6.2f}s  <0.3s {r['within_0.3']:4.0%}"
                  f"  <1s {r['within_1']:4.0%}  bias {r['bias']:+.2f}", flush=True)
        print(f"{m.name}: median-of-medians {np.median([r['median_abs'] for r in rows]):.2f}s, "
              f"<0.3s {np.mean([r['within_0.3'] for r in rows]):.0%}, "
              f"<1s {np.mean([r['within_1'] for r in rows]):.0%}, "
              f"compute {spent / audio_s:.3f}x realtime", flush=True)
        out = data.parent / "results"
        out.mkdir(exist_ok=True)
        (out / f"align-{m.name}.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
