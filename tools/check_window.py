"""Is the loss in the online emissions (short window) or in the online follower?

Forced alignment over the *cached online* final frames: if this is as good as
the 20 s offline numbers, the follower is the weak part; if not, the short
window is.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np
from autolyrics import model as models
from autolyrics.text import tokenize
from bench_models import load_song, viterbi
from evalkit import cached_hops, load_truth, vocab_of

data, model_dir, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
src = sys.argv[4] if len(sys.argv) > 4 else "mix"
v = vocab_of(model_dir)
for stem in sorted(p.stem for p in (data / "mp3").glob("*.mp3")):
    if not any(n.lower() in stem.lower() for n in names):
        continue
    tr = load_truth(data, stem, source=src)
    fr = [f for _, f, _ in cached_hops(Path("cache"), model_dir, f"{src}-{stem}", tr.decode, 6.0, 0.4, 0.32)]
    emit = np.concatenate(fr)
    _, flat, truth = load_song(data, stem)
    toks, starts = [], []
    for w in flat:
        t = tokenize(w, v.index); starts.append(len(toks)); toks.extend(t)
    first = viterbi(emit, toks, v.blank)
    est = first[np.minimum(starts, len(toks) - 1)] * models.FRAME_S
    err = np.abs(est - truth)
    print(f"{stem[:36]:36} online-window frames, offline Viterbi: median {np.median(err):5.2f}s  <0.3s {np.mean(err<=0.3):4.0%}  <1s {np.mean(err<=1):4.0%}")
