"""Print what the tracker believes over time:  python tools/trace.py DATA MODEL NAME T0 T1"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evalkit import cached_hops, load_truth, vocab_of
from eval_follow import parse_sets
from autolyrics.follower import Follower, FollowerConfig
from autolyrics.aligner import AlignerConfig

import os
SRC = os.environ.get('SRC','mix')
data, model, name, t0, t1 = sys.argv[1:6]
fcfg, acfg = parse_sets(sys.argv[6:])
stem = next(p.stem for p in sorted((Path(data)/'mp3').glob('*.mp3')) if name.lower() in p.stem.lower())
tr = load_truth(Path(data), stem, source=SRC)
f = Follower(tr.song, vocab_of(model), FollowerConfig(**fcfg), AlignerConfig(**acfg))
for now, fin, prov in cached_hops(Path(data).parent/'cache', model, stem, tr.decode, 6.0, 0.4, 0.32):
    ch = f.update(now, fin, prov)
    if float(t0) <= now <= float(t1):
        ms = sorted(((f.mass(f.first_tok[i], f.last_tok[i]), i) for i in f.sung), reverse=True)[:3]
        tw = next((k for k, o in enumerate(tr.onsets) if o > now), len(tr.onsets)) - 1
        w = f.current_word()
        print(f"{now:7.2f} shown {f.shown:2} true s{tr.slide_of_word[max(tw,0)]:2} w{tw:3} est w{w:3} {f.map.words[w] if w>=0 else '-':10} "
              + " ".join(f"{i}:{m:.2f}" for m, i in ms) + ("  <<" + ",".join(f"{c.reason}->{c.slide}" for c in ch) if ch else ""))
