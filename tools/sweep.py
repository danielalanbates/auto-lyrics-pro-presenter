"""Replay cached frames under several tracker settings.
    python tools/sweep.py DATA MODEL "k=v k=v" "k=v" ... [--songs N]"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_follow import parse_sets, run_one, summarise

def main():
    args = sys.argv[1:]
    n = None
    if "--songs" in args:
        i = args.index("--songs"); n = int(args[i+1]); del args[i:i+2]
    acoustic = (6.0, 0.4, 0.32)
    if "--acoustic" in args:
        i = args.index("--acoustic"); acoustic = tuple(float(x) for x in args[i+1].split(",")); del args[i:i+2]
    source = "mix"
    if "--source" in args:
        i = args.index("--source"); source = args[i+1]; del args[i:i+2]
    only = None
    if "--only" in args:
        i = args.index("--only"); only = args[i+1].split(","); del args[i:i+2]
    data, model, settings = args[0], args[1], args[2:] or [""]
    stems = sorted(p.stem for p in (Path(data)/'mp3').glob('*.mp3'))
    if source == 'vocals':
        stems = [s for s in stems if (Path(data)/'vocals'/(s+'.flac')).exists()]
    if only:
        stems = [s for s in stems if any(o.lower() in s.lower() for o in only)]
    stems = stems[:n]
    cache = str(Path(data).resolve().parent/'cache')
    with ProcessPoolExecutor(int(__import__('os').environ.get('JOBS', 3))) as ex:
        for s in settings:
            fcfg, acfg = parse_sets(s.split())
            rows = list(ex.map(run_one, [(data, model, st, cache, acoustic, fcfg, acfg, source) for st in stems]))
            t = summarise(rows)
            print(f"{s or 'default':70} acc {t['accuracy']:.1%} early {t['early']:3} late {t['late']:3} miss {t['missed']:3} spur {t['spurious']:3} words {t['words_on_screen']:.1%} perfect {t['perfect_songs']}/{t['songs']} gapexp {t.get('gap_exposure_median',float('nan')):.1f}s lag {t.get('lag_median',0):+.2f}/{t.get('lag_p90',0):+.2f}", flush=True)
if __name__ == "__main__":
    main()
