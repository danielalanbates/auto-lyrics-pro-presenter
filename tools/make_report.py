"""Turn the evaluation outputs in results/ into the per-song table in docs/RESULTS.md.

    make_report.py RESULTS_DIR JAMENDO_DIR > docs/RESULTS.md

Inputs (produced by the tools named in docs/TESTING.md): align-parakeet110m.json (bench_models),
check_window_mix.log (check_window), final_mix.json / final_vocals.json / final_gaps.json (eval_follow).

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""
import csv
import json
import re
import sys
from pathlib import Path

res, data = Path(sys.argv[1]), Path(sys.argv[2])
genre = {Path(r["Filepath"]).stem: r["Genre"] for r in csv.DictReader(open(data / "JamendoLyrics.csv"))}
off = {r["song"]: r for r in json.load(open(res / "align-parakeet110m.json"))}
win = {}
for line in open(res / "check_window_mix.log"):
    m = re.match(r"(\S+)\s+online-window.*<1s\s+(\d+)%", line)
    if m:
        win[m.group(1)] = int(m.group(2))


def load(name):
    p = res / name
    return {r["song"]: r for r in json.load(open(p))} if p.exists() else {}


mix, voc, gaps = load("final_mix.json"), load("final_vocals.json"), load("final_gaps.json")


def cell(r):
    return f"{r['ok']}/{r['total']}" if r else "n/a"


rows = sorted(mix, key=lambda s: -mix[s]["ok"] / max(1, mix[s]["total"]))
print("| Song | Genre | Hindsight alignment, words within 1 s | Live follower, full mix | Live follower, vocal stem | Words on screen (mix) |")
print("|---|---|---|---|---|---|")
for s in rows:
    name = re.sub(r"\s+", " ", s.replace("_-_", " - ").replace("_", " ")).strip()
    print(f"| {name} | {genre.get(s, '')} | {win.get(s, '')}% | {cell(mix[s])} | {cell(voc.get(s))} | {mix[s]['words_on_screen']:.0%} |")


def tot(d):
    ok, n = sum(r["ok"] for r in d.values()), sum(r["total"] for r in d.values())
    return ok, n


ok, n = tot(mix)
print(f"| **All {len(mix)} songs** | | | **{ok}/{n} = {ok / n:.1%}** | | |")
