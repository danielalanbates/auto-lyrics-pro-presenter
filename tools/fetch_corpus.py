"""Fetch the English songs of JamendoLyrics, the test corpus.

    fetch_corpus.py OUT_DIR [--no-audio]

JamendoLyrics (Durand et al., ICASSP 2023; huggingface.co/datasets/jamendolyrics/jamendolyrics)
gives word-level start times for 20 English songs across pop, rock, electronic,
hip-hop, indie, reggae, blues, metal and R&B. The annotations are MIT-licensed.
The recordings are Creative Commons tracks from Jamendo with their own terms
(see JamendoLyrics.csv); they are for local testing and are never redistributed
by this repository.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""
import csv
import io
import sys
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/main/"


def get(path: str) -> bytes:
    r = requests.get(BASE + path, timeout=60)
    r.raise_for_status()
    return r.content


def main() -> int:
    out = Path(sys.argv[1])
    audio = "--no-audio" not in sys.argv
    meta = get("JamendoLyrics.csv").decode()
    (out).mkdir(parents=True, exist_ok=True)
    (out / "JamendoLyrics.csv").write_text(meta)
    rows = [r for r in csv.DictReader(io.StringIO(meta)) if r["Language"].strip() == "English"]
    for sub in ("mp3", "lyrics", "words", "lines"):
        (out / sub).mkdir(exist_ok=True)
    names = []
    for r in rows:
        stem = Path(r["Filepath"]).stem
        names.append(r["Filepath"])
        (out / "lyrics" / f"{stem}.txt").write_bytes(get(f"lyrics/{stem}.txt"))
        (out / "words" / f"{stem}.csv").write_bytes(get(f"annotations/words/{stem}.csv"))
        (out / "lines" / f"{stem}.csv").write_bytes(get(f"annotations/lines/{stem}.csv"))
        if audio and not (out / "mp3" / r["Filepath"]).exists():
            (out / "mp3" / r["Filepath"]).write_bytes(get(f"mp3/{r['Filepath']}"))
        print(stem)
    (out / "list.txt").write_text("\n".join(names) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
