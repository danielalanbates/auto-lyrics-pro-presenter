"""Ground truth from the church's own band: the 2026-08-23 church worship set.

The recording is the HyperDeck's room mix of a real Sunday — a real band, a
real congregation, the studio lyrics on the deck — cut to the worship set and
downsampled to 16 kHz mono (workspace/hyperdeck/church-2026-08-23-set.16k.wav).
Three songs, played in a row with no gaps a file-per-song harness would have.

This script turns it into test material the rest of the repo can score against:

  1. splits the set into its songs (transcript + energy, see `boundaries`) and
     writes workspace/church-set/<slug>.16k.wav
  2. transcribes each song with base.en AND distil-small.en (whole file, word
     timestamps) and caches both
  3. aligns the studio lines (LRCLIB, the way tests/cover_replay picks them)
     to the words with tests/word_align — every singing of every line, in the
     band's order, with the second-to-last word's time — and writes
     workspace/church-set/<slug>.json plus a human-readable <slug>.audit.txt
  4. where the church's own .pro deck exists, maps every occurrence to the
     deck slide carrying those words
  5. runs today's listening follower over each song (tests/cover_replay's
     hear/follow/score, distil-small.en, hop 3 s, buffer 12 s) against the
     truth → workspace/church-set/baseline.json. This is the number the
     estimator rewrite has to beat.

    python -m tests.church_set                 # everything, cached where possible
    python -m tests.church_set --no-baseline   # stop after the truth files
    python -m tests.church_set --realign       # redo step 3+ from cached words

No audio is played. Whisper runs on files only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from loguru import logger  # noqa: E402

from src.lyrics_source import FetchedLyrics, LyricSlide, to_slides  # noqa: E402
from tests.word_align import (  # noqa: E402
    AlignResult, HeardWord, Occurrence, align, audit_lines, heard_from_json,
    heard_to_json, line_words, norm_word, occurrence_to_json, transcribe_words)

ROOT = Path(__file__).resolve().parents[1]
HYPERDECK = ROOT / "workspace" / "hyperdeck"
SET_WAV = HYPERDECK / "church-2026-08-23-set.16k.wav"
SET_WORDS = HYPERDECK / "church-2026-08-23-set.words.json"
OUT = ROOT / "workspace" / "church-set"
SAMPLE_RATE = 16000
MODELS = ("base.en", "distil-small.en")
# The church's own ProPresenter library (the real .pro decks). Its location is
# personal to this installation, so it is read from AUTOLYRICS_PRO_LIBRARY or
# from a gitignored `private/pro-library` symlink at the repo root.
PRO_LIBRARY = Path(os.getenv("AUTOLYRICS_PRO_LIBRARY", str(ROOT / "private" / "pro-library")))

# The set, in the order it was sung. Titles/artists are what LRCLIB is asked
# for; the church deck name is the file in the worship library (None where
# the church has no deck of its own for the song).
SONGS = [
    {"slug": "great-things", "title": "Great Things", "artist": "Phil Wickham",
     "pro": "GREAT THINGS.pro"},
    {"slug": "trust-in-god", "title": "Trust In God", "artist": "Elevation Worship",
     "pro": None},
    {"slug": "how-great-is-our-god", "title": "How Great Is Our God", "artist": "Chris Tomlin",
     "pro": "HOW GREAT IS OUR GOD.pro"},
]

# --- segmentation ---------------------------------------------------------- #
# A song's occurrences form one run when consecutive ones are closer than
# this. The longest quiet stretch inside a song on this set is the Trust In
# God vamp: 33 s between "He will never fail" (590 s) and the next "I trust
# in God" (623 s). Between songs: 42 s (Great Things → Trust In God).
RUN_MAX_GAP_S = 40.0
# A weak occurrence hanging off the edge of a run this far from its neighbour
# is not the song starting early, it is the pastor quoting the chorus: "we
# serve a great God who does great things" fitted a chorus line at 10 s,
# 24 s before the first sung line, at confidence 0.51.
EDGE_TRIM_GAP_S = 15.0
EDGE_TRIM_CONF = 0.7
# Where to look for the seam between songs: after the last word heard at
# least this long before the next song's first located line — the line
# before it may have been sung and simply mis-heard ("This word shed our
# King" for "Come let us worship our King", 4 s before the first hit).
SEAM_WORD_MARGIN_S = 8.0
# The seam itself is the quietest second in that window (the pastor praying
# between songs, the beat of silence before a count-in); with no window to
# search — Trust In God ran straight into How Great Is Our God, 0.8 s between
# the last "My Savior" and the first "How great" — the midpoint.
SEAM_BLOCK_S = 1.0
SEAM_MIN_WINDOW_S = 2.0

# --- baseline -------------------------------------------------------------- #
BASELINE_MODEL = "distil-small.en"
BASELINE_HOP_S = 3.0
BASELINE_BUFFER_S = 12.0


def slug_paths(slug: str) -> dict[str, Path]:
    return {
        "wav": OUT / f"{slug}.16k.wav",
        "json": OUT / f"{slug}.json",
        "audit": OUT / f"{slug}.audit.txt",
        **{f"words:{m}": OUT / f"{slug}.{m}.words.json" for m in MODELS},
    }


# --------------------------------------------------------------------------- #
# studio lyrics
# --------------------------------------------------------------------------- #

def studio_for(song: dict, live_duration: float) -> FetchedLyrics:
    from tests.cover_replay import studio_lyrics
    got = studio_lyrics(song["title"], song["artist"], live_duration)
    if got is None or not got.synced:
        raise SystemExit(f"no studio lyrics on LRCLIB for {song['title']}")
    return got


# --------------------------------------------------------------------------- #
# 1. split the set
# --------------------------------------------------------------------------- #

def _runs(occs: list[Occurrence]) -> list[list[Occurrence]]:
    runs: list[list[Occurrence]] = []
    for o in sorted(occs, key=lambda o: o.start_s):
        if runs and o.start_s - runs[-1][-1].start_s <= RUN_MAX_GAP_S:
            runs[-1].append(o)
        else:
            runs.append([o])
    return runs


def song_run(occs: list[Occurrence]) -> list[Occurrence]:
    """The run of occurrences that is the song: the one explaining most words,
    with weak, isolated edge occurrences trimmed."""
    runs = _runs(occs)
    if not runs:
        return []
    run = max(runs, key=lambda r: sum(o.explained for o in r))
    while len(run) > 1 and run[0].confidence < EDGE_TRIM_CONF \
            and run[1].start_s - run[0].start_s > EDGE_TRIM_GAP_S:
        run = run[1:]
    while len(run) > 1 and run[-1].confidence < EDGE_TRIM_CONF \
            and run[-1].start_s - run[-2].start_s > EDGE_TRIM_GAP_S:
        run = run[:-1]
    return run


def rms_blocks(audio: np.ndarray, block_s: float = SEAM_BLOCK_S) -> np.ndarray:
    n = int(block_s * SAMPLE_RATE)
    k = len(audio) // n
    a = audio[:k * n].reshape(k, n)
    return np.sqrt(np.mean(a * a, axis=1))


def seam(audio: np.ndarray, rms: np.ndarray, lo: float, hi: float) -> float:
    """The quietest second in [lo, hi], or the midpoint if there is no room."""
    if hi - lo < SEAM_MIN_WINDOW_S:
        return round((lo + hi) / 2, 2)
    a, b = int(lo / SEAM_BLOCK_S), int(hi / SEAM_BLOCK_S)
    k = a + int(np.argmin(rms[a:b]))
    return round(k * SEAM_BLOCK_S, 2)


def boundaries(set_words: list[HeardWord], audio: np.ndarray,
               studios: list[FetchedLyrics]) -> list[tuple[float, float, list[Occurrence]]]:
    """(start, end, located occurrences) per song, from the set transcript."""
    total = len(audio) / SAMPLE_RATE
    rms = rms_blocks(audio)
    runs = []
    for st in studios:
        res = align([l.text for l in st.lines], {"base.en(set)": set_words})
        run = song_run(res.occurrences)
        if not run:
            raise SystemExit(f"could not find {st.track} in the set transcript")
        runs.append(run)
    spans: list[tuple[float, float]] = [(r[0].start_s, r[-1].end_s) for r in runs]
    for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
        if b0 < a1 - 1.0:
            raise SystemExit(f"songs overlap in the transcript: {spans}")

    starts: list[float] = []
    for k, (s0, _) in enumerate(spans):
        prev_end = spans[k - 1][1] if k else 0.0
        # last word heard well before this song's first located line, after
        # the previous song
        earlier = [w.end_s for w in set_words if prev_end <= w.end_s <= s0 - SEAM_WORD_MARGIN_S]
        lo = max(prev_end, max(earlier) if earlier else prev_end)
        hi = max(lo, s0 - SEAM_WORD_MARGIN_S) if s0 - lo > SEAM_WORD_MARGIN_S else s0
        starts.append(seam(audio, rms, lo, hi) if k else seam(audio, rms, lo, hi))
    ends = starts[1:] + [round(total, 2)]
    return [(s, e, r) for s, e, r in zip(starts, ends, runs)]


def cut(audio: np.ndarray, start: float, end: float, path: Path) -> None:
    seg = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, seg, SAMPLE_RATE, subtype="PCM_16")


# --------------------------------------------------------------------------- #
# 2. transcribe, cached
# --------------------------------------------------------------------------- #

def words_for(slug: str, model: str, refresh: bool = False) -> list[HeardWord]:
    path = slug_paths(slug)[f"words:{model}"]
    if path.exists() and not refresh:
        return heard_from_json(json.loads(path.read_text()))
    t0 = time.time()
    words = transcribe_words(slug_paths(slug)["wav"], model)
    print(f"    transcribed {slug} with {model}: {len(words)} words in {time.time() - t0:.0f}s")
    path.write_text(json.dumps(heard_to_json(words)))
    return words


# --------------------------------------------------------------------------- #
# 4. the church's own deck
# --------------------------------------------------------------------------- #

# A studio line is "on" a deck slide when this share of its words appear on
# the slide in order. 0.75: the church deck breaks "You free every captive
# and break every chain" over two lines and spells "Hero" with a capital,
# neither of which matters; "He has done great things" (5) must not be
# credited to a slide that only says "great things" (2/5).
DECK_MIN_SHARE = 0.75


def deck_map(doc, truth: list[Occurrence]) -> list[Optional[int]]:
    slide_words = [line_words(s.text) for s in doc.slides]
    out: list[Optional[int]] = []
    cursor = -1
    for o in truth:
        lw = line_words(o.text)
        scored = []
        for s, sw in zip(doc.slides, slide_words):
            if not sw:
                continue
            sm = SequenceMatcher(None, lw, sw, autojunk=False)
            share = sum(b.size for b in sm.get_matching_blocks()) / max(1, len(lw))
            if share >= DECK_MIN_SHARE:
                scored.append((share, s.index))
        if not scored:
            out.append(None)
            continue
        top = max(sh for sh, _ in scored)
        best = [i for sh, i in scored if sh >= top - 1e-9]
        ahead = [i for i in best if i >= cursor]
        pick = min(ahead) if ahead else min(best)
        out.append(pick)
        cursor = pick
    return out


# --------------------------------------------------------------------------- #
# 3. truth files
# --------------------------------------------------------------------------- #

def studio_deck_slides(studio: FetchedLyrics) -> tuple[list[LyricSlide], dict[int, int]]:
    """to_slides of the studio lyrics, and studio line index → slide index."""
    deck = to_slides(studio, song_duration=studio.duration)
    line_to_slide: dict[int, int] = {}
    for s in deck:
        texts = s.text.split("\n")
        for t, lt in zip(texts, s.line_times):
            for i, l in enumerate(studio.lines):
                if i not in line_to_slide and abs(l.time_s - lt) < 1e-6 and l.text == t:
                    line_to_slide[i] = s.index
                    break
    return deck, line_to_slide


def write_truth(song: dict, studio: FetchedLyrics, res: AlignResult, duration: float,
                notes: list[str]) -> dict:
    paths = slug_paths(song["slug"])
    lines = [l.text for l in studio.lines]
    data = {
        "slug": song["slug"], "title": song["title"], "artist": song["artist"],
        "audio_16k_wav": str(paths["wav"].resolve()),
        "studio": {
            "title": studio.track, "artist": studio.artist, "album": studio.album,
            "duration": studio.duration, "lrclib_track": studio.track,
            "lrclib_artist": studio.artist,
        },
        "truth": [occurrence_to_json(o) for o in res.occurrences],
        "unlocated_lines": list(res.unlocated),
        "notes": "",
    }
    if song.get("pro") and (PRO_LIBRARY / song["pro"]).exists():
        from src.pro_reader import read_pro
        doc = read_pro(PRO_LIBRARY / song["pro"])
        mapping = deck_map(doc, res.occurrences)
        data["deck"] = {
            "pro_path": str(doc.path),
            "slides": [{"index": s.index, "group": s.group, "text": s.text} for s in doc.slides],
            "truth_slide_index": mapping,
        }
        notes.append(f"church deck {song['pro']}: {sum(1 for m in mapping if m is not None)}"
                     f"/{len(mapping)} occurrences map to a slide")
    conf = [o.confidence for o in res.occurrences]
    both = sum(1 for o in res.occurrences if len(o.models) > 1)
    sl = sum(1 for o in res.occurrences if o.second_last_word_s is not None)
    located_texts = {tuple(res.line_words[o.line_index]) for o in res.occurrences}
    distinct = {tuple(w) for w in res.line_words if len(w) >= 2}
    notes.insert(0, (
        f"{len(res.occurrences)} occurrences over {duration:.0f}s; "
        f"{len(located_texts)}/{len(distinct)} distinct lines located; "
        f"{len(res.unlocated)} line indices never found, {len(res.unassigned_copies)} copies "
        f"of located text never chosen, {len(res.unlocatable)} single-word lines not locatable; "
        f"confidence median {statistics.median(conf):.2f} min {min(conf):.2f}; "
        f"{both} heard by both models; second-to-last word heard for {sl}"))
    data["notes"] = " | ".join(notes)
    paths["json"].write_text(json.dumps(data, indent=1))
    audit = [f"{song['title']} — {song['artist']}  (studio: {studio.artist} — {studio.track} "
             f"[{studio.album}] {studio.duration:.0f}s, {len(lines)} lines; performance {duration:.0f}s)",
             data["notes"], ""]
    audit += audit_lines(res, lines)
    if "deck" in data:
        audit += ["", "church deck slide per occurrence: "
                  + " ".join(f"#{o.index}->{m}" for o, m in zip(res.occurrences, data["deck"]["truth_slide_index"]))]
    paths["audit"].write_text("\n".join(audit) + "\n")
    return data


# --------------------------------------------------------------------------- #
# 5. baseline: today's follower against the truth
# --------------------------------------------------------------------------- #

def perf_slides(truth: list[dict], line_to_slide: dict[int, int], duration: float,
                paired: bool) -> list[LyricSlide]:
    """LyricSlides of the performance from the truth.

    `paired=False`: one slide per located line, as scored by cover_replay.
    `paired=True`: consecutive lines that share a studio deck slide are one
    performance slide, so the text matches the deck slide's the way
    cover_replay.map_slides expects (MAP_MIN_RATIO 0.6 rejects most one-line
    texts against two-line slides).
    """
    out: list[LyricSlide] = []
    k = 0
    while k < len(truth):
        a = truth[k]
        b = truth[k + 1] if k + 1 < len(truth) else None
        if (paired and b is not None and b["line_index"] == a["line_index"] + 1
                and line_to_slide.get(a["line_index"]) == line_to_slide.get(b["line_index"])
                and b["start_s"] - a["start_s"] < 12.0):
            out.append(LyricSlide(len(out), a["text"] + "\n" + b["text"], a["start_s"], 0.0,
                                  line_times=[a["start_s"], b["start_s"]]))
            k += 2
        else:
            out.append(LyricSlide(len(out), a["text"], a["start_s"], 0.0, line_times=[a["start_s"]]))
            k += 1
    for s, nxt in zip(out, out[1:] + [None]):
        s.end_s = nxt.start_s if nxt else min(duration, s.start_s + 12.0)
    return out


def baseline_for(song: dict, data: dict, studio: FetchedLyrics, audio: np.ndarray) -> dict:
    os.environ.setdefault("AUTOLYRICS_ESTIMATOR", "words")     # today's estimator
    from tests.cover_replay import MODEL_LATENCY_S, Window, follow, hear, score
    duration = len(audio) / SAMPLE_RATE
    deck, line_to_slide = studio_deck_slides(studio)
    windows = hear(audio, f"church-{song['slug']}", BASELINE_MODEL, BASELINE_HOP_S, BASELINE_BUFFER_S)
    charged = MODEL_LATENCY_S[BASELINE_MODEL]
    windows = [Window(w.t, w.start, w.words, charged) for w in windows]
    shown, est, pos = follow(deck, windows, duration)
    name = f"{song['title']} (church 2026-08-23, {duration:.0f}s)"
    deck_name = f"{studio.artist} — {studio.track} [{studio.album}] {studio.duration:.0f}s"
    summaries = {}
    for label, paired in (("lines", False), ("paired", True)):
        perf = perf_slides(data["truth"], line_to_slide, duration, paired)
        res = score(name, deck_name, perf, deck, shown, windows)
        res.re_anchors = pos.re_anchors
        summaries[label] = res.summary()

    # Exact per-line table: the deck slide carrying this studio line is known
    # from the studio lyrics themselves, no fuzzy mapping involved.
    deck_norm = {d.index: re.sub(r"[^a-z0-9 ]", "", d.text.lower().replace("\n", " ")).strip()
                 for d in deck}

    def same_words(a: Optional[int], b: Optional[int]) -> bool:
        if a is None or b is None:
            return False
        return a == b or SequenceMatcher(None, deck_norm[a], deck_norm[b], autojunk=False).ratio() >= 0.9

    rows = []
    for o in data["truth"]:
        want = line_to_slide.get(o["line_index"])
        cur = None
        up_at = None
        for at, idx in shown:
            if at > o["start_s"]:
                break
            cur = idx
            if same_words(idx, want):
                up_at = at
        ok = same_words(cur, want)
        rows.append({
            "index": o["index"], "line_index": o["line_index"], "start_s": o["start_s"],
            "second_last_word_s": o["second_last_word_s"], "want": want, "shown": cur,
            "on_time": ok, "lead_s": round(o["start_s"] - up_at, 2) if ok and up_at is not None else None,
            "text": o["text"][:44],
        })
    on = sum(1 for r in rows if r["on_time"])
    scored = sum(1 for r in rows if r["want"] is not None)
    return {
        "song": song["slug"], "estimator": type(pos).__name__,
        "model": BASELINE_MODEL, "hop_s": BASELINE_HOP_S, "buffer_s": BASELINE_BUFFER_S,
        "charged_latency_s": charged, "windows": len(windows), "deck_slides": len(deck),
        "fires": len(shown), "re_anchors": pos.re_anchors,
        "score_lines": summaries["lines"], "score_paired": summaries["paired"],
        "per_line_on_time": on, "per_line_scored": scored,
        "per_line_on_time_pct": round(100 * on / scored, 1) if scored else None,
        "per_line": rows,
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--realign", action="store_true", help="redo alignment from cached words")
    ap.add_argument("--resegment", action="store_true", help="redo the split and transcriptions")
    ap.add_argument("--only", action="append", default=[], help="slug(s) to process")
    args = ap.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    OUT.mkdir(parents=True, exist_ok=True)

    set_audio, sr = sf.read(SET_WAV, dtype="float32")
    if set_audio.ndim > 1:
        set_audio = set_audio.mean(axis=1)
    assert sr == SAMPLE_RATE, sr
    set_words = heard_from_json(json.loads(SET_WORDS.read_text()))

    seg_path = OUT / "segments.json"
    if seg_path.exists() and not args.resegment:
        segments = json.loads(seg_path.read_text())
    else:
        print("splitting the set")
        studios = [studio_for(s, 0.0) for s in SONGS]
        segments = {}
        for song, (start, end, run) in zip(SONGS, boundaries(set_words, set_audio, studios)):
            segments[song["slug"]] = {"start_s": start, "end_s": end,
                                      "first_line_s": run[0].start_s, "last_line_s": run[-1].end_s,
                                      "located_in_set": len(run)}
            cut(set_audio, start, end, slug_paths(song["slug"])["wav"])
            print(f"  {song['slug']:<22} {start:7.2f} – {end:7.2f}s  ({end - start:.0f}s; "
                  f"lines heard {run[0].start_s:.1f}–{run[-1].end_s:.1f}s, {len(run)} located)")
        seg_path.write_text(json.dumps(segments, indent=1))

    results = []
    baselines = []
    for song in SONGS:
        if args.only and song["slug"] not in args.only:
            continue
        slug = song["slug"]
        paths = slug_paths(slug)
        seg = segments[slug]
        duration = seg["end_s"] - seg["start_s"]
        print(f"\n=== {song['title']} ({duration:.0f}s)")
        heard = {m: words_for(slug, m, refresh=args.resegment) for m in MODELS}
        for m, w in heard.items():
            print(f"    {m}: {len(w)} words")
        if paths["json"].exists() and not (args.realign or args.resegment):
            data = json.loads(paths["json"].read_text())
            studio = studio_for(song, duration)
            print(f"    truth cached: {len(data['truth'])} occurrences")
        else:
            studio = studio_for(song, duration)
            notes = [f"studio entry chosen by tests.cover_replay.studio_lyrics: {studio.artist} — "
                     f"{studio.track} [{studio.album}] {studio.duration:.0f}s, {len(studio.lines)} lines",
                     f"set offset {seg['start_s']:.2f}s (performance 0 = set {seg['start_s']:.2f}s)"]
            res = align([l.text for l in studio.lines], heard)
            data = write_truth(song, studio, res, duration, notes)
            print(f"    {data['notes']}")
            print(f"    written {paths['json'].name}, {paths['audit'].name}")
        results.append(data)
        if not args.no_baseline:
            audio, _ = sf.read(paths["wav"], dtype="float32")
            b = baseline_for(song, data, studio, audio)
            baselines.append(b)
            s = b["score_paired"]
            print(f"    baseline [{b['estimator']}]: per-line on time {b['per_line_on_time']}/{b['per_line_scored']} "
                  f"({b['per_line_on_time_pct']}%)  paired-slide on time {s['on_time']}/{s['scored']} "
                  f"({s['on_time_pct']}%)  wrong-slide time {s['wrong_pct']}%  re-anchors {b['re_anchors']}")
    if baselines:
        path = OUT / "baseline.json"
        path.write_text(json.dumps({
            "measured_at": time.strftime("%Y-%m-%d %H:%M"),
            "head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                   text=True, cwd=ROOT).stdout.strip(),
            "songs": baselines,
        }, indent=1))
        print(f"\nwritten {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
