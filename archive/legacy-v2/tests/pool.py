"""The hundred cases, chosen once and written down.

The proving run is a hundred performances in a row out of this Mac's speakers,
scored at 100 %. *Which* hundred is not a detail: sixty-eight album cuts played
straight through would prove that album cuts work, and Sunday is not an album
cut. So the pool is assembled here, deterministically under a seed, from four
kinds of case, and written to `workspace/hundred-pool.json` so that the plan,
the dry run and the live run all mean the same hundred.

    straight    a local corpus song played through from its file. The deck is
                LRCLIB-by-duration — exactly what the product loads — the truth
                is the same file's stamps, and we own the playhead.
    repeat /    the same songs with ONE unplanned change spliced in by
    skip /      `tests.live_flow.build`: the chorus comes round again, a section
    vamp        is dropped, or a bar is held. The deck is unchanged. The truth is
                the splice map, which is exact.
    cover       "studio lyrics, live band": a live cut from the Apple Music
                playlist "My Praise" plays through Music.app while the STUDIO
                release's slides — resolved the way `tests.cover_replay.mic_case`
                does — are on the screen. Truth is the live cut's own LRCLIB
                stamps, mapped onto the studio slides by their words.
    band        recordings of the church band from `workspace/church-set`, each with
                a hand-checked truth file, against the studio deck.

    python -m tests.pool                    # build and write the pool
    python -m tests.pool --seed 3 --show    # a different mix, printed

Building needs LRCLIB (every deck is resolved and stored, so nothing after
this step needs the network); `--show` on an existing pool needs nothing.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lyrics_source import LyricSlide  # noqa: E402
from tests.live_flow import pick_section, section_spans  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "workspace" / "hundred-pool.json"
PLAYLIST = ROOT / "tests" / "live_playlist" / "playlist.json"
RECORDINGS = ROOT / "tests" / "recordings"
CHURCH_SET = ROOT / "workspace" / "church-set"
MUSIC_PLAYLIST = "My Praise"        # the Apple Music playlist the captures came from (gone)
# tests/recordings/<slug>.wav were captured through this Mac's microphone with
# Apple Music playing at the 30 % cap, and the church set is the HyperDeck's room
# mix; both are quiet files (RMS 0.006–0.04). Played from disk at the 30 % cap
# as they are, they land at the room's noise floor, so every 16 kHz array is
# brought to one stated level before it is played. Measured 2026-08-25 on
# "Who You Say I Am": played at RMS 0.178 the microphone heard 0.030 against
# 0.022 for the original Apple Music play (room noise 0.0028), so 0.13 lands
# where the original did. Peaks are clipped at 0.95 if a file is that spiky.
PLAY_RMS = 0.13

TARGET = 100
MUTATIONS = ("repeat", "skip", "vamp")
KINDS = ("straight",) + MUTATIONS + ("cover", "band")

# A song needs this many slides before a splice has room to sit in the middle
# three fifths of it with a section on either side — one before, one after, and
# the three the middle can hold. `tests.live_flow` needs four section spans for
# the same reason, and its `pick_section` returns None when the structure is
# too thin regardless. Six was the first number written and shut out every
# five-slide deck, fixtures included.
MIN_MUTATION_SLIDES = 5

# The corpus could one day hold a hundred followable songs on its own, and a
# hundred straight plays would then quietly become the whole bar. Each
# mutation type keeps at least this many slots however large the corpus grows;
# straight cases give way to make room. Three is the smallest number that can
# tell a policy from a fluke on one song.
MIN_PER_MUTATION = 3

# Which section a splice acts on. `longest` is what a band actually repeats
# (the chorus) and what `tests.live_flow` measures by default; `middle` exists
# there to measure the 8–10 s floor deliberately and is not a proving case.
SECTION_HOW = "longest"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:60]


# --------------------------------------------------------------------------- #
# slides in and out of JSON
# --------------------------------------------------------------------------- #

def slides_to_json(slides: list[LyricSlide]) -> list[dict]:
    return [{"index": s.index, "text": s.text, "start_s": round(s.start_s, 3),
             "end_s": round(s.end_s, 3), "section": s.section,
             "line_times": [round(t, 3) for t in (s.line_times or [])]}
            for s in slides]


def slides_from_json(rows: list[dict]) -> list[LyricSlide]:
    return [LyricSlide(index=int(r["index"]), text=r["text"], start_s=float(r["start_s"]),
                       end_s=float(r["end_s"]), section=r.get("section", ""),
                       line_times=[float(t) for t in r.get("line_times", [])])
            for r in rows]


# --------------------------------------------------------------------------- #
# one unplanned change, planned
# --------------------------------------------------------------------------- #

def mutation_plan(slides: list[LyricSlide], duration: float, mutation: str,
                  section: str = SECTION_HOW) -> Optional[dict]:
    """Where a splice would land, by the same arithmetic `live_flow.build` uses.

    Computed from the slides alone so the pool can be planned without decoding
    sixty-eight songs. The run itself calls `build` on the real audio and
    checks that the change lands within a tenth of a second of this — the plan
    describes the performance, it does not replace it.
    """
    if mutation not in MUTATIONS:
        raise ValueError(mutation)
    if len(slides) < MIN_MUTATION_SLIDES:
        return None
    spans = section_spans(slides)
    if len(spans) < 4:
        return None
    chosen = pick_section(spans, duration, section)
    if chosen is None:
        return None
    a, b, label = chosen
    b = min(b, duration)
    if mutation == "repeat":
        change_at, perf_duration = b, duration + (b - a)
    elif mutation == "skip":
        change_at, perf_duration = a, duration - (b - a)
    else:
        # A held bar is the four seconds before the section's downbeat, played
        # three times; `build` refuses a bar shorter than a second.
        bar = a - max(0.0, a - 4.0)
        if bar < 1.0:
            return None
        change_at, perf_duration = a, duration + 3.0 * bar
    return {"mutation": mutation, "section": label, "section_how": section,
            "song_a": round(a, 3), "song_b": round(b, 3),
            "change_at": round(change_at, 3), "perf_duration": round(perf_duration, 3)}


# --------------------------------------------------------------------------- #
# the pool itself — pure, so the mix can be tested without a network
# --------------------------------------------------------------------------- #

def _straight_case(e: dict) -> dict:
    return {
        "id": f"straight:{slug(e['artist'])}-{slug(e['title'])}",
        "kind": "straight", "title": e["title"], "artist": e["artist"],
        "genre": e.get("genre") or "?", "duration": round(float(e["duration"]), 3),
        "play": {"how": "file", "path": e["path"]},
        "deck": {"how": "lrclib-duration", "slides": e["slides"]},
        "truth": {"source": "file-stamps", "clock": "LocalPlayer playhead"},
    }


def _mutation_case(e: dict, plan: dict) -> dict:
    m = plan["mutation"]
    return {
        "id": f"{m}:{slug(e['artist'])}-{slug(e['title'])}",
        "kind": m, "title": e["title"], "artist": e["artist"],
        "genre": e.get("genre") or "?", "duration": plan["perf_duration"],
        "play": {"how": "performance", "path": e["path"], **plan},
        "deck": {"how": "lrclib-duration", "slides": e["slides"]},
        "truth": {"source": "splice-map", "clock": "LocalPlayer playhead"},
    }


def build_pool(straight: list[dict], covers: list[dict], band: list[dict],
               seed: int = 0, target: int = TARGET) -> list[dict]:
    """Assemble the run from resolved ingredients. Deterministic under `seed`.

    `straight` rows: {title, artist, genre, duration, path, slides(json)}.
    `covers` and `band` rows are complete cases already (they carry their own
    truth) and are always included — they are the cases the run exists for.
    Straight cases fill what is left, capped so every mutation keeps its
    minimum; mutations fill the remainder, spread across genres and types.
    """
    rng = random.Random(seed)
    # Copies: the run number is written onto each case below, and a second
    # build under another seed must not renumber the first pool's cases.
    fixed = [dict(c) for c in sorted(covers, key=lambda c: c["id"])
             + sorted(band, key=lambda c: c["id"])]
    straight = sorted(straight, key=lambda e: _straight_case(e)["id"])

    cap = max(0, target - len(fixed) - MIN_PER_MUTATION * len(MUTATIONS))
    kept = list(straight)
    if len(kept) > cap:
        kept = sorted(rng.sample(kept, cap), key=lambda e: _straight_case(e)["id"])
    cases = fixed + [_straight_case(e) for e in kept]
    need = target - len(cases)

    # Candidates for a splice, grouped by genre and shuffled within it, so the
    # round-robin below spreads the changes across the corpus rather than
    # giving every one to whichever genre sorts first.
    by_genre: dict[str, list[dict]] = {}
    for e in straight:
        if len(e["slides"]) >= MIN_MUTATION_SLIDES:
            by_genre.setdefault(e.get("genre") or "?", []).append(e)
    for v in by_genre.values():
        rng.shuffle(v)
    genres = sorted(by_genre)

    picked: list[dict] = []
    used: dict[str, set[str]] = {}          # song id -> mutations already given
    # First pass: one change per song. Later passes allow a second and a third,
    # so a corpus of forty songs can still fill twenty-two slots.
    for allowance in (1, 2, 3):
        if len(picked) >= need:
            break
        progress = True
        while progress and len(picked) < need:
            progress = False
            for g in genres:
                if len(picked) >= need:
                    break
                for e in by_genre[g]:
                    sid = _straight_case(e)["id"]
                    if len(used.get(sid, ())) >= allowance:
                        continue
                    # The type this slot wants: cycle repeat → skip → vamp so the
                    # three stay within one of each other however many there are.
                    want = MUTATIONS[len(picked) % len(MUTATIONS)]
                    order = [want] + [m for m in MUTATIONS if m != want]
                    plan = None
                    for m in order:
                        if m in used.get(sid, set()):
                            continue
                        slides = slides_from_json(e["slides"])
                        plan = mutation_plan(slides, float(e["duration"]), m)
                        if plan:
                            break
                    if not plan:
                        continue
                    used.setdefault(sid, set()).add(plan["mutation"])
                    picked.append(_mutation_case(e, plan))
                    progress = True
                    break
    cases += picked

    # Run order: shuffled under the seed, so kinds interleave the way a service
    # does rather than sixty straight plays followed by every hard case at once.
    rng.shuffle(cases)
    for n, c in enumerate(cases, 1):
        c["n"] = n
    return cases


def counts(cases: list[dict]) -> dict[str, int]:
    out = {k: 0 for k in KINDS}
    for c in cases:
        out[c["kind"]] = out.get(c["kind"], 0) + 1
    return out


# --------------------------------------------------------------------------- #
# gathering the ingredients — this half talks to LRCLIB
# --------------------------------------------------------------------------- #

def _lines_of(slides: list[LyricSlide]) -> list[dict]:
    """Every timed line of a slide list: what the room sings, when."""
    out = []
    for s in slides:
        for t, line in zip(s.line_times or [s.start_s], s.text.split("\n")):
            if line.strip():
                out.append({"t": round(float(t), 3), "text": line.strip()})
    out.sort(key=lambda r: r["t"])
    return out


def gather_straight(log=print) -> list[dict]:
    from tests.listen_replay import slides_for, usable_songs
    rows = []
    for entry in usable_songs():
        try:
            track, slides = slides_for(entry)
        except Exception as e:  # noqa: BLE001 — one bad file must not sink the pool
            log(f"  skip {entry.get('name')}: {e}")
            continue
        if not slides:
            log(f"  skip {entry.get('name')}: no slides")
            continue
        rows.append({"title": track.name, "artist": track.artist,
                     "genre": entry.get("genre") or "?", "duration": track.duration,
                     "path": str(track.path), "slides": slides_to_json(slides)})
    return rows


def gather_covers(log=print) -> tuple[list[dict], list[dict]]:
    """Live cuts from the playlist with a studio deck and live truth on LRCLIB."""
    from src.lyrics_source import fetch, to_slides
    from tests.cover_replay import ARTISTS, studio_lyrics
    cases, skipped = [], []
    if not PLAYLIST.exists():
        return cases, [{"id": "cover:*", "why": f"no manifest at {PLAYLIST}"}]
    manifest = json.loads(PLAYLIST.read_text())
    for row in sorted(manifest.get("songs", []), key=lambda r: r["slug"]):
        cid = f"cover:{row['slug']}"
        artist = ARTISTS.get(row["slug"], "")
        duration = float(row["duration"])
        # Same fallback `cover_replay.mic_case` uses: LRCLIB credits live cuts to
        # collaborators, and the strict artist match can throw away the only
        # entry whose stamps fit.
        live = fetch(row["track"], duration, artist_hint=artist)
        if not live or not live.synced:
            live = fetch(row["track"], duration)
        perf = to_slides(live, song_duration=duration) if live else []
        if not perf:
            skipped.append({"id": cid, "why": "no synced lyrics for the live cut (truth)"})
            log(f"  skip {cid}: no live-cut stamps")
            continue
        studio = studio_lyrics(row["track"], artist, duration)
        deck = to_slides(studio, song_duration=studio.duration) if studio else []
        if not deck:
            skipped.append({"id": cid, "why": "no studio version on LRCLIB"})
            log(f"  skip {cid}: no studio version")
            continue
        capture = RECORDINGS / f"{row['slug']}.wav"
        if not capture.exists():
            skipped.append({"id": cid, "why": f"no capture of the live cut at {capture}"})
            log(f"  skip {cid}: no capture")
            continue
        # The Apple Music playlist the captures were made from is gone (no
        # sign-in), so the live cut is the capture itself, played from disk by
        # LocalPlayer at CAPTURE_GAIN — measured so that 30 % on the speakers
        # puts the same level in the room the original play did.
        cases.append({
            "id": cid, "kind": "cover", "title": row["track"], "artist": artist,
            "genre": "Christian & Gospel", "duration": round(duration, 3),
            "play": {"how": "capture", "wav": str(capture), "sample_rate": 16000,
                     "rms": PLAY_RMS, "track": row["track"]},
            "deck": {"how": "studio",
                     "name": f"{studio.artist} — {studio.track} [{studio.album}] {studio.duration:.0f}s",
                     "studio_duration": round(studio.duration, 3),
                     # LRCLIB had no separate studio release, so the deck IS
                     # the live cut's own lyrics: the same words on the same
                     # clock. Still a performance through a room, but not the
                     # goal's "studio lyrics, different band" — say so.
                     "same_release": "(same release)" in (studio.album or ""),
                     "slides": slides_to_json(deck)},
            "truth": {"source": "live-stamps", "clock": "LocalPlayer playhead",
                      "lines": _lines_of(perf)},
        })
    return cases, skipped


def _deck_from_pro(pro_path: Path, studio, studio_lyrics=None) -> list[LyricSlide]:
    """A church's own `.pro` deck, in the church's order, timed from the studio stamps.

    `src.deck_timing.align_deck` does the work: a monotonic alignment of the
    studio's LRC lines onto the deck's lines, so the second copy of a chorus
    borrows the second chorus's stamps rather than the first's, and lines the
    record never sings are interpolated between their neighbours. Blank and
    title slides get no cue and are not followed. The first version of this
    matched every slide to its best studio slide independently and then
    sorted by time — three copies of a chorus landed on one stamp and the
    church's arrangement was thrown away (measured: 18/33 lines on the church
    band's Great Things).

    `studio` is the studio slide list (for a fallback when no lyrics object is
    given); `studio_lyrics` the FetchedLyrics the stamps come from.
    """
    from src.deck_timing import align_deck, cueable, deck_from_pro
    from src.pro_reader import read_pro
    doc = read_pro(pro_path)
    deck = deck_from_pro(doc)
    if studio_lyrics is None:
        return []
    al = align_deck(deck, studio_lyrics, deck_name=getattr(doc, "name", pro_path.stem))
    out: list[LyricSlide] = []
    for i, ts in enumerate(cueable(al.slides)):
        out.append(LyricSlide(index=i, text=ts.text, start_s=float(ts.start_s), end_s=float(ts.end_s),
                              section=ts.section or "", line_times=[float(t) for t in ts.line_times]))
    print(f"    {pro_path.name}: {len(out)} cue-able slides in deck order, "
          f"{al.matched_lines}/{al.total_lines} lines stamped from the record")
    return out


def gather_band(log=print) -> tuple[list[dict], list[dict]]:
    """church band recordings, if another engineer has produced them.

    Expected per file (what `tests.church_set` writes): {"slug", "audio_16k_wav",
    "truth": [{"index", "text", "start_s"}], "studio": {"title", "artist"}} and
    optionally the church's own deck as "pro" or "deck": {"pro_path"}, which
    then supplies the slide text and order.
    """
    cases, skipped = [], []
    if not CHURCH_SET.is_dir():
        return cases, skipped
    from src.lyrics_source import to_slides
    from tests.cover_replay import studio_lyrics
    for path in sorted(CHURCH_SET.glob("*.json")):
        if path.name.endswith(".words.json") or path.name == "segments.json":
            continue                      # church_set's caches, not truth files
        try:
            row = json.loads(path.read_text())
            cid = f"band:{row['slug']}"
            wav = Path(row["audio_16k_wav"])
            if not wav.is_absolute():
                wav = (path.parent / wav).resolve()
            if not wav.exists():
                skipped.append({"id": cid, "why": f"no audio at {wav}"})
                continue
            import soundfile as sf
            duration = float(sf.info(str(wav)).duration)
            title, artist = row["studio"]["title"], row["studio"]["artist"]
            studio = studio_lyrics(title, artist, duration)
            deck = to_slides(studio, song_duration=studio.duration) if studio else []
            if not deck:
                skipped.append({"id": cid, "why": "no studio version on LRCLIB"})
                continue
            how = "studio"
            pro = row.get("pro") or (row.get("deck") or {}).get("pro_path")
            if pro and Path(pro).exists():
                row["pro"] = pro
                deck = _deck_from_pro(Path(pro), deck, studio)
                how = "pro"
                if not deck:
                    skipped.append({"id": cid, "why": "no .pro slide matched the studio lyrics"})
                    continue
            lines = sorted(({"t": round(float(x["start_s"]), 3), "text": str(x["text"]).strip()}
                            for x in row.get("truth", []) if str(x.get("text", "")).strip()),
                           key=lambda r: r["t"])
            if not lines:
                skipped.append({"id": cid, "why": "empty truth"})
                continue
            cases.append({
                "id": cid, "kind": "band", "title": title, "artist": artist,
                "genre": "church band", "duration": round(duration, 3),
                "play": {"how": "array", "wav": str(wav), "sample_rate": 16000, "rms": PLAY_RMS},
                "deck": {"how": how, "pro": row.get("pro"),
                         "name": f"{studio.artist} — {studio.track} [{studio.album}] {studio.duration:.0f}s",
                         "studio_duration": round(studio.duration, 3),
                         "slides": slides_to_json(deck)},
                "truth": {"source": "church-truth", "clock": "LocalPlayer playhead", "lines": lines},
            })
        except Exception as e:  # noqa: BLE001 — a malformed file is reported, not fatal
            skipped.append({"id": f"band:{path.stem}", "why": f"{type(e).__name__}: {e}"})
            log(f"  skip {path.name}: {e}")
    return cases, skipped


def gather(seed: int = 0, target: int = TARGET, log=print) -> dict:
    """Resolve every ingredient and build the pool. Needs LRCLIB."""
    t0 = time.time()
    log("resolving straight songs from the local corpus (LRCLIB by duration)…")
    straight = gather_straight(log)
    log(f"  {len(straight)} songs with a followable deck")
    log("resolving covers: live cuts from the playlist, studio decks…")
    covers, skipped = gather_covers(log)
    log(f"  {len(covers)} cover case(s)")
    band, skipped_band = gather_band(log)
    log(f"  {len(band)} band case(s)" + ("" if CHURCH_SET.is_dir() else f" ({CHURCH_SET.name} absent)"))
    cases = build_pool(straight, covers, band, seed=seed, target=target)
    return {"seed": seed, "target": target, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "wall_s": round(time.time() - t0, 1), "counts": counts(cases),
            "skipped": skipped + skipped_band, "cases": cases}


def load_pool(path: Path = OUT) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def write_pool(pool: dict, path: Path = OUT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(pool, indent=1))
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# printing
# --------------------------------------------------------------------------- #

def describe_play(c: dict) -> str:
    p = c["play"]
    if p["how"] == "file":
        return "LocalPlayer file"
    if p["how"] == "performance":
        return "LocalPlayer performance"
    if p["how"] == "music_app":
        return f'Music.app "{p["playlist"]}"'
    return "LocalPlayer array (16 kHz wav)"


def describe_deck(c: dict) -> str:
    if c["kind"] == "cover" and c["deck"].get("same_release"):
        return f"same release as the live cut ({len(c['deck']['slides'])} slides)"
    d = c["deck"]
    if d["how"] == "lrclib-duration":
        return f"LRCLIB-by-duration ({len(d['slides'])} slides)"
    if d["how"] == "pro":
        return f".pro {Path(d.get('pro') or '?').name} ({len(d['slides'])} slides)"
    return f"studio {d.get('studio_duration', 0):.0f}s ({len(d['slides'])} slides)"


def describe_change(c: dict) -> str:
    p = c["play"]
    if p["how"] != "performance":
        return "-"
    return f"{p['mutation']} of '{p['section']}' @ {p['change_at']:.1f}s"


def print_plan(pool: dict, out=print) -> None:
    cases = pool["cases"]
    out(f"pool seed {pool.get('seed')}, built {pool.get('built_at')}, "
        f"{len(cases)} of {pool.get('target')} cases")
    out(f"{'#':>3}  {'kind':8} {'song':46} {'dur':>5}  {'played as':24} {'deck':30} "
        f"{'truth':14} change")
    for c in cases:
        song = f"{c['title']} — {c['artist']}"[:46]
        out(f"{c['n']:3}  {c['kind']:8} {song:46} {c['duration']:5.0f}  "
            f"{describe_play(c):24} {describe_deck(c):30} {c['truth']['source']:14} "
            f"{describe_change(c)}")
    ct = counts(cases)
    out("counts: " + ", ".join(f"{k} {v}" for k, v in ct.items()) + f" = {len(cases)}")
    songs = sorted({f"{c['title']} — {c['artist']}" for c in cases if c["kind"] in MUTATIONS})
    if songs:
        out(f"songs given an unplanned change ({len(songs)}):")
        for c in sorted((c for c in cases if c["kind"] in MUTATIONS), key=lambda c: c["id"]):
            out(f"    {c['kind']:7} {c['title']} — {c['artist']}  [{c['genre']}]  "
                f"section '{c['play']['section']}' at {c['play']['change_at']:.1f}s")
    for s in pool.get("skipped", []):
        out(f"skipped {s['id']}: {s['why']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", type=int, default=TARGET)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--show", action="store_true", help="print the pool (built if absent)")
    ap.add_argument("--refresh", action="store_true", help="rebuild even if the file exists")
    args = ap.parse_args()

    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    pool = None if args.refresh else load_pool(args.out)
    if pool is None or pool.get("seed") != args.seed or pool.get("target") != args.target:
        pool = gather(seed=args.seed, target=args.target)
        write_pool(pool, args.out)
        print(f"written: {args.out}  ({len(pool['cases'])} cases in {pool['wall_s']}s)")
    if args.show:
        print_plan(pool)
    else:
        print("counts: " + ", ".join(f"{k} {v}" for k, v in pool["counts"].items()))
    return 0 if len(pool["cases"]) >= args.target else 1


if __name__ == "__main__":
    raise SystemExit(main())
