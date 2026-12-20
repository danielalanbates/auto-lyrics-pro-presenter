"""Studio lyrics on the screen, a different band in the room.

The test Sunday actually poses. The operator imports a song — words and
timestamps from the studio release — and the band in front of them plays
their own rendition: a different key, a slower tempo, a longer intro, an extra
chorus, a vamp before the bridge. Every other replay in this repo plays the
performance the stamps came from. This one deliberately does not.

Two sources of "a different band":

    --mic <slug>     a microphone capture of a LIVE cut from tests/recordings,
                     followed against the STUDIO version's lyrics from LRCLIB.
                     Ground truth is the live cut's own LRCLIB stamps, mapped
                     onto the studio slides by their words.
    --pair <title>   two artists' recordings of the same song in the local
                     corpus (Bublé and Pentatonix both sing Silent Night). One
                     is the deck, the other is the room.

Scored the way the room scores it: at the moment each line of the performance
is actually sung, is the slide carrying those words on the screen?

    python -m tests.cover_replay --mic who-you-say-i-am-live
    python -m tests.cover_replay --all
    python -m tests.cover_replay --all --model base.en --hop 1.5

Transcriptions are cached per (audio, model, hop, buffer) under
workspace/cover-words, so a question about *policy* costs seconds rather than
minutes. Delete the cache to re-hear the audio.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from loguru import logger  # noqa: E402

from src.acoustic_position import AcousticPosition  # noqa: E402
from src.particle_position import make_estimator  # noqa: E402
from src.config import AppConfig  # noqa: E402
from src.deck_loader import DeckLoader  # noqa: E402
from src.listen_driver import CueScheduler  # noqa: E402
from src.local_playback import probe  # noqa: E402
from src.lyric_engine import LyricEngine  # noqa: E402
from src.lyrics_source import (  # noqa: E402
    FetchedLyrics, LyricSlide, _api, _sync_covers, fetch, parse_lrc, to_slides)
from src.now_playing import NowPlaying  # noqa: E402
from src.timeline_driver import build_cues  # noqa: E402
from tests.listen_replay import load_audio, usable_songs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "tests" / "recordings"
PLAYLIST = ROOT / "tests" / "live_playlist" / "playlist.json"
CACHE = ROOT / "workspace" / "cover-words"
OUT = ROOT / "workspace" / "cover-replay.json"
SAMPLE_RATE = 16000

# What a transcription costs on this machine, per model, measured in isolation
# (README, "Reading position out of the sound"). Charged against every fire
# time instead of the elapsed time recorded when the cache was built, because
# that number depends on whatever else the Mac was doing at the time — two
# replays running side by side would each report the other's load as latency.
# `--latency` overrides; `--latency 0` charges the recorded elapsed time.
MODEL_LATENCY_S = {"distil-small.en": 3.47, "base.en": 1.46, "tiny.en": 0.74, "small.en": 4.2}

# The live playlist manifest carries titles only; the artist is what keeps
# LRCLIB from handing back a different song of the same name.
ARTISTS = {
    "who-you-say-i-am-live": "Hillsong Worship",
    "holy-ground-feat-melodie-malone-live": "Passion",
    "freedom-feat-kim-walker-smith-live": "Jesus Culture",
    "for-all-my-days-live-at-camp": "Southeast Worship",
    "the-god-you-are-live": "Patrick Mayberry",
    "abundantly-more-feat-clay-finnesand-live-at-decatur-city": "North Point Worship",
    "glory-honor-power-live": "Influence Music",
    "first-love-live": "Elevation Worship",
    "know-be-still-live-in-anaheim-california": "Jeremy Riddle",
    "one-live-at-church": "Housefires",
}

# A slide of the performance is "the same words" as a slide of the deck above
# this similarity. Below it the line has no counterpart on the deck (an ad-lib,
# a tag the studio version does not sing) and is not scored.
MAP_MIN_RATIO = 0.6


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower().replace("\n", " ")).strip()


# --------------------------------------------------------------------------- #
# the studio version of a song we only have live
# --------------------------------------------------------------------------- #

def studio_lyrics(title: str, artist: str, live_duration: float) -> Optional[FetchedLyrics]:
    """The studio release's synced lyrics, deliberately NOT the live cut's.

    `fetch` gates on duration because that is what makes an ordinary lookup
    safe. Here the duration we have is the wrong one on purpose, so the search
    is by title and artist, live releases are excluded by name and by being the
    length of the cut we are playing, and the most common remaining length wins
    — a song's studio single, album cut and compilation copy usually agree.
    """
    bare = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", title)
    bare = re.sub(r"\s*feat\..*$", "", bare, flags=re.I).strip()
    try:
        hits = _api("search", track_name=bare, artist_name=artist)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"LRCLIB search failed for {bare}: {e}")
        return None
    cands = []
    same = []
    want = _norm(bare)
    for h in hits if isinstance(hits, list) else []:
        dur = float(h.get("duration") or 0)
        album = (h.get("albumName") or "").lower()
        name = (h.get("trackName") or "").lower()
        # The search is by title, and LRCLIB ranks "Freedom Is Coming" as a hit
        # for "Freedom". Only the same title, give or take decorations, is the
        # same song.
        got = _norm(re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", h.get("trackName") or ""))
        if got != want and SequenceMatcher(None, got, want, autojunk=False).ratio() < 0.9:
            continue
        if not _sync_covers(h.get("syncedLyrics"), dur):
            continue
        if not dur or abs(dur - live_duration) < 4.0:
            same.append((dur, h))
            continue
        # A remix is not the studio version anybody loads; nor is a live album.
        if any(k in album or k in name for k in ("live", "remix", "reimagined", "instrumental", "karaoke")):
            continue
        cands.append((dur, h))
    if not cands:
        # Some worship songs only exist as live releases ("Holy Ground" is on
        # "Worthy Of Your Name (Live)"). Then the deck a church would load IS
        # the live cut's own lyrics, and the case is a same-release test —
        # still through the room, but not a cover. Say so in the deck name.
        if same:
            dur, h = max(same, key=lambda dh: len(parse_lrc(dh[1].get("syncedLyrics"))))
            got = FetchedLyrics(
                track=h.get("trackName", ""), artist=h.get("artistName", ""),
                album=(h.get("albumName", "") or "") + " (same release)", duration=float(h.get("duration") or dur),
                lines=parse_lrc(h.get("syncedLyrics")), plain=(h.get("plainLyrics") or "").strip())
            return got
        return None
    # Most common duration, to the second; ties go to the entry with more lines.
    by_dur: dict[int, list] = {}
    for dur, h in cands:
        by_dur.setdefault(int(round(dur)), []).append(h)
    dur_s, group = max(by_dur.items(), key=lambda kv: (len(kv[1]), -kv[0]))
    h = max(group, key=lambda h: len(parse_lrc(h.get("syncedLyrics"))))
    return FetchedLyrics(
        track=h.get("trackName", ""), artist=h.get("artistName", ""),
        album=h.get("albumName", "") or "", duration=float(h.get("duration") or dur_s),
        lines=parse_lrc(h.get("syncedLyrics")), plain=(h.get("plainLyrics") or "").strip(),
    )


# --------------------------------------------------------------------------- #
# which deck slide carries the words being sung
# --------------------------------------------------------------------------- #

def map_slides(perf: list[LyricSlide], deck: list[LyricSlide]) -> dict[int, Optional[int]]:
    """For each slide of the performance, the deck slide with the same words.

    Position is not consulted: a live cut that sings the chorus a fourth time
    still wants the chorus slide. Where several deck slides carry the words
    (that fourth chorus), the deck copy nearest in relative song position wins,
    which is only a tie-break — every copy is the right words on the screen.
    """
    out: dict[int, Optional[int]] = {}
    deck_norm = [_norm(s.text) for s in deck]
    dur_p = perf[-1].end_s or 1.0
    dur_d = deck[-1].end_s or 1.0
    for p in perf:
        key = _norm(p.text)
        best, best_score = None, 0.0
        for d, text in zip(deck, deck_norm):
            r = SequenceMatcher(None, key, text, autojunk=False).ratio()
            if r < MAP_MIN_RATIO:
                continue
            # Prefer the copy at a similar point in the song, weakly.
            near = 1.0 - min(1.0, abs(p.start_s / dur_p - d.start_s / dur_d))
            score = r + 0.05 * near
            if score > best_score:
                best, best_score = d.index, score
        out[p.index] = best
    return out


# --------------------------------------------------------------------------- #
# hearing it, once
# --------------------------------------------------------------------------- #

@dataclass
class Window:
    t: float                 # performance time the window closes at
    start: float             # ...and opens at
    words: list              # [(word, seconds into the window)]
    elapsed: float           # how long transcription took


def hear(audio: np.ndarray, key: str, model: str, hop: float, buf: float,
         use_cache: bool = True, prompt: str = "") -> list[Window]:
    """Every transcription window of a performance, cached.

    `prompt` is the lyric sheet Whisper is primed with (`LyricEngine.prime`);
    it is part of the cache key, so primed and unprimed hearings sit side by
    side and can be compared on the same audio.
    """
    tag = f"|{hashlib.sha1(prompt.encode()).hexdigest()[:8]}" if prompt else ""
    digest = hashlib.sha1(f"{key}|{model}|{hop}|{buf}|{len(audio)}{tag}".encode()).hexdigest()[:10]
    path = CACHE / f"{key}-{model}-{hop}-{buf}-{'primed-' if prompt else ''}{digest}.json"
    if use_cache and path.exists():
        raw = json.loads(path.read_text())
        return [Window(w["t"], w["start"], [tuple(x) for x in w["words"]], w["elapsed"])
                for w in raw]
    config = AppConfig()
    config.whisper.model_size = model
    engine = LyricEngine(config.whisper, config.matching)
    if prompt:
        engine.prompt = prompt
    total = len(audio) / SAMPLE_RATE
    out: list[Window] = []
    t = hop
    while t <= total:
        start = max(0.0, t - buf)
        seg = audio[int(start * SAMPLE_RATE):int(t * SAMPLE_RATE)]
        t0 = time.time()
        words = engine.transcribe_words(seg, SAMPLE_RATE)
        out.append(Window(t, start, words, time.time() - t0))
        t += hop
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{"t": w.t, "start": w.start, "words": w.words,
                                 "elapsed": w.elapsed} for w in out]))
    return out


# --------------------------------------------------------------------------- #
# following it
# --------------------------------------------------------------------------- #

@dataclass
class Outcome:
    perf_index: int
    text: str
    stamp: float
    wanted: Optional[int]       # deck slide carrying these words, None = no counterpart
    shown: Optional[int]        # deck slide on the screen when the line was sung
    up_at: Optional[float]      # when `wanted` most recently went up before the stamp

    @property
    def scored(self) -> bool:
        return self.wanted is not None

    # Whether the WORDS on the screen were the words being sung. A deck sings
    # its chorus three times as three slides; showing the second copy while the
    # mapping named the first is not a wrong slide, it is the right lyric.
    right_words: bool = False
    # Where the estimator thought the deck was when the line was sung, and the
    # span of the wanted deck slide — tells a wrong POSITION apart from a right
    # position fired at the wrong moment.
    est_song: Optional[float] = None
    want_span: Optional[tuple] = None

    @property
    def on_time(self) -> bool:
        return self.scored and self.right_words

    @property
    def lead(self) -> Optional[float]:
        if self.up_at is None or not self.on_time:
            return None
        return self.stamp - self.up_at


@dataclass
class Result:
    name: str
    deck: str
    perf_slides: int
    outcomes: list[Outcome] = field(default_factory=list)
    wrong_time_s: float = 0.0       # seconds a wrong slide was up while mapped words were sung
    sung_time_s: float = 0.0
    transcribe_s: float = 0.0
    windows: int = 0
    re_anchors: int = 0

    def summary(self) -> dict:
        scored = [o for o in self.outcomes if o.scored]
        on = [o for o in scored if o.on_time]
        leads = [o.lead for o in on if o.lead is not None]
        return {
            "name": self.name, "deck": self.deck,
            "perf_slides": self.perf_slides, "scored": len(scored),
            "on_time": len(on),
            "on_time_pct": round(100 * len(on) / len(scored), 1) if scored else None,
            "median_lead": round(statistics.median(leads), 2) if leads else None,
            "wrong_pct": round(100 * self.wrong_time_s / self.sung_time_s, 1) if self.sung_time_s else None,
            "re_anchors": self.re_anchors,
            "mean_transcribe_s": round(self.transcribe_s / self.windows, 2) if self.windows else None,
        }


def follow(deck: list[LyricSlide], windows: list[Window], duration: float,
           trace: bool = False, tick_s: float = 0.05
           ) -> tuple[list[tuple[float, int]], list[tuple[float, float]], AcousticPosition]:
    """Drive a deck from cached windows. Returns what was shown, and the estimate."""
    pos = make_estimator(deck, duration=deck[-1].end_s if deck else duration)
    cues = build_cues(deck)
    sched = CueScheduler(cues)
    pos.seed(0.0)
    shown: list[tuple[float, int]] = []
    f = sched.open(0.0)
    if f:
        shown.append((0.0, f.slide_index))
    est: list[tuple[float, float]] = []
    served = 0.0
    sure = lambda t: pos.confident(t) and not getattr(pos, "provisional", False)  # noqa: E731
    for w in windows:
        ready = w.t + w.elapsed
        t = served
        while t < ready:
            if sure(t):
                fired = sched.tick(t, pos.predict(t), pos.uncertainty(t), epoch=pos.re_anchors)
                if fired:
                    shown.append((t, fired.slide_index))
                    if trace:
                        print(f"    {t:7.1f}s  FIRE -> deck {fired.slide_index:<3}"
                              f" (est {fired.song_t:.1f}s{', skipped %d' % fired.skipped if fired.skipped else ''}"
                              f"{', rewound' if fired.rewound else ''})")
                    continue
                p = pos.predict(t)
                if p is not None and int(t * 4) != int((t - tick_s) * 4):
                    est.append((t, p))
            t += tick_s
        served = ready
        obs = pos.observe([(x, w.start + rel) for x, rel in w.words])
        if trace:
            heard = " ".join(x for x, _ in w.words)[:90]
            print(f"    {w.t:7.1f}s  {'pos %6.1fs w%.1f' % (obs.song, obs.weight) if obs else 'no fix        '}"
                  f"  | {heard}")
    # Run the scheduler out past the last window.
    t = served
    while t < duration + 5:
        if sure(t):
            fired = sched.tick(t, pos.predict(t), pos.uncertainty(t), epoch=pos.re_anchors)
            if fired:
                shown.append((t, fired.slide_index))
                continue
        t += tick_s
    return shown, est, pos


def score(name: str, deck_name: str, perf: list[LyricSlide], deck: list[LyricSlide],
          shown: list[tuple[float, int]], windows: list[Window],
          est: Optional[list[tuple[float, float]]] = None) -> Result:
    mapping = map_slides(perf, deck)
    est = est or []

    def est_at(t: float) -> Optional[float]:
        best = None
        for at, song in est:
            if at <= t:
                best = song
            else:
                break
        return best
    res = Result(name=name, deck=deck_name, perf_slides=len(perf),
                 windows=len(windows), transcribe_s=sum(w.elapsed for w in windows))

    def on_screen(t: float) -> Optional[int]:
        cur = None
        for at, idx in shown:
            if at <= t:
                cur = idx
            else:
                break
        return cur

    deck_norm = {d.index: _norm(d.text) for d in deck}

    def same_words(a: Optional[int], b: Optional[int]) -> bool:
        if a is None or b is None:
            return False
        if a == b:
            return True
        return SequenceMatcher(None, deck_norm[a], deck_norm[b], autojunk=False).ratio() >= 0.9

    for p in perf:
        want = mapping.get(p.index)
        cur = on_screen(p.start_s)
        up_at = None
        if want is not None:
            for at, idx in shown:
                if at <= p.start_s and same_words(idx, want):
                    up_at = at
        o = Outcome(p.index, p.text.split("\n")[0][:44], p.start_s, want, cur, up_at)
        o.right_words = same_words(cur, want)
        o.est_song = est_at(p.start_s)
        o.want_span = (deck[want].start_s, deck[want].end_s) if want is not None else None
        res.outcomes.append(o)
        # Time the words were being sung with the wrong slide up. A slide is
        # "being sung" from its stamp to the next stamp, capped at 12 s so an
        # instrumental after it is not charged to it.
        if want is not None:
            end = min(p.end_s, p.start_s + 12.0)
            t = p.start_s
            while t < end:
                res.sung_time_s += 0.25
                if not same_words(on_screen(t), want):
                    res.wrong_time_s += 0.25
                t += 0.25
    return res


# --------------------------------------------------------------------------- #
# sources
# --------------------------------------------------------------------------- #

def _slides_of(lyrics: FetchedLyrics, duration: float) -> list[LyricSlide]:
    return to_slides(lyrics, song_duration=duration)


def mic_case(slug: str) -> Optional[tuple[str, str, list[LyricSlide], list[LyricSlide], np.ndarray]]:
    manifest = json.loads(PLAYLIST.read_text())
    row = next((s for s in manifest["songs"] if s["slug"] == slug), None)
    wav = RECORDINGS / f"{slug}.wav"
    if not row or not wav.exists():
        print(f"  skip {slug}: no manifest row or recording")
        return None
    artist = ARTISTS.get(slug, "")
    # The artist hint narrows the search, but LRCLIB credits live cuts to
    # collaborators ("Passion, Melodie Malone") and the strict match can throw
    # away the only entry whose stamps fit. Fall back to duration alone, which
    # is what the product does for these captures.
    live = fetch(row["track"], row["duration"], artist_hint=artist)
    if not live or not live.synced:
        live = fetch(row["track"], row["duration"])
    perf = _slides_of(live, row["duration"]) if live else []
    if not perf:
        print(f"  skip {slug}: no synced lyrics for the live cut (ground truth)")
        return None
    studio = studio_lyrics(row["track"], artist, row["duration"])
    deck = _slides_of(studio, studio.duration) if studio else []
    if not deck:
        print(f"  skip {slug}: no studio version on LRCLIB")
        return None
    name = f"{row['track']} (mic, {row['duration']:.0f}s)"
    deck_name = f"{studio.artist} — {studio.track} [{studio.album}] {studio.duration:.0f}s"
    return name, deck_name, perf, deck, load_audio(wav)


def pair_cases(title: str) -> list[tuple[str, str, list[LyricSlide], list[LyricSlide], np.ndarray]]:
    pool = [r for r in usable_songs()
            if _norm(re.sub(r"\s*[\(\[].*?[\)\]]", "", r["name"])) == _norm(title)]
    if len(pool) < 2:
        print(f"  skip pair {title}: need two artists in the corpus, have {len(pool)}")
        return []
    loaded = []
    for r in pool:
        track = probe(r["path"])
        slides = DeckLoader(None, dry_run=True).load(NowPlaying(
            track.key, track.name, track.artist, track.album, track.duration, 0.0, False))
        if slides:
            loaded.append((track, slides))
    cases = []
    for i, (perf_track, perf_slides) in enumerate(loaded):
        for j, (deck_track, deck_slides) in enumerate(loaded):
            if i == j:
                continue
            name = f"{perf_track.artist} — {perf_track.name} ({perf_track.duration:.0f}s)"
            deck_name = f"{deck_track.artist} — {deck_track.name} ({deck_track.duration:.0f}s)"
            cases.append((name, deck_name, perf_slides, deck_slides, load_audio(perf_track.path)))
    return cases


def all_pair_titles() -> list[str]:
    seen: dict[str, set] = {}
    for r in usable_songs():
        k = _norm(re.sub(r"\s*[\(\[].*?[\)\]]", "", r["name"]))
        seen.setdefault(k, set()).add(r["artist"])
    return [k for k, v in seen.items() if len(v) > 1]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def run_case(case, args) -> Result:
    name, deck_name, perf, deck, audio = case
    key = hashlib.sha1(name.encode()).hexdigest()[:8] + "-" + re.sub(r"[^a-z0-9]+", "-", name.lower())[:40]
    print(f"\n=== room: {name}")
    print(f"    deck: {deck_name}  ({len(deck)} slides; performance has {len(perf)})")
    prompt = ""
    if getattr(args, "prime", False):
        from src.lyric_engine import lyric_prompt
        prompt = lyric_prompt("\n".join(s.text for s in deck), style=AppConfig().whisper.prompt_style)
    windows = hear(audio, key, args.model, args.hop, args.buffer, use_cache=not args.no_cache,
                   prompt=prompt)
    charged = args.latency if args.latency is not None else MODEL_LATENCY_S.get(args.model)
    if charged:
        windows = [Window(w.t, w.start, w.words, charged) for w in windows]
    shown, est, pos = follow(deck, windows, len(audio) / SAMPLE_RATE, trace=args.trace)
    res = score(name, deck_name, perf, deck, shown, windows, est)
    res.re_anchors = pos.re_anchors
    s = res.summary()
    print(f"    on time {s['on_time']}/{s['scored']} ({s['on_time_pct']}%)  "
          f"median lead {s['median_lead']}s  wrong-slide time {s['wrong_pct']}%  "
          f"re-anchors {s['re_anchors']}  transcribe {s['mean_transcribe_s']}s/window")
    if args.per_slide:
        for o in res.outcomes:
            flag = "  - " if not o.scored else ("ok  " if o.on_time else "WRONG")
            lead = f"{o.lead:+5.1f}s" if o.lead is not None else "     -"
            where = ""
            if o.want_span is not None:
                a, b = o.want_span
                e = o.est_song
                where = (f" est {e:6.1f}s vs deck [{a:5.1f},{b:5.1f}]" if e is not None
                         else f" est   none vs deck [{a:5.1f},{b:5.1f}]")
            print(f"      {flag} perf {o.perf_index:<3} @{o.stamp:6.1f}s want {str(o.wanted):>4} "
                  f"got {str(o.shown):>4} lead {lead}{where}  {o.text}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mic", action="append", default=[], help="live capture slug")
    ap.add_argument("--pair", action="append", default=[], help="song title with 2+ artists in the corpus")
    ap.add_argument("--all", action="store_true", help="every mic capture and every corpus pair")
    ap.add_argument("--all-mic", action="store_true")
    ap.add_argument("--model", default=AppConfig().whisper.model_size)
    ap.add_argument("--hop", type=float, default=AppConfig().audio.chunk_duration)
    ap.add_argument("--buffer", type=float, default=float(AppConfig().audio.buffer_size))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--latency", type=float, default=None,
                    help="seconds charged per transcription (default: the model's measured cost)")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--prime", action="store_true",
                    help="prime Whisper with the deck's lyrics (LyricEngine.prime)")
    ap.add_argument("--per-slide", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    mics = list(args.mic)
    pairs = list(args.pair)
    if args.all or args.all_mic:
        manifest = json.loads(PLAYLIST.read_text())
        mics += [s["slug"] for s in manifest["songs"]
                 if (RECORDINGS / f"{s['slug']}.wav").exists() and s["slug"] not in mics]
    if args.all:
        pairs += [t for t in all_pair_titles() if t not in pairs]

    results: list[Result] = []
    for slug in mics:
        case = mic_case(slug)
        if case:
            results.append(run_case(case, args))
    for title in pairs:
        for case in pair_cases(title):
            results.append(run_case(case, args))

    if results:
        scored = sum(r.summary()["scored"] for r in results)
        on = sum(r.summary()["on_time"] for r in results)
        wrong = sum(r.wrong_time_s for r in results)
        sung = sum(r.sung_time_s for r in results)
        print(f"\n{'=' * 70}")
        print(f"{len(results)} performances, {scored} sung lines with a slide to show")
        print(f"  right slide up when the line was sung : {on}/{scored} ({100 * on / max(1, scored):.1f}%)")
        print(f"  time a wrong slide was up while singing: {100 * wrong / max(1, sung):.1f}%")
        perfect = sum(1 for r in results if r.summary()["on_time"] == r.summary()["scored"])
        print(f"  performances with every line right     : {perfect}/{len(results)}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps([r.summary() for r in results], indent=2))
        print(f"  written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
