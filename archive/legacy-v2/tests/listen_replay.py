"""Replay audio through the LISTENING path against the song's REAL lyrics.

This exists because `harness.build_reference` builds its "reference deck" out of
Whisper's own transcription of the recording, and then `harness.simulate` scores
Whisper against Whisper. That measures self-consistency. It cannot fail for the
reason the room fails, because on Sunday the deck holds the *real* words:

    reference deck : "I want to send you a minute here, you've done."
    real lyric     : "I want to spend my minutes here with You"

A matcher can ace the first and never once find the second. So this harness
throws the derived deck away and matches against the slides that LRCLIB and the
deck builder actually produce — the same objects that get exported into the .pro
file — and scores every slide on the only question the room asks:

    was the slide on screen before its first word was sung?

Two sources, because they answer different questions:

    --source   decode the song file. Clean audio, sample-exact alignment with
               the stamps. Isolates *matching* from *acoustics*: a failure here
               is the matcher's, with the room given no chance to be blamed.
    --mic      a microphone capture from tests/recordings. Adds the room, the
               speaker, and the 30 % volume cap on top.

Transcription latency is charged against the fire time. A window that closes at
t=45 s cannot move a slide until faster-whisper returns, and pretending
otherwise flatters every number by roughly the model's decode time.

    python -m tests.listen_replay --songs 6
    python -m tests.listen_replay --track "Indescribable" --trace
    python -m tests.listen_replay --mic who-you-say-i-am-live
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from loguru import logger  # noqa: E402

from src import lyric_engine as _le  # noqa: E402
from src.acoustic_position import AcousticPosition, OnsetDetector  # noqa: E402
from src.particle_position import make_estimator  # noqa: E402
from src.config import AppConfig  # noqa: E402
from src.deck_loader import DeckLoader  # noqa: E402
from src.local_playback import decode, probe  # noqa: E402
from src.listen_driver import CueScheduler  # noqa: E402
from src.lyric_engine import LyricEngine  # noqa: E402
from src.lyrics_source import fetch, to_slides  # noqa: E402
from src.now_playing import NowPlaying  # noqa: E402
from src.timeline_driver import build_cues  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "workspace" / "local-corpus.json"
RECORDINGS = ROOT / "tests" / "recordings"
OUT = ROOT / "workspace" / "listen-replay.json"
SAMPLE_RATE = 16000


# --------------------------------------------------------------------------- #
# simulated clock
# --------------------------------------------------------------------------- #

class FakeClock:
    """Stands in for `time` inside the engine so debounce runs on song time.

    The engine asks the clock two things — how long since the last move
    (debounce) and how long it has been stalled (window widening). Both are
    meaningless against wall time when a 5-minute song replays in 40 seconds,
    and leaving them on wall time silently disables debounce, which is one of
    the few things standing between a noisy window and a runaway advance.
    """

    def __init__(self):
        self.now = 0.0

    def time(self) -> float:
        return self.now


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #

@dataclass
class SlideOutcome:
    index: int
    text: str
    stamp: float                  # when its first word is sung (ground truth)
    fired_at: float | None        # when we'd have put it up, None = never
    section: str = ""

    @property
    def reached(self) -> bool:
        return self.fired_at is not None

    @property
    def lead(self) -> float | None:
        """Seconds the slide was up before its first word. Negative = late."""
        if self.fired_at is None:
            return None
        return self.stamp - self.fired_at

    @property
    def on_time(self) -> bool:
        return self.fired_at is not None and self.fired_at <= self.stamp


@dataclass
class SongResult:
    track: str
    slides: int
    source: str
    outcomes: list[SlideOutcome] = field(default_factory=list)
    windows: int = 0
    transcribe_s: float = 0.0
    trace: list[dict] = field(default_factory=list)
    obs_err: list[float] = field(default_factory=list)
    error: str = ""

    @property
    def reached(self) -> int:
        return sum(1 for o in self.outcomes if o.reached)

    @property
    def on_time(self) -> int:
        return sum(1 for o in self.outcomes if o.on_time)

    def summary(self) -> dict:
        leads = [o.lead for o in self.outcomes if o.lead is not None]
        late = [-l for l in leads if l < 0]
        return {
            "track": self.track,
            "source": self.source,
            "slides": self.slides,
            "reached": self.reached,
            "on_time": self.on_time,
            "on_time_pct": round(100 * self.on_time / self.slides, 1) if self.slides else 0.0,
            "median_lead": round(statistics.median(leads), 2) if leads else None,
            "worst_late": round(max(late), 2) if late else 0.0,
            "windows": self.windows,
            "mean_transcribe_s": round(self.transcribe_s / self.windows, 2) if self.windows else 0.0,
            # Only meaningful for --source, where wall time IS song time: the
            # median signed error of every acoustic reading. A non-zero median
            # is bias, not noise, and bias is what the fit hides by folding it
            # into the offset — which then fires every cue late by that much.
            "obs_bias": round(statistics.median(self.obs_err), 3) if self.obs_err else None,
            "obs_n": len(self.obs_err),
            "error": self.error,
        }


# --------------------------------------------------------------------------- #
# the replay itself
# --------------------------------------------------------------------------- #

def replay_predictive(slides, audio: np.ndarray, source: str, track: str,
                      config: AppConfig | None = None, trace: bool = False,
                      model=None, song_id: str = "") -> SongResult:
    """Localize acoustically, then fire cues on a clock — the predictive path.

    The reactive engine decides slide-by-slide and is therefore never earlier
    than `hop + transcribe`. This one uses the audio only to answer "where in
    the song are we", and hands the firing to the same `build_cues` arithmetic
    the file-playhead path uses, run by a 50 ms scheduler. A window arriving
    late now lags an *estimate* rather than missing a deadline.
    """
    config = config or AppConfig()
    hop = config.audio.chunk_duration
    buf = config.audio.buffer_size

    engine = LyricEngine(config.whisper, config.matching)
    pos = make_estimator(slides, duration=len(audio) / SAMPLE_RATE)
    cues = build_cues(slides, model=model, song_id=song_id, title=track)

    res = SongResult(track=track, slides=len(slides), source=source)
    fired_at: dict[int, float] = {}
    sched = CueScheduler(cues)
    served = 0.0          # wall time up to which the scheduler has already run

    def record(f):
        fired_at.setdefault(f.slide_index, f.at)
        if trace:
            res.trace.append({
                "t": round(f.at, 1), "cur": f.slide_index, "conf": 1.0,
                "fire": f.slide_index,
                "why": f"cue @ song {f.song_t:.1f}s"
                       + (f", skipped {f.skipped}" if f.skipped else ""),
                "heard": ""})

    # The deck is on screen before the band starts; its first slide goes up with
    # it rather than waiting for an anchor that only the singing can provide.
    opened = sched.open(0.0)
    if opened:
        record(opened)

    def run_scheduler(frm: float, to: float):
        """Advance the 50 ms firing loop over [frm, to) with today's estimate."""
        if trace and sched.next_cue < len(cues):
            ok = pos.confident(frm)
            pred = pos.predict(frm)
            res.trace.append({
                "t": round(frm, 1), "cur": -2, "conf": 0.0, "fire": None,
                "why": (f"sched {'ok ' if ok else 'BLIND'} "
                        f"pred={pred:.1f}s " if pred is not None else
                        f"sched {'ok ' if ok else 'BLIND'} pred=none ")
                       + f"next cue {sched.next_cue}@{cues[sched.next_cue].fire_at:.1f}s",
                "heard": ""})
        t = frm
        while t < to:
            if pos.confident(t):
                f = sched.tick(t, pos.predict(t), pos.uncertainty(t),
                               epoch=pos.re_anchors)
                if f:
                    record(f)
                    continue
            t += 0.05

    total = len(audio) / SAMPLE_RATE
    # A file begins where the song begins, so the start is known rather than
    # detected, and the opening slides can fire before anyone has sung. Note
    # what this does NOT measure: `OnsetDetector`, which is how the live
    # follower finds the downbeat in a room that was never silent. There is no
    # pre-roll in a decode to detect against — the first sample is already the
    # music — so onset detection is exercised by tests.live_listen, not here.
    pos.seed(0.0)
    t = hop
    while t <= total:
        seg = audio[max(0, int((t - buf) * SAMPLE_RATE)):int(t * SAMPLE_RATE)]
        win_start = max(0.0, t - buf)

        t0 = time.time()
        words = engine.transcribe_words(seg, SAMPLE_RATE)
        latency = time.time() - t0
        res.transcribe_s += latency
        res.windows += 1

        ready = t + latency
        # Everything before this estimate existed runs on the previous one.
        run_scheduler(served, ready)
        served = ready

        obs = pos.observe([(w, win_start + rel) for w, rel in words])
        if obs is not None:
            res.obs_err.append(obs.song - obs.wall)
        if trace:
            res.trace.append({
                "t": round(t, 1),
                "cur": -1,
                "conf": round(obs.spread, 2) if obs else 0.0,
                "fire": None,
                "why": (f"pos {obs.song:.1f}s err {obs.song - obs.wall:+.2f}s "
                        f"({obs.matched}w)" if obs else "no fix"),
                "heard": " ".join(w for w, _ in words)[:110],
            })
        t += hop

    run_scheduler(served, total + 5)

    for s in slides:
        res.outcomes.append(SlideOutcome(
            index=s.index, text=s.text.split("\n")[0][:48],
            stamp=s.start_s, fired_at=fired_at.get(s.index), section=s.section,
        ))
    return res


def load_audio(path: Path) -> np.ndarray:
    """Mono float32 at 16 kHz, from a song file or a mic capture WAV."""
    if path.suffix.lower() == ".wav":
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            # Mic captures are written at 16 kHz; anything else is a mistake
            # worth failing loudly on rather than silently resampling.
            raise ValueError(f"{path.name}: expected {SAMPLE_RATE} Hz, got {sr}")
        return audio.astype(np.float32)
    audio = decode(path, sample_rate=SAMPLE_RATE)
    return audio.mean(axis=1).astype(np.float32)


def replay(slides, audio: np.ndarray, source: str, track: str,
           config: AppConfig | None = None, trace: bool = False,
           offset: float = 0.0) -> SongResult:
    """Walk the audio in live-sized windows and record when each slide fires."""
    config = config or AppConfig()
    hop = config.audio.chunk_duration          # 3 s
    buf = config.audio.buffer_size             # 12 s

    engine = LyricEngine(config.whisper, config.matching)
    engine.load_song("\n\n".join(s.text for s in slides))

    clock = FakeClock()
    real_time = _le.time
    _le.time = clock                            # engine now runs on song time

    res = SongResult(track=track, slides=len(slides), source=source)
    fired_at: dict[int, float] = {}
    try:
        total = len(audio) / SAMPLE_RATE
        t = offset + hop
        while t <= total:
            seg = audio[max(0, int((t - buf) * SAMPLE_RATE)):int(t * SAMPLE_RATE)]

            t0 = real_time.time()
            text = engine.transcribe(seg, SAMPLE_RATE)
            latency = real_time.time() - t0
            res.transcribe_s += latency
            res.windows += 1

            # The slide cannot move before the transcription comes back.
            clock.now = t + latency

            r = engine.match_lyrics(text)
            if trace:
                res.trace.append({
                    "t": round(t, 1),
                    "cur": engine.get_current_slide(),
                    "conf": round(r.confidence, 3),
                    "fire": r.suggestion.index if r.suggestion else None,
                    "why": r.suggestion.reason if r.suggestion else "",
                    "heard": text[:110],
                })
            if r.suggestion:
                idx = r.suggestion.index
                engine.confirm_move(idx)
                fired_at.setdefault(idx, clock.now)
            t += hop
    finally:
        _le.time = real_time

    for s in slides:
        res.outcomes.append(SlideOutcome(
            index=s.index, text=s.text.split("\n")[0][:48],
            stamp=s.start_s, fired_at=fired_at.get(s.index), section=s.section,
        ))
    return res


# --------------------------------------------------------------------------- #
# song selection
# --------------------------------------------------------------------------- #

def usable_songs() -> list[dict]:
    """Corpus entries with trustworthy synced lyrics, most varied first."""
    if not CORPUS.exists():
        raise SystemExit("no workspace/local-corpus.json — run tests.local_corpus first")
    rows = json.loads(CORPUS.read_text())
    ok = [r for r in rows
          if r.get("synced") and r.get("slides", 0) >= 5 and r.get("coverage", 0) > 0.5]

    # One entry per song. The same track sits in two or three places on this
    # Mac (a local copy and an iCloud one), and counting those as separate
    # songs would inflate a soak run: 147 "songs" here are 68 real ones, and a
    # hundred-song claim built out of duplicates would be a fiction. Prefer the
    # longest file when a song has copies, since a truncated rip is the usual
    # reason two copies differ.
    best: dict[tuple[str, str], dict] = {}
    for r in ok:
        key = (r.get("artist", "").strip().lower(), r.get("name", "").strip().lower())
        if key not in best or r.get("duration", 0) > best[key].get("duration", 0):
            best[key] = r
    ok = list(best.values())
    # Spread across genre and artist: eight tracks off one album share an
    # engineer and a vocal mix, and pass or fail together.
    by_genre: dict[str, list[dict]] = {}
    for r in ok:
        by_genre.setdefault(r.get("genre") or "?", []).append(r)
    for v in by_genre.values():
        v.sort(key=lambda r: r["duration"])

    # Round-robin the genres so a short run is varied rather than alphabetical,
    # and take a new artist first each pass. Songs by an artist already seen are
    # *deferred*, never dropped: a long soak needs every song there is, and
    # discarding them silently capped the pool at 47 when 147 were usable.
    spread: list[dict] = []
    deferred: list[dict] = []
    seen_artist: set[str] = set()
    while any(by_genre.values()):
        for g in sorted(by_genre):
            bucket = by_genre[g]
            while bucket:
                r = bucket.pop(0)
                if r.get("artist") in seen_artist:
                    deferred.append(r)
                    continue
                seen_artist.add(r.get("artist", ""))
                spread.append(r)
                break
    return spread + deferred


def slides_for(entry: dict):
    track = probe(entry["path"])
    loader = DeckLoader(None, dry_run=True)
    return track, loader.load(NowPlaying(
        track.key, track.name, track.artist, track.album, track.duration, 0.0, False))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--songs", type=int, default=6, help="how many songs to replay")
    ap.add_argument("--track", help="replay one track by name substring")
    ap.add_argument("--mic", help="replay a mic capture (slug from tests/recordings)")
    ap.add_argument("--trace", action="store_true", help="print every window")
    ap.add_argument("--reactive", action="store_true",
                    help="use the old window-by-window matcher instead")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    run = replay if args.reactive else replay_predictive

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    results: list[SongResult] = []

    if args.mic:
        wav = RECORDINGS / f"{args.mic}.wav"
        if not wav.exists():
            raise SystemExit(f"no recording {wav}")
        manifest = json.loads((ROOT / "tests" / "live_playlist" / "playlist.json").read_text())
        row = next((s for s in manifest["songs"] if s["slug"] == args.mic), None)
        if not row:
            raise SystemExit(f"{args.mic} is not in the playlist manifest")
        # These captures were played from Apple Music, so the songs are not
        # files in the local corpus. Resolve their lyrics the same way the app
        # does at runtime — by title *and exact duration*, which is what keeps
        # LRCLIB from confidently returning a different song of the same name.
        got = fetch(row["track"], row["duration"])
        slides = to_slides(got, song_duration=row["duration"]) if got else []
        if not slides:
            raise SystemExit(f"no synced lyrics for {row['track']}")
        print(f"\n=== {row['track']} — MIC capture, real lyrics ===")
        results.append(run(slides, load_audio(wav), "mic", row["track"], trace=args.trace))
    else:
        pool = usable_songs()
        if args.track:
            pool = [r for r in pool if args.track.lower() in r["name"].lower()]
            if not pool:
                raise SystemExit(f"no corpus song matching '{args.track}'")
        for entry in pool[:args.songs]:
            try:
                track, slides = slides_for(entry)
            except Exception as e:
                print(f"  skip {entry['name']}: {e}")
                continue
            if not slides:
                print(f"  skip {entry['name']}: no slides")
                continue
            name = f"{track.artist} — {track.name}"
            print(f"\n=== {name} ({track.duration:.0f}s, {len(slides)} slides) ===")
            t0 = time.time()
            res = run(slides, load_audio(track.path), "source", name, trace=args.trace)
            results.append(res)
            s = res.summary()
            print(f"  reached {s['reached']}/{s['slides']}  "
                  f"on time {s['on_time']}/{s['slides']} ({s['on_time_pct']}%)  "
                  f"median lead {s['median_lead']}s  worst late {s['worst_late']}s  "
                  f"[{time.time() - t0:.0f}s wall]")

    if args.trace:
        for res in results:
            print(f"\n--- trace: {res.track}")
            for w in sorted(res.trace, key=lambda w: w["t"]):
                if w["fire"] is not None:
                    print(f"  {w['t']:6.1f}s   FIRE→{w['fire']:<3} ({w['why']})")
                else:
                    print(f"  {w['t']:6.1f}s   {w['why']:<34} | {w['heard']}")
        for res in results:
            print(f"\n--- per-slide: {res.track}")
            for o in res.outcomes:
                when = f"{o.fired_at:7.1f}s" if o.fired_at is not None else "  never"
                lead = f"{o.lead:+6.1f}s" if o.lead is not None else "      -"
                flag = "ok " if o.on_time else ("LATE" if o.reached else "MISS")
                print(f"  {flag} slide {o.index:<3} stamp {o.stamp:7.1f}s fired {when} "
                      f"lead {lead}  {o.text}")

    if results:
        tot_slides = sum(r.slides for r in results)
        tot_on = sum(r.on_time for r in results)
        tot_reached = sum(r.reached for r in results)
        print(f"\n{'=' * 66}")
        print(f"{len(results)} songs, {tot_slides} slides")
        print(f"  reached : {tot_reached}/{tot_slides} ({100*tot_reached/tot_slides:.1f}%)")
        print(f"  on time : {tot_on}/{tot_slides} ({100*tot_on/tot_slides:.1f}%)")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps([r.summary() for r in results], indent=2))
        print(f"  written : {args.out}")


if __name__ == "__main__":
    main()
