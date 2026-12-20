"""A hundred performances through the speakers, into the microphone, onto the screen.

This is the proving test. Everything else in `tests/` isolates one piece; this
plays the hundred cases of `tests.pool` in a row out of this Mac's speakers at
the operator's 30 % cap, listens on the built-in microphone, drives real
ProPresenter, and asks ProPresenter what it showed. Nothing is mocked unless
`--dry-run` says so.

Scored the way the room scores it, per sung line:

    was the slide carrying THOSE WORDS on the screen before the line's first
    word — text-equal, so the second copy of a chorus is as right as the first —

and, for every hand-off, how long after the previous slide's SECOND-TO-LAST
WORD (located the way `build_cues` locates it) the incoming slide went up.
Where we own the playback the clock is the DAC's playhead; where Music.app
plays, it is Music's own position carried on the wall clock.

Two verdicts per case. STRICT: every line. RECOVERY: lines inside eight
seconds of an unplanned change are exempt, and how long after the change the
screen took to come right is reported instead. A case PASSES on STRICT — or,
when the band did something unplanned, on RECOVERY: the first line of a
section the band went back to is judged at the instant they went, before
the change is audible to anyone, and no follower can be right there. What
is asked of it is that the screen comes right within eight seconds (measured
out loud: 3.5 s on a repeat; on a vamp, from when singing resumes). The run
passes on 100/100 and nothing less.

    python -m tests.live_hundred --plan                 # the hundred, printed; no audio, no ProPresenter
    python -m tests.live_hundred --dry-run              # cached transcriptions through a fake ProPresenter
    python -m tests.live_hundred --check-pp             # ProPresenter reachable, a deck indexes, read-back answers
    python -m tests.live_hundred                        # the real thing: plays audio
    python -m tests.live_hundred --resume --kinds repeat,skip,vamp
    python -m tests.live_hundred --only cover:who-you-say-i-am-live

Every case appends one row to `workspace/hundred.jsonl` as it finishes, so a
run that dies at case ninety keeps the first eighty-nine and `--resume`
continues from there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from loguru import logger  # noqa: E402

from src.lyrics_source import LyricSlide  # noqa: E402
from src.section_timing import DEFAULT_WORD_RATE, TimingModel, estimate_word_rate, song_key  # noqa: E402
from src.timeline_driver import _word_count, build_cues  # noqa: E402
from src.listen_driver import WORDS_ON_SCREEN, WORDS_RESPECT_S  # noqa: E402
from tests import pool as pool_mod  # noqa: E402
from tests.pool import MUTATIONS, slides_from_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "workspace" / "hundred.jsonl"
POOL = pool_mod.OUT
# Learned leads go to their own store: `tests.live_listen` and friends write to
# the production timing.json, which the map calls out as a trap — a hundred
# test songs would teach the service their hand-offs. `--production-store`
# opts back in deliberately.
TIMING_STORE = ROOT / "workspace" / "hundred-timing.json"
COVER_CACHE = ROOT / "workspace" / "cover-words"
CAPTURES = ROOT / "workspace" / "captures"
FLOW_CACHE = ROOT / "workspace" / "flow-words"
SAMPLE_RATE_16K = 16000

# How alike a line on a slide and the line being sung must be to be "those
# words". The truth for a cover is the live cut's LRCLIB text and the deck is
# the studio's, so punctuation, "oh"s and capitalisation differ while the words
# do not; 0.8 on normalised text lets those through and stops a line that
# shares only its first half. cover_replay uses 0.6 at whole-slide level and
# 0.9 for "same slide"; a single line has fewer characters to be wrong in.
LINE_MATCH_RATIO = 0.8

# A line is still "being sung" this long after its stamp when nothing follows
# it. The stretch after the last line of a section is an instrumental, not that
# line, and charging it to the line would fail a slide for the break. Same cap
# as cover_replay.
SUNG_CAP_S = 12.0

# The RECOVERY exemption: lines this long after an unplanned change is first
# audible are not held against the case. Eight seconds is the owner's number
# and also, not by coincidence, the floor the word route has for a backward
# correction — two readings a hop apart plus the transcription behind them.
RECOVERY_WINDOW_S = 8.0
# How far after a change the screen is watched for coming right.
RECOVERY_SCAN_S = 60.0
RECOVERY_STEP_S = 0.25
# A slide up ahead of the next line counts as the screen being right only
# when that line is this close: any further and it is a slide for some future
# verse, not a recovery.
RECOVERY_DUE_AHEAD_S = 8.0

# ProPresenter is asked what it is showing this often. `TimelineDeck.run` polls
# at the same rate; a local round trip is ~5 ms and the read-back itself trails
# the trigger by ~230 ms, so polling faster would resolve nothing.
READBACK_POLL_S = 0.1
# `follow()` waits this long past the track before giving up on it.
DEADLINE_SLACK_S = 20.0
# How often the estimator is compared with the true playhead; `follow()`'s rate.
DRIFT_SAMPLE_S = 2.0

# Music.app carries no DAC clock we can read. Its `player position` moves in
# roughly one-second steps and costs an AppleScript round trip, so it is read
# on a side thread this often and the wall clock carries the position between
# reads; a read is only allowed to move the clock when it disagrees by more
# than its own quantisation.
MUSIC_RESYNC_S = 5.0
MUSIC_RESYNC_TOLERANCE_S = 1.5
# A truth line of a cover is scored against a clock that is at best a second
# right, so a line missed by less than this is reported but not failed... no:
# it IS failed. The clock's error is recorded per case instead (`clock`), so a
# reader can see how much of a cover verdict is the clock's doing.

# Whisper cost charged in --dry-run instead of whatever elapsed when the cache
# was made, because another engineer may have been transcribing at the time.
MODEL_LATENCY_S = {"distil-small.en": 3.47, "base.en": 1.46, "tiny.en": 0.74}


# --------------------------------------------------------------------------- #
# scoring — pure functions, unit-tested in tests.test_live_hundred
# --------------------------------------------------------------------------- #

def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", (text or "").lower().replace("\n", " "))).strip()


def carries(slide_text: str, line_text: str) -> bool:
    """Whether a slide has this line's words on it."""
    want = norm(line_text)
    if not want:
        return False
    for line in slide_text.split("\n"):
        have = norm(line)
        if not have:
            continue
        if have == want or (len(want) >= 12 and want in have):
            return True
        if SequenceMatcher(None, have, want, autojunk=False).ratio() >= LINE_MATCH_RATIO:
            return True
    return False


def wanted_slides(deck: list[LyricSlide], line_text: str) -> list[int]:
    """Every deck slide that carries the line — all copies of a chorus."""
    return [s.index for s in deck if carries(s.text, line_text)]


def on_screen(shown: list[tuple[float, int]], t: float) -> Optional[int]:
    cur = None
    for at, idx in shown:
        if at <= t:
            cur = idx
        else:
            break
    return cur


def second_to_last_word_time(prev_t: float, prev_line: str, next_t: float,
                             rate: float, words_from_end: int = 2) -> float:
    """When the outgoing line's second-to-last word is sung — `build_cues`' rule.

    The line runs from its own stamp to the next line's, but across an
    instrumental that span is mostly silence, so it is clamped to how long the
    words take at this song's rate; the word then sits (w-2)/w of the way along.
    """
    w = _word_count(prev_line)
    span = max(0.0, next_t - prev_t)
    sung = min(span, w / rate) if rate else span
    frac = max(0.0, (w - words_from_end) / w)
    return min(prev_t + frac * sung, next_t)


@dataclass
class TruthLine:
    t: float          # performance time of its first word
    text: str


@dataclass
class LineVerdict:
    t: float
    text: str
    wanted: list[int]
    shown: Optional[int]
    right: bool
    exempt: bool = False


@dataclass
class Handoff:
    t: float                     # first word of the incoming line
    text: str
    wanted: list[int]
    up_at: Optional[float]       # when a slide carrying the words went up (before or after t)
    lead: Optional[float]        # t - up_at; negative = it went up late
    word2_t: Optional[float]     # the outgoing line's second-to-last word
    delay: Optional[float]       # up_at - word2_t; the goal wants this small


@dataclass
class Score:
    lines: list[LineVerdict] = field(default_factory=list)
    handoffs: list[Handoff] = field(default_factory=list)
    recoveries: list[dict] = field(default_factory=list)

    @property
    def scored(self) -> int:
        return len(self.lines)

    @property
    def right(self) -> int:
        return sum(1 for v in self.lines if v.right)

    @property
    def wrong(self) -> list[LineVerdict]:
        return [v for v in self.lines if not v.right]

    @property
    def strict(self) -> bool:
        return self.scored > 0 and all(v.right for v in self.lines)

    @property
    def recovery(self) -> bool:
        return self.scored > 0 and all(v.right or v.exempt for v in self.lines)

    def delays(self) -> list[float]:
        return [h.delay for h in self.handoffs if h.delay is not None]

    def leads(self) -> list[float]:
        return [h.lead for h in self.handoffs if h.lead is not None]

    def summary(self) -> dict:
        delays, leads = self.delays(), self.leads()
        return {
            "scored": self.scored, "right": self.right,
            "strict": self.strict, "recovery": self.recovery,
            "exempt_wrong": sum(1 for v in self.lines if v.exempt and not v.right),
            "wrong": [{"t": round(v.t, 1), "text": v.text[:40], "wanted": v.wanted[:4],
                       "shown": v.shown} for v in self.wrong][:8],
            "handoffs": len(self.handoffs),
            "never_up": sum(1 for h in self.handoffs if h.up_at is None),
            "median_lead": round(statistics.median(leads), 2) if leads else None,
            "worst_lead": round(min(leads), 2) if leads else None,
            "median_delay": round(statistics.median(delays), 2) if delays else None,
            "worst_delay": round(max(delays), 2) if delays else None,
            "recoveries": self.recoveries,
        }


def exempt_windows(truth: list[TruthLine], changes: list[tuple[float, str]]) -> list[tuple[float, float]]:
    """[start, end) of performance time the RECOVERY verdict forgives.

    The window opens at the change and closes RECOVERY_WINDOW_S after the first
    line that reveals it. For a repeat or a skip that line is at the change
    itself; for a vamp the band holds for twelve seconds first, and the change
    is not audible in the words until singing resumes.
    """
    out = []
    for c, _ in changes:
        after = [ln for ln in truth if ln.t >= c]
        reveal = after[0].t if after else c
        out.append((c, reveal + RECOVERY_WINDOW_S))
    return out


def score_case(deck: list[LyricSlide], truth: list[TruthLine],
               shown: list[tuple[float, int]], changes: list[tuple[float, str]] = (),
               rate: Optional[float] = None) -> Score:
    """Judge one performance. `shown` is [(performance time, deck slide)]."""
    changes = list(changes)
    rate = rate or (estimate_word_rate(deck) if deck else DEFAULT_WORD_RATE)
    shown = sorted(shown, key=lambda x: x[0])
    texts = {s.index: s.text for s in deck}
    windows = exempt_windows(truth, changes)
    sc = Score()

    prev: Optional[tuple[TruthLine, list[int]]] = None
    for ln in sorted(truth, key=lambda x: x.t):
        wanted = wanted_slides(deck, ln.text)
        if not wanted:
            continue                 # an ad-lib the deck never carries: not scored
        cur = on_screen(shown, ln.t)
        right = cur is not None and carries(texts[cur], ln.text)
        exempt = any(a <= ln.t < b for a, b in windows)
        sc.lines.append(LineVerdict(ln.t, ln.text, wanted, cur, right, exempt))

        # A hand-off is a line the screen has to change for.
        if prev is None or not (set(wanted) & set(prev[1])):
            up_at = None
            if right:
                for at, idx in shown:
                    if at <= ln.t and idx in wanted:
                        up_at = at
            else:
                for at, idx in shown:
                    if at > ln.t and idx in wanted:
                        up_at = at
                        break
            word2 = None
            if prev is not None:
                word2 = second_to_last_word_time(prev[0].t, prev[0].text, ln.t, rate)
            sc.handoffs.append(Handoff(
                t=ln.t, text=ln.text, wanted=wanted, up_at=up_at,
                lead=None if up_at is None else ln.t - up_at,
                word2_t=word2,
                delay=None if (up_at is None or word2 is None) else up_at - word2))
        prev = (ln, wanted)

    # After each change: how long until the screen carried what was being sung.
    # The scan starts at the line that reveals the change, not at the change
    # itself — until that line is sung the previous slide is still the right
    # one, and a scan from the change instant reported every case "recovered
    # in 0.0 s". The screen is right when it carries the line being sung, or
    # the next line due: a slide up ahead of its first word is what a follower
    # is supposed to do, and STRICT never marks it wrong for that.
    scored_lines = sorted(sc.lines, key=lambda v: v.t)
    for (c, what), (_, window_end) in zip(changes, windows):
        recovered = None
        reveal = [v for v in scored_lines if v.t >= c]
        u = reveal[0].t if reveal else c
        while u <= c + RECOVERY_SCAN_S:
            sung = None
            for v in scored_lines:
                if v.t <= u < v.t + SUNG_CAP_S:
                    sung = v
            due = next((v for v in scored_lines if v.t > u), None)
            if due is not None and due.t - u > RECOVERY_DUE_AHEAD_S:
                due = None                # a slide for a line half a minute off is not "right"
            cur = on_screen(shown, u)
            if cur is not None and (
                    (sung is not None and carries(texts[cur], sung.text))
                    or (due is not None and carries(texts[cur], due.text))):
                recovered = u - c
                break
            u += RECOVERY_STEP_S
        after = [v for v in scored_lines if v.t >= c]
        wrong_after = [v for v in after if not v.right
                       and (recovered is None or v.t < c + recovered)]
        sc.recoveries.append({
            "at": round(c, 1), "what": what,
            "singing_resumes_s": round(after[0].t - c, 1) if after else None,
            "recovered_s": None if recovered is None else round(recovered, 1),
            "wrong_lines": len(wrong_after),
            "exempt_until": round(window_end, 1),
        })
    return sc


# --------------------------------------------------------------------------- #
# truth timelines
# --------------------------------------------------------------------------- #

def deck_lines(deck: list[LyricSlide]) -> list[TruthLine]:
    """A straight play sings the deck's own lines at the deck's own stamps."""
    out = []
    for s in deck:
        times = s.line_times or [s.start_s]
        for t, line in zip(times, s.text.split("\n")):
            if line.strip():
                out.append(TruthLine(float(t), line.strip()))
    return sorted(out, key=lambda x: x.t)


def spliced_lines(deck: list[LyricSlide], segments) -> list[TruthLine]:
    """The deck's lines placed on a spliced performance's clock.

    Each segment of the performance is a stretch of song time; a line whose
    stamp falls inside a moving segment is sung at the corresponding
    performance time. A repeated section's lines appear twice, a skipped
    section's not at all, and nothing is sung during a hold.
    """
    out = []
    for seg in segments:
        if seg.rate <= 0:
            continue
        for ln in deck_lines(deck):
            if seg.song_start <= ln.t < seg.song_start + seg.dur * seg.rate:
                out.append(TruthLine(seg.perf_start + (ln.t - seg.song_start) / seg.rate, ln.text))
    return sorted(out, key=lambda x: x.t)


def implied_changes(deck: list[LyricSlide], truth: list[TruthLine],
                    skip_slides: int = 2) -> list[tuple[float, str]]:
    """Where a performance departs from the deck's order — its unplanned changes.

    A cover or the band carries no splice map; the truth is the live cut's
    own lines. Walking them against the deck says where the arrangement went
    back (a tag sung a sixth time where the deck has two copies) or jumped
    ahead (a verse dropped). Those are the same events `live_flow` splices in
    deliberately, and are exempted the same way: nobody can know at the first
    word of a repeat that the band is repeating.
    """
    out: list[tuple[float, str]] = []
    frontier: Optional[int] = None          # furthest slide the flow has reached
    cur: Optional[int] = None
    for ln in truth:
        wanted = wanted_slides(deck, ln.text)
        if not wanted:
            continue
        if cur is None:
            cur = frontier = min(wanted)
            continue
        # the copy the natural flow would pick: the first at or after cur
        ahead = [i for i in wanted if i >= cur]
        nxt = min(ahead) if ahead else None
        if nxt is None:
            # only earlier copies carry these words: the band went back
            back_to = max(wanted)
            out.append((ln.t, f"back to slide {back_to}"))
            cur = back_to
        elif nxt - cur > skip_slides:
            out.append((ln.t, f"ahead to slide {nxt}"))
            cur = nxt
        else:
            cur = nxt
        frontier = max(frontier or 0, cur)
    return out


def truth_from_json(rows: list[dict]) -> list[TruthLine]:
    return sorted((TruthLine(float(r["t"]), str(r["text"])) for r in rows), key=lambda x: x.t)


def render_segments(audio: np.ndarray, segments, sample_rate: int) -> np.ndarray:
    """Rebuild a spliced performance at another sample rate from its segment plan.

    `live_flow.build` splices 16 kHz mono for Whisper; the speakers want the
    44.1 kHz stereo decode. Both come from the same plan, so the truth mapping
    holds for either to within a sample. A held bar is re-tiled the way `build`
    tiles it: the four seconds before the downbeat, three times.
    """
    parts = []
    for seg in segments:
        n = int(round(seg.dur * sample_rate))
        if seg.rate > 0:
            a = int(round(seg.song_start * sample_rate))
            piece = audio[a:a + n]
        else:
            a = seg.song_start
            bar = audio[int(max(0.0, a - 4.0) * sample_rate):int(a * sample_rate)]
            piece = np.concatenate([bar] * 3)[:n] if len(bar) else audio[:0]
        parts.append(piece)
    return np.concatenate(parts) if parts else audio[:0]


def at_level(audio16: np.ndarray, play: dict) -> np.ndarray:
    """The array scaled to the level the case states (`rms`, or a legacy `gain`)."""
    a = np.asarray(audio16, dtype=np.float32)
    if play.get("rms"):
        cur = float(np.sqrt(np.mean(a * a))) or 1e-6
        a = a * (float(play["rms"]) / cur)
    elif play.get("gain"):
        a = a * float(play["gain"])
    return np.clip(a, -0.95, 0.95)


def to_16k_mono(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    if sample_rate == SAMPLE_RATE_16K:
        return mono.astype(np.float32)
    n = int(len(mono) * SAMPLE_RATE_16K / sample_rate)
    src = np.arange(len(mono)) / sample_rate
    dst = np.arange(n) / SAMPLE_RATE_16K
    return np.interp(dst, src, mono).astype(np.float32)


def to_player_rate(mono16k: np.ndarray, sample_rate: int) -> np.ndarray:
    """A 16 kHz mono capture as (frames, 2) at the player's rate."""
    n = int(len(mono16k) * sample_rate / SAMPLE_RATE_16K)
    src = np.arange(len(mono16k)) / SAMPLE_RATE_16K
    dst = np.arange(n) / sample_rate
    up = np.interp(dst, src, mono16k).astype(np.float32)
    return np.repeat(up[:, None], 2, axis=1)


# --------------------------------------------------------------------------- #
# bookkeeping — resume, streaks, the report
# --------------------------------------------------------------------------- #

FINAL = ("pass", "fail")


def saved_capture(rows_path: Path, case_id: str) -> Optional[np.ndarray]:
    """The microphone capture a live run saved for this case, on the playhead's clock."""
    import soundfile as sf
    for r in load_done(rows_path).values():
        if r.get("id") != case_id or not r.get("capture") or r.get("capture_offset_s") is None:
            continue
        p = Path(r["capture"])
        if not p.exists():
            continue
        audio, sr = sf.read(str(p), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE_16K:
            audio = to_16k_mono(audio, sr)
        return audio[int(float(r["capture_offset_s"]) * SAMPLE_RATE_16K):]
    return None


def passes(row: dict) -> bool:
    """The pass rule: STRICT, or RECOVERY where the band changed the plan."""
    if row.get("strict"):
        return True
    return bool(row.get("changes")) and bool(row.get("recovery"))


def load_done(path: Path) -> dict[str, dict]:
    """Latest row per case id; a case re-run later replaces its earlier row."""
    done: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("id"):
                done[row["id"]] = row
    return done


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def select_cases(plan: list[dict], done: dict[str, dict], resume: bool = False,
                 only: Optional[list[str]] = None, kinds: Optional[list[str]] = None,
                 max_cases: int = 0) -> list[dict]:
    cases = list(plan)
    if kinds:
        cases = [c for c in cases if c["kind"] in kinds]
    if only:
        cases = [c for c in cases if any(o == c["id"] or o in c["id"] for o in only)]
    if resume:
        # Errors and skips are re-run; a verdict stands.
        cases = [c for c in cases if done.get(c["id"], {}).get("status") not in FINAL]
    if max_cases:
        cases = cases[:max_cases]
    return cases


def streaks(rows: list[dict]) -> tuple[int, int]:
    """(current, longest) run of STRICT passes, in the order the rows were made."""
    cur = longest = 0
    for r in rows:
        if r.get("status") in FINAL:
            cur = cur + 1 if r.get("strict") else 0
            longest = max(longest, cur)
    return cur, longest


def report(plan: list[dict], done: dict[str, dict], rows_in_order: list[dict],
           target: int, out: Callable[[str], None] = print) -> int:
    ids = [c["id"] for c in plan]
    ran = [done[i] for i in ids if i in done and done[i].get("status") in FINAL]
    strict = [r for r in ran if r.get("strict")]
    recov = [r for r in ran if r.get("recovery")]
    errors = [done[i] for i in ids if i in done and done[i].get("status") == "error"]
    skips = [done[i] for i in ids if i in done and done[i].get("status") == "skip"]
    cur, longest = streaks(rows_in_order)

    out(f"\n{'=' * 76}")
    out(f"{len(plan)} cases planned, {len(ran)} run, {len(errors)} errored, {len(skips)} skipped")
    out(f"  STRICT   : {len(strict)}/{len(ran)} pass")
    out(f"  RECOVERY : {len(recov)}/{len(ran)} pass")
    out(f"  streak   : {cur} now, {longest} longest")

    by_kind: dict[str, list[dict]] = {}
    for r in ran:
        by_kind.setdefault(r.get("kind", "?"), []).append(r)
    if by_kind:
        out(f"\n  {'kind':9}{'cases':>6}{'strict':>8}{'recov':>7}{'lead med':>10}"
            f"{'delay med':>11}{'delay max':>11}{'recov med':>11}")
        for k in pool_mod.KINDS:
            rs = by_kind.get(k)
            if not rs:
                continue
            leads = [r["median_lead"] for r in rs if r.get("median_lead") is not None]
            dmed = [r["median_delay"] for r in rs if r.get("median_delay") is not None]
            dmax = [r["worst_delay"] for r in rs if r.get("worst_delay") is not None]
            recs = [x["recovered_s"] for r in rs for x in r.get("recoveries", [])
                    if x.get("recovered_s") is not None]
            fmt = lambda v: f"{v:.2f}" if v is not None else "-"   # noqa: E731
            out(f"  {k:9}{len(rs):6}{sum(1 for r in rs if r.get('strict')):8}"
                f"{sum(1 for r in rs if r.get('recovery')):7}"
                f"{fmt(statistics.median(leads) if leads else None):>10}"
                f"{fmt(statistics.median(dmed) if dmed else None):>11}"
                f"{fmt(max(dmax) if dmax else None):>11}"
                f"{fmt(statistics.median(recs) if recs else None):>11}")

    worst = sorted((r for r in ran if r.get("worst_delay") is not None),
                   key=lambda r: -r["worst_delay"])[:5]
    if worst:
        out("\n  worst delays after the second-to-last word:")
        for r in worst:
            out(f"    {r['worst_delay']:6.2f}s  {r['id']}")
    passed = [r for r in ran if passes(r)]
    for r in ran:
        if not passes(r):
            w = r.get("wrong") or []
            head = "; ".join(f"{x['t']:.0f}s shown {x['shown']} wanted {x['wanted']}" for x in w[:3])
            out(f"    FAIL {r['id'][:52]:54} {r.get('right')}/{r.get('scored')} lines  {head}")
    for r in errors:
        out(f"    ERR  {r['id'][:52]:54} {str(r.get('why', ''))[:60]}")

    clean = len(plan) >= target and len(passed) == len(plan)
    out(f"\n  {'PASS' if clean else 'NOT YET'}: {target} performances straight, every line STRICT "
        f"(RECOVERY across an unplanned change)"
        f"{'' if clean else f' — {len(passed)}/{len(plan)} passed, {len(strict)} strict'}")
    return 0 if clean else 1


# --------------------------------------------------------------------------- #
# a ProPresenter that is not there
# --------------------------------------------------------------------------- #

class FakeBridge:
    """Stands in for ProPresenter in --dry-run and the unit tests.

    Remembers what it was told to show and when, on whatever clock the caller
    supplies, and reports it back the way `live_slide` would.
    """

    def __init__(self, clock: Optional[Callable[[], float]] = None):
        self.clock = clock or (lambda: 0.0)
        self.shown: list[tuple[float, int]] = []
        self.presentation_uuid: Optional[str] = None

    def connect(self) -> bool:
        return True

    def find_presentation(self, name: str) -> str:
        return "fake-" + hashlib.sha1(name.encode()).hexdigest()[:8]

    def focus_presentation(self, uuid: str) -> None:
        self.presentation_uuid = uuid

    def go_to_slide(self, index: int) -> None:
        self.shown.append((self.clock(), index))

    def verify_slide(self, index: int, retries: int = 5, delay: float = 0.2) -> bool:
        return bool(self.shown) and self.shown[-1][1] == index

    def live_slide(self) -> tuple[Optional[str], Optional[int]]:
        return self.presentation_uuid, (self.shown[-1][1] if self.shown else None)

    def live_slide_index(self) -> Optional[int]:
        return self.shown[-1][1] if self.shown else None


def _estimator(deck: list[LyricSlide], duration: float):
    """Whichever estimator the product is using this week."""
    try:
        from src.particle_position import make_estimator
        return make_estimator(deck, duration=duration)
    except ImportError:
        from src.acoustic_position import AcousticPosition
        return AcousticPosition(deck, duration=duration)


def dry_drive(deck: list[LyricSlide], windows, duration: float, model: Optional[TimingModel],
              song_id: str, title: str, latency: Optional[float] = None,
              tick_s: float = 0.05) -> list[tuple[float, int]]:
    """Run the follower's own pieces over cached transcription windows.

    The same objects the live path uses — the estimator, `build_cues`, the
    `CueScheduler` — with the fake bridge recording what would have been on
    the screen at each performance time. `windows` are `cover_replay.Window`s
    (t, start, words, elapsed); `latency` replaces each window's recorded cost.
    """
    from src.listen_driver import CueScheduler, WordsOnScreen
    clock = {"t": 0.0}
    bridge = FakeBridge(clock=lambda: clock["t"])
    pos = _estimator(deck, duration=deck[-1].end_s if deck else duration)
    cues = build_cues(deck, model=model, song_id=song_id, title=title)
    sched = CueScheduler(cues)
    words_on_screen = WordsOnScreen(deck)
    pos.seed(0.0)
    f = sched.open(0.0)
    if f:
        bridge.go_to_slide(f.slide_index)
    served = 0.0
    respect_until = 0.0
    sure = lambda t: pos.confident(t) and not getattr(pos, "provisional", False)  # noqa: E731
    for w in windows:
        ready = w.t + (latency if latency is not None else w.elapsed)
        t = served
        while t < ready:
            clock["t"] = t
            if t < respect_until and pos.re_anchors == sched._epoch:
                t += tick_s
                continue
            if sure(t):
                fired = sched.tick(t, pos.predict(t), pos.uncertainty(t), epoch=pos.re_anchors)
                if fired:
                    bridge.go_to_slide(fired.slide_index)
                    continue
            t += tick_s
        served = ready
        heard = [(x, w.start + rel) for x, rel in w.words]
        pos.observe(heard)
        predicted = pos.predict(ready) if (pos.confident(ready) and not pos.provisional) else None
        fix = None
        if WORDS_ON_SCREEN:
            fix = words_on_screen.correction(heard, bridge.shown, predicted, w.t)
        if fix is not None:
            idx, song, wall, far = fix
            clock["t"] = ready
            if far:
                # No position at all: the words give it one, and the
                # scheduler's epoch rule walks the deck to the due cue.
                pos.relocate(song, wall)
            else:
                bridge.go_to_slide(idx)
                sched.acknowledge(idx)
                sched.showing, sched.next_cue = idx, idx + 1
                respect_until = ready + WORDS_RESPECT_S
    t = served
    while t < duration + 5:
        clock["t"] = t
        if sure(t):
            fired = sched.tick(t, pos.predict(t), pos.uncertainty(t), epoch=pos.re_anchors)
            if fired:
                bridge.go_to_slide(fired.slide_index)
                continue
        t += tick_s
    return bridge.shown


def _flow_slug(title: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in title).lower()


def _cover_cache_path(key: str, model: str, hop: float, buf: float, n_samples: int) -> Path:
    digest = hashlib.sha1(f"{key}|{model}|{hop}|{buf}|{n_samples}".encode()).hexdigest()[:10]
    return COVER_CACHE / f"{key}-{model}-{hop}-{buf}-{digest}.json"


def cached_windows(case: dict, audio16: np.ndarray, model: str, hop: float, buf: float,
                   perf_duration: float, transcribe: bool = False,
                   source: str = "", prompt: str = ""):
    """Transcription windows for a case, from whichever cache already has them.

    Mutations were heard by `tests.live_flow` (workspace/flow-words, keyed by
    the performance's duration); covers by `tests.cover_replay` (workspace/
    cover-words, keyed by name, model, hop, buffer and length). Straight and
    band cases have no cache of their own until `--transcribe` makes one under
    the case id, in cover_replay's format.
    """
    from tests.cover_replay import Window, hear
    if source or prompt:
        # A different hearing of the same case — what the microphone heard on
        # a given run, or a primed decoder — is its own cache, under the case
        # id, so the plain hearing is never mistaken for it.
        key = re.sub(r"[^a-z0-9]+", "-", f"{case['id']}-{source}".lower().strip("-"))[:56]
        if _cover_cache_path(key, model, hop, buf, len(audio16)).exists() or transcribe:
            return hear(audio16, key, model, hop, buf, prompt=prompt)
        return None
    if case["kind"] in MUTATIONS:
        p = case["play"]
        path = FLOW_CACHE / f"{_flow_slug(case['title'])}-{p['section_how']}-{p['mutation']}.json"
        if path.exists():
            blob = json.loads(path.read_text())
            if abs(blob.get("duration", -1) - perf_duration) < 0.05:
                out = []
                for key, hit in sorted(blob["windows"].items(), key=lambda kv: float(kv[0])):
                    t = float(key)
                    out.append(Window(t, max(0.0, t - buf), [tuple(x) for x in hit["words"]],
                                      float(hit["elapsed"])))
                return out
        if not transcribe:
            return None
        key = re.sub(r"[^a-z0-9]+", "-", case["id"].lower())[:48]
        return hear(audio16, key, model, hop, buf)
    if case["kind"] == "cover":
        # cover_replay names a mic case "<track> (mic, <dur>s)".
        name = f"{case['title']} (mic, {case['duration']:.0f}s)"
        key = hashlib.sha1(name.encode()).hexdigest()[:8] + "-" + re.sub(r"[^a-z0-9]+", "-", name.lower())[:40]
    else:
        key = re.sub(r"[^a-z0-9]+", "-", case["id"].lower())[:48]
    if _cover_cache_path(key, model, hop, buf, len(audio16)).exists() or transcribe:
        return hear(audio16, key, model, hop, buf)
    return None


# --------------------------------------------------------------------------- #
# realising a case: audio, deck, truth
# --------------------------------------------------------------------------- #

@dataclass
class Realised:
    case: dict
    deck: list[LyricSlide]
    truth: list[TruthLine]
    changes: list[tuple[float, str]]
    duration: float
    audio16: Optional[np.ndarray] = None        # for the dry run and the chroma reference
    audio_player: Optional[np.ndarray] = None   # (frames, 2) at LocalPlayer's rate, when spliced/array
    track: object = None                        # local_playback.Track for file/performance/array
    segments: object = None                     # live_flow Segments for a spliced performance
    # The recording the deck's stamps came from, 16 kHz mono — the harmony
    # reference. For a straight case it is `audio16`; for a spliced one it is
    # NOT: the performance carries the repeat or the hold, and a follower
    # given that as its reference reports performance time and calls a
    # 12-second vamp "on schedule" (measured: Indescribable one slide ahead
    # after the hold, never re-established).
    reference: Optional[np.ndarray] = None

    def song_time(self, perf_t: float) -> float:
        """Song time for a performance time — identity unless spliced."""
        if not self.segments:
            return perf_t
        for seg in self.segments:
            if seg.perf_start <= perf_t < seg.perf_start + seg.dur:
                return seg.song_start + (perf_t - seg.perf_start) * seg.rate
        last = self.segments[-1]
        return last.song_start + (perf_t - last.perf_start) * last.rate


def realise(case: dict, want_audio: bool = True, want_player_audio: bool = True) -> Realised:
    """Everything the run needs for one case, with the truth on its clock."""
    from src.local_playback import SAMPLE_RATE as PLAYER_RATE, Track, decode, probe
    deck = slides_from_json(case["deck"]["slides"])
    kind, play = case["kind"], case["play"]
    if kind == "straight":
        track = probe(play["path"])
        audio16 = None
        if want_audio:
            audio16 = to_16k_mono(decode(track.path, sample_rate=SAMPLE_RATE_16K), SAMPLE_RATE_16K)
        return Realised(case, deck, deck_lines(deck), [], track.duration, audio16, None, track,
                        reference=audio16)
    if kind in MUTATIONS:
        from tests.live_flow import build
        track = probe(play["path"])
        record16 = to_16k_mono(decode(track.path, sample_rate=SAMPLE_RATE_16K), SAMPLE_RATE_16K)
        audio16 = record16
        perf = build(audio16, deck, play["mutation"], section=play["section_how"])
        if perf is None:
            raise RuntimeError("the song no longer has the structure the plan assumed")
        change_at = perf.changes[0][0]
        if abs(change_at - play["change_at"]) > 0.1:
            raise RuntimeError(f"splice landed at {change_at:.2f}s, plan said {play['change_at']:.2f}s")
        player_audio = None
        if want_player_audio:
            player_audio = render_segments(decode(track.path, sample_rate=PLAYER_RATE),
                                           perf.segments, PLAYER_RATE)
        return Realised(case, deck, spliced_lines(deck, perf.segments), list(perf.changes),
                        perf.duration, perf.audio if want_audio else None, player_audio, track,
                        segments=list(perf.segments), reference=record16 if want_audio else None)
    if kind == "cover":
        from tests.listen_replay import load_audio
        if play.get("how") == "capture":
            # The live cut is its microphone capture, played from disk.
            wav = Path(play["wav"])
            audio16 = load_audio(wav)
            track = Track(path=wav, name=case["title"], artist=case["artist"], album="live",
                          duration=len(audio16) / SAMPLE_RATE_16K)
            player_audio = None
            if want_player_audio:
                player_audio = to_player_rate(at_level(audio16, play), PLAYER_RATE)
            truth = truth_from_json(case["truth"]["lines"])
            return Realised(case, deck, truth, implied_changes(deck, truth),
                            track.duration, audio16 if want_audio else None, player_audio, track)
        audio16 = None
        if want_audio and play.get("capture") and Path(play["capture"]).exists():
            audio16 = load_audio(Path(play["capture"]))
        truth = truth_from_json(case["truth"]["lines"])
        return Realised(case, deck, truth, implied_changes(deck, truth),
                        float(case["duration"]), audio16, None, None)
    if kind == "band":
        from tests.listen_replay import load_audio
        wav = Path(play["wav"])
        audio16 = load_audio(wav)
        track = Track(path=wav, name=case["title"], artist=case["artist"], album="church",
                      duration=len(audio16) / SAMPLE_RATE_16K)
        player_audio = to_player_rate(at_level(audio16, play), PLAYER_RATE) if want_player_audio else None
        truth = truth_from_json(case["truth"]["lines"])
        return Realised(case, deck, truth, implied_changes(deck, truth),
                        track.duration, audio16 if want_audio else None, player_audio, track)
    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# playback backends
# --------------------------------------------------------------------------- #

class FilePlayback:
    """We own the speaker: a file or an in-memory performance on the DAC clock."""

    def __init__(self, track, player_audio: Optional[np.ndarray] = None):
        from src.local_playback import LocalPlayer
        self.player = LocalPlayer()
        self.track = track
        self.player_audio = player_audio

    def prepare(self) -> None:
        if self.player_audio is not None:
            self.player.prepare_array(self.player_audio, self.track)
        else:
            self.player.prepare(self.track)

    def start(self) -> None:
        self.player.start(0.0)

    @property
    def position(self) -> float:
        return self.player.position

    @property
    def playing(self) -> bool:
        return self.player.playing

    def stop(self) -> None:
        self.player.stop()

    def clock_note(self) -> dict:
        return {"clock": "LocalPlayer DAC playhead"}


class MusicPlayback:
    """Music.app plays; we read its position now and then and carry the wall clock."""

    def __init__(self, track: str, playlist: str):
        self.track = track
        self.playlist = playlist
        self.duration = 0.0
        self._t0 = 0.0
        self._pos0 = 0.0
        self._state = "stopped"
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.resyncs: list[float] = []      # how far Music's report was from our clock

    def prepare(self) -> None:
        from tests import harness
        harness.force_speakers()
        harness.set_test_volumes()
        if not harness.music_has_track(self.track, self.playlist):
            from src.local_playback import PlaybackError
            raise PlaybackError(f'"{self.track}" is not in the Music playlist "{self.playlist}"')
        self.duration = harness.music_duration(self.track, self.playlist)

    def start(self) -> None:
        from tests import harness
        # music_play pins the speakers, re-applies the 30 % cap, plays from the
        # top and returns once Music reports "playing".
        self.duration = harness.music_play(self.track) or self.duration
        pos = harness.music_position()
        with self._lock:
            self._t0 = time.time()
            self._pos0 = pos or 0.0
            self._state = "playing"
        self._stop.clear()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        from tests import harness
        while not self._stop.wait(MUSIC_RESYNC_S):
            try:
                state = harness.music_state()
                pos = harness.music_position()
            except RuntimeError:
                continue
            now = time.time()
            with self._lock:
                self._state = state
                if pos is not None and state == "playing":
                    err = pos - (self._pos0 + (now - self._t0))
                    self.resyncs.append(round(err, 2))
                    if abs(err) > MUSIC_RESYNC_TOLERANCE_S:
                        self._t0, self._pos0 = now, pos

    @property
    def position(self) -> float:
        with self._lock:
            if self._state != "playing" and self._t0 == 0.0:
                return 0.0
            return max(0.0, self._pos0 + (time.time() - self._t0))

    @property
    def playing(self) -> bool:
        with self._lock:
            playing = self._state == "playing"
        return playing and self.position < self.duration + 2.0

    def stop(self) -> None:
        from tests import harness
        self._stop.set()
        harness.music_stop()

    def clock_note(self) -> dict:
        return {"clock": "Music.app position + wall clock",
                "clock_resync_worst_s": max((abs(x) for x in self.resyncs), default=0.0),
                "clock_resyncs": len(self.resyncs)}


# --------------------------------------------------------------------------- #
# ProPresenter: the deck goes up, and what it shows is watched
# --------------------------------------------------------------------------- #

def publish_deck(bridge, case: dict, deck: list[LyricSlide], timeout: float = 30.0) -> Optional[str]:
    """Export the case's deck and point ProPresenter at it, like `DeckLoader`.

    Not `DeckLoader.load` itself: that resolves lyrics by the played file's
    duration, and a cover's deck is deliberately not that. The name is
    content-hashed the same way, so a changed deck is a new name and
    ProPresenter's per-session parse cache cannot serve the old words.
    """
    from src.deck_loader import deck_name
    from src.now_playing import NowPlaying
    from src.pro_export import export_song
    body = "\n\n".join(s.text for s in deck)
    np_ = NowPlaying(case["id"], case["title"], case["artist"], "", float(case["duration"]), 0.0, False)
    name = deck_name(np_, body)
    export_song(name, body)
    deadline = time.time() + timeout
    uuid = None
    while time.time() < deadline:
        uuid = bridge.find_presentation(name)
        if uuid:
            break
        time.sleep(0.5)
    if not uuid:
        return None
    bridge.focus_presentation(uuid)
    return uuid


class CaptureFeed(threading.Thread):
    """Feed the follower a microphone capture in step with the playhead.

    The six cover cases play a capture of the live cut that was itself made
    through this room at the 30 % cap (Apple Music, 2026-08-11/12). Played
    out loud and captured AGAIN, the first room's noise floor is amplified to
    the music's level and Whisper hears loops of nothing ("Who You Say I Am":
    2/55 lines out loud against 54/55 on the capture). The capture IS what a
    microphone in this room heard of the live cut, so for those cases it is
    what the follower hears — a rolling window ending at the playhead, every
    hop, exactly as `AudioCapture` would hand it over — while the room hears
    the same audio out of the speakers. Rows say `mic: capture-replay`.
    """

    def __init__(self, audio16: np.ndarray, position_fn: Callable[[], float],
                 callback: Callable, hop_s: float, buffer_s: float):
        super().__init__(daemon=True)
        self.audio = audio16
        self.position_fn = position_fn
        self.callback = callback
        self.hop_s = hop_s
        self.buf = int(buffer_s * SAMPLE_RATE_16K)
        self._stop = threading.Event()
        self.windows = 0

    def run(self) -> None:
        served = -1.0
        while not self._stop.wait(self.hop_s):
            pos = self.position_fn()
            if pos <= served:
                continue
            served = pos
            end = min(len(self.audio), int(pos * SAMPLE_RATE_16K))
            if end <= 0:
                continue
            window = np.zeros(self.buf, dtype=np.float32)
            chunk = self.audio[max(0, end - self.buf):end]
            window[-len(chunk):] = chunk
            self.windows += 1
            try:
                self.callback(window, SAMPLE_RATE_16K)
            except Exception as e:  # noqa: BLE001 — a bad window is a missed window
                logger.warning("capture feed: {}", e)

    def stop(self) -> None:
        self._stop.set()


class ReadBack(threading.Thread):
    """Asks ProPresenter what is on the screen, and dates each change on our clock.

    Only changes on OUR presentation count: ProPresenter keeps reporting the
    last deck it showed, deleted or not, so the uuid is compared first.
    """

    def __init__(self, bridge, uuid: Optional[str], position_fn: Callable[[], float]):
        super().__init__(daemon=True)
        self.bridge = bridge
        self.uuid = (uuid or "").lower()
        self.position_fn = position_fn
        self.seen: list[tuple[float, int]] = []
        self.samples = 0
        self.foreign = 0
        self._stop = threading.Event()

    def run(self) -> None:
        last = None
        while not self._stop.is_set():
            try:
                u, i = self.bridge.live_slide()
            except Exception:  # noqa: BLE001 — a dropped poll is a missed sample, not a crash
                u, i = None, None
            pos = self.position_fn()
            self.samples += 1
            if u is not None and i is not None and self.uuid and u.lower() == self.uuid:
                if i != last:
                    self.seen.append((pos, i))
                    last = i
            elif u is not None:
                self.foreign += 1
            self._stop.wait(READBACK_POLL_S)

    def stop(self) -> None:
        self._stop.set()


# --------------------------------------------------------------------------- #
# one case, for real
# --------------------------------------------------------------------------- #

def drive_live(r: Realised, bridge, model: TimingModel, playback, chroma: bool,
               capture_latency: float, save_capture: bool = False) -> dict:
    """Play, listen, drive ProPresenter, watch it. Mirrors `follow_listen.follow`.

    Built on `ListenFollower` rather than on `follow()` because `follow()` can
    only play a file it also resolves the deck from, and two of the four kinds
    here play something else (a spliced performance, Music.app) against a deck
    that is deliberately not that file's.
    """
    from src.audio_capture import AudioCapture
    from src.config import AppConfig
    from src.follow_listen import (
        CHROMA_BUFFER_S, CHROMA_STEP_S, PREROLL_S, TICK_S, ListenFollower)
    config = AppConfig()
    # The built-in microphone, whatever the system default is this morning.
    from tests import harness
    try:
        config.audio.device_index = harness.mic_device()
    except Exception:  # noqa: BLE001 — fall back to the default input
        pass
    reference = None
    # Only where the played audio IS the recording the deck's stamps came
    # from. A cover or the band is a different performance — following that
    # against itself would be matching the answer key.
    if chroma and r.reference is not None and r.case["kind"] not in ("cover", "band"):
        reference = r.reference
        config.audio.chunk_duration = CHROMA_STEP_S
        config.audio.buffer_size = CHROMA_BUFFER_S
    sid = song_key(r.case["artist"], r.case["title"])
    # A cover played from its own microphone capture is heard from that
    # capture (see CaptureFeed); everything else is heard from the room.
    feed_from_capture = r.case["kind"] == "cover" and r.case["play"].get("how") == "capture"
    if feed_from_capture:
        capture_latency = 0.0
    follower = ListenFollower(bridge, r.deck, r.case["title"], song_id=sid, config=config,
                              model=model, capture_latency=capture_latency, confirm=False,
                              position_fn=lambda: playback.position, reference=reference,
                              presentation_uuid=getattr(bridge, "presentation_uuid", None))
    readback = ReadBack(bridge, getattr(bridge, "presentation_uuid", None),
                        lambda: playback.position)
    record_to = None
    if save_capture:
        CAPTURES.mkdir(parents=True, exist_ok=True)
        record_to = str(CAPTURES / (re.sub(r"[^a-z0-9]+", "-", r.case["id"].lower())[:60] + ".16k.wav"))
    feed = None
    if feed_from_capture:
        feed = CaptureFeed(r.audio16, lambda: playback.position, follower.on_audio,
                           config.audio.chunk_duration, float(config.audio.buffer_size))
        capture = AudioCapture(config.audio, callback=None, record_to=record_to)
    else:
        capture = AudioCapture(config.audio, callback=follower.on_audio, record_to=record_to)

    drift: list[float] = []
    capture_offset = None
    playback.prepare()
    capture.start()
    follower.open_deck()
    readback.start()
    if feed is not None:
        feed.start()
    t_start = None
    try:
        # The room on its own first, so the onset detector has a floor.
        quiet_until = time.time() + PREROLL_S
        while time.time() < quiet_until:
            time.sleep(TICK_S)
        playback.start()
        t_start = time.time()
        # Where playhead 0 sits on the capture's clock, so the saved audio can
        # be replayed against the true position later.
        capture_offset = capture.recorded_seconds() if record_to else None
        deadline = t_start + r.duration + DEADLINE_SLACK_S
        next_sample = 0.0
        while time.time() < deadline:
            if not playback.playing:
                break
            follower.tick()
            now = time.time()
            if now >= next_sample:
                next_sample = now + DRIFT_SAMPLE_S
                try:
                    e = follower._estimate(now)       # whichever route: words or harmony
                    est = e[0] if e else None
                except Exception:  # noqa: BLE001 — an estimator mid-rewrite must not end the run
                    est = None
                if est is not None:
                    drift.append(est - playback.position)
            time.sleep(TICK_S)
    finally:
        playback.stop()
        readback.stop()
        if feed is not None:
            feed.stop()
        capture.stop()

    out = {
        "fired": len(follower.fired),
        "trigger_timeline": [(round(p, 3), i) for p, i in follower.fired_pos],
        "readback_timeline": [(round(p, 3), i) for p, i in readback.seen],
        "readback_samples": readback.samples,
        "readback_foreign": readback.foreign,
        "re_anchors": getattr(follower.pos, "re_anchors", None),
        "anchored": bool(getattr(follower, "anchored", False)),
        "played_s": round(time.time() - t_start, 1) if t_start else None,
        "route": "chroma" if reference is not None else "words",
        "mic": "capture-replay" if feed_from_capture else "room",
        "chroma_readings": follower.chroma_readings,
        "chroma_rejected": follower.chroma_rejected,
        "capture": capture.recorded_path,
        "capture_offset_s": None if capture_offset is None else round(capture_offset, 3),
    }
    if drift:
        drift.sort()
        out["position_error_median"] = round(drift[len(drift) // 2], 3)
        out["position_error_worst"] = round(max(drift, key=abs), 3)
    out.update(playback.clock_note())
    return out


def confirm_pairs(trigger: list[tuple[float, int]], readback: list[tuple[float, int]]) -> dict:
    """Trigger → seen-on-screen, per slide: ProPresenter's own transition delay."""
    seen_at: dict[int, list[float]] = {}
    for p, i in readback:
        seen_at.setdefault(i, []).append(p)
    delays, unconfirmed = [], []
    for p, i in trigger:
        later = [s for s in seen_at.get(i, []) if s >= p - 0.05]
        if later:
            delays.append(round(min(later) - p, 3))
        else:
            unconfirmed.append(i)
    return {"pp_confirmed": len(delays), "pp_unconfirmed": unconfirmed[:12],
            "pp_delay_median": round(statistics.median(delays), 3) if delays else None,
            "pp_delay_worst": round(max(delays), 3) if delays else None}


def run_case(case: dict, bridge, model: TimingModel, args) -> dict:
    """One case end to end. Never raises: a crash is a row too."""
    started = time.time()
    row = {"id": case["id"], "n": case.get("n"), "kind": case["kind"],
           "title": case["title"], "artist": case["artist"],
           "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        if args.dry_run:
            r = realise(case, want_audio=True, want_player_audio=False)
            source = ""
            if args.hear_captures is not None:
                # Hear what the microphone heard on a previous live run of this
                # case, aligned so capture time == playhead time.
                got = saved_capture(args.hear_captures, case["id"])
                if got is None:
                    row.update(status="skip", why="no saved capture for this case")
                    return row
                r.audio16, source = got, "capture-" + args.hear_captures.stem
            if r.audio16 is None:
                row.update(status="skip", why="no audio to hear (cover without a capture)")
                return row
            from src.config import AppConfig
            cfg = AppConfig()
            hop, buf = cfg.audio.chunk_duration, float(cfg.audio.buffer_size)
            if args.hop:
                hop = args.hop
            prompt = ""
            if args.prime:
                from src.lyric_engine import lyric_prompt
                style = cfg.whisper.prompt_style
                prompt = lyric_prompt("\n".join(s.text for s in r.deck), style=style)
                source = (source + f"-primed-{style}") if source else f"primed-{style}"
            windows = cached_windows(case, r.audio16, args.model, hop, buf, r.duration,
                                     transcribe=args.transcribe, source=source, prompt=prompt)
            if windows is None:
                row.update(status="skip", why="no cached transcription (pass --transcribe)")
                return row
            latency = MODEL_LATENCY_S.get(args.model)
            shown = dry_drive(r.deck, windows, r.duration, model,
                              song_key(case["artist"], case["title"]), case["title"],
                              latency=latency)
            live = {"fired": len(shown), "trigger_timeline": shown, "readback_timeline": shown,
                    "clock": "performance time (dry run)", "windows": len(windows)}
            score_from = "trigger"
        else:
            r = realise(case)
            if case["kind"] == "cover" and case["play"].get("how") == "music_app":
                playback = MusicPlayback(case["play"]["track"], case["play"]["playlist"])
            else:
                playback = FilePlayback(r.track, r.audio_player)
            uuid = publish_deck(bridge, case, r.deck)
            if not uuid:
                row.update(status="error", why="ProPresenter never indexed the deck")
                return row
            live = drive_live(r, bridge, model, playback, args.chroma, args.capture_latency,
                              save_capture=args.save_capture)
            live["pp_uuid"] = uuid
            live.update(confirm_pairs(live["trigger_timeline"], live["readback_timeline"]))
            score_from = args.score_from
            if score_from == "readback" and not live["readback_timeline"]:
                score_from = "trigger"        # read-back saw nothing: say so, score what was sent

        shown = live["readback_timeline"] if score_from == "readback" else live["trigger_timeline"]
        sc = score_case(r.deck, r.truth, [(float(p), int(i)) for p, i in shown], r.changes)
        row.update(sc.summary())
        row.update({k: v for k, v in live.items() if k not in ("trigger_timeline", "readback_timeline")})
        row["score_from"] = score_from
        row["changes"] = [(round(t, 1), what) for t, what in r.changes]
        row["status"] = "pass" if passes(row) else "fail"
        row["duration_s"] = round(r.duration, 1)
        row["slides"] = len(r.deck)
        if args.keep_timelines:
            row["trigger_timeline"] = live["trigger_timeline"]
            row["readback_timeline"] = live["readback_timeline"]
    except KeyboardInterrupt:
        raise
    except Exception as e:  # noqa: BLE001 — a crash is data
        import traceback
        row.update(status="error", why=f"{type(e).__name__}: {e}",
                   trace=traceback.format_exc()[-800:])
    row["wall_s"] = round(time.time() - started, 1)
    return row


def show_row(row: dict, streak: int) -> None:
    st = row["status"]
    mark = {"pass": " ok ", "fail": "FAIL", "error": "ERR ", "skip": " -- "}[st]
    n = row.get("n") or 0
    head = f"{mark} [{n:3}] {row['kind']:8} {row['title'][:34]:36}"
    if st in FINAL:
        rec = "" if row.get("recovery") == row.get("strict") else (
            "  recovery ok" if row.get("recovery") else "")
        print(f"{head} {row.get('right')}/{row.get('scored')} lines  lead {row.get('median_lead')}s"
              f"  delay {row.get('median_delay')}s (worst {row.get('worst_delay')}s)"
              f"{rec}  streak {streak}", flush=True)
        for rc in row.get("recoveries", []):
            print(f"        {rc['what'][:30]:32} at {rc['at']:6.1f}s  screen right in "
                  f"{'never' if rc['recovered_s'] is None else f'{rc['recovered_s']:.1f}s'}"
                  f"  ({rc['wrong_lines']} wrong line(s))")
        if "pp_confirmed" in row:
            print(f"        ProPresenter confirmed {row['pp_confirmed']} trigger(s), "
                  f"median {row.get('pp_delay_median')}s; unconfirmed {row.get('pp_unconfirmed')}")
    else:
        print(f"{head} {str(row.get('why', ''))[:70]}", flush=True)


# --------------------------------------------------------------------------- #
# ProPresenter reachability, without moving a slide
# --------------------------------------------------------------------------- #

def check_pp(plan: list[dict]) -> int:
    from src.config import AppConfig
    from src.propresenter_bridge import ProPresenterBridge
    bridge = ProPresenterBridge(AppConfig().propresenter)
    if not bridge.connect():
        print("ProPresenter unreachable — is it running with Network enabled?")
        return 2
    print(f"ProPresenter API reachable on port {bridge.config.http_port}")
    u, i = bridge.live_slide()
    print(f"read-back answers: live presentation {u}, slide {i}")
    if not plan:
        return 0
    case = plan[0]
    deck = slides_from_json(case["deck"]["slides"])
    t0 = time.time()
    uuid = publish_deck(bridge, case, deck)
    if not uuid:
        print(f"deck for {case['id']} was written but never indexed within 30 s")
        return 1
    n = bridge.slide_count(uuid)
    print(f"deck for {case['id']} indexed as {uuid} in {time.time() - t0:.1f}s; "
          f"ProPresenter parses {n} slides (we exported {len(deck)})"
          + ("" if n == len(deck) else "  <-- MISMATCH: a same-named deck is cached; restart ProPresenter"))
    print("no slide was triggered.")
    return 0 if n == len(deck) else 1


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def load_plan(args) -> dict:
    pool = pool_mod.load_pool(args.pool)
    if pool is None or pool.get("seed") != args.seed or pool.get("target") != args.target:
        if pool is not None:
            print(f"pool on disk has seed {pool.get('seed')}/target {pool.get('target')}; "
                  f"rebuilding for seed {args.seed}/target {args.target}")
        pool = pool_mod.gather(seed=args.seed, target=args.target)
        pool_mod.write_pool(pool, args.pool)
        print(f"pool written: {args.pool}")
    return pool


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="print the hundred and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="drive a fake ProPresenter from cached transcriptions; no audio")
    ap.add_argument("--transcribe", action="store_true",
                    help="with --dry-run, transcribe cases that have no cache (CPU, minutes each)")
    ap.add_argument("--check-pp", action="store_true",
                    help="connect, index one deck, read back; trigger nothing")
    ap.add_argument("--resume", action="store_true", help="skip cases with a verdict already")
    ap.add_argument("--only", action="append", default=[], help="case id (or substring); repeatable")
    ap.add_argument("--kinds", help="comma-separated: straight,repeat,skip,vamp,cover,band")
    ap.add_argument("--max-cases", type=int, default=0, help="stop after this many (smoke)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", type=int, default=pool_mod.TARGET)
    ap.add_argument("--pool", type=Path, default=POOL)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--chroma", action="store_true",
                    help="follow the harmony where the reference is the played file")
    ap.add_argument("--capture-latency", type=float, default=0.25)
    ap.add_argument("--score-from", choices=["readback", "trigger"], default="readback",
                    help="date slides by ProPresenter's read-back (default) or by our trigger")
    ap.add_argument("--model", default="distil-small.en", help="whisper model for --dry-run caches")
    ap.add_argument("--hop", type=float, default=0.0, help="with --dry-run, transcription hop (s)")
    ap.add_argument("--prime", action="store_true",
                    help="with --dry-run, prime Whisper with the deck's lyrics (separate cache)")
    ap.add_argument("--hear-captures", type=Path, default=None,
                    help="with --dry-run, hear the microphone captures a live run saved (rows file)")
    ap.add_argument("--timing-store", type=Path, default=TIMING_STORE)
    ap.add_argument("--production-store", action="store_true",
                    help="learn into the service's own timing.json (off by default)")
    ap.add_argument("--keep-timelines", action="store_true",
                    help="store every trigger and read-back time in the row")
    ap.add_argument("--save-capture", action="store_true",
                    help="keep what the microphone heard, per case, under workspace/captures")
    args = ap.parse_args()

    logger.remove()
    # Live runs log at DEBUG: the estimator's anchors, onsets and readings are
    # the only account of a case that goes wrong out loud, and stderr goes to
    # a file under workspace/logs anyway.
    logger.add(sys.stderr, level="ERROR" if (args.plan or args.dry_run) else "DEBUG")

    pool = load_plan(args)
    plan = pool["cases"]
    kinds = [k.strip() for k in args.kinds.split(",")] if args.kinds else None

    if args.plan:
        pool_mod.print_plan(pool)
        return 0 if len(plan) >= args.target else 1
    if args.check_pp:
        return check_pp(plan)

    done = load_done(args.out) if args.resume else {}
    todo = select_cases(plan, done, resume=args.resume, only=args.only, kinds=kinds,
                        max_cases=args.max_cases)
    if args.resume:
        print(f"resuming: {sum(1 for v in done.values() if v.get('status') in FINAL)} "
              f"verdict(s) on disk, {len(todo)} case(s) left")

    bridge = None
    if not args.dry_run:
        from src.config import AppConfig
        from src.propresenter_bridge import ProPresenterBridge
        from tests import harness
        bridge = ProPresenterBridge(AppConfig().propresenter)
        if not bridge.connect():
            print("ProPresenter unreachable — Settings → Network → Enable Network")
            return 2
        harness.force_speakers()
        harness.set_test_volumes()
        print(f"speakers pinned, output volume {harness.MAX_OUTPUT_VOLUME}%, "
              f"{len(todo)} case(s) to play out loud\n")
    model = TimingModel() if args.production_store else TimingModel(path=args.timing_store)

    rows_in_order = [done[c["id"]] for c in plan if c["id"] in done] if args.resume else []
    t0 = time.time()
    try:
        for case in todo:
            row = run_case(case, bridge, model, args)
            append_row(args.out, row)
            done[case["id"]] = row
            rows_in_order.append(row)
            show_row(row, streaks(rows_in_order)[0])
    except KeyboardInterrupt:
        print("\ninterrupted — progress is in", args.out)
    if not args.dry_run and model.path != TIMING_STORE:
        model.save()
    return report(plan, done, rows_in_order, args.target)


if __name__ == "__main__":
    raise SystemExit(main())
