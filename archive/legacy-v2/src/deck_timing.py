"""Put studio timestamps on a church's own ProPresenter deck.

The deck the operator opens on Sunday is not one AutoLyrics wrote. It is the
church's — imported from SongSelect years ago, edited by hand, with a title
slide, blank spacer slides after every chorus, a chorus sung three times where
the record sings it twice, and groups named the way the band names them:
"Verse 1", "Chorus", "Bridge 2", "Tag". Those group names are what the timing
model learns against, and the slides are what the follower has to trigger, in
ProPresenter's own order.

What the deck lacks is *when*. LRCLIB has the studio release stamped line by
line, and the studio release is not the deck: its lines may be split
differently, a chorus copy may be missing or extra, a bridge may sit somewhere
else. So the two are aligned rather than assumed equal:

  * a **monotonic dynamic-programming alignment** of LRC lines to deck lines on
    normalised text, in which either side may skip lines (a deck chorus copy
    the record lacks; a verse the deck dropped) and a deck line may be one LRC
    line, two LRC lines merged, or half of one split in two;
  * deck lines that matched nothing are **interpolated** between their stamped
    neighbours at the song's own word rate, and the slide is flagged so the
    plan shows what was measured and what was guessed;
  * blank slides and the title slide get **no cue at all** — the follower must
    never put them on the screen, whatever the clock says.

The result is one `TimedSlide` per deck slide, in deck order, carrying the
ProPresenter trigger index and the group name, ready for `build_cues`.

    python -m src.deck_timing plan "path/to/GREAT THINGS.pro" [--lyrics "Artist - Title"]
    python -m src.deck_timing survey "path/to/Worship Songs" --out workspace/deck-survey.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

from loguru import logger

from .lyrics_source import FetchedLyrics, LyricLine, LyricSlide, fetch_studio_candidates
from .section_timing import TimingModel, song_key, transitions_for
from .timeline_driver import Cue, build_cues

# --------------------------------------------------------------------------- #
# policy constants
# --------------------------------------------------------------------------- #

# A deck line and an LRC line are "the same line" above this SequenceMatcher
# ratio on normalised text. Measured over 8 real church decks against their
# LRCLIB studio entries: genuine pairs sit at 0.85-1.0 (the churches' edits are
# capitalisation, punctuation and "Saviour"/"Savior"), while the closest
# non-pairs — two chorus lines sharing an opening phrase — reach 0.62. 0.66
# sits in the gap; the DP below still prefers the stronger of two admissible
# matches, so the threshold only has to exclude the clearly wrong.
MIN_LINE_SIM = 0.66

# Cost of leaving a line on either side unmatched. Small against a match (which
# scores its similarity, 0.66-1.0) so a chorus copy the record lacks is simply
# skipped rather than forced onto a verse; non-zero so that, of two equally
# good LRC copies of a chorus, the deck's first copy aligns to the record's
# first copy rather than to a later one across a skipped stretch.
GAP_COST = 0.05

# Sung words per second when the LRC's own spacing cannot tell us (fewer than
# two lines close enough together). Same default the timing model uses.
DEFAULT_WORD_RATE = 2.6

# A deck "resolves" to a set of lyrics when at least this share of its lyric
# lines (blank and title slides excluded) found a stamp. Measured on the
# church's library against LRCLIB: the right song scores 0.7-1.0 (what it loses
# is an extra chorus copy or a tag the record does not sing), the wrong song of
# the same title scores under 0.25, and nothing landed in between. 0.5 is the
# midpoint of that gap.
RESOLVED_COVERAGE = 0.5

# Words that mark a slide as the deck's title card rather than a lyric: the
# church writes the arrangement on it ("Flow: V1 C V2 C B C"), or the CCLI
# credit line. A slide whose text is the deck's own name is a title too.
_TITLE_MARKERS = re.compile(r"\bflow\b|\bccli\b|©|\bcopyright\b|\bwords and music\b|\barr\.", re.I)


def _norm(text: str) -> str:
    """Case, punctuation and apostrophe variants folded away for comparison."""
    text = text.lower().replace("’", "'").replace("‘", "'").replace("í", "'")
    text = re.sub(r"[^a-z0-9 ]", "", text.replace("'", ""))
    return re.sub(r"\s+", " ", text).strip()


def _words(text: str) -> int:
    return max(1, len(_norm(text).split()))


# --------------------------------------------------------------------------- #
# the output
# --------------------------------------------------------------------------- #

@dataclass
class TimedSlide(LyricSlide):
    """A deck slide with studio timestamps, or a reason it has none.

    `index` is the ProPresenter trigger index — the slide's position in the
    deck as ProPresenter shows it, blanks included — because that is the number
    `go_to_slide` needs. `cueable()` re-numbers a copy for the cue arithmetic
    and remembers the deck index in `deck_index`.
    """
    deck_index: int = -1
    group: str = ""
    cue: bool = True            # False: blank or title — never triggered
    stamped: bool = True        # every line found an LRC stamp
    matched_lines: int = 0
    total_lines: int = 0
    why: str = ""               # "blank", "title", "interpolated", ""


@dataclass
class DeckAlignment:
    slides: list[TimedSlide]
    lyrics: FetchedLyrics
    matched_lines: int
    total_lines: int            # lyric lines on cue-able slides
    lrc_lines_used: int
    lrc_lines_total: int

    @property
    def coverage(self) -> float:
        return self.matched_lines / self.total_lines if self.total_lines else 0.0

    @property
    def resolved(self) -> bool:
        return self.coverage >= RESOLVED_COVERAGE and self.matched_lines >= 4


# --------------------------------------------------------------------------- #
# deck sources
# --------------------------------------------------------------------------- #

def deck_from_pro(doc) -> list[tuple[str, str]]:
    """(text, group) per slide from `pro_reader.read_pro(...)`."""
    return [(s.text, s.group) for s in doc.slides]


def deck_from_pp(song) -> list[tuple[str, str]]:
    """(text, group) per slide from `pp_song_source.load_song(...)`."""
    return [(s.text, s.group) for s in song.slides]


def deck_title(name: str) -> str:
    """The song's title, out of the church's file name.

    Real names from the library: "AMAZING GRACE (CHAINS)-1", "AWESOME GOD x3c",
    "AS THE DEER     Flow- V1 C V2 C V3 C Tag", "BECAUSE HE LIVES  (Gaither)
    flow- C V1 C C Tag", "AGNUS DEI v1 c v2", "BE THOU MY VISION full",
    "BLESSED BE THE NAME OF THE LORD-PSC". The arrangement notes, repeat
    counts, version suffixes and performer notes all have to go; the
    parenthetical sometimes *is* the title ("Amazing Grace (Chains)" is what
    LRCLIB calls it), so it is kept only when it carries no artist-looking
    word — a surname — and dropped otherwise.
    """
    s = name
    s = re.split(r"\bflow\b", s, flags=re.I)[0]
    s = re.sub(r"-\s*\d+\s*$", "", s)                       # "-1", "-123"
    s = re.sub(r"-\s*[A-Z]{2,4}\s*$", "", s)                 # "-PSC"
    # Parenthesised remarks: keep a one-or-two-word parenthetical that reads as
    # a subtitle ("(Chains)", "(Bless the Lord)"), drop performer credits.
    def _paren(m):
        inner = m.group(1).strip()
        if re.search(r"\b(version|jeff|gaither|tomlin|redman|feat|live|by|as written|full|new)\b", inner, re.I):
            return ""
        if len(inner.split()) <= 3 and not re.search(r"\d", inner):
            return f" ({inner})"
        return ""
    s = re.sub(r"\s*[\(\[]([^)\]]*)[\)\]]", _paren, s)
    # Trailing tokens that describe the arrangement, not the song.
    tail = re.compile(r"^(c?x\d+c?|\d?x|v\d+|c|b|t|tag|full|new|only|chorus|cx|x|\d+|pre|intro|outro|end|ending)$", re.I)
    toks = s.split()
    while toks and tail.match(toks[-1]):
        toks.pop()
    s = " ".join(toks).strip(" -_.")
    return s


# --------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------- #

@dataclass
class _DeckLine:
    slide: int          # deck index
    line: int           # line within the slide
    text: str
    norm: str
    words: int
    time: Optional[float] = None
    exact: bool = False  # True when the time is an LRC stamp, not a guess


def _lrc_word_rate(lines: list[LyricLine]) -> float:
    """Sung words per second from the record's own line spacing (median)."""
    rates = []
    for a, b in zip(lines, lines[1:]):
        gap = b.time_s - a.time_s
        # Under 0.3 s is a double stamp; over 8 s is a held note or a break,
        # and neither measures how fast anybody sings.
        if 0.3 < gap < 8.0:
            rates.append(_words(a.text) / gap)
    if not rates:
        return DEFAULT_WORD_RATE
    return max(1.0, min(6.0, statistics.median(rates)))


class _Sim:
    """Similarity between normalised lines, memoised: the DP asks repeatedly."""

    def __init__(self):
        self._cache: dict[tuple[str, str], float] = {}

    def __call__(self, a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        key = (a, b)
        v = self._cache.get(key)
        if v is None:
            m = SequenceMatcher(None, a, b, autojunk=False)
            # The cheap upper bound rules most pairs out before the real one.
            v = m.ratio() if m.real_quick_ratio() >= MIN_LINE_SIM and m.quick_ratio() >= MIN_LINE_SIM else 0.0
            self._cache[key] = v
        return v


def align_lines(lrc: list[LyricLine], deck: list[_DeckLine]) -> tuple[int, int]:
    """Stamp deck lines from LRC lines by monotonic alignment.

    Fills `time`/`exact` on the deck lines in place. Returns (deck lines
    matched, LRC lines consumed).

    The recurrence over prefixes A[:i] (LRC) and B[:j] (deck) allows five
    moves: match one to one; skip an LRC line; skip a deck line; **split** one
    LRC line across two consecutive deck lines (the church breaks a long line
    in two); **merge** two LRC lines into one deck line (LRCLIB stamps a
    couplet separately, the deck sets it on one line). Split and merge score
    their combined similarity times 1.5 — a pair of lines is worth more than
    one line, but not two whole lines, so two clean one-to-one matches still
    win where they exist.
    """
    sim = _Sim()
    A = [(_norm(l.text), l.time_s) for l in lrc]
    B = [d.norm for d in deck]
    n, m = len(A), len(B)
    NEG = float("-inf")
    # score[i][j] and the move that produced it: 0 none, 1 match, 2 skip-A,
    # 3 skip-B, 4 split (A[i-1] -> B[j-2],B[j-1]), 5 merge (A[i-2],A[i-1] -> B[j-1])
    score = [[NEG] * (m + 1) for _ in range(n + 1)]
    move = [[0] * (m + 1) for _ in range(n + 1)]
    score[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, arg = NEG, 0
            if i > 0 and score[i - 1][j] - GAP_COST > best:
                best, arg = score[i - 1][j] - GAP_COST, 2
            if j > 0 and score[i][j - 1] - GAP_COST > best:
                best, arg = score[i][j - 1] - GAP_COST, 3
            if i > 0 and j > 0:
                s = sim(A[i - 1][0], B[j - 1])
                if s >= MIN_LINE_SIM and score[i - 1][j - 1] + s > best:
                    best, arg = score[i - 1][j - 1] + s, 1
            if i > 0 and j > 1:
                s = sim(A[i - 1][0], B[j - 2] + " " + B[j - 1])
                if s >= MIN_LINE_SIM and score[i - 1][j - 2] + 1.5 * s > best:
                    best, arg = score[i - 1][j - 2] + 1.5 * s, 4
            if i > 1 and j > 0:
                s = sim(A[i - 2][0] + " " + A[i - 1][0], B[j - 1])
                if s >= MIN_LINE_SIM and score[i - 2][j - 1] + 1.5 * s > best:
                    best, arg = score[i - 2][j - 1] + 1.5 * s, 5
            score[i][j], move[i][j] = best, arg

    matched = used = 0
    i, j = n, m
    while i > 0 or j > 0:
        mv = move[i][j]
        if mv == 1:
            deck[j - 1].time, deck[j - 1].exact = A[i - 1][1], True
            matched += 1; used += 1
            i, j = i - 1, j - 1
        elif mv == 2:
            i -= 1
        elif mv == 3:
            j -= 1
        elif mv == 4:
            t = A[i - 1][1]
            # The second half starts partway through the LRC line: after the
            # first half's words at the record's rate, but never past the
            # next stamp.
            nxt = A[i][1] if i < n else t + 8.0
            rate = _lrc_word_rate(lrc)
            first, second = deck[j - 2], deck[j - 1]
            span = min(nxt - t, (first.words + second.words) / rate)
            first.time, first.exact = t, True
            # Anchored to a stamp and walked forward by the record's own rate:
            # the same within-line interpolation `WordTimeline` does for every
            # word, so it counts as stamped rather than guessed.
            second.time, second.exact = t + span * first.words / (first.words + second.words), True
            matched += 2; used += 1
            i, j = i - 1, j - 2
        elif mv == 5:
            deck[j - 1].time, deck[j - 1].exact = A[i - 2][1], True
            matched += 1; used += 2
            i, j = i - 2, j - 1
        else:  # pragma: no cover - only reachable from (0, 0)
            break
    return matched, used


def _interpolate(deck: list[_DeckLine], rate: float, duration: float) -> None:
    """Give every unstamped line a time between its stamped neighbours.

    Inside a gap the lines share the interval in proportion to their words,
    the stamped line before the gap included (it takes time to sing too).
    Before the first stamp and after the last, the record's word rate walks
    outward, clamped to the song.
    """
    idx = [k for k, d in enumerate(deck) if d.time is not None]
    if not idx:
        # Nothing matched at all: a steady walk from the top, so the result is
        # at least monotonic. The caller reports coverage 0 and will not trust it.
        t = 0.0
        for d in deck:
            d.time = t
            t += d.words / rate
        return
    first, last = idx[0], idx[-1]
    # leading run: count back from the first stamp
    t = deck[first].time
    for k in range(first - 1, -1, -1):
        t = max(0.0, t - deck[k].words / rate)
        deck[k].time = t
    # interior gaps
    for a, b in zip(idx, idx[1:]):
        if b - a < 2:
            continue
        ta, tb = deck[a].time, deck[b].time
        total = deck[a].words + sum(deck[k].words for k in range(a + 1, b))
        acc = deck[a].words
        for k in range(a + 1, b):
            deck[k].time = ta + (tb - ta) * acc / total
            acc += deck[k].words
    # trailing run: walk forward from the last stamp
    t = deck[last].time
    for k in range(last + 1, len(deck)):
        t = t + deck[k - 1].words / rate
        deck[k].time = t
    # Clamp to the song and keep strictly increasing (a duplicate LRC stamp or
    # the clamp can otherwise put two lines at the same instant, and a slide
    # starting exactly when its predecessor does reads as a flash).
    cap = duration if duration > 0 else deck[-1].time + 1.0
    prev = -1.0
    for d in deck:
        t = min(d.time, cap)
        if t <= prev:
            t = prev + 0.01
        d.time, prev = t, t


def _is_title_slide(text: str, group: str, deck_name: str, first: bool) -> bool:
    if _TITLE_MARKERS.search(text):
        return True
    # A slide that opens with the song's own name is the title card — but only
    # where a title card can be: ungrouped, or at the top of the deck. A "Tag"
    # group whose one line happens to be the title is a lyric.
    if not (group and not first):
        lines = [l for l in text.split("\n") if l.strip()]
        if deck_name and lines and _norm(lines[0]) and _norm(lines[0]) == _norm(deck_title(deck_name)):
            return True
        if deck_name and _norm(text) == _norm(deck_name):
            return True
    return False


def timed_slides(deck: list[tuple[str, str]], lyrics: FetchedLyrics,
                 deck_name: str = "", duration: float = 0.0) -> list[TimedSlide]:
    """One TimedSlide per deck slide, in deck order, with studio timestamps.

    `deck` is [(text, group_name)] as ProPresenter displays it. `lyrics` is the
    studio version's synced lyrics. Section names are the group names,
    lowercased, because that is what the timing model keys on.
    """
    return align_deck(deck, lyrics, deck_name, duration).slides


def align_deck(deck: list[tuple[str, str]], lyrics: FetchedLyrics,
               deck_name: str = "", duration: float = 0.0) -> DeckAlignment:
    duration = duration or lyrics.duration or (lyrics.lines[-1].time_s + 8.0 if lyrics.lines else 0.0)
    slides: list[TimedSlide] = []
    lines: list[_DeckLine] = []
    for k, (text, group) in enumerate(deck):
        text = text or ""
        body = [l.strip() for l in text.split("\n") if l.strip()]
        ts = TimedSlide(index=k, text="\n".join(body), start_s=0.0, end_s=0.0,
                        section=(group or "ungrouped").strip().lower(),
                        deck_index=k, group=group or "", total_lines=len(body))
        if not body:
            ts.cue, ts.why = False, "blank"
        elif _is_title_slide(text, group, deck_name, k == 0):
            ts.cue, ts.why = False, "title"
        else:
            for j, l in enumerate(body):
                lines.append(_DeckLine(slide=k, line=j, text=l, norm=_norm(l), words=_words(l)))
        slides.append(ts)

    matched = used = 0
    if lyrics.lines and lines:
        matched, used = align_lines(lyrics.lines, lines)
    # A cue-able slide none of whose lines matched, sitting ungrouped at the
    # top of the deck, is a title card in disguise (the CCLI line in a
    # different font). Drop it before interpolation would give it a time.
    if lines and slides and slides[0].cue and not slides[0].group:
        own = [d for d in lines if d.slide == 0]
        if own and not any(d.time is not None for d in own):
            slides[0].cue, slides[0].why = False, "title"
            lines = [d for d in lines if d.slide != 0]
    rate = _lrc_word_rate(lyrics.lines) if lyrics.lines else DEFAULT_WORD_RATE
    if lines:
        _interpolate(lines, rate, duration)

    by_slide: dict[int, list[_DeckLine]] = {}
    for d in lines:
        by_slide.setdefault(d.slide, []).append(d)
    cueable = [s for s in slides if s.cue]
    for pos, s in enumerate(cueable):
        own = by_slide.get(s.deck_index, [])
        s.line_times = [d.time for d in own]
        s.start_s = own[0].time if own else 0.0
        s.matched_lines = sum(1 for d in own if d.exact)
        s.stamped = bool(own) and all(d.exact for d in own)
        if not s.stamped:
            s.why = "interpolated"
        nxt = cueable[pos + 1].start_s if pos + 1 < len(cueable) else None
        # A slide is "up" until the next one is needed; the last one until the
        # record ends (or a short tail if the record's length is unknown).
        last_line = own[-1].time if own else s.start_s
        s.end_s = nxt if nxt is not None else max(last_line + 5.0, min(duration, last_line + 30.0))
    # start_s for the next slide can be computed before its own line_times
    # when iterating; do one more pass so end_s always looks at final starts.
    for pos, s in enumerate(cueable):
        if pos + 1 < len(cueable):
            s.end_s = max(s.start_s, cueable[pos + 1].start_s)

    total = sum(s.total_lines for s in slides if s.cue)
    return DeckAlignment(slides=slides, lyrics=lyrics, matched_lines=matched,
                         total_lines=total, lrc_lines_used=used,
                         lrc_lines_total=len(lyrics.lines))


def cueable(slides: list[TimedSlide]) -> list[TimedSlide]:
    """The slides the follower may trigger, re-indexed 0..k-1 for `build_cues`.

    `deck_index` still says which ProPresenter slide each one is.
    """
    out = []
    for pos, s in enumerate(s for s in slides if s.cue):
        c = TimedSlide(index=pos, text=s.text, start_s=s.start_s, end_s=s.end_s,
                       section=s.section, line_times=list(s.line_times),
                       deck_index=s.deck_index, group=s.group, cue=True,
                       stamped=s.stamped, matched_lines=s.matched_lines,
                       total_lines=s.total_lines, why=s.why)
        out.append(c)
    return out


def deck_cues(slides: list[TimedSlide], model: Optional[TimingModel] = None,
              song_id: str = "", title: str = "", pp_latency: float = 0.0) -> list[Cue]:
    """`build_cues` over the cue-able slides, with ProPresenter's indices.

    The cue arithmetic is untouched — it is the same call every path makes —
    only the `slide_index` each cue carries is the deck index, so a scheduler
    can hand it straight to `go_to_slide`.
    """
    cs = cueable(slides)
    if not cs:
        return []
    cues = build_cues(cs, pp_latency=pp_latency, model=model, song_id=song_id, title=title)
    return [Cue(cs[c.slide_index].deck_index, c.fire_at, c.section, c.display) for c in cues]


# --------------------------------------------------------------------------- #
# choosing the lyrics by what is on the deck
# --------------------------------------------------------------------------- #

def choose_lyrics(deck: list[tuple[str, str]], candidates: list[FetchedLyrics],
                  deck_name: str = "") -> Optional[DeckAlignment]:
    """The candidate whose words are the ones on the deck.

    Title search returns every song of that name and every entry of the right
    one; the deck itself is the arbiter. Coverage (share of deck lines that
    found a stamp) picks the song; among entries of the same song, ties go to
    the one using more of its own lines (a fuller transcription) and then to
    the earlier candidate, which `fetch_studio_candidates` already ranked by
    how typical its length is.
    """
    best: Optional[DeckAlignment] = None
    for k, cand in enumerate(candidates):
        if not cand.synced:
            continue
        al = align_deck(deck, cand, deck_name)
        key = (round(al.coverage, 2), round(al.lrc_lines_used / max(1, al.lrc_lines_total), 2), -k)
        if best is None or key > best._key:  # type: ignore[attr-defined]
            al._key = key  # type: ignore[attr-defined]
            best = al
    return best


def resolve_deck(deck: list[tuple[str, str]], deck_name: str, title: str = "",
                 artist: str = "", cache_dir: Optional[str] = None,
                 ) -> Optional[DeckAlignment]:
    """Deck -> LRCLIB studio lyrics -> timed slides, or None if nothing fits."""
    title = title or deck_title(deck_name)
    cands = fetch_studio_candidates(title, artist, cache_dir=cache_dir)
    if not cands and artist:
        cands = fetch_studio_candidates(title, "", cache_dir=cache_dir)
    if not cands:
        logger.warning(f"LRCLIB has no synced studio entry for '{title}'")
        return None
    al = choose_lyrics(deck, cands, deck_name)
    if al is None:
        return None
    logger.info(
        f"'{deck_name}' -> {al.lyrics.artist} — {al.lyrics.track} [{al.lyrics.album}] "
        f"{al.lyrics.duration:.0f}s: {al.matched_lines}/{al.total_lines} deck lines stamped "
        f"({100 * al.coverage:.0f}%), {'resolved' if al.resolved else 'NOT resolved'}"
    )
    return al


# --------------------------------------------------------------------------- #
# CLI: plan one deck, or survey a library
# --------------------------------------------------------------------------- #

def describe_plan(al: DeckAlignment, cues: Optional[list[Cue]] = None) -> list[str]:
    fire = {c.slide_index: c.fire_at for c in (cues or [])}
    out = []
    for s in al.slides:
        head = s.text.split("\n")[0][:40] if s.text else ""
        if not s.cue:
            out.append(f"  [{s.deck_index:2}] {s.group[:12]:<12}  {'—':>7}  {'—':>7}  no cue ({s.why})  {head}")
            continue
        flag = "stamped" if s.stamped else f"interp {s.matched_lines}/{s.total_lines}"
        f = f"{fire[s.deck_index]:7.1f}" if s.deck_index in fire else "       "
        out.append(f"  [{s.deck_index:2}] {s.group[:12]:<12}  {s.start_s:7.1f}  {f}  {flag:<12} {head}")
    return out


def _split_artist_title(spec: str) -> tuple[str, str]:
    for sep in (" — ", " - ", " – "):
        if sep in spec:
            a, t = spec.split(sep, 1)
            return a.strip(), t.strip()
    return "", spec.strip()


def survey(library: Path, out: Path, cache_dir: Optional[str], limit: int = 0) -> dict:
    """Which of a library's decks resolve to synced studio lyrics at all."""
    from .pro_reader import read_pro

    paths = sorted(p for p in library.glob("*.pro"))
    if limit:
        paths = paths[:limit]
    rows = []
    t0 = time.time()
    for k, p in enumerate(paths):
        row: dict = {"file": p.name}
        try:
            doc = read_pro(p)
        except Exception as e:  # noqa: BLE001
            row.update(status="unreadable", error=str(e)[:120])
            rows.append(row)
            continue
        deck = deck_from_pro(doc)
        lyric_slides = [s for s in doc.slides if s.text.strip()]
        row.update(slides=len(doc.slides), groups=[g for g, _ in doc.groups],
                   title=deck_title(doc.name), ccli_title=doc_ccli_title(p),
                   artist=doc_ccli_artist(p))
        if len(lyric_slides) < 2 or not doc.groups:
            # A sermon, an announcement, a one-slide chorus card.
            row["status"] = "not-a-song"
            rows.append(row)
            continue
        try:
            al = resolve_deck(deck, doc.name, title=row["ccli_title"] or row["title"],
                              artist=row["artist"], cache_dir=cache_dir)
        except Exception as e:  # noqa: BLE001
            row.update(status="error", error=str(e)[:120])
            rows.append(row)
            continue
        if al is None:
            row["status"] = "no-candidates"
        else:
            row.update(
                status="resolved" if al.resolved else "unresolved",
                coverage=round(al.coverage, 3), matched=al.matched_lines,
                lines=al.total_lines, lrc_used=al.lrc_lines_used, lrc_lines=al.lrc_lines_total,
                lyrics=f"{al.lyrics.artist} — {al.lyrics.track} [{al.lyrics.album}] {al.lyrics.duration:.0f}s",
                lrclib_id=al.lyrics.lrclib_id,
                interpolated=sum(1 for s in al.slides if s.cue and not s.stamped),
                cueable=sum(1 for s in al.slides if s.cue),
            )
        rows.append(row)
        if (k + 1) % 20 == 0:
            done = sum(1 for r in rows if r.get("status") == "resolved")
            print(f"  {k + 1}/{len(paths)} decks, {done} resolved, {time.time() - t0:.0f}s", flush=True)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    result = {"library": str(library), "decks": len(rows), "counts": counts,
              "resolved_coverage_threshold": RESOLVED_COVERAGE,
              "surveyed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    return result


def doc_ccli_title(path: Path) -> str:
    from .pp_proto import presentation_pb2
    p = presentation_pb2.Presentation()
    p.ParseFromString(Path(path).read_bytes())
    return (p.ccli.song_title or "").strip()


def doc_ccli_artist(path: Path) -> str:
    """Performer credit if the deck has one; writers are not performers."""
    from .pp_proto import presentation_pb2
    p = presentation_pb2.Presentation()
    p.ParseFromString(Path(path).read_bytes())
    return (p.ccli.artist_credits or "").strip()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="deck_timing", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help="time one .pro deck against LRCLIB studio lyrics")
    pl.add_argument("pro")
    pl.add_argument("--lyrics", default="", help='"Artist - Title" to search LRCLIB for')
    pl.add_argument("--lrc", default="", help="an .lrc file instead of LRCLIB")
    pl.add_argument("--cache", default="workspace/lrclib-cache")
    sv = sub.add_parser("survey", help="which decks in a folder resolve to synced lyrics")
    sv.add_argument("library")
    sv.add_argument("--out", default="workspace/deck-survey.json")
    sv.add_argument("--cache", default="workspace/lrclib-cache")
    sv.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    if args.cmd == "survey":
        res = survey(Path(args.library).expanduser(), Path(args.out), args.cache, args.limit)
        print(f"\n{res['decks']} decks: {res['counts']}")
        print(f"written: {args.out}")
        return 0

    from .pro_reader import read_pro
    from .lyrics_source import load_lrc
    doc = read_pro(args.pro)
    deck = deck_from_pro(doc)
    if args.lrc:
        al = align_deck(deck, load_lrc(args.lrc), doc.name)
    else:
        artist, title = _split_artist_title(args.lyrics) if args.lyrics else ("", "")
        al = resolve_deck(deck, doc.name, title=title, artist=artist, cache_dir=args.cache)
    if al is None:
        print("no synced lyrics found for this deck")
        return 1
    model = TimingModel(autosave=False)
    sid = song_key(al.lyrics.artist, al.lyrics.track)
    cues = deck_cues(al.slides, model=model, song_id=sid, title=al.lyrics.track)
    print(f"\n{doc.name}  ->  {al.lyrics.artist} — {al.lyrics.track} [{al.lyrics.album}] "
          f"{al.lyrics.duration:.0f}s  (lrclib {al.lyrics.lrclib_id})")
    print(f"{al.matched_lines}/{al.total_lines} deck lines stamped ({100 * al.coverage:.0f}%), "
          f"{al.lrc_lines_used}/{al.lrc_lines_total} record lines used, "
          f"{'resolved' if al.resolved else 'NOT RESOLVED'}\n")
    print(f"  {'idx':>4} {'group':<12}  {'first':>7}  {'fire':>7}  stamps")
    for line in describe_plan(al, cues):
        print(line)
    trs = transitions_for(cueable(al.slides), model.word_rate(sid))
    keys = sorted({t.key for t in trs if t})
    print(f"\n{len(cues)} cues; {len(keys)} section hand-offs: {', '.join(keys)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
