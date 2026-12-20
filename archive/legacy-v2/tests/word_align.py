"""Where each lyric line was sung in a live performance, from Whisper words.

Every ground truth the listening path has been scored against so far was the
LRCLIB stamps of the very recording being played. A church band gives none of
that: the words on the deck are the studio release's, the order is the band's
(an extra chorus, a tag, a vamp before the bridge) and the only record of what
happened is the room audio. This aligner turns a whole-performance transcript
with word timestamps, plus the studio lines, into a list of *occurrences* —
(line, when) — allowing a line to be sung any number of times in any order,
but requiring that inside one occurrence the words come in the line's order.

    heard = transcribe_words(wav_path, "base.en")          # faster-whisper
    result = align(lines, {"base.en": heard, "distil-small.en": heard2})
    for occ in result.occurrences: ...

How it decides
  * Every line is fitted to the transcript by a *fitting* alignment — global
    over the line, local over the transcript. A word of the line is heard
    (exact or fuzzy), mis-heard (aligned to a wrong word) or missed; words the
    transcript has that the line does not are extras. Silence inside a fit is
    penalised so two halves of a line ten seconds apart are not one occurrence.
  * A fit's confidence is the share of the line's words actually heard: 0.6
    means three words of five. Nothing is inferred from the studio timing.
  * Both models' fits are pooled; the same line heard at the same moment by
    both becomes one occurrence. Then a maximum-weight chain of non-overlapping
    occurrences is chosen, weight = words explained, with a penalty small
    enough to only break ties for leaving the studio order.
  * Where nothing clears the bar the line is left unlocated. It is ground
    truth: a wrong "found" is worse than a gap.

Everything here is offline and deterministic; the only slow part is
`transcribe_words`, and its output is what callers should cache.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Optional

# --------------------------------------------------------------------------- #
# tunables — each measured on the 2026-08-23 church set (three songs, 13.8 min,
# base.en + distil-small.en) unless the comment says otherwise
# --------------------------------------------------------------------------- #

# A heard word counts as the line's word when normalised text is identical, or
# — for words of three letters or more — when they are this similar by
# character ratio. 0.75 accepts "wil"/"will" (0.86), "youve"/"you" (0.75 —
# the band drops the contraction), "answered"/"answer" (0.86) and the LRCLIB
# typo "strust"/"trust" (0.91), and rejects "hurt"/"heard" (0.44), "does"/"do"
# (0.67) and "captain"/"captive" (0.71) — whisper's mondegreons for this band.
FUZZY_MIN_RATIO = 0.75
FUZZY_MIN_LEN = 3
# What a fuzzy match is worth against an exact one, in confidence. Half-credit
# plus a little: a fuzzy word is evidence the line is being sung but not
# evidence of *which* copy of a near-identical line, and 0.6 keeps a line of
# five with two exact and two fuzzy words (0.64) above the bar while one with
# one exact and two fuzzy (0.44) stays below it.
FUZZY_CREDIT = 0.6

# Alignment costs. Sized so that a mis-heard word in the middle of a line is
# cheaper as a substitution (−0.3) than as a miss plus an extra (−0.35−0.25),
# so the path keeps its shape through a mondegreen, and so that a line fitted
# with half its words missing (5 words: 2.0 heard − 3×0.35) still scores
# positive and reaches the confidence test rather than vanishing in the DP.
MISS_COST = -0.35      # a word of the line the transcript never produced
EXTRA_COST = -0.25     # a transcript word inside the fit that the line lacks
SUBST_COST = -0.30     # a line word aligned to a wrong transcript word

# Silence inside a fit. Each second beyond the allowance between consecutive
# transcript words costs this much, so that "he has done" and "great things"
# heard ten seconds apart (the tag of one verse, the tag of the next) cannot
# be joined into one five-word occurrence: 2.0 of credit does not pay for 9 s
# of gap. The 1 s allowance is a breath between two halves of a sung line —
# whisper's word ends are sloppy by a few hundred ms, and this band holds a
# note between "the One" and "who will never fail".
GAP_ALLOWANCE_S = 1.0
GAP_COST_PER_S = -0.30

# Bar for an occurrence. Half the line's words must be heard, at least two of
# them, and a two-word line needs both: "my savior" occurs only as those two
# words and a single "savior" would place it at every chorus. Lines of fewer
# than two words ("Mmm", "Oh") are not locatable from words at all and are
# reported unlocated with a note rather than pinned to the nearest "oh".
MIN_CONFIDENCE = 0.5
MIN_MATCHED_WORDS = 2
MIN_LINE_WORDS = 2
# Two heard words of four is half the line, and on the set it was exactly the
# false positives: "I ... God" inside "lifted high, O God" placed "I trust in
# God" in a different song, "in His" placed "Washed in His blood", "and the"
# placed "Beginning and the end" in a vamp. So a fit that reaches only the
# bare half must be three words or more, and at least one exactly-heard word
# has to be a content word — function words and interjections land anywhere.
MIN_CONFIDENCE_FOR_TWO_WORDS = 0.75
# ...and a fit sitting exactly on the half-way bar with three words needs two
# of them to be content words: "and ... will ... great" (three heard, two of
# them function words) fitted "And all will see how great" into the middle of
# a different song, while the true "see how great" for the same line — also
# three words of six — carries two.
MIN_CONFIDENCE_WITH_ONE_CONTENT_WORD = 0.6
STOPWORDS = frozenset("""
    the and a an of to in on at is it its i you your he his him she her we our
    they them me my that this with for from oh o yes so all will are was be been
    who what how when why do does did done has have had not no us let lets up by
    as or but if then than there here im ive youve youll hes shes its were
""".split())

# Hard cap on how long a fit may span, over the gap penalty: a line sung at
# 1.5 s per word plus three seconds of holds. Trust In God's "the one who
# will never fail" was sung over 4.8 s (6 words → cap 12 s); the cap is only
# meant to catch a fit the gap penalty let through across a quiet vamp.
MAX_SPAN_PER_WORD_S = 1.5
MAX_SPAN_SLACK_S = 3.0

# Two models hearing the same line at the same moment. Starts within 1.5 s and
# overlapping spans are the same singing — whisper's word times differ between
# models by up to ~0.8 s on this set. Agreement is worth a small bump in
# confidence; it is capped at 1.0 and is deliberately smaller than one word
# of a five-word line (0.2) so it never outranks actually hearing more.
MERGE_MAX_START_DIFF_S = 1.5
AGREEMENT_BONUS = 0.05

# Chain selection. Occurrences may overlap by this much (whisper often ends a
# word after the next one has started) and a fit that departs from the studio
# order pays a penalty far below one word's weight — it exists only to break
# ties, e.g. between two copies of a chorus line.
CHAIN_OVERLAP_TOL_S = 0.5
FLOW_PENALTY_REPEAT = 0.05      # same line again (vamps, tags)
FLOW_PENALTY_FORWARD = 0.15     # skipped ahead
FLOW_PENALTY_BACKWARD = 0.20    # went back (an extra chorus)

# When the first word of a line was not heard, its start is extrapolated back
# from the first heard word at the pace of the words that were heard, never
# by more than this: a line whose whole first half is missing has its start
# reported as late-ish rather than invented.
MAX_START_EXTRAPOLATION_S = 1.5
DEFAULT_WORD_STEP_S = 0.4       # median heard word spacing on this set: 0.38 s


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

@dataclass
class HeardWord:
    word: str
    start_s: float
    end_s: float
    prob: float = 1.0


@dataclass
class Occurrence:
    line_index: int                 # index into the caller's `lines`
    text: str
    start_s: float
    end_s: float
    confidence: float               # share of the line's words heard (0..1]
    anchors: list[str]              # transcript words that matched, in order
    second_last_word_s: Optional[float]
    models: list[str]
    explained: float = 0.0          # sum of word credits — the chain weight
    matched: int = 0
    misses: int = 0
    extras: int = 0
    group: int = -1                 # identical-text line group
    index: int = -1                 # running number, assigned in time order
    spans: dict = field(default_factory=dict)   # model -> (first, last) transcript index consumed

    @property
    def weight(self) -> float:
        # Words explained, less a little for words of the line not heard and
        # for foreign words inside the fit, so that when a short line and a
        # longer line that contains it explain the same words, the one that
        # fits without gaps wins ("how great is our God" alone must not be
        # credited to "sing with me, how great is our God").
        w = self.explained - 0.2 * self.misses - 0.1 * self.extras
        if len(self.models) > 1:
            w *= 1.0 + AGREEMENT_BONUS
        return w


@dataclass
class AlignResult:
    occurrences: list[Occurrence]
    unlocated: list[int]            # line indices whose text was never located
    unassigned_copies: list[int]    # located text, but this copy was never the one chosen
    unlocatable: list[int]          # fewer than MIN_LINE_WORDS words
    line_words: list[list[str]]


# --------------------------------------------------------------------------- #
# words
# --------------------------------------------------------------------------- #

def norm_word(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def line_words(text: str) -> list[str]:
    """The line's words, normalised. Parentheses (backing vocals in LRCLIB
    transcriptions) are just words; the band may or may not sing them."""
    return [w for w in (norm_word(t) for t in text.replace("-", " ").split()) if w]


_sim_cache: dict[tuple[str, str], float] = {}


def word_credit(line_word: str, heard: str) -> float:
    """1.0 exact, FUZZY_CREDIT close, 0.0 otherwise."""
    if line_word == heard:
        return 1.0
    if len(line_word) < FUZZY_MIN_LEN or len(heard) < FUZZY_MIN_LEN:
        return 0.0
    key = (line_word, heard)
    v = _sim_cache.get(key)
    if v is None:
        v = SequenceMatcher(None, line_word, heard, autojunk=False).ratio()
        _sim_cache[key] = v
    return FUZZY_CREDIT if v >= FUZZY_MIN_RATIO else 0.0


# --------------------------------------------------------------------------- #
# transcription (offline, whole file)
# --------------------------------------------------------------------------- #

def transcribe_words(wav_path: str | Path, model: str, beam_size: int = 5,
                     cpu_threads: int = 4) -> list[HeardWord]:
    """Whole-file faster-whisper transcription with word timestamps.

    `vad_filter=False` because VAD rewrites the timeline it reports into;
    `condition_on_previous_text=False` because a repeated chorus otherwise
    makes the decoder loop. faster-whisper's default no-speech and log-prob
    thresholds are kept: they are what stops a 20 s vamp coming back as a
    hallucinated verse, and this is ground truth, not the live path.
    """
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=cpu_threads)
    segments, _ = m.transcribe(
        str(wav_path), beam_size=beam_size, word_timestamps=True, vad_filter=False,
        condition_on_previous_text=False, language="en",
    )
    out: list[HeardWord] = []
    for seg in segments:
        for w in (seg.words or []):
            text = w.word.strip()
            if text:
                out.append(HeardWord(text, float(w.start), float(w.end), float(w.probability)))
    return out


def heard_to_json(words: list[HeardWord]) -> list[list]:
    return [[w.word, round(w.start_s, 3), round(w.end_s, 3), round(w.prob, 3)] for w in words]


def heard_from_json(rows: Iterable) -> list[HeardWord]:
    """Accepts [[word, start, end, prob], ...] or segments with a "words" key."""
    out: list[HeardWord] = []
    for r in rows:
        if isinstance(r, dict) and "words" in r:
            out.extend(heard_from_json(r["words"]))
        elif isinstance(r, (list, tuple)) and len(r) >= 3:
            out.append(HeardWord(str(r[0]), float(r[1]), float(r[2]),
                                 float(r[3]) if len(r) > 3 else 1.0))
    out.sort(key=lambda w: w.start_s)
    return out


# --------------------------------------------------------------------------- #
# one line against one transcript
# --------------------------------------------------------------------------- #

@dataclass
class _Fit:
    line: int
    score: float
    pairs: list[tuple[int, int, float]]      # (line word i, heard j, credit)
    first_j: int
    last_j: int
    misses: int
    extras: int


# traceback codes
_OPEN_MATCH, _IN_MATCH, _MISS, _EXTRA = 1, 2, 3, 4


def _fit_line(words: list[str], heard: list[HeardWord], hw: list[str],
              gaps: list[float]) -> list[_Fit]:
    """Every worthwhile fitting of `words` into `heard`, non-overlapping."""
    m, n = len(words), len(heard)
    NEG = -1e9
    # S_in[i][j]: best score with line[:i] aligned and at least one transcript
    # word consumed, the fit ending at or before transcript word j-1.
    # S_open[i] = i*MISS: nothing consumed yet (start anywhere, free).
    s_in = [[NEG] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]
    s_open = [i * MISS_COST for i in range(m + 1)]
    for i in range(1, m + 1):
        lw = words[i - 1]
        row, prev = s_in[i], s_in[i - 1]
        brow = back[i]
        for j in range(1, n + 1):
            c = word_credit(lw, hw[j - 1])
            sc = c if c > 0 else SUBST_COST
            best, choice = prev[j] + MISS_COST, _MISS
            v = s_open[i - 1] + sc
            if v > best:
                best, choice = v, _OPEN_MATCH
            v = prev[j - 1] + sc + gaps[j - 1]
            if v > best:
                best, choice = v, _IN_MATCH
            v = row[j - 1] + EXTRA_COST + gaps[j - 1]
            if v > best:
                best, choice = v, _EXTRA
            row[j] = best
            brow[j] = choice
    fits: list[_Fit] = []
    for j in range(1, n + 1):
        if s_in[m][j] <= 0.0 or back[m][j] == _EXTRA:
            continue
        # traceback
        i, k = m, j
        pairs: list[tuple[int, int, float]] = []
        misses = extras = 0
        while i > 0:
            ch = back[i][k]
            if ch == _MISS:
                misses += 1
                i -= 1
            elif ch == _EXTRA:
                extras += 1
                k -= 1
            else:
                c = word_credit(words[i - 1], hw[k - 1])
                pairs.append((i - 1, k - 1, c))
                i -= 1
                k -= 1
                if ch == _OPEN_MATCH:
                    break
        if not pairs:
            continue
        pairs.reverse()
        fits.append(_Fit(-1, s_in[m][j], pairs, pairs[0][1], pairs[-1][1], misses, extras))
    # Same consumed range reached from several end columns: keep the best,
    # then drop fits overlapping a better fit of the same line.
    fits.sort(key=lambda f: -f.score)
    kept: list[_Fit] = []
    for f in fits:
        if any(not (f.last_j < g.first_j or f.first_j > g.last_j) for g in kept):
            continue
        kept.append(f)
    return kept


def _candidates(line_idx: int, words: list[str], heard: list[HeardWord], hw: list[str],
                gaps: list[float], model: str, text: str) -> list[Occurrence]:
    out: list[Occurrence] = []
    m = len(words)
    for f in _fit_line(words, heard, hw, gaps):
        credited = [(i, j, c) for i, j, c in f.pairs if c > 0]
        explained = sum(c for _, _, c in credited)
        conf = explained / m
        if conf < MIN_CONFIDENCE or len(credited) < MIN_MATCHED_WORDS:
            continue
        if len(credited) < 3 and conf < MIN_CONFIDENCE_FOR_TWO_WORDS:
            continue
        content = sum(1 for i, _, c in credited
                      if c >= 1.0 and words[i] not in STOPWORDS and len(words[i]) >= 3)
        if content < 1:
            continue
        if content < 2 and conf < MIN_CONFIDENCE_WITH_ONE_CONTENT_WORD:
            continue
        t_first = heard[credited[0][1]].start_s
        t_last = heard[credited[-1][1]].end_s
        if t_last - t_first > m * MAX_SPAN_PER_WORD_S + MAX_SPAN_SLACK_S:
            continue
        # Start: the first heard word of the line, or, when the line's opening
        # words were missed, a bounded extrapolation at the heard pace.
        k0 = credited[0][0]
        start = t_first
        if k0 > 0:
            steps = [heard[b].start_s - heard[a].start_s
                     for (_, a, _), (_, b, _) in zip(credited, credited[1:])]
            step = statistics.median(steps) if steps else DEFAULT_WORD_STEP_S
            step = min(max(step, 0.15), 1.0)
            start = t_first - min(k0 * step, MAX_START_EXTRAPOLATION_S)
        second_last = None
        if m >= 2:
            for i, j, c in credited:
                if i == m - 2:
                    second_last = heard[j].start_s
        anchors = [heard[j].word for _, j, _ in credited]
        substituted = sum(1 for _, _, c in f.pairs if c == 0)
        out.append(Occurrence(
            line_index=line_idx, text=text, start_s=round(start, 3), end_s=round(t_last, 3),
            confidence=round(conf, 3), anchors=anchors, second_last_word_s=second_last,
            models=[model], explained=explained, matched=len(credited),
            misses=f.misses + substituted, extras=f.extras,
            spans={model: (credited[0][1], credited[-1][1])},
        ))
    return out


# --------------------------------------------------------------------------- #
# the whole performance
# --------------------------------------------------------------------------- #

def _overlap(a: Occurrence, b: Occurrence) -> float:
    return min(a.end_s, b.end_s) - max(a.start_s, b.start_s)


def _merge_models(cands: list[Occurrence]) -> list[Occurrence]:
    """Same line group, same moment, different model → one occurrence."""
    by_group: dict[int, list[Occurrence]] = {}
    for c in cands:
        by_group.setdefault(c.group, []).append(c)
    merged: list[Occurrence] = []
    for group, items in by_group.items():
        items.sort(key=lambda c: (-c.confidence, -c.explained, c.start_s))
        used = [False] * len(items)
        for a_i, a in enumerate(items):
            if used[a_i]:
                continue
            used[a_i] = True
            for b_i in range(a_i + 1, len(items)):
                b = items[b_i]
                if used[b_i] or b.models == a.models:
                    continue
                if _overlap(a, b) <= 0 or abs(a.start_s - b.start_s) > MERGE_MAX_START_DIFF_S:
                    continue
                if any(mm in a.models for mm in b.models):
                    continue
                used[b_i] = True
                a.models = a.models + b.models
                a.spans.update(b.spans)
                a.confidence = round(min(1.0, a.confidence + AGREEMENT_BONUS), 3)
                if a.second_last_word_s is None:
                    a.second_last_word_s = b.second_last_word_s
                seen = {norm_word(x) for x in a.anchors}
                a.anchors = a.anchors + [x for x in b.anchors if norm_word(x) not in seen]
            merged.append(a)
    return merged


def _flow_penalty(prev: Occurrence, cur: Occurrence, groups: dict[int, list[int]]) -> float:
    best = FLOW_PENALTY_BACKWARD
    for ip in groups[prev.group]:
        for ic in groups[cur.group]:
            if ic == ip + 1:
                return 0.0
            if ic == ip:
                best = min(best, FLOW_PENALTY_REPEAT)
            elif ic > ip:
                best = min(best, FLOW_PENALTY_FORWARD)
    return best


def _conflict(a: Occurrence, b: Occurrence) -> bool:
    """Two occurrences cannot both stand if they consumed the same transcript
    words. Where they were heard by the same model that is a question of
    indices, which matters when whisper stamps a run of words at one instant
    (it does, at segment ends: seven lines once fitted the same 0.0 s). With
    no model in common only time can say, with a little tolerance."""
    common = set(a.spans) & set(b.spans)
    if common:
        return any(not (a.spans[m][1] < b.spans[m][0] or a.spans[m][0] > b.spans[m][1])
                   for m in common)
    return _overlap(a, b) > CHAIN_OVERLAP_TOL_S


def _select_chain(cands: list[Occurrence], groups: dict[int, list[int]]) -> list[Occurrence]:
    """Maximum-weight set of non-conflicting occurrences, in time order."""
    cands = sorted(cands, key=lambda c: (c.start_s, c.end_s))
    n = len(cands)
    best = [0.0] * n
    prev = [-1] * n
    for i, c in enumerate(cands):
        best[i] = c.weight
        for p in range(i - 1, -1, -1):
            q = cands[p]
            if _conflict(q, c):
                continue
            v = best[p] - _flow_penalty(q, c, groups) + c.weight
            if v > best[i]:
                best[i], prev[i] = v, p
    if not n:
        return []
    i = max(range(n), key=lambda k: best[k])
    chain: list[Occurrence] = []
    while i >= 0:
        chain.append(cands[i])
        i = prev[i]
    chain.reverse()
    return chain


def align(lines: list[str], heard_by_model: dict[str, list[HeardWord]],
          min_confidence: float = MIN_CONFIDENCE) -> AlignResult:
    """Locate every singing of every line. See the module docstring."""
    words = [line_words(t) for t in lines]
    # Identical-text lines are one thing to find; which copy gets the credit
    # is decided afterwards by following the studio order.
    group_of: list[int] = []
    groups: dict[int, list[int]] = {}
    key_to_group: dict[tuple[str, ...], int] = {}
    for idx, w in enumerate(words):
        key = tuple(w)
        g = key_to_group.setdefault(key, len(key_to_group))
        group_of.append(g)
        groups.setdefault(g, []).append(idx)

    unlocatable = [i for i, w in enumerate(words) if len(w) < MIN_LINE_WORDS]

    cands: list[Occurrence] = []
    for model, heard in heard_by_model.items():
        heard = sorted(heard, key=lambda w: w.start_s)
        hw = [norm_word(w.word) for w in heard]
        gaps = [0.0] + [
            GAP_COST_PER_S * max(0.0, heard[j].start_s - heard[j - 1].end_s - GAP_ALLOWANCE_S)
            for j in range(1, len(heard))
        ]
        done: set[int] = set()
        for idx, w in enumerate(words):
            g = group_of[idx]
            if g in done or len(w) < MIN_LINE_WORDS:
                continue
            done.add(g)
            for c in _candidates(idx, w, heard, hw, gaps, model, lines[idx]):
                if c.confidence < min_confidence:
                    continue
                c.group = g
                cands.append(c)

    merged = _merge_models(cands)
    chain = _select_chain(merged, groups)

    # Which copy of a repeated line: follow the studio order — the next copy
    # after the previous occurrence's line if there is one, else the first.
    cursor = -1
    located_groups: set[int] = set()
    assigned: set[int] = set()
    for k, occ in enumerate(chain):
        members = groups[occ.group]
        nxt = [i for i in members if i > cursor]
        occ.line_index = nxt[0] if nxt else members[0]
        occ.text = lines[occ.line_index]
        occ.index = k
        cursor = occ.line_index
        located_groups.add(occ.group)
        assigned.add(occ.line_index)

    unlocated = [i for i in range(len(lines))
                 if group_of[i] not in located_groups and i not in unlocatable]
    unassigned = [i for i in range(len(lines))
                  if group_of[i] in located_groups and i not in assigned]
    return AlignResult(chain, unlocated, unassigned, unlocatable, words)


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #

def occurrence_to_json(o: Occurrence) -> dict:
    return {
        "index": o.index, "line_index": o.line_index, "text": o.text,
        "start_s": round(o.start_s, 3),
        "second_last_word_s": None if o.second_last_word_s is None else round(o.second_last_word_s, 3),
        "confidence": round(o.confidence, 3), "anchors": list(o.anchors),
    }


def audit_lines(result: AlignResult, lines: list[str]) -> list[str]:
    out = []
    for o in result.occurrences:
        sl = f"{o.second_last_word_s:7.2f}" if o.second_last_word_s is not None else "      -"
        out.append(f"#{o.index:<3} {o.start_s:7.2f}s  2nd-last {sl}s  conf {o.confidence:4.2f}  "
                   f"{'+'.join(m[:6] for m in o.models):<13} L{o.line_index:<3} {o.text[:52]:<52} "
                   f"| {' '.join(o.anchors)}")
    if result.unlocated:
        out.append("")
        out.append("never located: " + ", ".join(f"L{i} {lines[i][:40]!r}" for i in result.unlocated))
    if result.unlocatable:
        out.append("not locatable from words (<2 words): "
                   + ", ".join(f"L{i} {lines[i][:20]!r}" for i in result.unlocatable))
    if result.unassigned_copies:
        out.append("copies never chosen (same text located elsewhere): "
                   + ", ".join(f"L{i}" for i in result.unassigned_copies))
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("usage: python -m tests.word_align <words.json> <lines.txt> [more words.json...]")
        raise SystemExit(2)
    lines = [l for l in Path(sys.argv[2]).read_text().splitlines() if l.strip()]
    heard = {p: heard_from_json(json.loads(Path(p).read_text()))
             for p in [sys.argv[1]] + sys.argv[3:]}
    res = align(lines, heard)
    print("\n".join(audit_lines(res, lines)))
