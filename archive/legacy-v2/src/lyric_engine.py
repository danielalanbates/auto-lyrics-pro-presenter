"""Lyric engine — transcribes vocals and matches against slide-grouped lyrics.

Slides are groups of lyric lines (as they appear in ProPresenter). The engine
tracks the current slide, matches live transcription against a window of
nearby slides, and emits SlideSuggestions that the app either auto-fires or
surfaces for operator confirmation.
"""

import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

import numpy as np
from loguru import logger

from .config import MatchingConfig, WhisperConfig


@dataclass
class Slide:
    """A ProPresenter slide: one or more lyric lines shown together."""
    index: int
    lines: list[str]
    text: str = ""  # normalized full text, filled in load_song

    @property
    def display(self) -> str:
        return " / ".join(self.lines)


@dataclass
class SlideSuggestion:
    """A proposed slide move."""
    index: int
    confidence: float
    reason: str  # e.g. "next-slide match", "jump +2", "repeat section"


@dataclass
class MatchResult:
    """Result of matching transcribed text against lyrics."""
    matched_line: Optional[Slide] = None
    confidence: float = 0.0
    suggestion: Optional[SlideSuggestion] = None


STOPWORDS = set("""a an and are as at be but by for from he her his i in is it its me my of on or
our she so that the their them they this to us was we were will with you your oh yeah has have
had let all not now can will""".split())


def lyric_vocabulary(lyrics_text: str, max_words: int = 80) -> str:
    """The song's distinctive words, most frequent first, as a comma list.

    A lyric sheet as the prompt makes the decoder ECHO it: through a room,
    primed with the full lines, base.en transcribed "He has done great things"
    four times over a passage where it was sung once, with timestamps to
    match — false evidence. A list of words is the form the prompt is meant
    for (names, jargon) and is not a sentence to continue.
    """
    import re as _re
    counts: dict[str, int] = {}
    order: dict[str, int] = {}
    for raw in lyrics_text.split("\n"):
        for w in raw.split():
            key = _re.sub(r"[^A-Za-z']", "", w)
            if len(key) < 3 or key.lower() in STOPWORDS:
                continue
            k = key.lower()
            counts[k] = counts.get(k, 0) + 1
            order.setdefault(k, len(order))
    words = sorted(counts, key=lambda k: (-counts[k], order[k]))[:max_words]
    return ", ".join(words)


def lyric_prompt(lyrics_text: str, max_words: int = 160, style: str = "lines") -> str:
    """The song's own words as a Whisper `initial_prompt` (`style` lines|words|none).

    Whisper decodes conditioned on a text prompt that is meant to be the
    preceding transcript; fed the lyrics instead, it prefers the words that
    are actually being sung — the standard trick for names and jargon, and a
    worship chorus is jargon to a model trained on speech. Distinct lines
    only (a chorus sung four times is one line here), most frequent first so
    the words that matter most survive the cut, then put back in the song's
    order so the prompt reads like a lyric sheet. Capped well under the
    224-token prompt window: a longer prompt is silently truncated from the
    front, which would drop exactly the lines we want.
    """
    if style == "none":
        return ""
    if style == "words":
        return lyric_vocabulary(lyrics_text)
    seen: dict[str, int] = {}
    for raw in lyrics_text.split("\n"):
        line = " ".join(raw.split())
        if line:
            seen[line] = seen.get(line, 0) + 1
    order = {l: i for i, l in enumerate(seen)}
    lines = sorted(seen, key=lambda l: (-seen[l], order[l]))
    out, n = [], 0
    for line in lines:
        w = len(line.split())
        if n + w > max_words:
            continue
        out.append(line)
        n += w
    out.sort(key=lambda l: order[l])
    return " ".join(out)


class LyricEngine:
    """Transcribes live vocals and matches against slide-grouped lyrics."""

    def __init__(self, whisper_config: WhisperConfig, matching_config: MatchingConfig):
        self.whisper_config = whisper_config
        self.matching_config = matching_config
        self._model = None
        self._slides: list[Slide] = []
        self._current_slide: int = -1  # -1 = song not started
        self._last_move_time: float = 0.0
        self._soft_idx: int = -1  # candidate accumulating sub-threshold hits
        self._soft_hits: int = 0
        # Early advance may only fire once we've actually WATCHED the singer
        # partway through the current slide (see _early_advance).
        self._early_saw_midslide: bool = False
        self._pre_start_windows: int = 0
        # What the decoder is told before it hears anything: the song's own
        # lines, so "there is freedom" is not transcribed as "very sweet".
        # See `prime`. Empty means Whisper decodes with no prior.
        self.prompt: str = ""
        self._load_whisper()

    # ------------------------------------------------------------------ setup

    def _load_whisper(self):
        """Load faster-whisper model (MIT-licensed CTranslate2 backend)."""
        try:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(
                self.whisper_config.model_size,
                device="cpu",
                compute_type=self.whisper_config.compute_type,
                # Cap worker threads: an uncapped CTranslate2 saturates every
                # core, starving coreaudiod's real-time threads → audible static.
                cpu_threads=4,
                num_workers=1,
            )
            logger.info(f"faster-whisper model loaded: {self.whisper_config.model_size}")
        except Exception as e:
            logger.error(f"Failed to load faster-whisper: {e}")

    def prime(self, lyrics_text: str, max_words: int = 160, style: Optional[str] = None) -> str:
        """Give Whisper the song's vocabulary as its `initial_prompt` (see `lyric_prompt`)."""
        self.prompt = lyric_prompt(lyrics_text, max_words,
                                   style=style or self.whisper_config.prompt_style)
        return self.prompt

    def load_song(self, lyrics_text: str):
        """Load a song. Blank lines separate slides; each slide holds its lines."""
        self._slides = []
        block: list[str] = []
        for raw in lyrics_text.split("\n"):
            line = raw.strip()
            if line:
                block.append(line)
            elif block:
                self._add_slide(block)
                block = []
        if block:
            self._add_slide(block)
        self._current_slide = -1
        self._last_move_time = 0.0
        self._early_saw_midslide = False
        self._pre_start_windows = 0
        logger.info(f"Loaded song with {len(self._slides)} slides")

    def _add_slide(self, lines: list[str]):
        s = Slide(index=len(self._slides), lines=list(lines))
        s.text = self._normalize(" ".join(lines))
        self._slides.append(s)

    # ------------------------------------------------------------- transcribe

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        """Transcribe audio (mono float32 @16kHz) with faster-whisper."""
        if self._model is None:
            return ""
        try:
            # Normalize: quiet room audio trips Whisper's no-speech gating.
            peak = float(np.abs(audio).max())
            if peak > 1e-4:
                audio = audio * (0.9 / peak)
            segments, _ = self._model.transcribe(
                audio,
                no_speech_threshold=None,
                log_prob_threshold=None,
                language=self.whisper_config.language,
                beam_size=self.whisper_config.beam_size,
                temperature=self.whisper_config.temperature,
                vad_filter=False,  # VAD drops sung vocals over instruments
                condition_on_previous_text=False,
            )
            return " ".join(s.text for s in segments).strip()
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return ""

    def transcribe_words(self, audio: np.ndarray, sample_rate: int
                         ) -> list[tuple[str, float]]:
        """Transcribe to (word, seconds_into_this_buffer) pairs.

        The position estimator needs to know *when* each word was heard, not
        merely that it was heard: a word's wall clock paired with its LRCLIB
        stamp is one estimate of where the song is. Whole-buffer text can't give
        that — every word in a 12 s window would share one timestamp.
        """
        if self._model is None:
            return []
        try:
            peak = float(np.abs(audio).max())
            if peak > 1e-4:
                audio = audio * (0.9 / peak)
            segments, _ = self._model.transcribe(
                audio,
                no_speech_threshold=None,
                log_prob_threshold=None,
                language=self.whisper_config.language,
                beam_size=self.whisper_config.beam_size,
                temperature=self.whisper_config.temperature,
                vad_filter=False,  # VAD rewrites the timeline it reports into
                condition_on_previous_text=False,
                word_timestamps=True,
                initial_prompt=self.prompt or None,
                repetition_penalty=self.whisper_config.repetition_penalty,
                no_repeat_ngram_size=self.whisper_config.no_repeat_ngram_size,
            )
            out: list[tuple[str, float]] = []
            for seg in segments:
                for w in (seg.words or []):
                    text = w.word.strip()
                    if text:
                        out.append((text, float(w.start)))
            return out
        except Exception as e:
            logger.error(f"Word transcription failed: {e}")
            return []

    # ---------------------------------------------------------------- matching

    def match_lyrics(self, transcribed_text: str) -> MatchResult:
        """Match transcription against a window of candidate slides.

        Considers the current slide (singer still on it — no move), the next
        slides within lookahead, and small backward jumps (repeats).
        """
        if not self._slides:
            return MatchResult()

        norm = self._normalize(transcribed_text)
        if len(norm.split()) < self.matching_config.min_words_match:
            return MatchResult()

        now = time.time()
        cur = self._current_slide
        m = self.matching_config

        # Song start: once we've heard this many windows of real singing, put
        # slide 0 up even if the intro never scores well. A blank screen for a
        # whole song is a far worse outcome than an early first slide.
        if cur < 0:
            self._pre_start_windows += 1
            if self._pre_start_windows >= m.start_after_windows:
                logger.debug(
                    "song start forced after {} windows of singing", self._pre_start_windows
                )
                result = MatchResult(matched_line=self._slides[0], confidence=0.5)
                result.suggestion = SlideSuggestion(
                    index=0, confidence=0.5, reason="song start"
                )
                return result

        # Early advance runs BEFORE whole-slide scoring: it asks "how far
        # through the current slide are we", which goes positive a beat before
        # the next slide's own words can possibly win the scoring contest.
        early = self._early_advance(norm, cur)
        if early is not None and now - self._last_move_time >= m.debounce_seconds:
            nxt = cur + 1
            slide = self._slides[nxt]
            logger.debug("early advance → slide {} (coverage {:.2f})", nxt, early)
            result = MatchResult(matched_line=slide, confidence=min(1.0, 0.5 + early / 2))
            result.suggestion = SlideSuggestion(
                index=nxt,
                confidence=result.confidence,
                reason=f"early: 2nd-to-last word of slide {cur}",
            )
            self._soft_idx, self._soft_hits = -1, 0
            return result

        scored: list[tuple[int, float]] = []
        for idx in self._candidate_indices(cur):
            conf = self._score(norm, self._slides[idx])
            # Slight bias toward the immediate next slide — the common case —
            # and a growing penalty on jumps, so near-identical repeated
            # sections (choruses) resolve to the closest forward copy.
            if idx == cur + 1:
                conf += self.matching_config.next_slide_bias
            elif idx > cur + 1:
                conf -= self.matching_config.next_slide_bias * (idx - cur - 1)
            scored.append((idx, conf))

        logger.debug(
            "window '{}' | cur {} | {}",
            norm[:80], cur, " ".join(f"{i}:{c:.2f}" for i, c in scored),
        )

        best_idx, best_conf = -1, 0.0
        if scored:
            top = max(c for _, c in scored)
            # Earliest candidate within epsilon of the top score — repeated
            # sections make later copies score the same; nearest wins.
            for idx, conf in scored:
                if conf >= top - self.matching_config.tie_epsilon:
                    best_idx, best_conf = idx, conf
                    break

        threshold = m.confidence_threshold
        if best_idx > cur + 1 and cur >= 0:
            threshold += m.jump_margin
        if cur == -1 and best_idx == 0:
            # Song start: intros are the noisiest transcription window, and
            # showing the first lyric slide is the lowest-risk move there is.
            threshold -= 0.08

        if best_idx >= 0 and best_conf < threshold and best_conf >= m.soft_threshold:
            # Sub-threshold but plausible: fire anyway if the same candidate
            # keeps winning consecutive windows (noisy sections stay matched).
            if best_idx == self._soft_idx:
                self._soft_hits += 1
            else:
                self._soft_idx, self._soft_hits = best_idx, 1
            needed = m.soft_hits_step if best_idx <= cur + 1 else m.soft_hits_jump
            if self._soft_hits >= needed:
                threshold = best_conf  # accept
        elif best_conf >= threshold:
            pass
        elif best_idx >= 0 and best_idx != self._soft_idx:
            # A different candidate won — restart accumulation on it. A merely
            # quiet/noisy window (no candidate) leaves the streak intact so a
            # single bad transcription can't erase progress toward a soft fire.
            self._soft_idx, self._soft_hits = best_idx, 0

        if best_idx < 0 or best_conf < threshold:
            return MatchResult(confidence=best_conf)
        self._soft_idx, self._soft_hits = -1, 0

        slide = self._slides[best_idx]
        result = MatchResult(matched_line=slide, confidence=min(best_conf, 1.0))

        if best_idx == cur:
            return result  # already showing the right slide

        if now - self._last_move_time < self.matching_config.debounce_seconds:
            return result  # matched, but too soon to move again

        step = best_idx - cur
        if step == 1 or cur < 0:
            reason = "next-slide match"
        elif step > 1:
            reason = f"jump +{step}"
        else:
            reason = f"repeat (back {-step})"
        result.suggestion = SlideSuggestion(index=best_idx, confidence=result.confidence, reason=reason)
        return result

    def _early_advance(self, norm_transcribed: str, cur: int) -> Optional[float]:
        """Slide coverage if the current slide's second-to-last word was heard.

        Returns None while the singer is still mid-slide. This is a *position*
        question, not a similarity one: align the transcription to the current
        slide word-for-word and ask how far into the slide the alignment
        reaches, so the move fires while the last word is still being sung.
        """
        m = self.matching_config
        if not m.early_fire or cur < 0 or cur + 1 >= len(self._slides):
            return None

        s_words = self._slides[cur].text.split()
        t_words = norm_transcribed.split()
        if len(s_words) < m.early_fire_min_slide_words or not t_words:
            return None

        blocks = [b for b in SequenceMatcher(None, t_words, s_words).get_matching_blocks() if b.size]
        if not blocks:
            return None

        # Furthest slide word reached by a run long enough to trust: a lone
        # incidental word ("the", "i") landing near the end must not advance.
        reached = max(
            (b.b + b.size for b in blocks if b.size >= m.early_fire_min_block), default=0
        )
        # Coverage guards against a tail-only coincidence — we should have
        # heard a real share of this slide before believing we're at its end.
        coverage = min(1.0, sum(b.size for b in blocks) / len(s_words))
        # Hearing word index N-2 (the second-to-last) means the matched run
        # ends at N-1, so that is the threshold the alignment must reach.
        need_end = len(s_words) - (m.early_fire_words_from_end - 1)
        if coverage < m.early_fire_min_coverage:
            return None

        # The rolling buffer still holds the PREVIOUS slide when we arrive
        # here, and consecutive slides share plenty of words, so a fresh slide
        # can look finished the instant it becomes current — which cascades
        # into a runaway advance every debounce interval. Require having seen
        # the singer genuinely mid-slide first; arriving late just falls back
        # to ordinary next-slide scoring.
        if reached < need_end:
            self._early_saw_midslide = True
            return None
        if not self._early_saw_midslide:
            return None
        return coverage

    def _candidate_indices(self, cur: int) -> list[int]:
        m = self.matching_config
        if cur < 0:  # song not started: allow entry anywhere in the first window
            return list(range(0, min(len(self._slides), m.lookahead_slides)))
        # Widen the window when stalled so a missed section (instrumental,
        # crowd noise) doesn't strand the matcher behind the singer.
        extra = 0
        if self._last_move_time > 0:
            stalled = time.time() - self._last_move_time
            extra = min(6, max(0, int((stalled - 20) / 8)))
        lo = max(0, cur - m.lookbehind_slides)
        hi = min(len(self._slides), cur + 1 + m.lookahead_slides + extra)
        return list(range(lo, hi))

    def _score(self, norm_transcribed: str, slide: Slide) -> float:
        """Confidence that the transcription contains the slide's lyrics."""
        t_words = norm_transcribed.split()
        s_words = slide.text.split()
        if not s_words or not t_words:
            return 0.0

        t_set = set(t_words)
        word_ratio = sum(1 for w in s_words if w in t_set) / len(s_words)

        seq_ratio = SequenceMatcher(None, norm_transcribed, slide.text).ratio()
        # The rolling buffer often holds the previous slide too — also score the tail.
        tail = " ".join(t_words[-max(len(s_words) + 4, 8):])
        seq_tail = SequenceMatcher(None, tail, slide.text).ratio()

        return word_ratio * 0.6 + max(seq_ratio, seq_tail) * 0.4

    # ------------------------------------------------------------------ state

    def confirm_move(self, index: int):
        """Record that a suggested move was executed (auto or by operator)."""
        if 0 <= index < len(self._slides):
            self._current_slide = index
            self._last_move_time = time.time()
            self._early_saw_midslide = False
            logger.debug(f"Now on slide {index}: '{self._slides[index].display[:60]}'")

    def get_current_slide(self) -> int:
        return self._current_slide

    def get_current_line(self) -> Optional[Slide]:
        """The next expected slide (for status display)."""
        nxt = self._current_slide + 1
        if 0 <= nxt < len(self._slides):
            return self._slides[nxt]
        return None

    def get_slides(self) -> list[Slide]:
        return self._slides

    def get_progress(self) -> float:
        if not self._slides:
            return 0.0
        return max(0, self._current_slide + 1) / len(self._slides)

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text
