"""Align what Whisper *hears* to what ProPresenter *shows*.

The matching engine works because the deck it matches against is itself a
Whisper transcript: garbled the same way the live audio will be garbled, so
"I will give You this for all my days" and its mishearing agree. Replace that
with clean lyrics and matching gets HARDER, not easier — the reference stops
looking like the input.

But garbled text is unreadable for a congregation. So a slide needs both:

    display_text   real lyrics, from ProPresenter — what goes on the screen
    match_text     Whisper's rendering of that same passage — what we match

This module derives the second from the first. It transcribes the song once
with word timestamps, aligns Whisper's words against the real lyrics, and cuts
the transcript at the real slide boundaries. Each slide comes back with its
fingerprint and the time span it occupies — and those spans are what the
section-aware delay learning needs to know how long a section actually runs.

The transcription uses the SAME model the live engine uses: a fingerprint from
a bigger, more accurate model would be cleaner than live output and would
therefore match it worse.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

import numpy as np
from loguru import logger

from .config import WhisperConfig


@dataclass
class SlideFingerprint:
    index: int
    display_text: str          # real lyrics, shown by ProPresenter
    match_text: str            # Whisper's rendering, used for matching
    start_s: float = 0.0       # when this slide's words begin in the audio
    end_s: float = 0.0
    section: str = ""          # ProPresenter group name, e.g. "chorus 1"

    @property
    def duration(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    @property
    def matched(self) -> bool:
        """False when alignment found no transcript for this slide."""
        return bool(self.match_text.strip())


def _norm_words(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return text.split()


def transcribe_words(
    audio: np.ndarray, sample_rate: int, config: WhisperConfig
) -> list[tuple[str, float, float]]:
    """(word, start, end) for the whole recording, using the LIVE model."""
    from faster_whisper import WhisperModel

    model = WhisperModel(
        config.model_size, device="cpu", compute_type=config.compute_type,
        cpu_threads=4, num_workers=1,
    )
    peak = float(np.abs(audio).max())
    if peak > 1e-4:
        audio = audio * (0.9 / peak)
    segments, _ = model.transcribe(
        audio,
        language=config.language,
        beam_size=config.beam_size,
        temperature=config.temperature,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        no_speech_threshold=None,
        log_prob_threshold=None,
    )
    words: list[tuple[str, float, float]] = []
    for seg in segments:
        if getattr(seg, "words", None):
            for w in seg.words:
                token = _norm_words(w.word)
                if token:
                    words.append((token[0], float(w.start), float(w.end)))
        else:
            # Some distil builds don't emit word timestamps; spread the
            # segment's words evenly across its span rather than losing it.
            toks = _norm_words(seg.text)
            if not toks:
                continue
            step = (seg.end - seg.start) / len(toks)
            for i, t in enumerate(toks):
                words.append((t, seg.start + i * step, seg.start + (i + 1) * step))
    logger.info(f"transcribed {len(words)} words with timestamps")
    return words


def _word_score(a: str, b: str) -> float:
    """Cheap similarity between a misheard word and a real one."""
    if a == b:
        return 2.0
    if len(a) >= 3 and len(b) >= 3 and a[:2] == b[:2]:
        return 0.5  # heard something starting the same — weak evidence
    return -1.0


def _map_hyp_to_real(hyp: list[str], real: list[str]) -> list[Optional[int]]:
    """For each Whisper word, the real-lyric word position it corresponds to.

    Needleman-Wunsch global alignment, NOT difflib. Worship songs repeat the
    chorus many times, and difflib's longest-match-then-recurse heuristic ties
    every repeat to whichever copy it matched first — later choruses then align
    to nothing and their time spans smear across minutes. A DP alignment is
    monotonic and global, so the Nth sung chorus lands on the Nth listed one.
    """
    n, m = len(hyp), len(real)
    if not n or not m:
        return [None] * n

    GAP = -1.0
    # score[i][j] = best alignment of hyp[:i] against real[:j]
    score = np.zeros((n + 1, m + 1), dtype=np.float32)
    score[:, 0] = np.arange(n + 1) * GAP
    score[0, :] = np.arange(m + 1) * GAP
    # 0 = diagonal (pair), 1 = up (hyp word unmatched), 2 = left (real unmatched)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    ptr[:, 0] = 1
    ptr[0, :] = 2

    for i in range(1, n + 1):
        hi = hyp[i - 1]
        row_prev, row_cur = score[i - 1], score[i]
        for j in range(1, m + 1):
            diag = row_prev[j - 1] + _word_score(hi, real[j - 1])
            up = row_prev[j] + GAP
            left = row_cur[j - 1] + GAP
            best = diag
            move = 0
            if up > best:
                best, move = up, 1
            if left > best:
                best, move = left, 2
            row_cur[j] = best
            ptr[i, j] = move

    mapping: list[Optional[int]] = [None] * n
    i, j = n, m
    last_real = m - 1
    while i > 0 and j > 0:
        move = ptr[i, j]
        if move == 0:
            mapping[i - 1] = j - 1
            last_real = j - 1
            i, j = i - 1, j - 1
        elif move == 1:
            # Whisper heard a word the lyrics don't have (ad-lib, crowd, noise);
            # keep it with the passage we're currently in.
            mapping[i - 1] = last_real
            i -= 1
        else:
            j -= 1
    while i > 0:
        mapping[i - 1] = 0
        i -= 1
    return mapping


def build_fingerprints(
    audio: np.ndarray,
    sample_rate: int,
    slides: list[tuple[str, str]],
    config: WhisperConfig,
) -> list[SlideFingerprint]:
    """Fingerprint each slide. `slides` is [(display_text, section), ...] in order."""
    words = transcribe_words(audio, sample_rate, config)
    hyp = [w for w, _, _ in words]

    # Flatten the real lyrics, remembering which slide each word belongs to.
    real: list[str] = []
    owner: list[int] = []
    for idx, (text, _section) in enumerate(slides):
        for w in _norm_words(text):
            real.append(w)
            owner.append(idx)

    if not real or not hyp:
        logger.warning("nothing to align (empty lyrics or transcript)")
        return [
            SlideFingerprint(i, t, "", section=sec) for i, (t, sec) in enumerate(slides)
        ]

    mapping = _map_hyp_to_real(hyp, real)

    buckets: list[list[int]] = [[] for _ in slides]
    for h_i, r_i in enumerate(mapping):
        if r_i is not None and 0 <= r_i < len(owner):
            buckets[owner[r_i]].append(h_i)

    out: list[SlideFingerprint] = []
    for idx, (text, section) in enumerate(slides):
        hits = buckets[idx]
        if hits:
            lo, hi = min(hits), max(hits)
            fp = SlideFingerprint(
                index=idx,
                display_text=text,
                match_text=" ".join(hyp[lo:hi + 1]),
                start_s=words[lo][1],
                end_s=words[hi][2],
                section=section,
            )
        else:
            fp = SlideFingerprint(index=idx, display_text=text, match_text="", section=section)
        out.append(fp)

    unmatched = [f.index for f in out if not f.matched]
    if unmatched:
        logger.warning(
            f"{len(unmatched)}/{len(out)} slides got no transcript "
            f"(indices {unmatched[:8]}) — they will fall back to display text"
        )
    return out


def fingerprints_from_spans(
    audio: np.ndarray,
    sample_rate: int,
    spans: list[tuple[str, str, float, float]],
    config: WhisperConfig,
    offset_s: float = 0.0,
    pad_s: float = 1.0,
) -> list[SlideFingerprint]:
    """Fingerprint slides whose times are already known.

    `spans` is [(display_text, section, start_s, end_s), ...] — exactly what
    LRCLIB's synced lyrics give us. Knowing the boundaries beats aligning a
    whole-song transcript: each slide is transcribed from its own audio, so
    repeated choruses can't collapse onto one another, which is the failure
    mode that made whole-song alignment unusable here.

    `offset_s` shifts LRC time into recording time (a mic capture starts a
    beat after playback does). `pad_s` widens each window slightly, since sung
    phrases bleed past their printed line.
    """
    out: list[SlideFingerprint] = []
    for i, (text, section, start, end) in enumerate(spans):
        a = max(0.0, start + offset_s - pad_s)
        b = min(len(audio) / sample_rate, end + offset_s + pad_s)
        if b - a < 0.5:
            out.append(SlideFingerprint(i, text, "", start, end, section))
            continue
        seg = audio[int(a * sample_rate):int(b * sample_rate)]
        heard = _transcribe_segment(seg, config)
        out.append(SlideFingerprint(i, text, heard, start, end, section))
    empty = [f.index for f in out if not f.matched]
    if empty:
        logger.warning(f"{len(empty)}/{len(out)} spans transcribed to nothing: {empty[:8]}")
    return out


_SEGMENT_MODEL = None


def _transcribe_segment(seg: np.ndarray, config: WhisperConfig) -> str:
    """Transcribe one slide's audio with the LIVE model (cached across calls)."""
    global _SEGMENT_MODEL
    if _SEGMENT_MODEL is None:
        from faster_whisper import WhisperModel
        _SEGMENT_MODEL = WhisperModel(
            config.model_size, device="cpu", compute_type=config.compute_type,
            cpu_threads=4, num_workers=1,
        )
    peak = float(np.abs(seg).max())
    if peak > 1e-4:
        seg = seg * (0.9 / peak)
    segments, _ = _SEGMENT_MODEL.transcribe(
        seg, language=config.language, beam_size=config.beam_size,
        temperature=config.temperature, vad_filter=False,
        condition_on_previous_text=False,
        no_speech_threshold=None, log_prob_threshold=None,
    )
    return " ".join(" ".join(_norm_words(s.text)) for s in segments).strip()


def estimate_offset(
    audio: np.ndarray,
    sample_rate: int,
    spans: list[tuple[str, str, float, float]],
    config: WhisperConfig,
    candidates: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
) -> float:
    """Best LRC->recording time shift, judged by how well early slides match.

    A mic capture doesn't start exactly when playback does, and LRC timings can
    sit slightly ahead of or behind the vocal. Guessing zero smears every
    fingerprint, so measure it on a few slides instead.
    """
    probes = [s for s in spans[:8] if s[3] - s[2] >= 2.0][:4]
    if not probes:
        return 0.0
    best, best_score = 0.0, -1.0
    for off in candidates:
        score = 0.0
        for text, _sec, start, end in probes:
            a = max(0.0, start + off - 1.0)
            b = min(len(audio) / sample_rate, end + off + 1.0)
            if b - a < 0.5:
                continue
            heard = _transcribe_segment(audio[int(a * sample_rate):int(b * sample_rate)], config)
            score += SequenceMatcher(None, heard, " ".join(_norm_words(text))).ratio()
        if score > best_score:
            best, best_score = off, score
    logger.info(f"LRC->recording offset estimated at {best:+.1f}s (score {best_score:.2f})")
    return best


def fingerprints_to_lyrics(fps: list[SlideFingerprint]) -> str:
    """Deck text for LyricEngine.load_song — fingerprint where we have one."""
    return "\n\n".join((f.match_text or f.display_text) for f in fps)


def _main():
    import sys
    from pathlib import Path

    import soundfile as sf

    from .config import AppConfig
    from .propresenter_bridge import ProPresenterBridge
    from .pp_song_source import find_song, load_song

    if len(sys.argv) < 3:
        raise SystemExit('usage: python -m src.fingerprint "Song Name" <recording.wav>')
    name, wav = sys.argv[1], Path(sys.argv[2])

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    bridge.connect()
    uuid = find_song(bridge, name)
    if not uuid:
        raise SystemExit(f"no ProPresenter presentation matches '{name}'")
    song = load_song(bridge, uuid)
    if not song:
        raise SystemExit("could not read that presentation")

    audio, sr = sf.read(str(wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    fps = build_fingerprints(
        audio, sr, [(s.text, s.section) for s in song.slides], config.whisper
    )
    print(f"\n{song.name}  —  {len(fps)} slides\n")
    for f in fps:
        print(f"[{f.index:2}] {f.section:<12} {f.start_s:6.1f}-{f.end_s:6.1f}s")
        print(f"     shows: {f.display_text.replace(chr(10), ' / ')[:72]}")
        print(f"     hears: {f.match_text[:72] or '(nothing aligned)'}")


if __name__ == "__main__":
    _main()
