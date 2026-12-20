"""NeMo-compatible log-mel features in plain numpy.

The CTC models we run were trained on NeMo's ``AudioToMelSpectrogramPreprocessor``
(16 kHz, 25 ms window, 10 ms hop, 512-point FFT, 80 Slaney mel bands, 0.97
pre-emphasis). Re-implementing it keeps torch out of the shipped application.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import numpy as np

SR = 16000
HOP = 160
WIN = 400
NFFT = 512
NMELS = 80
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24


def _hz_to_mel(hz):
    hz = np.asarray(hz, dtype=np.float64)
    f_sp = 200.0 / 3
    mel = hz / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(hz >= min_log_hz,
                    min_log_mel + np.log(np.maximum(hz, 1e-9) / min_log_hz) / logstep,
                    mel)


def _mel_to_hz(mel):
    mel = np.asarray(mel, dtype=np.float64)
    f_sp = 200.0 / 3
    hz = f_sp * mel
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(mel >= min_log_mel,
                    min_log_hz * np.exp(logstep * (mel - min_log_mel)),
                    hz)


def _mel_filterbank() -> np.ndarray:
    freqs = np.linspace(0, SR / 2, NFFT // 2 + 1)
    pts = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(SR / 2), NMELS + 2))
    fb = np.zeros((NMELS, len(freqs)), dtype=np.float32)
    for i in range(NMELS):
        lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        fb[i] = np.maximum(0, np.minimum(up, down)) * (2.0 / (hi - lo))
    return fb


_FB = _mel_filterbank()
# NeMo uses a symmetric Hann window, centred inside the FFT frame.
_WINDOW = np.zeros(NFFT, dtype=np.float32)
_WINDOW[(NFFT - WIN) // 2:(NFFT - WIN) // 2 + WIN] = np.hanning(WIN).astype(np.float32)


def _frames_to_logmel(frames: np.ndarray) -> np.ndarray:
    spec = np.fft.rfft(frames * _WINDOW, n=NFFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    return np.log(power @ _FB.T + LOG_GUARD).astype(np.float32)


def logmel(audio: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Whole-buffer features, shape (80, frames)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return np.zeros((NMELS, 0), dtype=np.float32)
    emph = np.concatenate([audio[:1], audio[1:] - PREEMPH * audio[:-1]])
    padded = np.pad(emph, NFFT // 2)
    n = 1 + (len(padded) - NFFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(padded, NFFT)[::HOP][:n]
    feats = _frames_to_logmel(frames).T
    if normalize and feats.shape[1] > 1:
        mean = feats.mean(axis=1, keepdims=True)
        std = feats.std(axis=1, ddof=1, keepdims=True)
        feats = (feats - mean) / (std + 1e-5)
    return feats


class StreamingLogMel:
    """Incremental, un-normalised features for cache-aware streaming models."""

    def __init__(self):
        self._tail = np.zeros(NFFT // 2, dtype=np.float32)
        self._last = 0.0

    def push(self, audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.size == 0:
            return np.zeros((NMELS, 0), dtype=np.float32)
        prev = np.concatenate([[self._last], audio[:-1]])
        emph = audio - PREEMPH * prev
        self._last = float(audio[-1])
        buf = np.concatenate([self._tail, emph.astype(np.float32)])
        if len(buf) < NFFT:
            self._tail = buf
            return np.zeros((NMELS, 0), dtype=np.float32)
        n = 1 + (len(buf) - NFFT) // HOP
        frames = np.lib.stride_tricks.sliding_window_view(buf, NFFT)[::HOP][:n]
        self._tail = buf[n * HOP:]
        return _frames_to_logmel(frames).T
