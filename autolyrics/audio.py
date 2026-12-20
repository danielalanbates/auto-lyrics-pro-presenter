"""Where the sound comes from.

``FileSource`` feeds a decoded recording as if it were a live input, on the
recording's own clock. It exists so every test runs without a single sound
leaving the computer. ``MicSource`` reads an input device and never opens an
output stream, so AutoLyrics cannot play anything.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from math import gcd
from pathlib import Path
from typing import Iterator

import numpy as np

from .features import SR


def decode_file(path: str | Path) -> np.ndarray:
    """Any audio file -> 16 kHz mono float32.

    Uses ffmpeg when it is installed, otherwise macOS's own afconvert.
    """
    import shutil

    if shutil.which("ffmpeg"):
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
            check=True, capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()
    import tempfile
    import wave

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "in.wav"
        subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(path), str(wav)],
                       check=True, capture_output=True)
        with wave.open(str(wav)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return (pcm.astype(np.float32) / 32768.0)


class StreamResampler:
    """Block-wise resampling to 16 kHz without seams (overlap-save).

    Output lags the input by ``CONTEXT`` seconds: each block is resampled with
    real neighbours on both sides so the filter has no edges to ring on.
    """

    CONTEXT = 0.02

    def __init__(self, rate: int):
        from scipy.signal import resample_poly

        self._rp = resample_poly
        self.rate = rate
        g = gcd(rate, SR)
        self.up, self.down = SR // g, rate // g
        ctx = int(self.CONTEXT * rate)
        self.ctx = -(-ctx // self.down) * self.down      # a whole number of output steps
        self.buf = np.zeros(0, dtype=np.float32)
        self.base = 0           # absolute input index of buf[0]
        self.done = 0           # input index up to which output was produced

    def push(self, block: np.ndarray) -> np.ndarray:
        if self.rate == SR:
            return block.astype(np.float32, copy=False)
        self.buf = np.concatenate([self.buf, block.astype(np.float32, copy=False)])
        avail = self.base + len(self.buf) - self.ctx
        end = self.done + ((avail - self.done) // self.down) * self.down
        if end <= self.done:
            return np.zeros(0, dtype=np.float32)
        start = max(self.base, self.done - self.ctx)
        x = self.buf[start - self.base: end + self.ctx - self.base]
        y = self._rp(x, self.up, self.down).astype(np.float32)
        lo = (self.done - start) * self.up // self.down
        hi = (end - start) * self.up // self.down
        keep_from = max(self.base, end - self.ctx)
        self.buf = self.buf[keep_from - self.base:]
        self.base = keep_from
        self.done = end
        return y[lo:hi]


class FileSource:
    """A recording played into the pipeline on its own clock (no sound)."""

    def __init__(self, samples: np.ndarray, realtime: bool = False, block_s: float = 0.1,
                 lead_in_s: float = 0.0, tail_s: float = 2.0):
        pad_in = np.zeros(int(lead_in_s * SR), dtype=np.float32)
        pad_out = np.zeros(int(tail_s * SR), dtype=np.float32)
        self.samples = np.concatenate([pad_in, samples, pad_out])
        self.realtime = realtime
        self.block = int(block_s * SR)

    def blocks(self) -> Iterator[tuple[float, np.ndarray]]:
        t0 = time.monotonic()
        for i in range(0, len(self.samples), self.block):
            if self.realtime:
                wait = t0 + (i + self.block) / SR - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            yield i / SR, self.samples[i:i + self.block]


class MicSource:
    """An input device (microphone, interface, loopback) read as 16 kHz mono."""

    def __init__(self, device: int | str | None = None, block_s: float = 0.1):
        import sounddevice as sd

        self.sd = sd
        info = sd.query_devices(device if device is not None else sd.default.device[0], "input")
        self.rate = int(info["default_samplerate"])
        self.name = info["name"]
        self.device = device
        self.block = int(block_s * self.rate)
        self.resampler = StreamResampler(self.rate)
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self.level = 0.0

    @staticmethod
    def inputs() -> list[tuple[int, str]]:
        import sounddevice as sd

        return [(i, d["name"]) for i, d in enumerate(sd.query_devices())
                if d["max_input_channels"] > 0]

    def stop(self) -> None:
        self._stop.set()

    def blocks(self) -> Iterator[tuple[float, np.ndarray]]:
        def cb(indata, frames, time_info, status):  # audio thread: no work, just hand over
            try:
                self._q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

        t = 0.0
        with self.sd.InputStream(device=self.device, channels=1, samplerate=self.rate,
                                 dtype="float32", blocksize=self.block, callback=cb):
            while not self._stop.is_set():
                try:
                    raw = self._q.get(timeout=0.5)
                except queue.Empty:
                    continue
                self.level = float(np.sqrt(np.mean(raw ** 2)))
                out = self.resampler.push(raw)
                if len(out):
                    yield t, out
                    t += len(out) / SR
