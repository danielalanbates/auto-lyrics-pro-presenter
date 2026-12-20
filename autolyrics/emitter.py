"""Turn a live audio stream into acoustic frames with low delay.

For a whole-window model the newest window is re-run every ``hop``. Frames old
enough to have seen some audio after them are *final* and are handed out once;
the newest ones are *provisional* and are recomputed on the next hop. The
tracker commits the former and only peeks at the latter.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import numpy as np

from .features import SR
from .model import FRAME_S

FRAME = int(round(FRAME_S * SR))        # samples per acoustic frame


class Emitter:
    def __init__(self, model, window_s: float = 6.0, margin_s: float = 0.4,
                 hop_s: float = 0.32):
        self.model = model
        self.window = int(round(window_s / FRAME_S)) * FRAME
        self.margin = int(round(margin_s / FRAME_S))
        self.hop = max(1, int(round(hop_s / FRAME_S))) * FRAME
        self.reset()

    def reset(self) -> None:
        self.buffer = np.zeros(0, dtype=np.float32)
        self.offset = 0             # sample number of buffer[0]
        self.seen = 0               # samples received
        self.next_run = self.hop
        self.committed = 0          # frames handed out as final
        if self.model.streaming:
            self.model.reset()

    def push(self, audio: np.ndarray):
        """Yield ``(time_s, final_frames, provisional_frames)`` for each hop due."""
        audio = np.asarray(audio, dtype=np.float32)
        while audio.size:
            take = min(audio.size, self.next_run - self.seen)
            chunk, audio = audio[:take], audio[take:]
            self.seen += take
            if self.model.streaming:
                self._pending = np.concatenate([getattr(self, "_pending", chunk[:0]), chunk])
            else:
                self.buffer = np.concatenate([self.buffer, chunk])
            if self.seen >= self.next_run:
                self.next_run += self.hop
                yield self._run()

    def _run(self):
        now = self.seen / SR
        empty = np.zeros((0, self.model.vocab.size), dtype=np.float32)
        if self.model.streaming:
            out = self.model.push(self._pending)
            self._pending = self._pending[:0]
            self.committed += len(out)
            return now, out, empty
        # keep the window start on the frame grid so frame numbers stay stable
        excess = len(self.buffer) - self.window
        if excess > 0:
            drop = (excess // FRAME) * FRAME
            self.buffer = self.buffer[drop:]
            self.offset += drop
        lp = self.model.logprobs(self.buffer)
        first = self.offset // FRAME
        whole = self.seen // FRAME          # frames with all their audio
        lp = lp[: max(0, whole - first)]
        final_end = max(self.committed, whole - self.margin)
        a = max(0, self.committed - first)
        b = max(a, min(len(lp), final_end - first))
        final = lp[a:b]
        self.committed = first + b
        return now, final, lp[b:]
