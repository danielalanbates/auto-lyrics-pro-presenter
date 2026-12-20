"""CTC acoustic models (NeMo exports) run with ONNX Runtime.

Two flavours share one interface, "give me per-frame token log-probabilities":

* ``OfflineCTC`` sees a whole window at once. More accurate, costs more.
* ``StreamingCTC`` is cache-aware and only processes new audio. Cheap and
  steady, at some cost in accuracy.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import features

FRAME_S = 0.08          # both model families subsample 10 ms frames by 8


def _session(path: Path, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    # Spinning worker threads burn a core while waiting for the next hop, which
    # starves the audio thread and everything else on a small Mac.
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _model_file(folder: Path) -> Path:
    for name in ("model.int8.onnx", "model.onnx"):
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"no ONNX model in {folder}")


def _read_vocab(folder: Path) -> list[str]:
    for name in ("tokens.txt", "vocab.txt"):
        f = folder / name
        if f.exists():
            out = []
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                piece, _, idx = line.rpartition(" ")
                out.append((int(idx), piece))
            out.sort()
            return [p for _, p in out]
    raise FileNotFoundError(f"no vocabulary in {folder}")


class Vocabulary:
    """The model's token set folded to what lyrics need.

    Upper- and lower-case pieces are merged and punctuation is merged into the
    CTC blank, so a punctuating model behaves like a plain lower-case one.
    """

    def __init__(self, pieces: list[str]):
        blank_like = {"<blk>", "<unk>", "<s>", "</s>", "▁"}
        keys: list[str] = []
        index: dict[str, int] = {}
        target = np.zeros(len(pieces) + 1, dtype=np.int64)
        for i, piece in enumerate(pieces):
            low = piece.lower()
            body = low.replace("▁", "")
            if low in blank_like or not body or not any(c.isalnum() or c == "'" for c in body):
                target[i] = -1
                continue
            if low not in index:
                index[low] = len(keys)
                keys.append(low)
            target[i] = index[low]
        self.pieces = keys
        self.index = index
        self.blank = len(keys)
        if len(pieces) and pieces[-1] == "<blk>":
            target = target[:-1]        # the blank is already listed
        else:
            target[len(pieces)] = -1    # implicit blank is the last output
        target[target == -1] = self.blank
        self._order = np.argsort(target, kind="stable")
        self._starts = np.searchsorted(target[self._order], np.arange(len(keys) + 1))
        self.size = len(keys) + 1

    def fold(self, logprobs: np.ndarray) -> np.ndarray:
        """(T, model_vocab) log-probabilities -> (T, self.size) log-probabilities."""
        probs = np.exp(logprobs[:, self._order])
        folded = np.add.reduceat(probs, self._starts, axis=1)
        return np.log(np.maximum(folded, 1e-10))


class OfflineCTC:
    streaming = False

    def __init__(self, folder: str | Path, threads: int = 4):
        folder = Path(folder)
        self.session = _session(_model_file(folder), threads)
        self.vocab = Vocabulary(_read_vocab(folder))
        self.name = folder.name

    def logprobs(self, audio: np.ndarray) -> np.ndarray:
        feats = features.logmel(audio, normalize=True)
        if feats.shape[1] < 16:
            return np.zeros((0, self.vocab.size), dtype=np.float32)
        out = self.session.run(
            ["logprobs"],
            {"audio_signal": feats[None], "length": np.array([feats.shape[1]], dtype=np.int64)},
        )[0][0]
        return self.vocab.fold(out)


class StreamingCTC:
    streaming = True

    def __init__(self, folder: str | Path, threads: int = 2):
        folder = Path(folder)
        self.session = _session(_model_file(folder), threads)
        self.vocab = Vocabulary(_read_vocab(folder))
        self.name = folder.name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.window = int(meta["window_size"])
        self.shift = int(meta["chunk_shift"])
        self._c1 = [int(meta[f"cache_last_channel_dim{i}"]) for i in (1, 2, 3)]
        self._c2 = [int(meta[f"cache_last_time_dim{i}"]) for i in (1, 2, 3)]
        self.reset()

    def reset(self) -> None:
        self._mel = features.StreamingLogMel()
        self._feats = np.zeros((features.NMELS, 0), dtype=np.float32)
        self._cache_channel = np.zeros([1, *self._c1], dtype=np.float32)
        self._cache_time = np.zeros([1, *self._c2], dtype=np.float32)
        self._cache_len = np.zeros([1], dtype=np.int64)

    def push(self, audio: np.ndarray) -> np.ndarray:
        """New audio in, log-probabilities for the newly decodable frames out."""
        self._feats = np.concatenate([self._feats, self._mel.push(audio)], axis=1)
        outputs = []
        while self._feats.shape[1] >= self.window:
            chunk = self._feats[:, : self.window]
            self._feats = self._feats[:, self.shift:]
            out, self._cache_channel, self._cache_time, self._cache_len = self.session.run(
                ["logprobs", "cache_last_channel_next", "cache_last_time_next",
                 "cache_last_channel_next_len"],
                {"audio_signal": chunk[None],
                 "length": np.array([self.window], dtype=np.int64),
                 "cache_last_channel": self._cache_channel,
                 "cache_last_time": self._cache_time,
                 "cache_last_channel_len": self._cache_len},
            )
            outputs.append(out[0])
        if not outputs:
            return np.zeros((0, self.vocab.size), dtype=np.float32)
        return self.vocab.fold(np.concatenate(outputs, axis=0))

    def logprobs(self, audio: np.ndarray) -> np.ndarray:
        self.reset()
        pad = np.zeros(features.SR, dtype=np.float32)
        out = self.push(np.concatenate([audio, pad]))
        return out[: int(round(len(audio) / features.SR / FRAME_S))]


def load(folder: str | Path, threads: int = 4):
    folder = Path(folder)
    cls = StreamingCTC if "streaming" in folder.name else OfflineCTC
    return cls(folder, threads=threads)
