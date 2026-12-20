"""Where the speech model lives and how it gets there.

AutoLyrics listens with NVIDIA's Parakeet-TDT-CTC-110M (CC-BY-4.0), exported to
ONNX and quantised to 8 bit by the OpenVoiceOS project: 131 MB, runs on the CPU
at about 1/60 of real time. It is downloaded once, on first use, and checked
against a fixed checksum. Nothing else is ever downloaded and no audio or lyric
leaves the Mac.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable

import requests

REPO = "OpenVoiceOS-Model-Exports/nvidia-parakeet-tdt_ctc-110m-onnx"
REVISION = "40cd0e28e787fc8a2635abf5258e0f886b5304a9"
NAME = "parakeet110m"
FILES = {
    # file: (size in bytes, sha256 or None)
    "model.int8.onnx": (131651549, "e383a76f912fd687eeef4b7c2b4ffffe3f02dc4913d6bb8d5304e5d950806a84"),
    "vocab.txt": (9953, None),
    "config.json": (119, None),
}


def support_dir() -> Path:
    return Path(os.environ.get("AUTOLYRICS_HOME", Path.home() / "Library/Application Support/AutoLyrics"))


def model_dir() -> Path:
    return support_dir() / "models" / NAME


def present(folder: Path | None = None) -> bool:
    folder = folder or model_dir()
    return all((folder / f).exists() and (folder / f).stat().st_size == size
               for f, (size, _) in FILES.items())


def ensure(progress: Callable[[str, float], None] | None = None) -> Path:
    """Return the model folder, downloading it first if it is not there."""
    folder = model_dir()
    if present(folder):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        target = folder / name
        if target.exists() and target.stat().st_size == size:
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        part = target.with_suffix(target.suffix + ".part")
        h = hashlib.sha256()
        got = 0
        with requests.get(url, stream=True, timeout=30) as r:
            r.raise_for_status()
            with open(part, "wb") as out:
                for chunk in r.iter_content(1 << 20):
                    out.write(chunk)
                    h.update(chunk)
                    got += len(chunk)
                    if progress:
                        progress(name, got / size)
        if got != size or (digest and h.hexdigest() != digest):
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{name} did not download correctly ({got} of {size} bytes)")
        part.rename(target)
    return folder
