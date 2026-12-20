"""How long after one section ends the next one is actually needed.

Some hand-offs are immediate (verse into chorus) and some leave a gap (a chorus
that ends, a breath, then bridge 2 two seconds later). That gap belongs to the
*section hand-off* in *that song*, never to a slide number: re-order the
arrangement next week and "chorus -> bridge" still means the same thing.

The model learns the gap from what it hears, remembers it between services and
can also be told it (``set``), which counts as ground truth.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import json
import os
import statistics
import threading
from pathlib import Path

DEFAULT_PATH = Path.home() / "Library/Application Support/AutoLyrics/gaps.json"
KEEP = 8                    # observations remembered per hand-off


class GapModel:
    def __init__(self, path: Path | str | None = DEFAULT_PATH):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        if self.path and self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except (OSError, ValueError):
                self._data = {}

    @staticmethod
    def _key(song: str, a: str, b: str) -> str:
        return f"{song}\x1f{a}\x1f{b}"

    def observe(self, song: str, a: str, b: str, gap_s: float) -> None:
        """Record what this hand-off just measured."""
        if not (-1.0 <= gap_s <= 60.0):
            return
        gap_s = max(0.0, gap_s)
        with self._lock:
            for key in (self._key(song, a, b), self._key("*", a, b)):
                row = self._data.setdefault(key, {"seen": [], "told": None})
                row["seen"] = (row["seen"] + [round(gap_s, 2)])[-KEEP:]
            self._save()

    def set(self, song: str, a: str, b: str, gap_s: float | None) -> None:
        """An operator's correction. ``None`` forgets it."""
        with self._lock:
            row = self._data.setdefault(self._key(song, a, b), {"seen": [], "told": None})
            row["told"] = gap_s
            self._save()

    def expected(self, song: str, a: str, b: str) -> float | None:
        """Seconds between the last word of ``a`` and the first of ``b``, if known."""
        with self._lock:
            row = self._data.get(self._key(song, a, b))
            if row:
                if row.get("told") is not None:
                    return float(row["told"])
                if row["seen"]:
                    return float(statistics.median(row["seen"]))
            # nothing for this song: only trust other songs' hand-offs that agree
            row = self._data.get(self._key("*", a, b))
            if row and len(row["seen"]) >= 4:
                seen = row["seen"]
                if max(seen) - min(seen) <= 1.5:
                    return float(statistics.median(seen))
        return None

    def rows(self) -> list[tuple[str, str, str, float | None, float | None, int]]:
        """(song, from section, to section, told, learned, observations) for every hand-off
        specific to a song, for display."""
        out = []
        with self._lock:
            for key, row in sorted(self._data.items()):
                song, a, b = key.split("\x1f")
                if song == "*":
                    continue
                seen = row.get("seen") or []
                out.append((song, a, b, row.get("told"),
                            float(statistics.median(seen)) if seen else None, len(seen)))
        return out

    def _save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=1, sort_keys=True))
            os.replace(tmp, self.path)
        except OSError:
            pass            # learning is a bonus; never break a service over it
