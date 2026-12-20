"""Lyric text -> the words and model tokens the aligner walks through.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import re
import unicodedata

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _number(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if not rest else " " + _number(rest))
    if n < 10000:
        if 1100 <= n <= 2099 and n % 100:              # a year: "nineteen ninety nine"
            tail = n % 100
            return _number(n // 100) + " " + (("oh " + _ONES[tail]) if tail < 10 else _number(tail))
        rest = n % 1000
        return _number(n // 1000) + " thousand" + ("" if not rest else " " + _number(rest))
    if n < 1_000_000:
        rest = n % 1000
        return _number(n // 1000) + " thousand" + ("" if not rest else " " + _number(rest))
    return " ".join(_ONES[int(d)] for d in str(n))


def words(line: str) -> list[str]:
    """Sung words of a lyric line, lower-case, apostrophes kept.

    Stage directions such as ``(x2)`` or ``[Chorus]`` are not sung.
    """
    line = re.sub(r"\[[^\]]*\]|\(\s*x\s*\d+\s*\)|\bx\d+\b", " ", line, flags=re.I)
    line = line.replace("’", "'").replace("‘", "'").replace("&", " and ")
    line = unicodedata.normalize("NFKD", line)
    line = "".join(c for c in line if not unicodedata.combining(c)).lower()
    line = re.sub(r"(?<=\d),(?=\d{3}\b)", "", line)       # 10,000 is one number
    line = re.sub(r"\d+", lambda m: f" {_number(int(m.group()))} ", line)
    out = []
    for w in re.findall(r"[a-z']+", line):
        w = w.strip("'")
        if w:
            out.append(w)
    return out


def tokenize(word: str, index: dict[str, int]) -> list[int]:
    """Fewest-pieces segmentation of one word into the model's sub-word tokens."""
    target = "▁" + word
    n = len(target)
    best: list[tuple[float, list[int]] | None] = [None] * (n + 1)
    best[0] = (0.0, [])
    for i in range(n):
        if best[i] is None:
            continue
        cost, path = best[i]
        for j in range(i + 1, n + 1):
            piece = target[i:j]
            tid = index.get(piece)
            if tid is None:
                # the bare word-boundary marker is folded into blank, so it is free
                if piece == "▁":
                    if best[j] is None or cost < best[j][0]:
                        best[j] = (cost, list(path))
                continue
            c = cost + 1.0 + (0.001 if len(piece) == 1 else 0.0)
            if best[j] is None or c < best[j][0]:
                best[j] = (c, path + [tid])
    if best[n] is None:
        return [index[ch] for ch in word if ch in index]
    return best[n][1]
