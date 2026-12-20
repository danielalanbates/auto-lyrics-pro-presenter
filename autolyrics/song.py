"""A song as the follower sees it: slides in performance order.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .text import tokenize, words


@dataclass
class Slide:
    text: str                   # as shown, lines separated by "\n"
    section: str = ""           # ProPresenter group: "Verse 1", "Chorus", "Bridge 2"
    pp_index: int = 0           # index ProPresenter is asked to trigger


@dataclass
class Song:
    name: str
    slides: list[Slide] = field(default_factory=list)
    uuid: str = ""              # ProPresenter presentation uuid


@dataclass
class TokenMap:
    """The song flattened into model tokens, with the bookkeeping to get back."""

    tokens: list[int]
    token_word: list[int]       # word number of each token
    word_slide: list[int]       # slide number of each word
    word_first: list[int]       # first token of each word
    word_last: list[int]        # last token of each word
    slide_words: list[tuple[int, int]]   # [first, end) word numbers per slide
    line_starts: list[int]      # first token of each lyric line
    words: list[str]

    @property
    def n(self) -> int:
        return len(self.tokens)


def build_token_map(song: Song, index: dict[str, int]) -> TokenMap:
    """Slides with nothing sung on them (title, blank) get an empty word range."""
    tokens: list[int] = []
    token_word: list[int] = []
    word_slide: list[int] = []
    word_first: list[int] = []
    word_last: list[int] = []
    slide_words: list[tuple[int, int]] = []
    line_starts: list[int] = []
    flat: list[str] = []
    for s, slide in enumerate(song.slides):
        first_word = len(flat)
        for line in slide.text.split("\n"):
            started = False
            for w in words(line):
                toks = tokenize(w, index)
                if not toks:
                    continue
                if not started:
                    line_starts.append(len(tokens))
                    started = True
                word_first.append(len(tokens))
                tokens.extend(toks)
                token_word.extend([len(flat)] * len(toks))
                word_last.append(len(tokens) - 1)
                word_slide.append(s)
                flat.append(w)
        slide_words.append((first_word, len(flat)))
    return TokenMap(tokens, token_word, word_slide, word_first, word_last,
                    slide_words, line_starts, flat)
