"""Write lyric decks ProPresenter can open: sections and arrangements included.

Used for tests and for "make me a deck from this lyric sheet". The cue and
header bytes below were authored by ProPresenter itself and verified to
round-trip: hand-built cues parse to zero slides, so every slide is a clone of
the template with fresh UUIDs and text.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import base64
import hashlib
import re
import uuid as uuidlib
from pathlib import Path

from . import pp_proto  # noqa: F401  (puts the generated modules on the path)
from .pp_proto import cue_pb2, presentation_pb2
from .song import Song

RTF_TEMPLATE = (
    "{\\rtf1\\ansi\\ansicpg1252\\cocoartf2870\n"
    "\\cocoatextscaling0\\cocoaplatform0"
    "{\\fonttbl\\f0\\fswiss\\fcharset0 HelveticaNeue-Bold;}\n"
    "{\\colortbl;\\red255\\green255\\blue255;}\n"
    "{\\*\\expandedcolortbl;;}\n"
    "\\pard\\qc\\partightenfactor0\n\n"
    "\\f0\\b\\fs120 \\cf1 %s}"
)


# A cue serialized from a deck ProPresenter itself authored, then verified to
# round-trip: PP parses it into a real slide and triggers it over the API.
# Hand-built cues that *look* structurally identical parse to zero slides —
# PP is picky in ways the schema doesn't express — so we clone this template
# and swap uuids + rtf_data instead of constructing cues field by field.
TEMPLATE_CUE_B64 = (
    "CiYKJDI3NEJFMjMxLTQ4QzUtNDFEMy04MjVELTE5Q0UyRUY2RjNBRigBQgBSyAYKJgokODI5Q0JGM0UtRUMzRC00RkMwLUE3"
    "MEYtRjAwRTg2OTEzMkJDMAFIC7oBmAYSlQYKjgYKzwUKtAUKJgokMjU1MkE2MkYtQjM4Qy00MEY3LTgwRDQtODk0QjU3M0Mw"
    "NkZCGigKEgkAAAAAAABOQBEAAAAAAABOQBISCQAAAAAAIJxAEQAAAAAAAI5AKQAAAAAAAPA/QpIBCAESBgoAEgAaABIhCgkJ"
    "AAAAAAAA8D8SCQkAAAAAAADwPxoJCQAAAAAAAPA/EjwKEgkAAAAAAADwPxEAAAAAAADwPxISCQAAAAAAAPA/EQAAAAAAAPA/"
    "GhIJAAAAAAAA8D8RAAAAAAAA8D8SIQoJEQAAAAAAAPA/EgkRAAAAAAAA8D8aCREAAAAAAADwPxoCCAFKAFIAWgBiAGq3Axpm"
    "Ci8KEkhlbHZldGljYU5ldWUtQm9sZBEAAAAAAABOQEABSg5IZWx2ZXRpY2EgTmV1ZRoUDQAAgD8VAACAPx0AAIA/JQAAgD8i"
    "ADIWCAIpAAAAAAAA8D9hAAAAAAAAVUBqAEoAmAEBIgAqowJ7XHJ0ZjFcYW5zaVxhbnNpY3BnMTI1Mlxjb2NvYXJ0ZjI4NzAK"
    "XGNvY29hdGV4dHNjYWxpbmcwXGNvY29hcGxhdGZvcm0we1xmb250dGJsXGYwXGZzd2lzc1xmY2hhcnNldDAgSGVsdmV0aWNh"
    "TmV1ZS1Cb2xkO30Ke1xjb2xvcnRibDtccmVkMjU1XGdyZWVuMjU1XGJsdWUyNTU7fQp7XCpcZXhwYW5kZWRjb2xvcnRibDs7"
    "fQpccGFyZFxxY1xwYXJ0aWdodGVuZmFjdG9yMAoKXGYwXGJcZnMxMjAgXGNmMSBNeSBsaWZlIGlzIGEgc3RvcnkgYWJvdXQg"
    "aG93IEkgd2FzIHRoaW5raW5nIHdoZW4gSSBkaWQgaXQgZG9uZX0wAUIASAFaByAg4oCiICBiFhoUDT81fj8VXI9CPx1vEgM9"
    "JQAAgD9yACADShQRAAAAAAAA4D8YASFYpAw83ZqvPzISCQAAAAAAAJ5AEQAAAAAA4JBAOiYKJDBGNUNFRjU0LTJCREItNDYx"
    "MC04MEEzLUYwNkE2NEUyRkREQyICGAFgAQ=="
)


def _template_cue():
    from .pp_proto import cue_pb2
    cue = cue_pb2.Cue()
    cue.ParseFromString(base64.b64decode(TEMPLATE_CUE_B64))
    return cue


# Presentation skeleton from the same PP-authored deck (cues stripped) — the
# header fields PP wrote, verified to parse. Hand-built headers yield decks
# whose cues PP silently drops.
TEMPLATE_PRES_B64 = "Ch0IARIGCBoQBRgBGAEiDwgVEAMiCTM1MjUxODE3OBIAQgBKAhgBcgCKAQA="




def _uuid() -> str:
    return str(uuidlib.uuid4()).upper()


def _rtf_escape(text: str) -> str:
    out = []
    for ch in text:
        if ch in "\\{}":
            out.append("\\" + ch)
        elif ord(ch) > 127:
            out.append(f"\\u{ord(ch)}?")
        else:
            out.append(ch)
    return "".join(out)


def deck_name(title: str, sections: list[tuple[str, list[str]]],
              arrangement: list[str] | None = None) -> str:
    """Content-hashed: ProPresenter caches a deck's parse by name for a session."""
    h = hashlib.sha1(repr((title, sections, arrangement)).encode()).hexdigest()[:6]
    return f"{title} [{h}]"


def build(name: str, sections: list[tuple[str, list[str]]],
          arrangement: list[str] | None = None) -> "presentation_pb2.Presentation":
    """``sections`` is [(group name, [slide text, ...])]; ``arrangement`` is the
    order to perform them in, by group name (repeats allowed)."""
    p = presentation_pb2.Presentation()
    p.ParseFromString(base64.b64decode(TEMPLATE_PRES_B64))
    p.uuid.string = str(uuidlib.uuid5(uuidlib.NAMESPACE_URL, "autolyrics:" + name)).upper()
    p.name = name
    tpl = cue_pb2.Cue()
    tpl.ParseFromString(base64.b64decode(TEMPLATE_CUE_B64))
    group_ids: dict[str, str] = {}
    for gname, slides in sections:
        cg = p.cue_groups.add()
        gid = _uuid()
        group_ids[gname] = gid
        cg.group.uuid.string = gid
        cg.group.name = gname
        cg.group.hotKey.SetInParent()
        for text in slides:
            cue = p.cues.add()
            cue.CopyFrom(tpl)
            cue.uuid.string = _uuid()
            cue.actions[0].uuid.string = _uuid()
            sl = cue.actions[0].slide.presentation.base_slide
            sl.uuid.string = _uuid()
            sl.elements[0].element.uuid.string = _uuid()
            body = "\\\n".join(_rtf_escape(l) for l in text.split("\n"))
            sl.elements[0].element.text.rtf_data = (RTF_TEMPLATE % body).encode()
            cg.cue_identifiers.add().string = cue.uuid.string
    if arrangement:
        arr = p.arrangements.add()
        arr.uuid.string = _uuid()
        arr.name = "AutoLyrics"
        for g in arrangement:
            arr.group_identifiers.add().string = group_ids[g]
        p.selected_arrangement.string = arr.uuid.string
    return p


def write(name: str, sections, arrangement=None, folder: Path | str = ".") -> Path:
    """Write ``name.pro`` into ``folder``; import it with :func:`import_into_propresenter`."""
    pres = build(name, sections, arrangement)
    out = Path(folder) / (re.sub(r"[/:]", "-", name) + ".pro")
    out.write_bytes(pres.SerializeToString())
    return out


def import_into_propresenter(path: Path | str) -> None:
    """Hand a .pro file to ProPresenter. Does not bring it to the front."""
    import subprocess
    subprocess.run(["open", "-g", "-a", "ProPresenter", str(path)], check=True)


def sections_of(song: Song) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """Group a performance-ordered song back into sections plus an arrangement.

    A section met again later (a repeated chorus, even twice in a row) keeps its
    first definition and is only added to the arrangement.
    """
    slides = song.slides
    sections: dict[str, list[str]] = {}
    arrangement: list[str] = []
    i = 0
    while i < len(slides):
        name = slides[i].section or "Lyrics"
        known = sections.get(name)
        if known and [x.text for x in slides[i:i + len(known)]] == known:
            arrangement.append(name)
            i += len(known)
            continue
        j = i
        while j < len(slides) and (slides[j].section or "Lyrics") == name:
            j += 1
        if name in sections:                # same name, different words
            name = f"{name} ({len(sections) + 1})"
        sections[name] = [x.text for x in slides[i:j]]
        arrangement.append(name)
        i = j
    return list(sections.items()), arrangement


def build_from_sheet(title: str, text: str):
    """A plain lyric sheet -> (deck name, sections, arrangement).

    ``[Verse 1]`` style lines start a section; a blank line starts a new slide
    inside it. A section name seen again (``[Chorus]`` with no words under it)
    repeats the first definition in the arrangement.
    """
    sections: dict[str, list[str]] = {}
    arrangement: list[str] = []
    cur, slide, ignore = None, [], False

    def close():
        nonlocal slide
        if cur is not None and slide and not ignore:
            sections[cur].append("\n".join(slide))
        slide = []

    for raw in text.splitlines():
        line = raw.strip()
        m = re.fullmatch(r"\[(.+)\]", line)
        if m:
            close()
            cur = m.group(1).strip()
            arrangement.append(cur)
            ignore = bool(sections.get(cur))        # a repeat: the first definition stands
            sections.setdefault(cur, [])
        elif not line:
            close()
        elif cur is not None:
            slide.append(line)
    close()
    sections = {k: v for k, v in sections.items() if v}
    arrangement = [a for a in arrangement if a in sections]
    ordered = list(sections.items())
    return deck_name(title, ordered, arrangement), ordered, arrangement
