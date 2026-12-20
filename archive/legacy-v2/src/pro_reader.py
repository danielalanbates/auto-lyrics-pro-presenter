"""Read a ProPresenter `.pro` document straight off disk.

`pp_song_source` reads a song *through* ProPresenter's API, which needs
ProPresenter running with the song in its library. A church's library is a
folder of `.pro` files, and everything the follower needs from one — the slide
texts, the group each slide belongs to, the arrangements — is in the protobuf.
Reading it directly means a deck can be inspected, tested against a recording
and timed without ProPresenter in the loop at all.

    python -m src.pro_reader "path/to/GREAT THINGS.pro"

Slides carry their text as RTF. The reader strips the RTF down to plain lines;
it is deliberately simple (control words, groups, hex escapes, `\\par` and
`\\line`) because ProPresenter's RTF is machine-written and regular.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import pp_proto  # noqa: F401  (sets up the generated modules' import path)
from .pp_proto import presentation_pb2


@dataclass
class ProSlide:
    index: int          # position in document order
    text: str           # plain lyric text, lines joined by "\n"
    group: str          # group (section) name this slide sits in, "" if none
    cue_uuid: str
    label: str = ""


@dataclass
class ProDoc:
    path: Path
    name: str
    uuid: str
    slides: list[ProSlide] = field(default_factory=list)
    groups: list[tuple[str, list[int]]] = field(default_factory=list)   # (name, slide indices)
    arrangements: dict[str, list[str]] = field(default_factory=dict)    # name -> group names
    timeline_cues: int = 0

    def sections(self) -> list[str]:
        out: list[str] = []
        for s in self.slides:
            if not out or out[-1] != s.group:
                out.append(s.group)
        return out

    def lyrics_text(self) -> str:
        return "\n\n".join(s.text for s in self.slides if s.text.strip())


# --------------------------------------------------------------------------- #
# RTF -> text
# --------------------------------------------------------------------------- #

_RTF_CTRL = re.compile(r"\\([a-zA-Z]+)(-?\d+)? ?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])")


def rtf_to_text(rtf: str) -> str:
    """The visible text of a simple RTF body."""
    out: list[str] = []
    depth = 0
    skip_depth: Optional[int] = None    # inside a destination group we ignore
    i = 0
    n = len(rtf)
    uc_skip = 0
    while i < n:
        c = rtf[i]
        if c == "{":
            depth += 1
            # Ignored destinations: fonttbl, colortbl, stylesheet, info, *
            m = re.match(r"\{\\\*?\\?(fonttbl|colortbl|stylesheet|info|expandedcolortbl|listtable|pntext|\*)", rtf[i:i + 24])
            if m and skip_depth is None:
                skip_depth = depth
            i += 1
            continue
        if c == "}":
            if skip_depth is not None and depth == skip_depth:
                skip_depth = None
            depth -= 1
            i += 1
            continue
        if c == "\\":
            m = _RTF_CTRL.match(rtf, i)
            if not m:
                i += 1
                continue
            word, arg, hexv, sym = m.group(1), m.group(2), m.group(3), m.group(4)
            i = m.end()
            if skip_depth is not None:
                continue
            if hexv is not None:
                try:
                    out.append(bytes([int(hexv, 16)]).decode("mac_roman"))
                except Exception:  # noqa: BLE001
                    pass
            elif sym is not None:
                if sym == "\n" or sym == "\r":
                    out.append("\n")
                elif sym in "{}\\":
                    out.append(sym)
                elif sym == "~":
                    out.append(" ")
            elif word in ("par", "line"):
                out.append("\n")
            elif word == "tab":
                out.append("\t")
            elif word == "u" and arg is not None:
                try:
                    out.append(chr(int(arg) % 0x10000))
                except ValueError:
                    pass
                uc_skip = 1
            elif word == "uc" and arg is not None:
                pass
            continue
        if skip_depth is None:
            if uc_skip and c not in "\\{}":
                uc_skip -= 1
            elif c not in "\r\n":
                out.append(c)
        i += 1
    text = "".join(out)
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in text.split("\n")]
    return "\n".join(l for l in lines if l)


# --------------------------------------------------------------------------- #
# the document
# --------------------------------------------------------------------------- #

def _slide_text(cue) -> str:
    parts: list[str] = []
    for action in cue.actions:
        if not action.HasField("slide"):
            continue
        slide = action.slide.presentation.base_slide
        for el in slide.elements:
            rtf = el.element.text.rtf_data
            if rtf:
                try:
                    parts.append(rtf_to_text(rtf.decode("utf-8", errors="replace")))
                except Exception:  # noqa: BLE001
                    continue
    return "\n".join(p for p in parts if p)


def read_pro(path: str | Path) -> ProDoc:
    path = Path(path)
    p = presentation_pb2.Presentation()
    p.ParseFromString(path.read_bytes())
    doc = ProDoc(path=path, name=p.name or path.stem, uuid=p.uuid.string)

    # ProPresenter shows a deck in GROUP order — the cue_groups sequence, each
    # group's cues in its cue_identifiers order — and stores `cues` in whatever
    # order they were authored. A church deck edited over years has its verses
    # and choruses interleaved on disk; the order on the screen is the groups'.
    by_uuid = {cue.uuid.string: cue for cue in p.cues}
    placed: set[str] = set()
    for cg in p.cue_groups:
        members: list[int] = []
        for ident in cg.cue_identifiers:
            cue = by_uuid.get(ident.string)
            if cue is None or ident.string in placed:
                continue
            placed.add(ident.string)
            doc.slides.append(ProSlide(
                index=len(doc.slides), text=_slide_text(cue), group=cg.group.name,
                cue_uuid=cue.uuid.string, label=cue.name or "",
            ))
            members.append(doc.slides[-1].index)
        doc.groups.append((cg.group.name, members))
    # Cues in no group at all come last, in document order.
    for cue in p.cues:
        if cue.uuid.string not in placed:
            placed.add(cue.uuid.string)
            doc.slides.append(ProSlide(
                index=len(doc.slides), text=_slide_text(cue), group="",
                cue_uuid=cue.uuid.string, label=cue.name or "",
            ))

    by_uuid = {cg.group.uuid.string: cg.group.name for cg in p.cue_groups}
    for arr in p.arrangements:
        doc.arrangements[arr.name] = [by_uuid.get(g.string, "?") for g in arr.group_identifiers]
    doc.timeline_cues = len(p.timeline.cues) + len(p.timeline.cues_v2)
    return doc


def main(argv: Optional[list[str]] = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    for a in args:
        doc = read_pro(a)
        print(f"\n{doc.name}   ({len(doc.slides)} slides, {len(doc.groups)} groups, "
              f"{len(doc.arrangements)} arrangements, {doc.timeline_cues} timeline cues)")
        for name, idx in doc.groups:
            print(f"  group {name!r}: slides {idx}")
        for name, seq in doc.arrangements.items():
            print(f"  arrangement {name!r}: {' > '.join(seq)}")
        for s in doc.slides:
            head = s.text.replace("\n", " / ")[:70]
            print(f"  [{s.index:2}] {s.group[:14]:<14} {head}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
