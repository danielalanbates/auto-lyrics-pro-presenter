"""Read songs OUT of ProPresenter instead of exporting decks into it.

AutoLyrics originally authored its own `.pro` decks from whisper transcripts.
That works as a matching fingerprint but puts garbled text on the screen, and
it throws away everything ProPresenter already knows about the song. When the
operator imports a song properly — MultiTracks, CCLI SongSelect, or by hand —
ProPresenter holds the authoritative version:

  * real lyrics, laid out in the slides the congregation will actually see
  * **groups**: named sections ("Verse 1", "Chorus", "Bridge")
  * **arrangements**: the section order for this performance

The groups are what make section-aware timing possible without guessing:
a learned delay keys on the section NAME, so re-ordering the song (a different
arrangement) carries the timings with it, which keying on slide index cannot do.

This module is read-only. Triggering still goes through ProPresenterBridge.
"""

from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

from .propresenter_bridge import ProPresenterBridge


@dataclass
class PPSlide:
    """One slide as ProPresenter will display it."""
    index: int          # position in the resolved order — what go_to_slide takes
    text: str           # the real lyric text on the slide
    group: str          # section name, e.g. "Chorus 1" ("" when ungrouped)
    group_uuid: str = ""
    label: str = ""

    @property
    def section(self) -> str:
        """Stable section key for learned timings.

        The NAME, not the index: ProPresenter keeps group names across
        arrangement changes, so a delay learned for "Chorus -> Bridge" still
        applies after the order is rearranged.
        """
        return (self.group or "ungrouped").strip().lower()


@dataclass
class PPSong:
    uuid: str
    name: str
    slides: list[PPSlide] = field(default_factory=list)
    arrangement: str = ""

    @property
    def lyrics_text(self) -> str:
        """Blank-line-separated slide text, the format LyricEngine.load_song wants."""
        return "\n\n".join(s.text for s in self.slides)

    def sections(self) -> list[str]:
        out: list[str] = []
        for s in self.slides:
            if not out or out[-1] != s.section:
                out.append(s.section)
        return out


def find_song_exact(bridge: ProPresenterBridge, name: str) -> Optional[str]:
    """UUID of the presentation named exactly `name` (case-insensitive), or None."""
    want = name.strip().lower()
    for uuid, n in list_songs(bridge):
        if n.strip().lower() == want:
            return uuid
    return None


def ensure_presentation(bridge: ProPresenterBridge, pro_path, timeout: float = 30.0) -> Optional[str]:
    """UUID of ProPresenter's copy of a `.pro` on disk, importing it if needed.

    ProPresenter names a library item after its file, so the deck is looked up
    by the file's stem first. When the library does not have it the file is
    copied into the Default library folder and the index polled until it
    appears — the same wait `deck_loader` does for a deck it exported, and
    measured at 0.5 s for a 16-slide church deck on 21.3.

    One trap survives the copy: ProPresenter caches a deck's parse *by name*
    for its whole session, so a deck deleted and re-created under the same
    name reads back with zero slides until ProPresenter restarts. That case is
    reported rather than silently followed.
    """
    import shutil
    import time
    from pathlib import Path

    from .pro_export import DEFAULT_LIBRARY

    pro_path = Path(pro_path)
    uuid = find_song_exact(bridge, pro_path.stem)
    if uuid is None:
        dst = DEFAULT_LIBRARY / pro_path.name
        if not dst.exists():
            DEFAULT_LIBRARY.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pro_path, dst)
            logger.info(f"copied '{pro_path.name}' into ProPresenter's Default library")
        deadline = time.time() + timeout
        while time.time() < deadline:
            uuid = find_song_exact(bridge, pro_path.stem)
            if uuid:
                break
            time.sleep(0.5)
        if uuid is None:
            logger.error(f"ProPresenter never indexed '{pro_path.name}' ({timeout:.0f}s)")
            return None
    if bridge.slide_count(uuid) == 0:
        logger.error(
            f"ProPresenter reads '{pro_path.stem}' back with zero slides — a stale "
            f"parse of a deleted deck of the same name. Restart ProPresenter."
        )
        return None
    return uuid


def list_songs(bridge: ProPresenterBridge) -> list[tuple[str, str]]:
    """(uuid, name) for every presentation in every library."""
    songs: list[tuple[str, str]] = []
    libraries = bridge._get("/v1/libraries") or []
    for lib in libraries:
        items = bridge._get(f"/v1/library/{lib['uuid']}") or {}
        for item in items.get("items", []):
            songs.append((item["uuid"], item["name"]))
    return songs


def find_song(bridge: ProPresenterBridge, name: str) -> Optional[str]:
    """UUID of the first presentation whose name contains `name`, case-insensitive."""
    needle = name.strip().lower()
    matches = [(u, n) for u, n in list_songs(bridge) if needle in n.lower()]
    if not matches:
        return None
    if len(matches) > 1:
        logger.warning(f"{len(matches)} presentations match '{name}'; using '{matches[0][1]}'")
    return matches[0][0]


def load_song(bridge: ProPresenterBridge, uuid: str) -> Optional[PPSong]:
    """Read a presentation's slides, section names and arrangement."""
    data = bridge._get(f"/v1/presentation/{uuid}")
    if not data or "presentation" not in data:
        logger.error(f"could not read presentation {uuid}")
        return None
    pres = data["presentation"]
    groups = pres.get("groups") or []

    # Resolve slide ORDER. With an arrangement selected, the arrangement's
    # group sequence wins and may repeat a group (a chorus sung three times is
    # one group referenced three times); otherwise groups play in document
    # order. Either way the resulting position is the trigger index.
    by_uuid = {g.get("uuid"): g for g in groups if g.get("uuid")}
    sequence = list(groups)
    arrangement_name = ""
    current = pres.get("current_arrangement") or ""
    for arr in pres.get("arrangements") or []:
        arr_id = arr.get("id") or {}
        if current and current not in (arr_id.get("uuid"), arr_id.get("name")):
            continue
        ids = arr.get("group_identifiers") or arr.get("groups") or []
        resolved = []
        for gid in ids:
            key = gid.get("uuid") if isinstance(gid, dict) else gid
            if key in by_uuid:
                resolved.append(by_uuid[key])
        if resolved:
            sequence, arrangement_name = resolved, arr_id.get("name", "")
        break

    slides: list[PPSlide] = []
    for group in sequence:
        for s in group.get("slides") or []:
            slides.append(PPSlide(
                index=len(slides),
                text=(s.get("text") or "").strip(),
                group=group.get("name") or "",
                group_uuid=group.get("uuid") or "",
                label=s.get("label") or "",
            ))

    song = PPSong(uuid=uuid, name=pres.get("id", {}).get("name", ""),
                  slides=slides, arrangement=arrangement_name)
    logger.info(
        f"Read '{song.name}' from ProPresenter: {len(slides)} slides, "
        f"sections {song.sections()}"
        + (f", arrangement '{arrangement_name}'" if arrangement_name else "")
    )
    return song


def _main():
    import sys
    from .config import AppConfig

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    if not bridge.connect():
        raise SystemExit("ProPresenter unreachable — Settings → Network → Enable Network")

    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        songs = list_songs(bridge)
        if not songs:
            print("ProPresenter's library is empty — import a song first.")
        for uuid, name in songs:
            print(f"{uuid}  {name}")
    elif cmd == "show":
        if len(sys.argv) < 3:
            raise SystemExit('usage: python -m src.pp_song_source show "Song Name"')
        uuid = find_song(bridge, " ".join(sys.argv[2:]))
        if not uuid:
            raise SystemExit("no presentation matched that name")
        song = load_song(bridge, uuid)
        if not song:
            raise SystemExit("could not read that presentation")
        print(f"\n{song.name}   ({len(song.slides)} slides)")
        if song.arrangement:
            print(f"arrangement: {song.arrangement}")
        for s in song.slides:
            head = s.text.replace("\n", " / ")[:64]
            print(f"  [{s.index:2}] {s.group or '(no group)':<14} {head}")
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    _main()
