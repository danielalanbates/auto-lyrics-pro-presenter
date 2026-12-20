"""Move AutoLyrics decks out of the ProPresenter library without deleting them.

Every song AutoLyrics follows leaves a `.pro` behind, which is the point — the
baked ones advance themselves and are worth keeping — but a few test runs will
put dozens in the library. This moves them somewhere safe instead.

    python tools/tidy_decks.py                 # list what's there
    python tools/tidy_decks.py --retire        # move them to workspace/retired-decks
    python tools/tidy_decks.py --retire --keep "Sunday"   # ...except matching ones

ProPresenter caches a deck's parse by name for the whole session, so a deck
retired and later re-created under the same name can come back as zero slides
until ProPresenter is restarted. Retire between services, not mid-set.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pro_export import DEFAULT_LIBRARY  # noqa: E402

RETIRED = Path(__file__).resolve().parents[1] / "workspace" / "retired-decks"
PREFIXES = ("AutoLyrics - ", "AutoLyrics TEST - ", "TLPROBE")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retire", action="store_true", help="actually move them")
    ap.add_argument("--keep", default=None, help="leave decks whose name contains this")
    ap.add_argument("--library", default=str(DEFAULT_LIBRARY))
    args = ap.parse_args()

    library = Path(args.library).expanduser()
    decks = sorted(p for p in library.glob("*.pro") if p.name.startswith(PREFIXES))
    if args.keep:
        decks = [p for p in decks if args.keep.lower() not in p.name.lower()]

    if not decks:
        print("no AutoLyrics decks in the library")
        return 0

    total = sum(p.stat().st_size for p in decks)
    for p in decks:
        print(f"  {p.stat().st_size / 1024:7.1f} KB  {p.name}")
    print(f"\n{len(decks)} decks, {total / 1024 / 1024:.1f} MB")

    if not args.retire:
        print("\n(dry run — pass --retire to move them to workspace/retired-decks)")
        return 0

    RETIRED.mkdir(parents=True, exist_ok=True)
    moved = 0
    for p in decks:
        try:
            shutil.move(str(p), str(RETIRED / p.name))
            moved += 1
        except OSError as e:
            print(f"could not move {p.name}: {e}")
    print(f"\nmoved {moved} decks -> {RETIRED}")
    print("restart ProPresenter before re-creating any of them by the same name")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
