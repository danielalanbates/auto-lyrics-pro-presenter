"""Summarise a hundred-run rows file: one line per case, then the misses.

    python -m tests.rows workspace/hundred.jsonl
    python -m tests.rows workspace/hundred-smoke.jsonl --wrong --only cover
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rows", type=Path)
    ap.add_argument("--wrong", action="store_true", help="list each case's wrong lines")
    ap.add_argument("--only", action="append", default=[])
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.rows.read_text().splitlines() if l.strip()]
    latest: dict[str, dict] = {}
    for r in rows:
        latest[r["id"]] = r
    rows = sorted(latest.values(), key=lambda r: r.get("n") or 0)
    if args.only:
        rows = [r for r in rows if any(o in r["id"] for o in args.only)]
    by_kind: dict[str, list] = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r)
        st = r.get("status", "?")
        print(f"{r.get('n', 0):3} {r['kind']:8} {r['title'][:32]:32} {st:5} "
              f"{r.get('right', '-')!s:>3}/{r.get('scored', '-')!s:<3} "
              f"lead {r.get('median_lead')!s:>6} delay {r.get('median_delay')!s:>6} "
              f"never_up {r.get('never_up', '-')!s:>2} pp {r.get('pp_delay_median')!s:>5}/{r.get('pp_delay_worst')!s:<5} "
              f"pos {r.get('position_error_median')!s:>7} route {r.get('route') or '-':6} mic {r.get('mic') or '-':7} "
              f"z-ok {r.get('chroma_readings') and r['chroma_readings'] - (r.get('chroma_rejected') or 0)}/{r.get('chroma_readings')} "
              f"{('why=' + str(r.get('why'))[:50]) if r.get('why') else ''}")
        if args.wrong:
            for w in r.get("wrong", []):
                print(f"        {w['t']:7.1f}s wanted {w['wanted']} shown {w['shown']}  {w['text'][:40]}")
            for rec in r.get("recoveries", []) or []:
                print(f"        change {rec}")
    print()
    for k, v in sorted(by_kind.items()):
        ok = sum(1 for r in v if r.get("status") == "pass")
        print(f"  {k:8} {ok}/{len(v)} STRICT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
