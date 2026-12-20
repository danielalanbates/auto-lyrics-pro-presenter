#!/bin/zsh
# Compare tracker settings on the unplanned-change performances, using cached model output
# (run run_splice.sh once first). Each argument is one set of settings:
#   tools/sweep_splice.sh "" "aligner.jump_slide=1e-5" "follower.jump=0.7 follower.jump_hold=2"
TOOLS="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-.venv/bin/python}
for cfg in "$@"; do
  sets=(); for kv in ${=cfg}; do sets+=(--set $kv); done
  ok=0; tot=0; spur=0
  for song in ${=SONGS:-Cortez JASON}; do
    for sc in skip repeat back vamp; do
      line=$(nice -n 10 $PY -I $TOOLS/splice_test.py ${DATA:-jamendo} ${MODEL:-models/parakeet110m} $song \
        --scenario $sc --source vocals --cache ${DATA:-jamendo}/../cache $sets 2>/dev/null | head -1)
      o=$(echo $line | sed -E 's/.*ok ([0-9]+)\/([0-9]+).*spurious ([0-9]+).*/\1 \2 \3/')
      set -- ${=o}; ok=$((ok+$1)); tot=$((tot+$2)); spur=$((spur+$3))
    done
  done
  printf "%-70s ok %d/%d = %.1f%%  spurious %d\n" "${cfg:-default}" $ok $tot $((100.0*ok/tot)) $spur
done
