#!/bin/zsh
# Unplanned-change scenarios (skip, repeat, back, vamp), one at a time: the model is the only heavy part.
# Run from the directory that holds the corpus and venv:
#   DATA=jamendo MODEL=models/parakeet110m SONGS="Cortez JASON" SRC=vocals tools/run_splice.sh
TOOLS="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-.venv/bin/python}
for song in ${=SONGS:-Cortez JASON}; do
  for sc in skip repeat back vamp; do
    nice -n 10 $PY -I $TOOLS/splice_test.py ${DATA:-jamendo} ${MODEL:-models/parakeet110m} $song \
      --scenario $sc --source ${SRC:-vocals} --cache ${DATA:-jamendo}/../cache
  done
done
