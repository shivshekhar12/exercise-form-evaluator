#!/usr/bin/env bash
# M16c follow-up: does the push-up form model do better on one camera view? Transformer, 3 views x 3 seeds = 9 runs, VAL only.
# Report ALL three views (picking the best of three on 4 val people would be cherry-picking). Then: python -m src.summarize
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for seed in 0 1 2; do
  for view in side front diagonal; do
    echo "=== form_transformer_pushup_$view seed $seed ==="
    $PY -m src.train --config configs/form_transformer_pushup_$view.yaml --seed $seed > /dev/null
    tail -n 1 results/form_transformer_pushup_${view}_s${seed}/metrics.csv
  done
done
.venv/bin/python -m src.summarize
