#!/usr/bin/env bash
# M9 main experiments: every run is 30 epochs, scored on VAL only (the test split is untouched).
#   Task A (exercise, 7 classes): mlp, gru, transformer, cnn (M13b) x seeds 0, 1, 2  = 12 runs
#   Mendeley form, the contrast:  pooled gru + squat-only gru x 3 seeds   = 6 runs
# Then: python -m src.summarize  -> results/summary.csv
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for seed in 0 1 2; do
  for config in exercise_mlp exercise_gru exercise_transformer exercise_cnn form_gru form_gru_squat; do
    echo "=== $config seed $seed ==="
    $PY -m src.train --config configs/$config.yaml --seed $seed > /dev/null
    tail -n 1 results/${config}_s${seed}/metrics.csv
  done
done
