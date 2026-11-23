#!/usr/bin/env bash
# M16c: deep form models on Mendeley good/bad for squat and push-up (VAL only; the test split is spent).
#   form_gru_squat is already in results/ (M9, 3 seeds). New here:
#   form_gru_pushup, form_transformer_squat, form_transformer_pushup x seeds 0, 1, 2 = 9 runs
# Then: python -m src.summarize -> results/summary.csv. Rule (plan.md reframe): works only if mean val macro-F1 >= 0.70.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for seed in 0 1 2; do
  for config in form_gru_pushup form_transformer_squat form_transformer_pushup; do
    echo "=== $config seed $seed ==="
    $PY -m src.train --config configs/$config.yaml --seed $seed > /dev/null
    tail -n 1 results/${config}_s${seed}/metrics.csv
  done
done
.venv/bin/python -m src.summarize
