#!/usr/bin/env bash
# M10 ablations, all on Task A (exercise) with the GRU (the best model in M9), 3 seeds each:
#   abl_side_only            side view only (train + val)
#   abl_all_to_<view>        reference: train on all 3 views, validate on one view
#   abl_cross_to_<view>      cross-view: train on the other 2 views, validate on that view
#   abl_no_augment           no mirror / jitter / time-stretch
#   abl_angles               99 coordinates + 8 joint angles per frame
# The full-data reference for the last two is exercise_gru (M9). Then: python -m src.summarize
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for seed in 0 1 2; do
  for config in abl_side_only abl_all_to_front abl_cross_to_front abl_all_to_side abl_cross_to_side \
                abl_all_to_diagonal abl_cross_to_diagonal abl_no_augment abl_angles; do
    echo "=== $config seed $seed ==="
    $PY -m src.train --config configs/$config.yaml --seed $seed > results/${config}_s${seed}.log 2>&1
    tail -n 1 results/${config}_s${seed}.log
  done
done
