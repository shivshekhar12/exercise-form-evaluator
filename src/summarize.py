"""Collect every run in results/ into one table: mean ± std over seeds of the best VAL scores.

Usage:
    python -m src.summarize      -> prints the table, writes results/summary.csv

A run is a folder results/<name>_s<seed>/ with metrics.csv and config.yaml (made by src.train --seed).
For each run we take the epoch with the best val macro-F1 (the same epoch best.pt was saved at),
then average over the seeds of the same experiment.
"""
from pathlib import Path

import pandas as pd
import yaml


def main():
    rows = []
    for metrics_path in sorted(Path("results").glob("*_s[0-9]/metrics.csv")):
        run = metrics_path.parent
        cfg = yaml.safe_load(open(run / "config.yaml"))
        m = pd.read_csv(metrics_path)
        best = m.loc[m["val_f1"].idxmax()]                        # model selection on val macro-F1
        rows.append({"experiment": run.name.rsplit("_s", 1)[0], "seed": cfg["seed"], "task": cfg["task"],
                     "model": cfg["model"]["name"], "exercise": cfg.get("exercise", "all"),
                     "best_epoch": int(best["epoch"]), "val_acc": best["val_acc"], "val_f1": best["val_f1"],
                     "train_acc_last": m["train_acc"].iloc[-1]})
    runs = pd.DataFrame(rows)
    summary = runs.groupby(["experiment", "task", "model", "exercise"]).agg(
        runs=("seed", "count"),
        val_f1_mean=("val_f1", "mean"), val_f1_std=("val_f1", "std"),
        val_acc_mean=("val_acc", "mean"), val_acc_std=("val_acc", "std"),
        train_acc_last=("train_acc_last", "mean")).reset_index()
    print(f"{len(runs)} runs\n")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    summary.to_csv("results/summary.csv", index=False)
    runs.to_csv("results/summary_runs.csv", index=False)
    print("\nwrote results/summary.csv and results/summary_runs.csv")


if __name__ == "__main__":
    main()
