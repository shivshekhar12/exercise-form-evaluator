"""Plot train vs val curves for one run, to diagnose under- and overfitting.

Usage:
    python -m src.plot_curves results/<run_name>      -> results/<run_name>/curves.png

How to read it: both curves bad = underfitting (model too small or not trained long enough);
train keeps improving while val gets worse = overfitting (more regularization or fewer epochs).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write PNGs without opening a window
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="results/<run_name>")
    args = parser.parse_args()
    run = Path(args.run)
    m = pd.read_csv(run / "metrics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric, title in zip(axes, ["loss", "acc", "f1"], ["cross-entropy loss", "accuracy", "macro-F1"]):
        ax.plot(m["epoch"], m[f"train_{metric}"], label="train")
        ax.plot(m["epoch"], m[f"val_{metric}"], label="val")
        ax.set_xlabel("epoch")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    best = m.loc[m["val_f1"].idxmax()]
    fig.suptitle(f"{run.name}: best val macro-F1 {best['val_f1']:.3f} at epoch {int(best['epoch'])}")
    fig.tight_layout()
    fig.savefig(run / "curves.png", dpi=120)
    print(f"wrote {run / 'curves.png'}")


if __name__ == "__main__":
    main()
