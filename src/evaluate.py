"""M11: evaluate trained runs on the TEST split. Run once; nothing is chosen or tuned on these numbers.

Usage:
    python -m src.evaluate                                  # every M9 + M10 run: results/*_s<seed>/
    python -m src.evaluate --runs results/exercise_gru_s0 results/form_gru_squat_s0
    python -m src.evaluate --split val --runs results/exercise_gru_s0   # sanity check: must match train.py's best val F1
    python -m src.evaluate --runs results/exercise_cnn_s0 results/exercise_cnn_s1 results/exercise_cnn_s2 \
        --out results/test_cnn                              # M13b: the CNN, added after M11, its own folder

Each run is evaluated with its own best.pt (picked on VAL in train.py) and its own config: the same task,
exercise filter, evaluation views and input features it was validated with, but on the 4 test people.

Two levels:
    window: one prediction per 4 s window (the number train.py reports for val)
    video:  average the window logits of a video, then take the argmax = one prediction per video

Writes results/test/:
    runs.csv            one row per run: window and video accuracy / macro-F1
    summary.csv         per experiment: mean and std over seeds
    breakdown.csv       video accuracy per view and per exercise, mean over seeds
    confusion_<experiment>.png / .csv   video-level confusion matrix, summed over seeds (M9 experiments)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write PNGs without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.data import EXERCISES, FORM_LABELS, VIEWS, KeypointDataset, load_index, load_splits
from src.train import build_model
from src.utils import get_device

OUT_DIR = Path("results/test")
M9_EXPERIMENTS = ["exercise_mlp", "exercise_gru", "exercise_transformer", "exercise_cnn", "form_gru", "form_gru_squat"]


def predict(run, index, test_subjects, device):
    """-> per-window logits (N, C), per-window labels (N,), and the test dataset (for video info)."""
    ckpt = torch.load(run / "best.pt", map_location="cpu")
    cfg = ckpt["config"]
    if cfg.get("exercise"):
        index = index[index["exercise"] == cfg["exercise"]]
    views = cfg.get("eval_views", cfg.get("views", VIEWS))
    test_set = KeypointDataset(index, test_subjects, cfg["task"], views=views, augment=False,
                               features=cfg.get("features", "coords"))
    model = build_model(cfg, input_dim=test_set.n_features, num_classes=test_set.n_classes).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()                                             # dropout off
    logits, labels = [], []
    with torch.no_grad():
        for x, y in DataLoader(test_set, batch_size=256, shuffle=False):
            logits.append(model(x.to(device)).cpu())         # (B, C)
            labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), test_set, cfg


def video_level(logits, test_set):
    """Average the logits of all windows of each video -> one prediction per video."""
    video_of_window = np.array([v for v, _ in test_set.samples])          # (N,)
    videos = np.unique(video_of_window)
    mean_logits = np.stack([logits[video_of_window == v].mean(axis=0) for v in videos])  # (n_videos, C)
    preds = mean_logits.argmax(axis=1)
    labels = np.array([test_set.video_labels[v] for v in videos])
    info = pd.DataFrame([test_set.video_info[v] for v in videos])
    return preds, labels, info


def save_confusion(cm, class_names, title, path):
    """Row-normalized heatmap (each row = one true class, sums to 1) with the raw counts written in."""
    rates = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.1 * len(class_names) + 2, 1.0 * len(class_names) + 1.5))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{rates[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if rates[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=None, help="run folders (default: every results/*_s<seed>)")
    parser.add_argument("--split", default="test", choices=["test", "val"], help="val = check the code only")
    parser.add_argument("--out", default=None, help="output folder (default results/test, or results/val_check)")
    args = parser.parse_args()
    runs = [Path(r) for r in args.runs] if args.runs else sorted(Path("results").glob("*_s[0-9]"))
    out_dir = OUT_DIR if args.split == "test" else Path("results/val_check")
    if args.out:
        out_dir = Path(args.out)   # e.g. results/test_cnn, so the M11 results in results/test are not overwritten
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    index = load_index()                                     # without duplicate videos
    test_subjects = load_splits("data/splits.json")[args.split]
    print(f"{args.split} subjects {test_subjects} | {len(runs)} runs | device {device}\n")

    rows, breakdown, confusions = [], [], {}
    for run in runs:
        logits, y_window, test_set, cfg = predict(run, index, test_subjects, device)
        experiment = run.name.rsplit("_s", 1)[0]
        p_window = logits.argmax(axis=1)
        p_video, y_video, info = video_level(logits, test_set)
        row = {"experiment": experiment, "seed": cfg["seed"], "task": cfg["task"], "model": cfg["model"]["name"],
               "windows": len(y_window), "videos": len(y_video),
               "window_acc": float((p_window == y_window).mean()),
               "window_f1": float(f1_score(y_window, p_window, average="macro")),
               "video_acc": float((p_video == y_video).mean()),
               "video_f1": float(f1_score(y_video, p_video, average="macro"))}
        rows.append(row)
        print(f"{run.name:28s} window acc {row['window_acc']:.3f} f1 {row['window_f1']:.3f} | "
              f"video acc {row['video_acc']:.3f} f1 {row['video_f1']:.3f} ({row['videos']} videos)")

        correct = p_video == y_video
        for column in ["view", "exercise"]:
            for value, ok in pd.Series(correct).groupby(info[column].to_numpy()):
                breakdown.append({"experiment": experiment, "seed": cfg["seed"], "by": column, "value": value,
                                  "videos": len(ok), "video_acc": float(ok.mean())})
        names = EXERCISES if cfg["task"] == "exercise" else FORM_LABELS
        cm = confusion_matrix(y_video, p_video, labels=list(range(len(names))))
        confusions[experiment] = confusions.get(experiment, 0) + cm   # summed over seeds

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(out_dir / "runs.csv", index=False)
    summary = runs_df.groupby(["experiment", "task", "model"], sort=False).agg(
        runs=("seed", "count"),
        window_f1_mean=("window_f1", "mean"), window_f1_std=("window_f1", "std"),
        window_acc_mean=("window_acc", "mean"),
        video_f1_mean=("video_f1", "mean"), video_f1_std=("video_f1", "std"),
        video_acc_mean=("video_acc", "mean")).reset_index()
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(f"\n{args.split.upper()}, mean (std) over seeds:")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    br = pd.DataFrame(breakdown)
    br = br.groupby(["experiment", "by", "value"], sort=False).agg(
        videos=("videos", "first"), video_acc=("video_acc", "mean")).reset_index()
    br.to_csv(out_dir / "breakdown.csv", index=False)
    for experiment in [e for e in M9_EXPERIMENTS if e in confusions]:
        print(f"\n{experiment}: video accuracy per view / exercise (mean over seeds)")
        part = br[br.experiment == experiment]
        print(part[["by", "value", "videos", "video_acc"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        names = EXERCISES if experiment.startswith("exercise") else FORM_LABELS
        cm = confusions[experiment]
        pd.DataFrame(cm, index=names, columns=names).to_csv(out_dir / f"confusion_{experiment}.csv")
        save_confusion(cm, names, f"{experiment}: test videos, summed over seeds",
                       out_dir / f"confusion_{experiment}.png")
    print(f"\nwrote {out_dir}/runs.csv, summary.csv, breakdown.csv, confusion_<experiment>.png/.csv")


if __name__ == "__main__":
    main()
