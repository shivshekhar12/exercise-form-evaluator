"""Non-deep-learning baselines that the neural models must beat.

Usage:
    python -m src.baselines --split val      -> prints the tables, writes results/baselines_<split>.csv

1. Majority class (both tasks): always predict the most common TRAIN class. This is the floor.
2. Joint-angle rules (form task): for each exercise, one hand-picked joint angle and a threshold,
   e.g. "squat is bad if the knee never bends below X degrees". Like a coach with a protractor.

How a rule is fitted (on TRAIN windows only): for each candidate feature we try every threshold
(the 1st..99th percentiles of the feature) in both directions ("bad if below" / "bad if above") and
keep the one with the best train accuracy. This is a one-feature decision stump. If an exercise has
two candidate features, train accuracy also picks which one to use. Then we report it on --split.

Like the training script, everything is per 4-second WINDOW. Note the rules are told the true
exercise (to pick the rule); the neural form model does not get that information.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data import EXERCISES, KeypointDataset, load_splits

# MediaPipe landmark indices: (left, right)
SHOULDER, ELBOW, WRIST = (11, 12), (13, 14), (15, 16)
HIP, KNEE, ANKLE = (23, 24), (25, 26), (27, 28)

# the joint angles we use: name -> (point a, vertex b, point c); the angle is measured at b
ANGLES = {
    "elbow": (SHOULDER, ELBOW, WRIST),     # 180 = arm straight
    "shoulder": (HIP, SHOULDER, ELBOW),    # 0 = arm down by the side, 180 = arm overhead
    "hip": (SHOULDER, HIP, KNEE),          # 180 = body straight, smaller = bent at the waist
    "knee": (HIP, KNEE, ANKLE),            # 180 = leg straight
}

# candidate rule features per exercise (the fault each one is meant to catch)
RULES = {
    "squat": ["knee_low"],                          # not squatting deep enough
    "push_up": ["hip_low", "elbow_range"],          # hips sagging/piking; half reps
    "bicep_curl": ["elbow_range", "shoulder_range"],  # partial range; swinging the upper arm
    "tricep": ["elbow_range", "shoulder_range"],    # partial range; elbows drifting
    "back": ["hip_median", "elbow_range"],          # not bent over enough; short pull
    "abs": ["hip_low", "hip_range"],                # not crunching far enough
    "shoulder": ["elbow_high", "elbow_range"],      # no lockout at the top; partial range
}


def joint_angle(xyz, a, b, c):
    """xyz: (T, 33, 3). Angle at landmark b between b->a and b->c, in degrees, per frame: (T,)."""
    u = xyz[:, a] - xyz[:, b]                                       # (T, 3)
    v = xyz[:, c] - xyz[:, b]                                       # (T, 3)
    cos = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))          # (T,)


def window_features(window):
    """window: (T, 99) normalized keypoints -> dict of scalar features for this window.

    Each angle is averaged over the left and right side (so mirroring doesn't matter).
    We use the 5th / 95th percentile instead of min / max so one bad skeleton frame can't decide it.
    """
    xyz = window.reshape(len(window), 33, 3)                        # (T, 33, 3)
    feats = {}
    for name, (a, b, c) in ANGLES.items():
        left = joint_angle(xyz, a[0], b[0], c[0])                   # (T,)
        right = joint_angle(xyz, a[1], b[1], c[1])                  # (T,)
        angle = (left + right) / 2                                  # (T,)
        low, high = np.percentile(angle, 5), np.percentile(angle, 95)
        feats[f"{name}_low"] = low                                  # most bent
        feats[f"{name}_high"] = high                                # most straight
        feats[f"{name}_range"] = high - low                         # range of motion
        feats[f"{name}_median"] = np.median(angle)                  # typical posture
    return feats


def load_windows(index, subjects):
    """One row per window: its features, exercise, and good(0)/bad(1) label. No augmentation."""
    ds = KeypointDataset(index, subjects, task="form", augment=False)
    rows = []
    for i, (v, _) in enumerate(ds.samples):
        x, y = ds[i]                                                # (T, 99), ()
        rows.append({**window_features(x.numpy()), "exercise": ds.video_info[v]["exercise"],
                     "form": int(y)})
    return pd.DataFrame(rows)


def fit_stump(values, labels):
    """Best threshold + direction for one feature on train. Returns (threshold, direction, train acc).
    direction "<" means: predict bad (1) if value < threshold."""
    best = (None, None, -1.0)
    for t in np.percentile(values, np.arange(1, 100)):
        for direction in ("<", ">"):
            pred = (values < t) if direction == "<" else (values > t)
            acc = (pred.astype(int) == labels).mean()
            if acc > best[2]:
                best = (t, direction, acc)
    return best


def apply_stump(values, threshold, direction):
    return ((values < threshold) if direction == "<" else (values > threshold)).astype(int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    index = pd.read_csv("data/index.csv")
    splits = load_splits("data/splits.json")
    train = load_windows(index, splits["train"])
    evals = load_windows(index, splits[args.split])
    print(f"windows: train {len(train)}, {args.split} {len(evals)}\n")

    results = []

    # 1. majority class, fitted on train
    for task, column in [("exercise", "exercise"), ("form", "form")]:
        majority = train[column].mode()[0]
        pred = np.full(len(evals), majority, dtype=object)
        y = evals[column].to_numpy(dtype=object)
        results.append({"task": task, "method": "majority", "exercise": "all",
                        "acc": (pred == y).mean(), "macro_f1": f1_score(y.astype(str), pred.astype(str),
                                                                       average="macro")})

    # 2. joint-angle rules for the form task, one per exercise
    print(f"form rules (fitted on train, evaluated on {args.split}); bad = 1")
    print(f"{'exercise':11s} {'feature':15s} {'rule':>16s} {'train acc':>9s} {args.split + ' acc':>8s}")
    all_pred, all_true = [], []
    for exercise in EXERCISES:
        tr = train[train.exercise == exercise]
        ev = evals[evals.exercise == exercise]
        fitted = []
        for feature in RULES[exercise]:
            t, d, train_acc = fit_stump(tr[feature].to_numpy(), tr["form"].to_numpy())
            eval_acc = (apply_stump(ev[feature].to_numpy(), t, d) == ev["form"].to_numpy()).mean()
            fitted.append((train_acc, feature, t, d, eval_acc))
            print(f"{exercise:11s} {feature:15s} {'bad if ' + d + f' {t:6.1f}°':>16s} "
                  f"{train_acc:9.3f} {eval_acc:8.3f}")
        best = fitted[0]
        for candidate in fitted[1:]:                                # the feature with the best TRAIN acc;
            if candidate[0] > best[0]:                              # on a tie the first-listed one wins
                best = candidate
        train_acc, feature, t, d, eval_acc = best
        pred = apply_stump(ev[feature].to_numpy(), t, d)
        results.append({"task": "form", "method": f"angle rule ({feature})", "exercise": exercise,
                        "acc": eval_acc, "macro_f1": f1_score(ev["form"], pred, average="macro")})
        all_pred.append(pred)
        all_true.append(ev["form"].to_numpy())
    all_pred, all_true = np.concatenate(all_pred), np.concatenate(all_true)
    results.append({"task": "form", "method": "angle rules", "exercise": "all",
                    "acc": (all_pred == all_true).mean(), "macro_f1": f1_score(all_true, all_pred, average="macro")})

    df = pd.DataFrame(results)
    print(f"\nsummary on {args.split} (per window):")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out = Path("results") / f"baselines_{args.split}.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
