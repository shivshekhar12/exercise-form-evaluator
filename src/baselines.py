"""Non-deep-learning baselines that the neural models must beat.

Usage:
    python -m src.baselines --split val      -> prints the tables, writes results/baselines_<split>.csv

1. Majority class (both tasks): always predict the most common TRAIN class. This is the floor.
2. Joint-angle rules (form task): for each exercise, one joint angle and a threshold, e.g. "squat is bad if the
   knee never bends below X degrees". Like a coach with a protractor. Two versions:
   a. M8:  3D angles, all camera views at once.
   b. M8b: 2D angles (x, y only: MediaPipe's depth z is its noisiest output), fitted and scored only on the ONE
      camera view that can see the fault (e.g. squat depth from the side, a side bend from the front).
3. Angle statistics + logistic regression (M8b, both tasks): per window, 6 statistics of every joint angle
   (in 2D and 3D) -> standardize -> logistic regression. This is softmax regression from lecture 2: one linear
   layer + cross-entropy, no hidden layers. For the form task there is one model per exercise.

How a rule is fitted (on TRAIN windows only): we try every threshold (the 1st..99th percentiles of the feature)
in both directions ("bad if below" / "bad if above") and keep the one with the best train accuracy: a one-feature
decision stump. If an exercise has two candidate features, train accuracy also picks which one to use.

Everything is per 4-second WINDOW, like the training script. The rules and the form logistic regression are told
the true exercise (to pick the rule / model); the neural form model does not get that information.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import EXERCISES, KeypointDataset, load_index, load_splits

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

# M8 rules: 3D angles, all views. Candidate features per exercise (the fault each is meant to catch).
RULES_3D = {
    "squat": ["3d_knee_low"],                             # not squatting deep enough
    "push_up": ["3d_hip_low", "3d_elbow_range"],          # hips sagging/piking; half reps
    "bicep_curl": ["3d_elbow_range", "3d_shoulder_range"],  # partial range; swinging the upper arm
    "tricep": ["3d_elbow_range", "3d_shoulder_range"],    # partial range; elbows drifting
    "back": ["3d_hip_median", "3d_elbow_range"],          # not bent over enough; short pull
    "abs": ["3d_hip_low", "3d_hip_range"],                # (M8 assumed a crunch; it is a side bend, see below)
    "shoulder": ["3d_elbow_high", "3d_elbow_range"],      # no lockout at the top; partial range
}

# M8b rules: 2D angles, each scored only on the camera view that can see the fault
RULES_2D = {
    "squat": ("side", ["2d_knee_low"]),                       # depth is visible from the side
    "push_up": ("side", ["2d_hip_low", "2d_elbow_range"]),    # hip sag / depth from the side
    "bicep_curl": ("side", ["2d_elbow_range", "2d_shoulder_range"]),  # range; upper arm swinging forward
    "tricep": ("side", ["2d_elbow_range", "2d_shoulder_range"]),      # range; upper arm drifting
    "back": ("side", ["2d_hip_median", "2d_elbow_range"]),    # torso angle and pull height from the side
    "abs": ("front", ["2d_tilt_high", "2d_tilt_range"]),      # side bend: how far the torso tilts sideways
    "shoulder": ("front", ["2d_elbow_high", "2d_elbow_range"]),  # lockout and range seen from the front
}

STATS = ["mean", "low", "high", "range", "std", "speed"]  # the 6 statistics the logistic regression uses


def joint_angle(points, a, b, c):
    """points: (T, 33, 2 or 3). Angle at landmark b between b->a and b->c, in degrees, per frame: (T,)."""
    u = points[:, a] - points[:, b]                                 # (T, dims)
    v = points[:, c] - points[:, b]                                 # (T, dims)
    cos = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))          # (T,)


def torso_tilt(points):
    """points: (T, 33, 2). Sideways tilt of the torso in the image, in degrees: 0 = upright, + / - = leaning
    to either side. Measured as the angle of the hip-mid -> shoulder-mid line from vertical. (T,)"""
    hip_mid = (points[:, HIP[0]] + points[:, HIP[1]]) / 2           # (T, 2)
    shoulder_mid = (points[:, SHOULDER[0]] + points[:, SHOULDER[1]]) / 2  # (T, 2)
    dx = shoulder_mid[:, 0] - hip_mid[:, 0]
    dy = hip_mid[:, 1] - shoulder_mid[:, 1]                         # image y points down, so flip it
    return np.degrees(np.arctan2(dx, dy))                           # (T,)


def summarize(name, angle, feats):
    """Add the statistics of one angle-over-time signal (T,) to the feature dict.
    5th / 95th percentiles instead of min / max, so one bad skeleton frame can't decide it."""
    low, high = np.percentile(angle, 5), np.percentile(angle, 95)
    feats[f"{name}_low"] = low                                      # most bent
    feats[f"{name}_high"] = high                                    # most straight
    feats[f"{name}_range"] = high - low                             # range of motion
    feats[f"{name}_median"] = np.median(angle)                      # typical posture
    feats[f"{name}_mean"] = angle.mean()
    feats[f"{name}_std"] = angle.std()
    feats[f"{name}_speed"] = np.abs(np.diff(angle)).mean()          # degrees per frame


def window_features(window):
    """window: (T, 99) normalized keypoints -> dict of scalar features for this window.
    Each joint angle is averaged over the left and right side (so mirroring doesn't matter)."""
    xyz = window.reshape(len(window), 33, 3)                        # (T, 33, 3)
    feats = {}
    for dims, points in [("3d", xyz), ("2d", xyz[:, :, :2])]:       # 3D, and 2D = drop z
        for name, (a, b, c) in ANGLES.items():
            left = joint_angle(points, a[0], b[0], c[0])            # (T,)
            right = joint_angle(points, a[1], b[1], c[1])           # (T,)
            summarize(f"{dims}_{name}", (left + right) / 2, feats)
    tilt = torso_tilt(xyz[:, :, :2])                                # (T,)
    summarize("2d_tilt", tilt, feats)
    feats["2d_tilt_high"] = np.percentile(np.abs(tilt), 95)         # furthest sideways lean, either side
    return feats


def load_windows(index, subjects):
    """One row per window: its features, exercise, view, and good(0)/bad(1) label. No augmentation."""
    ds = KeypointDataset(index, subjects, task="form", augment=False)
    rows = []
    for i, (v, _) in enumerate(ds.samples):
        x, y = ds[i]                                                # (T, 99), ()
        info = ds.video_info[v]
        rows.append({**window_features(x.numpy()), "exercise": info["exercise"], "view": info["view"],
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


def run_rules(train, evals, rules, label):
    """Fit one stump per exercise on train, score it on evals. rules[exercise] = (view or None, [features]).
    Prints one line per candidate feature; returns the summary rows."""
    print(f"\n{label} (fitted on train); bad = 1")
    print(f"{'exercise':11s} {'view':8s} {'feature':18s} {'rule':>16s} {'train acc':>9s} {'eval acc':>8s}")
    rows, all_pred, all_true = [], [], []
    for exercise in EXERCISES:
        view, features = rules[exercise]
        tr = train[train.exercise == exercise]
        ev = evals[evals.exercise == exercise]
        if view is not None:                                        # view-aware: only that camera
            tr, ev = tr[tr.view == view], ev[ev.view == view]
        fitted = []
        for feature in features:
            t, d, train_acc = fit_stump(tr[feature].to_numpy(), tr["form"].to_numpy())
            eval_acc = (apply_stump(ev[feature].to_numpy(), t, d) == ev["form"].to_numpy()).mean()
            fitted.append((train_acc, feature, t, d, eval_acc))
            print(f"{exercise:11s} {view or 'all':8s} {feature:18s} {'bad if ' + d + f' {t:6.1f}°':>16s} "
                  f"{train_acc:9.3f} {eval_acc:8.3f}")
        best = fitted[0]
        for candidate in fitted[1:]:                                # the feature with the best TRAIN acc;
            if candidate[0] > best[0]:                              # on a tie the first-listed one wins
                best = candidate
        train_acc, feature, t, d, eval_acc = best
        pred = apply_stump(ev[feature].to_numpy(), t, d)
        rows.append({"task": "form", "method": f"{label} ({feature})", "exercise": exercise,
                     "view": view or "all", "acc": eval_acc, "macro_f1": f1_score(ev["form"], pred, average="macro")})
        all_pred.append(pred)
        all_true.append(ev["form"].to_numpy())
    all_pred, all_true = np.concatenate(all_pred), np.concatenate(all_true)
    rows.append({"task": "form", "method": label, "exercise": "all", "view": "mixed" if label.startswith("2D") else "all",
                 "acc": (all_pred == all_true).mean(), "macro_f1": f1_score(all_true, all_pred, average="macro")})
    return rows


def logistic_regression(train_x, train_y, eval_x):
    """Standardize with TRAIN mean/std, then (multinomial) logistic regression. Returns eval predictions."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(train_x, train_y)
    return model.predict(eval_x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    index = load_index()  # without duplicate videos
    splits = load_splits("data/splits.json")
    train = load_windows(index, splits["train"])
    evals = load_windows(index, splits[args.split])
    lr_columns = [c for c in train.columns if any(c.endswith("_" + s) for s in STATS)]
    print(f"windows: train {len(train)}, {args.split} {len(evals)} | logistic regression uses "
          f"{len(lr_columns)} angle statistics per window")

    results = []

    # 1. majority class, fitted on train
    for task in ["exercise", "form"]:
        majority = train[task].mode()[0]
        y = evals[task].astype(str).to_numpy()
        pred = np.full(len(evals), str(majority))
        results.append({"task": task, "method": "majority", "exercise": "all", "view": "all",
                        "acc": (pred == y).mean(), "macro_f1": f1_score(y, pred, average="macro")})

    # 2. joint-angle rules for the form task
    results += run_rules(train, evals, {e: (None, f) for e, f in RULES_3D.items()}, "3D rules, all views (M8)")
    results += run_rules(train, evals, RULES_2D, "2D rules, one view (M8b)")

    # 3. angle statistics + logistic regression
    pred = logistic_regression(train[lr_columns], train["exercise"], evals[lr_columns])
    results.append({"task": "exercise", "method": "angle stats + logistic regression", "exercise": "all",
                    "view": "all", "acc": (pred == evals["exercise"]).mean(),
                    "macro_f1": f1_score(evals["exercise"], pred, average="macro")})
    all_pred, all_true = [], []
    for exercise in EXERCISES:                                      # one form model per exercise
        tr = train[train.exercise == exercise]
        ev = evals[evals.exercise == exercise]
        pred = logistic_regression(tr[lr_columns], tr["form"], ev[lr_columns])
        results.append({"task": "form", "method": "angle stats + logistic regression", "exercise": exercise,
                        "view": "all", "acc": (pred == ev["form"]).mean(),
                        "macro_f1": f1_score(ev["form"], pred, average="macro")})
        all_pred.append(pred)
        all_true.append(ev["form"].to_numpy())
    all_pred, all_true = np.concatenate(all_pred), np.concatenate(all_true)
    results.append({"task": "form", "method": "angle stats + logistic regression", "exercise": "all", "view": "all",
                    "acc": (all_pred == all_true).mean(), "macro_f1": f1_score(all_true, all_pred, average="macro")})

    df = pd.DataFrame(results)
    print(f"\nsummary on {args.split} (per window):")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out = Path("results") / f"baselines_{args.split}.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
