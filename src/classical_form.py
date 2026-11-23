"""Traditional (non-deep) machine learning for "is this form good or bad?", one exercise at a time (M16d).

Usage:
    python -m src.classical_form --exercise push_up         -> results/classical_form/push_up_summary.csv
    python -m src.classical_form --exercise squat           (comparison)

Every model gets the same inputs: per 4-second WINDOW, statistics of joint angles (src/baselines.py window_features:
6 statistics x 4 joint angles x 2D and 3D) plus the same statistics of the BODY LINE angle (shoulder-hip-ankle, 180 =
perfectly straight; hips sagging or piking change it). No neural network, no learned features: a person chose the
features, the model only draws the boundary.

Models (all scikit-learn, settings fixed in advance, NOT tuned on the validation people):
    majority            always the most common train label (the floor)
    logistic regression linear boundary (softmax regression, lecture 2)
    k-nearest neighbors vote of the 15 most similar training windows
    SVM (RBF kernel)    smooth non-linear boundary
    decision tree       depth 4: a few readable if/else questions
    random forest       300 trees (3 seeds)
    gradient boosting   trees added one after another to fix the previous errors (3 seeds)

Evaluation: train on the TRAIN people, score the VAL people (subject-wise split, the test split is spent). Per window
macro-F1 and accuracy; per video (mean predicted probability of "bad" over a video's windows); AUROC; and macro-F1 on each
camera view alone. Rule from the plan: a form model "works" only if val macro-F1 >= 0.70.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.baselines import STATS, summarize, window_features
from src.data import KeypointDataset, load_index, load_splits
from src.preprocess import joint_angle

OUT_DIR = Path("results/classical_form")
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_ANKLE, R_ANKLE = 11, 12, 23, 24, 27, 28


def form_features(window):
    """window: (T, 99) normalized keypoints -> dict of scalar features (angle statistics + body line statistics)."""
    feats = window_features(window)
    xyz = window.reshape(len(window), 33, 3)                                   # (T, 33, 3)
    for dims, points in [("3d", xyz), ("2d", xyz[:, :, :2])]:
        left = joint_angle(points, L_SHOULDER, L_HIP, L_ANKLE)                  # (T,) shoulder-hip-ankle
        right = joint_angle(points, R_SHOULDER, R_HIP, R_ANKLE)                 # (T,)
        summarize(f"{dims}_bodyline", (left + right) / 2, feats)
    return feats


def load_split(index, subjects):
    """One row per window: features, view, video_id, label (0 good, 1 bad). No augmentation."""
    ds = KeypointDataset(index, subjects, task="form", augment=False)
    rows = []
    for i, (v, _) in enumerate(ds.samples):
        x, y = ds[i]                                                           # (T, 99), ()
        info = ds.video_info[v]
        rows.append({**form_features(x.numpy()), "view": info["view"], "video_id": info["video_id"], "form": int(y)})
    return pd.DataFrame(rows)


def make_models(seed):
    return {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "k-nearest neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=seed)),
        "decision tree": DecisionTreeClassifier(max_depth=4, random_state=seed),
        "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed),
        "gradient boosting": GradientBoostingClassifier(random_state=seed),
    }


def score(model_name, p_bad, val):
    """p_bad: (N,) predicted probability of 'bad' for every val window -> one result row."""
    y = val["form"].to_numpy()
    pred = (p_bad > 0.5).astype(int)
    video = pd.DataFrame({"video_id": val["video_id"], "p": p_bad, "y": y}).groupby("video_id").mean()
    row = {"model": model_name,
           "window_f1": f1_score(y, pred, average="macro"), "window_acc": float((pred == y).mean()),
           "auroc": roc_auc_score(y, p_bad) if len(set(y)) > 1 else np.nan,
           "video_f1": f1_score(video["y"].round().astype(int), (video["p"] > 0.5).astype(int), average="macro")}
    for view in ["front", "side", "diagonal"]:
        m = (val["view"] == view).to_numpy()
        row[f"f1_{view}"] = f1_score(y[m], pred[m], average="macro")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", default="push_up")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="for the random models")
    args = parser.parse_args()

    index = load_index()
    index = index[index["exercise"] == args.exercise]
    splits = load_splits("data/splits.json")
    train, val = load_split(index, splits["train"]), load_split(index, splits["val"])
    columns = [c for c in train.columns if any(c.endswith("_" + s) for s in STATS)]
    print(f"{args.exercise}: train {len(train)} windows, val {len(val)} windows, {len(columns)} features | "
          f"val bad share {val['form'].mean():.2f}")

    rows = []
    majority = int(train["form"].mode()[0])
    rows.append(score("majority", np.full(len(val), float(majority)), val))
    for seed in args.seeds:
        for name, model in make_models(seed).items():
            if seed != args.seeds[0] and name not in ("random forest", "gradient boosting"):
                continue                                                       # the others are deterministic
            model.fit(train[columns], train["form"])
            rows.append({**score(name, model.predict_proba(val[columns])[:, 1], val), "seed": seed})
            if name == "random forest" and seed == args.seeds[0]:
                top = pd.Series(model.feature_importances_, index=columns).sort_values(ascending=False).head(6)
                print("random forest, 6 most used features:\n" + top.round(3).to_string() + "\n")

    table = pd.DataFrame(rows).drop(columns="seed", errors="ignore")
    summary = table.groupby("model", sort=False).mean().round(3)
    std = table.groupby("model", sort=False)["window_f1"].std().fillna(0).round(3)
    summary.insert(1, "window_f1_std", std)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / f"{args.exercise}_summary.csv")
    print(f"val people only; random models averaged over {len(args.seeds)} seeds; bar: window macro-F1 >= 0.70\n")
    print(summary.to_string())
    best = summary["window_f1"].drop("majority").idxmax()
    print(f"\nbest: {best} {summary.loc[best, 'window_f1']:.3f}  ({'passes' if summary.loc[best, 'window_f1'] >= 0.70 else 'below'} the 0.70 bar)")
    print(f"wrote {OUT_DIR}/{args.exercise}_summary.csv")


if __name__ == "__main__":
    main()
