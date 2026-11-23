"""Push-up and squat form checks on Qualcomm QEVD-FIT-300K with traditional machine learning (M17 steps 4-5).

Usage:
    python -m src.qevd_form --exercise push_up        # group cross-validation on the official TRAIN clips
    python -m src.qevd_form --exercise squat
    python -m src.qevd_form --exercise squat --test   # ONCE at the end: train on all train clips, score the official test
    python -m src.qevd_form --exercise squat --save-detectors   # the detectors that passed on test -> .joblib for the demo

One clip (~5 s) = one sample. Every clip gets the same hand-made features, then one YES/NO DETECTOR per fault
("too shallow?", "hands too wide?", ...) plus one for "any fault". A clip is "correct" when no detector fires.

Features (all from MediaPipe keypoints, no neural network):
  - classical_form.form_features: 6 statistics of the elbow, shoulder, hip, knee and body-line angles (2D and 3D),
    on the clip resampled to 60 frames, normalized like Mendeley (hip-centered, divided by torso length).
  - per-fault MEASURES, from the skeleton BEFORE hip-centering (hip-centering would erase how far the body moves):
        hand_width   wrist-to-wrist distance / shoulder width            (hands too wide / too narrow)
        feet_width   ankle-to-ankle distance / hip width                 (feet too wide / too narrow)
        feet_vs_shoulders  ankle distance / shoulder width               (same, second reference)
        hip_drop     how far the hips go down / torso length             (squat depth)
        shoulder_drop  how far the shoulders go down / torso length      (push-up depth)
        torso_short  shortest 2D torso / typical 2D torso                (leaning forward = the torso looks shorter
                                                                          to a front camera: back not straight)
        sway         sideways wobble of the hips / shoulder width        (moving side to side)
    Distances use x and y only (the image plane); MediaPipe's depth z is too noisy for widths (M13c finding).

Validation: 5-fold GroupKFold on the official train clips, groups = recording setups from src/qevd_people.py, so
one person's clips are never in both the training and the scoring folds (clip-level splits would leak people).
Metrics per detector: AUROC (threshold-free) and macro-F1 at 0.5. Rule (pre-registered): works if macro-F1 >= 0.70.
Settings fixed in advance (M16d models); class_weight="balanced" where supported because most faults are rare.
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.classical_form import form_features
from src.preprocess import fill_missing, mark_junk, normalize, resample
from src.qevd_labels import FAULTS

INDEX = Path("data/qevd_index.csv")
GROUPS = Path("data/qevd_groups.csv")
KEYPOINTS = Path("data/qevd_keypoints")
OUT_DIR = Path("results/qevd_form")
warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated")  # sklearn 1.9 notice, harmless
T = 60   # frames per clip after resampling, the same length as the Mendeley windows

L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 11, 12, 15, 16
L_HIP, R_HIP, L_ANKLE, R_ANKLE = 23, 24, 27, 28


def dist2d(xyz, a, b):
    """xyz: (F, 33, 3) -> (F,) image-plane distance between landmarks a and b."""
    return np.linalg.norm(xyz[:, a, :2] - xyz[:, b, :2], axis=1)


def measures(xyz):
    """xyz: (F, 33, 3) filled, aspect-corrected, NOT hip-centered -> dict of per-fault measures (scalars)."""
    shoulder_w = np.median(dist2d(xyz, L_SHOULDER, R_SHOULDER)) + 1e-6
    hip_w = np.median(dist2d(xyz, L_HIP, R_HIP)) + 1e-6
    hip_mid = (xyz[:, L_HIP] + xyz[:, R_HIP]) / 2                                  # (F, 3)
    shoulder_mid = (xyz[:, L_SHOULDER] + xyz[:, R_SHOULDER]) / 2                   # (F, 3)
    torso2d = np.linalg.norm(shoulder_mid[:, :2] - hip_mid[:, :2], axis=1)        # (F,)
    torso3d = np.median(np.linalg.norm(shoulder_mid - hip_mid, axis=1)) + 1e-6
    hand = dist2d(xyz, L_WRIST, R_WRIST) / shoulder_w                              # (F,)
    feet = dist2d(xyz, L_ANKLE, R_ANKLE)                                           # (F,)
    return {
        "hand_width": np.median(hand),
        "hand_width_high": np.percentile(hand, 95),
        "feet_width": np.median(feet) / hip_w,
        "feet_vs_shoulders": np.median(feet) / shoulder_w,
        # image y points DOWN, so "going down" = y increases; 95th - 5th percentile = range of the vertical travel
        "hip_drop": (np.percentile(hip_mid[:, 1], 95) - np.percentile(hip_mid[:, 1], 5)) / torso3d,
        "shoulder_drop": (np.percentile(shoulder_mid[:, 1], 95) - np.percentile(shoulder_mid[:, 1], 5)) / torso3d,
        "torso_short": np.percentile(torso2d, 5) / (np.percentile(torso2d, 95) + 1e-6),
        "sway": np.std(hip_mid[:, 0]) / shoulder_w,
        "shoulder_sway": np.std(shoulder_mid[:, 0]) / shoulder_w,
    }


def keypoint_features(keypoints, width, height):
    """keypoints: (F, 33, 4) MediaPipe output of one clip (NaN = no person) -> dict of features, or None if the person
    is missing in more than half the frames. Used for the cached Qualcomm clips AND by demo/form_demo.py (live)."""
    keypoints = mark_junk(keypoints)
    if np.isnan(keypoints[:, :, 0]).all(axis=1).mean() > 0.5:                       # more than half the frames empty
        return None
    xyz = fill_missing(keypoints[:, :, :3])                                         # (F, 33, 3)
    raw = xyz.copy()
    raw[:, :, 0] *= width / height                                                  # same aspect fix as normalize()
    raw[:, :, 2] *= width / height
    seq = normalize(xyz, width, height).reshape(len(xyz), -1)                       # (F, 99)
    feats = form_features(resample(seq, T))                                         # angle + body-line statistics
    feats.update(measures(raw))
    return feats


def clip_features(row):
    """One index row -> dict of features, or None if MediaPipe never found the person."""
    keypoints = np.load(KEYPOINTS / f"{row.video_id}.npy")                          # (F, 33, 4)
    return keypoint_features(keypoints, row.width, row.height)


def load(exercise):
    """-> (table of features + labels + group, list of feature columns)."""
    index = pd.read_csv(INDEX)
    index = index[index["exercise"] == exercise]
    groups = pd.read_csv(GROUPS).set_index("video_id")["group"]
    rows, skipped = [], 0
    for row in index.itertuples():
        feats = clip_features(row)
        if feats is None:
            skipped += 1
            continue
        rows.append({**feats, "video_id": row.video_id, "split": row.split, "variant": row.variant,
                     "group": groups[row.video_id], **{f: int(getattr(row, f)) for f in FAULTS[exercise]},
                     "any_fault": int(row.any_fault)})
    table = pd.DataFrame(rows)
    label_cols = list(FAULTS[exercise]) + ["any_fault"]
    columns = [c for c in table.columns if c not in label_cols + ["video_id", "split", "variant", "group"]]
    print(f"{exercise}: {len(table)} clips with a skeleton ({skipped} skipped: no person in most frames), "
          f"{len(columns)} features, {table['group'].nunique()} recording groups")
    return table, columns


def make_models(seed=0):
    """The M16d models with the same fixed settings, + class_weight='balanced' where sklearn supports it."""
    return {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
        "k-nearest neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, class_weight="balanced",
                                                         random_state=seed)),
        "decision tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=seed),
        "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                                random_state=seed, n_jobs=-1),
        "gradient boosting": GradientBoostingClassifier(random_state=seed),
    }


def scores(y, p):
    """y: (N,) 0/1, p: (N,) predicted probability of the fault -> dict of metrics."""
    pred = (p > 0.5).astype(int)
    return {"auroc": roc_auc_score(y, p), "macro_f1": f1_score(y, pred, average="macro"),
            "fault_recall": pred[y == 1].mean(), "false_alarm": pred[y == 0].mean()}


def cross_validate(table, columns, exercise):
    train = table[table["split"] == "train"].reset_index(drop=True)
    folds = list(GroupKFold(n_splits=5).split(train, groups=train["group"]))
    rows, fires = [], {}
    for target in list(FAULTS[exercise]) + ["any_fault"]:
        y = train[target].to_numpy()
        # majority: the same probability (the train share) for every clip -> always the common answer, AUROC 0.5
        rows.append({"detector": target, "model": "majority", "positives": int(y.sum()), "share": y.mean(),
                     **scores(y, np.full(len(y), y.mean()))})
        # confound check: push-up faults are not spread evenly over regular vs knee push-ups ("hips" is tagged on 45% of
        # knee push-ups, 14% of regular ones). This baseline only knows the variant: P(fault | variant) on the fit folds.
        if train["variant"].nunique() > 1:
            p = np.zeros(len(train))
            for fit_idx, score_idx in folds:
                share = train.loc[fit_idx].assign(y=y[fit_idx]).groupby("variant")["y"].mean()
                p[score_idx] = train.loc[score_idx, "variant"].map(share).fillna(y[fit_idx].mean()).to_numpy()
            rows.append({"detector": target, "model": "variant only", "positives": int(y.sum()), "share": y.mean(),
                         **scores(y, p)})
        oof = {}
        for name, model in make_models().items():
            p = np.zeros(len(train))
            for fit_idx, score_idx in folds:                                     # out-of-fold probabilities
                m = clone(model).fit(train.loc[fit_idx, columns], y[fit_idx])
                p[score_idx] = m.predict_proba(train.loc[score_idx, columns])[:, 1]
            oof[name] = p
            rows.append({"detector": target, "model": name, "positives": int(y.sum()), "share": y.mean(), **scores(y, p)})
        best = max((r for r in rows if r["detector"] == target and r["model"] in oof), key=lambda r: r["auroc"])
        if target != "any_fault":
            fires[target] = oof[best["model"]] > 0.5                              # (N,) this detector says "fault"
        # the same out-of-fold scores, judged WITHIN one variant at a time: if a detector only learned "on knees",
        # its AUROC inside each variant drops to ~0.5
        within = []
        for variant in sorted(train["variant"].unique()):
            m = (train["variant"] == variant).to_numpy()
            if 0 < y[m].sum() < m.sum():
                auroc = roc_auc_score(y[m], oof[best["model"]][m])
                best[f"auroc_{variant}"] = auroc
                within.append(f"{variant} {auroc:.3f}")
        print(f"  {target:18s} ({int(y.sum()):4d} of {len(y)}) best: {best['model']:20s} AUROC {best['auroc']:.3f}  "
              f"macro-F1 {best['macro_f1']:.3f}  {'PASS' if best['macro_f1'] >= 0.70 else 'below 0.70'}"
              f"   | within variant: {', '.join(within) or '-'}")
    # the verdict the demo would give: "correct" only if NO fault detector fires
    y = train["any_fault"].to_numpy()
    verdict = np.any(np.stack(list(fires.values())), axis=0).astype(float)      # (N,) 1 = some detector fired
    r = scores(y, verdict)
    rows.append({"detector": "any_fault", "model": "combined detectors", "positives": int(y.sum()), "share": y.mean(), **r})
    print(f"  {'any_fault':18s} via 'correct = no detector fires': macro-F1 {r['macro_f1']:.3f}, faulty clips caught "
          f"{r['fault_recall']:.2f}, correct clips flagged {r['false_alarm']:.2f}")
    return pd.DataFrame(rows)


def explain(table, columns, exercise):
    """Logistic-regression weights per detector (standardized features): which measure pushes towards the fault."""
    train = table[table["split"] == "train"]
    out = {}
    for target in list(FAULTS[exercise]) + ["any_fault"]:
        m = make_models()["logistic regression"].fit(train[columns], train[target])
        w = pd.Series(m[-1].coef_[0], index=columns)
        out[target] = w.reindex(w.abs().sort_values(ascending=False).index).head(5).round(2).to_dict()
    return out


def test_once(table, columns, exercise, cv):
    """Best model per detector (by group-CV AUROC) refit on all train clips, scored on the official test clips."""
    train, test = table[table["split"] == "train"], table[table["split"] == "test"]
    rows, fires = [], {}
    for target in list(FAULTS[exercise]) + ["any_fault"]:
        candidates = cv[(cv["detector"] == target) & cv["model"].isin(list(make_models()))]   # the 6 real models only
        choice = candidates.sort_values("auroc").iloc[-1]["model"]
        m = make_models()[choice].fit(train[columns], train[target])
        p = m.predict_proba(test[columns])[:, 1]
        if target != "any_fault":
            fires[target] = p > 0.5
        y = test[target].to_numpy()
        rows.append({"detector": target, "model": choice, "positives": int(y.sum()), "clips": len(test), **scores(y, p),
                     "majority_macro_f1": scores(y, np.full(len(y), train[target].mean()))["macro_f1"]})
    y = test["any_fault"].to_numpy()
    verdict = np.any(np.stack(list(fires.values())), axis=0).astype(float)    # "correct" only if no detector fires
    rows.append({"detector": "any_fault", "model": "combined detectors", "positives": int(y.sum()), "clips": len(test),
                 **scores(y, verdict)})
    return pd.DataFrame(rows)


def save_detectors(table, columns, exercise):
    """For the live demo: the detectors that PASSED the official test (macro-F1 >= 0.70), refit exactly as in
    test_once (same model, same settings, same train clips), saved to results/qevd_form/<exercise>_detectors.joblib.
    No new scoring happens here, so the spent test split is not used again."""
    test = pd.read_csv(OUT_DIR / f"{exercise}_test.csv")
    passed = test[test["detector"].isin(list(FAULTS[exercise])) & (test["macro_f1"] >= 0.70)]
    train = table[table["split"] == "train"]
    detectors = {}
    for r in passed.itertuples():
        detectors[r.detector] = make_models()[r.model].fit(train[columns], train[r.detector])
        print(f"  {r.detector:18s} {r.model:20s} test macro-F1 {r.macro_f1:.3f}")
    path = OUT_DIR / f"{exercise}_detectors.joblib"
    joblib.dump({"exercise": exercise, "columns": columns, "detectors": detectors,
                 "test_macro_f1": dict(zip(passed["detector"], passed["macro_f1"]))}, path)
    print(f"wrote {path} ({len(detectors)} detectors; the others did not pass on test and are not shown live)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", required=True, choices=list(FAULTS))
    parser.add_argument("--test", action="store_true", help="the ONE final run on the official test split")
    parser.add_argument("--save-detectors", action="store_true",
                        help="refit the detectors that passed on test and save them for demo/form_demo.py")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table, columns = load(args.exercise)
    if args.save_detectors:
        save_detectors(table, columns, args.exercise)
        return

    print("\ngroup 5-fold cross-validation on the official TRAIN clips (bar: macro-F1 >= 0.70)")
    cv = cross_validate(table, columns, args.exercise)
    cv.round(3).to_csv(OUT_DIR / f"{args.exercise}_cv.csv", index=False)
    print(f"\nwrote {OUT_DIR}/{args.exercise}_cv.csv")
    weights = explain(table, columns, args.exercise)
    with open(OUT_DIR / f"{args.exercise}_weights.json", "w") as f:
        json.dump(weights, f, indent=2)
    print("\nlogistic regression, 5 largest weights per detector (+ = pushes towards the fault):")
    for target, w in weights.items():
        print(f"  {target:18s} {w}")

    if args.test:
        test = test_once(table, columns, args.exercise, cv)
        test.round(3).to_csv(OUT_DIR / f"{args.exercise}_test.csv", index=False)
        print("\nOFFICIAL TEST (run once):\n" + test.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
