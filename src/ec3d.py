"""Task B: squat form checker on EC3D, evaluated leave-one-person-out, plus a feedback sentence per fault.

Usage:
    python -m src.ec3d --report                 # counts per person x label, and the fault measures per label
    python -m src.ec3d --loso --model gru       # 4 folds x 3 seeds -> results/ec3d/
    python -m src.ec3d --loso --model all       # mlp, gru, transformer + the two baselines

Data: EC3D (Zhao et al., ACCV 2022), data/raw/ec3d/data_3D.pickle from
https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises (no license stated: evaluation only,
not redistributed). It is a dict with two numpy arrays:
    labels (29789, 5) strings, one row per frame: exercise, person, label, repetition, frame number
    poses  (29789, 3, 25) floats: x, y, z of the 25 OpenPose BODY_25 joints
What we found when inspecting it (python -m src.ec3d --report shows the numbers):
  - squats: 4 people, labels 1-5 = 132 repetitions (the paper's count) + 9 with a label "10" (only Sena),
    which the paper does not describe -> dropped.
  - one sequence = one repetition, 48-172 frames.
  - the poses are already centered on the mid-hip AND rotated so the torso points along +z in every frame,
    with fixed bone lengths. So "lean from vertical" cannot be measured; only angles between body parts can.

Pickle files can run code when loaded, so we load with a restricted unpickler that only allows the three
numpy names this file uses (checked beforehand with python -m pickletools).
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.baselines import logistic_regression
from src.preprocess import WINDOW_T, joint_angle, resample
from src.train import build_model, run_epoch
from src.utils import get_device, set_seed

DATA_PATH = "data/raw/ec3d/data_3D.pickle"
OUT_DIR = Path("results/ec3d")
PEOPLE = ["Hugues", "Isinsu", "Sena", "Vidit"]
CLASSES = ["correct", "feet_too_wide", "knees_inward", "not_low_enough", "front_bent"]  # EC3D labels 1..5
RAW_LABELS = ["1", "2", "3", "4", "5"]                                                  # "10" is dropped

# the 19 joints the authors use (their dataset.py): BODY_25 joints 0-14, left big toe, left heel, right big toe,
# right heel. Eyes, ears and small toes are left out. Positions in THIS list (0..18) are used below.
JOINTS = list(range(15)) + [19, 21, 22, 24]
NECK, MID_HIP = 1, 8
R_HIP, R_KNEE, R_ANKLE, L_HIP, L_KNEE, L_ANKLE = 9, 10, 11, 12, 13, 14
LEFT_RIGHT_PAIRS = [(2, 5), (3, 6), (4, 7), (9, 12), (10, 13), (11, 14), (15, 17), (16, 18)]
MIRROR_INDEX = np.arange(len(JOINTS))
for a, b in LEFT_RIGHT_PAIRS:
    MIRROR_INDEX[a], MIRROR_INDEX[b] = b, a

# training settings: the model, lr, weight decay, clipping and augmentation come from the Task A configs
# (no tuning on EC3D). Only batch size and epochs change, because EC3D is ~100x smaller: with ~99 training
# reps, batch 64 would give 2 updates per epoch. Fixed before any EC3D result was seen.
BATCH_SIZE = 16
EPOCHS = 150
JITTER_STD = 0.01  # same as Task A, in torso lengths
MIRROR_PROB = 0.5


class SafeUnpickler(pickle.Unpickler):
    """Only rebuilds numpy arrays. Any other object type in the file raises an error instead of running."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        module = module.replace("numpy._core", "numpy.core")   # numpy 2 spells it numpy._core
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        return super().find_class(module.replace("numpy.core", "numpy._core"), name)  # where numpy 2 keeps it


def load_squats(path=DATA_PATH):
    """-> list of dicts, one per repetition: person, label (0..4), rep, poses (F, 19, 3), normalized."""
    with open(path, "rb") as f:
        data = SafeUnpickler(f).load()
    labels = pd.DataFrame(data["labels"], columns=["exercise", "person", "label", "rep", "frame"])
    poses = data["poses"].transpose(0, 2, 1)[:, JOINTS]  # (N, 3, 25) -> (N, 25, 3) -> (N, 19, 3)
    squats = labels[(labels["exercise"] == "SQUAT") & labels["label"].isin(RAW_LABELS)]
    reps = []
    for (person, label, rep), rows in squats.groupby(["person", "label", "rep"], sort=True):
        rows = rows.sort_values("frame", key=lambda s: s.astype(int))
        reps.append({"person": person, "label": RAW_LABELS.index(label), "rep": int(rep),
                     "poses": normalize(poses[rows.index])})
    return reps


def normalize(seq):
    """(F, 19, 3) -> (F, 19, 3): centered on the mid-hip and divided by the 3D torso length, like Mendeley.
    (EC3D is already hip-centered; subtracting again is a no-op that makes the step explicit.)"""
    seq = seq - seq[:, MID_HIP:MID_HIP + 1]                          # (F, 19, 3) - (F, 1, 3)
    torso = np.linalg.norm(seq[:, NECK] - seq[:, MID_HIP], axis=1)    # (F,) neck to mid-hip
    return (seq / torso.mean()).astype(np.float32)


def mirror(seq):
    """(T, 19, 3) -> (T, 19, 3) flipped left <-> right. x is the left-right axis (right shoulder has x < 0)."""
    out = seq[:, MIRROR_INDEX].copy()  # move each joint into its twin's slot
    out[..., 0] *= -1                  # and flip x
    return out


def measures(seq):
    """(F, 19, 3) -> the four numbers the feedback sentences quote (all measured on the actual rep).
    depth:  smallest knee angle (180 = straight leg; correct squats here reach about 55)
    stance: ankle distance / hip width, averaged over the rep
    knees:  knee distance / ankle distance at the bottom (< 1 = knees closer together than the feet)
    fold:   hip angle minus knee angle at the bottom (the front-bent reps are far from 0)"""
    knee = (joint_angle(seq, R_HIP, R_KNEE, R_ANKLE) + joint_angle(seq, L_HIP, L_KNEE, L_ANKLE)) / 2  # (F,)
    hip = (joint_angle(seq, NECK, R_HIP, R_KNEE) + joint_angle(seq, NECK, L_HIP, L_KNEE)) / 2         # (F,)
    hip_width = np.linalg.norm(seq[:, R_HIP] - seq[:, L_HIP], axis=1)
    ankle_dist = np.linalg.norm(seq[:, R_ANKLE] - seq[:, L_ANKLE], axis=1)
    knee_dist = np.linalg.norm(seq[:, R_KNEE] - seq[:, L_KNEE], axis=1)
    bottom = knee.argmin()
    return {"depth": float(knee[bottom]), "stance": float((ankle_dist / hip_width).mean()),
            "knees": float(knee_dist[bottom] / ankle_dist[bottom]), "fold": float(hip[bottom] - knee[bottom])}


def feedback(label, m):
    """One sentence per predicted label, quoting the measured value (m = measures(rep))."""
    if label == "correct":
        return f"Good squat: knees bent to {m['depth']:.0f} degrees, feet {m['stance']:.1f}x hip width."
    if label == "feet_too_wide":
        return f"Your feet are too wide ({m['stance']:.1f}x hip width). Bring them in to about shoulder width."
    if label == "knees_inward":
        if m["knees"] >= 1.0:  # the measurement disagrees with the model: knees were at least as wide as the feet
            return (f"The model flags knees caving in, but your knees stayed {m['knees']:.0%} of your ankle "
                    "distance apart, so this may be a false alarm. Keep pushing them out over your toes.")
        return (f"Your knees cave in at the bottom (only {m['knees']:.0%} of the distance between your ankles). "
                "Push them out over your toes.")
    if label == "not_low_enough":
        return (f"Go lower: your knees only bent to {m['depth']:.0f} degrees. "
                "Aim for thighs at least parallel to the floor.")
    if label == "front_bent":
        return (f"Your upper body bent forward (hip and knee angles differ by {abs(m['fold']):.0f} degrees at the "
                "bottom). Keep your chest up and your back straight.")
    raise ValueError(label)


class RepDataset(Dataset):
    """One sample = one repetition resampled to T frames, flattened to (T, 57). Training-only augmentation:
    mirror (with the left/right swap) and Gaussian jitter. Time-stretch is not needed: every rep is
    resampled to T anyway, so speed differences are already removed."""

    def __init__(self, reps, augment=False, T=WINDOW_T, seed=0):
        self.x = [resample(r["poses"], T) for r in reps]  # list of (T, 19, 3)
        self.y = [r["label"] for r in reps]
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        seq = self.x[i]                                                       # (T, 19, 3)
        if self.augment:
            if self.rng.random() < MIRROR_PROB:
                seq = mirror(seq)
            seq = seq + self.rng.normal(0, JITTER_STD, size=seq.shape)
        x = torch.tensor(seq.reshape(len(seq), -1), dtype=torch.float32)     # (T, 19, 3) -> (T, 57)
        return x, torch.tensor(self.y[i], dtype=torch.long)


def load_config(model_name):
    with open(f"configs/exercise_{model_name}.yaml") as f:
        return yaml.safe_load(f)                             # Task A settings, unchanged


def fit_model(model_name, train_reps, seed, device):
    """Train one model on the given reps for EPOCHS epochs. No validation person: the LAST epoch's model is used,
    so nothing is picked with held-out data. Returns (trained model in eval mode, train accuracy of the last epoch)."""
    cfg = load_config(model_name)
    set_seed(seed)
    train_set = RepDataset(train_reps, augment=cfg["augment"], seed=seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, generator=generator)

    model = build_model(cfg, input_dim=len(JOINTS) * 3, num_classes=len(CLASSES)).to(device)
    loss_fn = nn.CrossEntropyLoss()                          # 5 labels, roughly balanced (see --report)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    for _ in range(EPOCHS):
        train_m = run_epoch(model, train_loader, loss_fn, device, optimizer, cfg["grad_clip"])
        scheduler.step()
    model.eval()
    return model, train_m["acc"]


def predict_logits(model, reps, device):
    """(n_reps, 5) raw scores, one row per rep. model must already be in eval mode."""
    loader = DataLoader(RepDataset(reps), batch_size=256, shuffle=False)
    with torch.no_grad():
        return torch.cat([model(x.to(device)).cpu() for x, _ in loader])


def load_or_fit(model_name, train_reps, tag, seed=0, device=None):
    """The model for the demo: loads results/ec3d/checkpoints/<model>_<tag>.pt if it exists, else trains it
    (about a minute) and saves it, so the second run starts at once. tag = 'all' or 'minus_<person>'."""
    device = device or get_device()
    path = OUT_DIR / "checkpoints" / f"{model_name}_{tag}.pt"
    if path.exists():
        model = build_model(load_config(model_name), input_dim=len(JOINTS) * 3, num_classes=len(CLASSES))
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model.to(device).eval()
    print(f"training {model_name} on {len(train_reps)} reps ({tag}); saved afterwards to {path}")
    model, _ = fit_model(model_name, train_reps, seed, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def train_fold(model_name, train_reps, test_reps, seed, device):
    """Train on 3 people, predict the 4th. Returns test predictions (one per rep) and the last train accuracy."""
    model, train_acc = fit_model(model_name, train_reps, seed, device)
    logits = predict_logits(model, test_reps, device)        # (n_test, 5)
    return logits.argmax(dim=1).numpy(), train_acc


def scores(y_true, y_pred):
    """Per-label accuracy (= recall of each label; the paper's metric is their mean), plus macro-F1."""
    per_label = [float((y_pred[y_true == c] == c).mean()) for c in range(len(CLASSES))]
    return {"accuracy": float((y_pred == y_true).mean()), "mean_label_acc": float(np.mean(per_label)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(len(CLASSES))))),
            **{f"acc_{name}": a for name, a in zip(CLASSES, per_label)}}


def report(reps):
    table = pd.DataFrame([{"person": r["person"], "label": CLASSES[r["label"]], "frames": len(r["poses"]),
                           **measures(r["poses"])} for r in reps])
    print(f"{len(table)} squat repetitions (label '10' dropped), {table.frames.min()}-{table.frames.max()} "
          f"frames each, median {table.frames.median():.0f}\n")
    counts = pd.crosstab(table.person, table.label)[CLASSES]
    counts.loc["total"] = counts.sum()
    print(counts.to_string(), "\n")
    print("fault measures, median per label (correct = the reference):")
    print(table.groupby("label")[["depth", "stance", "knees", "fold"]].median().loc[CLASSES].round(2).to_string())
    print("\nsame, per person (each fault should differ from 'correct' for every person):")
    per_person = table.groupby(["label", "person"])[["depth", "stance", "knees", "fold"]].median().round(2)
    print(per_person.unstack("person").loc[CLASSES].to_string())


def loso(reps, model_names, seeds):
    """Leave-one-person-out: 4 folds. Every rep is predicted exactly once per seed, by a model that never saw
    that person. Results are pooled over the 4 folds (132 predictions), then averaged over seeds."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    y_all = np.array([r["label"] for r in reps])
    person_all = np.array([r["person"] for r in reps])
    feats = np.array([list(measures(r["poses"]).values()) for r in reps])  # (132, 4) for the baselines

    rows, preds = [], {}
    for name in ["majority", "logreg_measures"] + model_names:
        for seed in (seeds if name in model_names else [0]):   # the baselines are deterministic
            y_pred = np.zeros_like(y_all)
            for person in PEOPLE:
                test = person_all == person
                train_reps = [r for r, t in zip(reps, test) if not t]
                test_reps = [r for r, t in zip(reps, test) if t]
                if name == "majority":
                    y_pred[test] = np.bincount(y_all[~test]).argmax()
                    train_acc = np.nan
                elif name == "logreg_measures":
                    y_pred[test] = logistic_regression(feats[~test], y_all[~test], feats[test])
                    train_acc = np.nan
                else:
                    y_pred[test], train_acc = train_fold(name, train_reps, test_reps, seed, device)
                fold = scores(y_all[test], y_pred[test])
                rows.append({"model": name, "seed": seed, "held_out": person, "train_acc_last": train_acc, **fold})
                print(f"{name:16s} seed {seed} | held out {person:7s} | acc {fold['accuracy']:.3f} "
                      f"mean label acc {fold['mean_label_acc']:.3f} macro-F1 {fold['macro_f1']:.3f}")
            rows.append({"model": name, "seed": seed, "held_out": "all (pooled)", **scores(y_all, y_pred)})
            preds[(name, seed)] = y_pred

    folds = pd.DataFrame(rows)
    folds.to_csv(OUT_DIR / "folds.csv", index=False)
    pooled = folds[folds.held_out == "all (pooled)"]
    metric_cols = ["accuracy", "mean_label_acc", "macro_f1"] + [f"acc_{c}" for c in CLASSES]
    summary = pooled.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.insert(0, "runs", pooled.groupby("model", sort=False).size())
    summary.to_csv(OUT_DIR / "summary.csv")
    print("\npooled over the 4 held-out people, mean (std) over seeds:")
    print(summary[["runs", "accuracy_mean", "mean_label_acc_mean", "mean_label_acc_std", "macro_f1_mean",
                   "macro_f1_std"]].round(3).to_string())
    vidit = folds[folds.held_out == "Vidit"].groupby("model", sort=False)["mean_label_acc"].mean()
    print("\nheld-out Vidit only (the paper's test person; paper's squat model: 0.894 mean label accuracy):")
    print(vidit.round(3).to_string())

    # confusion matrices summed over the 4 folds and all seeds, and one feedback sentence per rep (seed 0)
    for name in model_names:
        cm = sum(confusion_matrix(y_all, preds[(name, s)], labels=list(range(len(CLASSES)))) for s in seeds)
        pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES]).to_csv(
            OUT_DIR / f"confusion_{name}.csv")
        print(f"\n{name} confusion matrix (rows = true, columns = predicted; summed over folds and seeds):")
        print(pd.DataFrame(cm, index=CLASSES, columns=[c[:8] for c in CLASSES]).to_string())
        examples = [{"person": r["person"], "rep": r["rep"], "true": CLASSES[r["label"]],
                     "predicted": CLASSES[p], "feedback": feedback(CLASSES[p], measures(r["poses"]))}
                    for r, p in zip(reps, preds[(name, seeds[0])])]
        pd.DataFrame(examples).to_csv(OUT_DIR / f"feedback_{name}.csv", index=False)
    print(f"\nwrote {OUT_DIR}/folds.csv, summary.csv, confusion_<model>.csv, feedback_<model>.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="counts and fault measures")
    parser.add_argument("--loso", action="store_true", help="leave-one-person-out training and evaluation")
    parser.add_argument("--model", default="gru", choices=["mlp", "gru", "transformer", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    reps = load_squats()
    if args.report:
        report(reps)
    if args.loso:
        names = ["mlp", "gru", "transformer"] if args.model == "all" else [args.model]
        loso(reps, names, args.seeds)


if __name__ == "__main__":
    main()
