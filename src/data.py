"""Subject-wise train/val/test splits and the PyTorch Dataset of keypoint windows.

Usage (write the fixed split once; every experiment then reads data/splits.json):
    python -m src.data --out data/splits.json --seed 0      (after python -m src.dedupe)

Why split by SUBJECT: one person's reps look almost the same, and windows from one video overlap.
If the same person were in train and test, the model could recognize the person instead of the exercise,
and test accuracy would be inflated. So every subject is in exactly one split.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocess import WINDOW_STRIDE, WINDOW_T, angle_features, mirror, prepare, resample, window_starts

EXERCISES = ["abs", "back", "bicep_curl", "push_up", "shoulder", "squat", "tricep"]  # class index = position
FORM_LABELS = ["good", "bad"]                                                       # good = 0, bad = 1
VIEWS = ["front", "side", "diagonal"]

# augmentation strength (training only)
JITTER_STD = 0.01           # Gaussian noise, in torso lengths (the torso is 1.0 after normalize)
STRETCH_RANGE = (0.8, 1.2)  # play the window up to 20% slower or faster
MIRROR_PROB = 0.5


def make_splits(index, seed=0, n_val=4, n_test=4):
    """Subject-wise split: 26 subjects -> 18 train / 4 val / 4 test (about 70 / 15 / 15).

    24 subjects did all 7 exercises; 2 did only some (subject 25: only tricep; 26: no back or push-up).
    The 2 incomplete subjects always go to train, so val and test are 4 complete people each and are
    equally informative. The 24 complete subjects are shuffled with a fixed seed and cut into
    test / val / rest-to-train. Afterwards we check that every exercise x label appears in every split.
    """
    n_exercises = index["exercise"].nunique()
    done = index.groupby("subject")["exercise"].nunique()            # exercises per subject
    complete = sorted(int(s) for s in done[done == n_exercises].index)
    incomplete = sorted(int(s) for s in done[done < n_exercises].index)
    rng = np.random.default_rng(seed)
    shuffled = [int(s) for s in rng.permutation(complete)]
    splits = {
        "seed": seed,
        "test": sorted(shuffled[:n_test]),
        "val": sorted(shuffled[n_test:n_test + n_val]),
        "train": sorted(shuffled[n_test + n_val:] + incomplete),
    }
    all_classes = set(zip(index["exercise"], index["label"]))
    for name in ["train", "val", "test"]:
        part = index[index["subject"].isin(splits[name])]
        missing = all_classes - set(zip(part["exercise"], part["label"]))
        assert not missing, f"{name} split is missing {missing}; try another seed"
    return splits


def load_index(path="data/index.csv", duplicates="data/duplicates.csv"):
    """The video index WITHOUT the duplicate videos found by src/dedupe.py (all copies are dropped).
    Every experiment uses this, never data/index.csv directly."""
    index = pd.read_csv(path)
    dropped = set(pd.read_csv(duplicates)["video_id"])
    return index[~index["video_id"].isin(dropped)].reset_index(drop=True)


def load_splits(path="data/splits.json"):
    with open(path) as f:
        return json.load(f)


class KeypointDataset(Dataset):
    """One sample = one window of T frames from one video, with that video's label.

    task="exercise": label = index into EXERCISES (7 classes)
    task="form":     label = 0 for good, 1 for bad (2 classes, all exercises together)

    All videos of the chosen subjects and views are preprocessed in __init__ (about 1 s for all 1,042).
    We keep each video's (F, 99) features once, plus a list of (video number, start frame) for every
    window, so overlapping windows don't copy the data. __getitem__ cuts the window out on demand.
    """

    def __init__(self, index, subjects, task, views=VIEWS, augment=False, T=WINDOW_T,
                 stride=WINDOW_STRIDE, keypoints_dir="data/keypoints", seed=0, features="coords"):
        assert task in ("exercise", "form")
        assert features in ("coords", "coords+angles")
        self.task = task
        self.features = features
        self.n_features = 99 if features == "coords" else 99 + 8   # input size D for the model
        self.augment = augment
        self.T = T
        self.rng = np.random.default_rng(seed)  # augmentation randomness, fixed so runs are reproducible

        rows = index[index["subject"].isin(subjects) & index["view"].isin(views)]
        self.videos = []      # list of (F, 99) float32 arrays
        self.video_info = []  # one dict per video: video_id, subject, exercise, label, view
        self.samples = []     # one (video number, start frame) per window
        for row in rows.itertuples():
            keypoints = np.load(f"{keypoints_dir}/{row.video_id}.npy")    # (F, 33, 4)
            features = prepare(keypoints, row.width, row.height)          # (F, 99)
            v = len(self.videos)
            self.videos.append(features)
            self.video_info.append({"video_id": row.video_id, "subject": row.subject,
                                    "exercise": row.exercise, "label": row.label, "view": row.view})
            for start in window_starts(len(features), T, stride):
                self.samples.append((v, start))

        if task == "exercise":
            self.video_labels = [EXERCISES.index(info["exercise"]) for info in self.video_info]
            self.n_classes = len(EXERCISES)
        else:
            self.video_labels = [FORM_LABELS.index(info["label"]) for info in self.video_info]
            self.n_classes = len(FORM_LABELS)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        v, start = self.samples[i]
        seq = self.videos[v]                                     # (F, 99)
        F = len(seq)

        length = self.T                                          # how many video frames to read
        if self.augment:
            # time-stretch: read 0.8T..1.2T frames, then resample them to T = a faster or slower rep
            length = int(round(self.T * self.rng.uniform(*STRETCH_RANGE)))
        if F <= length:
            clip = seq                                           # short video: use all of it
        else:
            start = min(start, F - length)                       # a longer read must still fit
            clip = seq[start:start + length]                     # (length, 99)
        window = clip if len(clip) == self.T else resample(clip, self.T)  # (T, 99)

        if self.augment:
            if self.rng.random() < MIRROR_PROB:
                window = mirror(window)                          # swap left <-> right
            window = window + self.rng.normal(0, JITTER_STD, size=window.shape)  # small noise
        if self.features == "coords+angles":
            # angles are computed AFTER augmentation, so a mirrored window gets mirrored angles
            window = np.concatenate([window, angle_features(window)], axis=1)  # (T, 99) -> (T, 107)

        x = torch.tensor(window, dtype=torch.float32)            # (T, D), D = 99 or 107
        y = torch.tensor(self.video_labels[v], dtype=torch.long)  # () class index
        return x, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/splits.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    index = load_index()  # without duplicate videos (src/dedupe.py)
    splits = make_splits(index, seed=args.seed)
    with open(args.out, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"wrote {args.out} (seed {args.seed})")
    for name in ["train", "val", "test"]:
        part = index[index["subject"].isin(splits[name])]
        n_windows = len(KeypointDataset(index, splits[name], task="exercise"))
        print(f"  {name:5s}: {len(splits[name]):2d} subjects {splits[name]} | "
              f"{len(part):4d} videos | {n_windows:5d} windows | "
              f"good/bad {(part.label == 'good').sum()}/{(part.label == 'bad').sum()} | "
              f"views {part.view.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
