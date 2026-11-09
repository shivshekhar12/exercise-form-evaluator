"""Tests for the splits and the Dataset. They use the real data/index.csv and keypoints, so they are
skipped on a machine where the data has not been downloaded and extracted yet."""
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data import EXERCISES, FORM_LABELS, KeypointDataset, load_index, load_splits, make_splits

pytestmark = pytest.mark.skipif(not Path("data/index.csv").exists() or not Path("data/keypoints").exists(),
                                reason="needs data/index.csv and data/keypoints (run M2 and M3 first)")


@pytest.fixture(scope="module")
def index():
    return load_index()  # without the duplicate videos


@pytest.fixture(scope="module")
def splits(index):
    return make_splits(index, seed=0)


def test_no_subject_in_two_splits(index, splits):
    train, val, test = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(index["subject"])  # and nobody is left out


def test_every_class_in_every_split(index, splits):
    for name in ["train", "val", "test"]:
        part = index[index["subject"].isin(splits[name])]
        assert set(part["exercise"]) == set(EXERCISES)
        assert set(part["label"]) == set(FORM_LABELS)
        assert len(part.groupby(["exercise", "label"])) == len(EXERCISES) * len(FORM_LABELS)


def test_val_and_test_are_complete_subjects(index, splits):
    done = index.groupby("subject")["exercise"].nunique()
    for name in ["val", "test"]:
        assert all(done[s] == len(EXERCISES) for s in splits[name])


def test_split_is_reproducible(index):
    assert make_splits(index, seed=0) == make_splits(index, seed=0)


def test_batch_shape_and_label_range(index, splits):
    for task, n_classes in [("exercise", 7), ("form", 2)]:
        ds = KeypointDataset(index, splits["val"], task=task, views=["front"])
        x, y = next(iter(DataLoader(ds, batch_size=8, shuffle=True)))
        assert x.shape == (8, 60, 99) and x.dtype == torch.float32
        assert y.shape == (8,) and y.dtype == torch.long
        labels = torch.tensor([ds[i][1] for i in range(len(ds))])
        assert labels.min() >= 0 and labels.max() < n_classes
        assert ds.n_classes == n_classes


def test_augmented_window_has_same_shape(index, splits):
    ds = KeypointDataset(index, splits["val"], task="form", views=["side"], augment=True)
    for i in range(0, len(ds), 50):
        x, _ = ds[i]
        assert x.shape == (60, 99) and torch.isfinite(x).all()


def test_view_filter(index, splits):
    ds = KeypointDataset(index, splits["val"], task="exercise", views=["side"])
    assert {info["view"] for info in ds.video_info} == {"side"}


def test_duplicates_are_dropped(index):
    dropped = set(pd.read_csv("data/duplicates.csv")["video_id"])
    assert dropped and not (dropped & set(index["video_id"]))


def test_no_file_twice_and_no_file_across_splits(index):
    """Each kept video file is unique (by MD5), so the same clip can't sit in train and test."""
    hashes = pd.read_csv("data/hashes.csv").set_index("video_id")["md5"]
    kept = hashes[index["video_id"]]
    assert kept.is_unique


def test_saved_split_matches_deduplicated_index(index):
    """data/splits.json must be regenerated after dedupe (same seed -> same result)."""
    assert load_splits("data/splits.json") == make_splits(index, seed=0)
