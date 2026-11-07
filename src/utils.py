"""Small helpers shared by train.py and later scripts: seeding, device choice, and a CSV logger."""
import csv
import random

import numpy as np
import torch


def set_seed(seed):
    """Fix every random number generator we use, so a run can be repeated.
    (On MPS a few GPU ops are still slightly nondeterministic, so numbers can differ in the last digits.)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the CUDA and MPS generators


def get_device():
    """Apple GPU (mps) if available, else an NVIDIA GPU (cuda, e.g. Colab), else the CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class CSVLogger:
    """Writes one row of metrics per epoch. The header comes from the keys of the first row."""

    def __init__(self, path):
        self.path = path
        self.fieldnames = None

    def log(self, row):
        if self.fieldnames is None:
            self.fieldnames = list(row.keys())
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, self.fieldnames).writeheader()
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, self.fieldnames).writerow(row)
