"""Train one model from one YAML config.

Usage:
    python -m src.train --config configs/exercise_gru.yaml
    python -m src.train --config configs/exercise_gru.yaml --seed 1    -> run name gets a suffix: exercise_gru_s1

Optional config fields:
    exercise: squat                 keep only that exercise's videos (squat-only form runs)
    views: [side]                   use only these camera views, for training AND validation
    train_views / eval_views        cross-view test: e.g. train on [front, diagonal], validate on [side]
    features: coords+angles         add 8 joint angles per frame to the 99 coordinates (M10 ablation)

Writes to results/<run_name>/:
    config.yaml   copy of the config that produced this run
    metrics.csv   one row per epoch: train and val loss, accuracy, macro-F1, learning rate
    best.pt       weights from the epoch with the best VAL macro-F1 (the test split is never touched here)

Metrics here are per WINDOW (4 s clips). Per-video results come later in evaluate.py.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from src.data import VIEWS, KeypointDataset, load_index, load_splits
from src.models import MLP, GRUClassifier, TCNClassifier, TransformerClassifier, count_parameters
from src.utils import CSVLogger, get_device, set_seed


def build_model(cfg, input_dim, num_classes):
    """cfg["model"] = {"name": "mlp" | "gru" | "lstm" | "transformer" | "cnn", plus that model's sizes}."""
    m = dict(cfg["model"])
    name = m.pop("name")
    if name == "mlp":
        return MLP(input_dim, num_classes, **m)
    if name in ("gru", "lstm"):
        return GRUClassifier(input_dim, num_classes, cell=name, **m)
    if name == "transformer":
        return TransformerClassifier(input_dim, num_classes, **m)
    if name == "cnn":
        return TCNClassifier(input_dim, num_classes, **m)
    raise ValueError(f"unknown model {name}")


def class_weights(labels, num_classes):
    """Inverse-frequency weights, w_c = N / (C * N_c): a rare class counts more in the loss,
    and a perfectly balanced dataset gets weight 1 for every class."""
    counts = np.bincount(labels, minlength=num_classes)
    return torch.tensor(len(labels) / (num_classes * counts), dtype=torch.float32)


def run_epoch(model, loader, loss_fn, device, optimizer=None, grad_clip=None):
    """One pass over the loader. With an optimizer it trains; without one it only evaluates.
    Returns mean loss, accuracy and macro-F1 over all windows."""
    training = optimizer is not None
    model.train() if training else model.eval()  # turns dropout on (train) or off (eval)
    total_loss, all_preds, all_labels = 0.0, [], []
    with torch.set_grad_enabled(training):       # no gradient bookkeeping during evaluation
        for x, y in loader:                      # x: (B, T, 99), y: (B,)
            x, y = x.to(device), y.to(device)
            logits = model(x)                    # (B, C) raw scores, no softmax
            loss = loss_fn(logits, y)            # CrossEntropyLoss applies log-softmax itself
            if training:
                optimizer.zero_grad()            # clear gradients from the previous step
                loss.backward()                  # backprop: compute d(loss)/d(weight) for every weight
                if grad_clip is not None:
                    # rescale the whole gradient if its norm is above grad_clip (exploding RNN gradients)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()                 # Adam update
            total_loss += loss.item() * len(y)
            all_preds.append(logits.argmax(dim=1).cpu())
            all_labels.append(y.cpu())
    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    return {
        "loss": total_loss / len(labels),
        "acc": float((preds == labels).mean()),
        # macro-F1 = the plain average of per-class F1, so every class counts equally
        "f1": float(f1_score(labels, preds, average="macro")),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None, help="override the config's seed (adds _s<seed> to the name)")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["run_name"] = f"{cfg['run_name']}_s{args.seed}"

    set_seed(cfg["seed"])
    device = get_device()
    out = Path("results") / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:   # the config actually used (after any --seed override)
        yaml.safe_dump(cfg, f, sort_keys=False)

    # data: training windows get augmentation, validation windows never do
    index = load_index()  # without duplicate videos
    if cfg.get("exercise"):                                   # e.g. squat-only form model
        index = index[index["exercise"] == cfg["exercise"]]
    splits = load_splits("data/splits.json")
    views = cfg.get("views", VIEWS)
    train_views = cfg.get("train_views", views)
    eval_views = cfg.get("eval_views", views)
    features = cfg.get("features", "coords")
    train_set = KeypointDataset(index, splits["train"], cfg["task"], views=train_views, augment=cfg["augment"],
                                seed=cfg["seed"], features=features)
    val_set = KeypointDataset(index, splits["val"], cfg["task"], views=eval_views, augment=False, features=features)
    # num_workers=0: the dataset's augmentation uses its own seeded RNG, and worker processes
    # would each get a copy of it (repeating the same "random" augmentations)
    generator = torch.Generator().manual_seed(cfg["seed"])  # fixes the shuffle order
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False)

    num_classes = train_set.n_classes
    model = build_model(cfg, input_dim=train_set.n_features, num_classes=num_classes).to(device)

    train_labels = np.array([train_set.video_labels[v] for v, _ in train_set.samples])  # one per window
    val_labels = np.array([val_set.video_labels[v] for v, _ in val_set.samples])
    majority = np.bincount(val_labels).max() / len(val_labels)
    print(f"train views {train_views} -> val views {eval_views} | features {features} ({train_set.n_features})")
    print(f"run {cfg['run_name']} | task {cfg['task']} | model {cfg['model']['name']} "
          f"({count_parameters(model):,} params) | device {device}")
    print(f"windows: train {len(train_set)}, val {len(val_set)} | train windows per class "
          f"{np.bincount(train_labels, minlength=num_classes).tolist()} | "
          f"val majority-class accuracy {majority:.3f}")

    # objective: cross-entropy (= maximum likelihood for a categorical output), optionally class-weighted
    weight = class_weights(train_labels, num_classes).to(device) if cfg["class_weights"] else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    # Adam with weight decay (an L2 penalty on the weights), and a cosine schedule that lowers the
    # learning rate from lr to ~0 over the run: lr_e = lr/2 * (1 + cos(pi * e / epochs))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    logger = CSVLogger(out / "metrics.csv")
    best_f1 = -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_m = run_epoch(model, train_loader, loss_fn, device, optimizer, cfg["grad_clip"])
        val_m = run_epoch(model, val_loader, loss_fn, device)
        scheduler.step()  # once per epoch
        logger.log({"epoch": epoch, "lr": lr,
                    **{f"train_{k}": v for k, v in train_m.items()},
                    **{f"val_{k}": v for k, v in val_m.items()}})
        marker = ""
        if val_m["f1"] > best_f1:  # model selection on VAL macro-F1 only
            best_f1 = val_m["f1"]
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_f1": best_f1},
                       out / "best.pt")
            marker = " *best"
        print(f"epoch {epoch:3d} | lr {lr:.2e} | train loss {train_m['loss']:.3f} acc {train_m['acc']:.3f} "
              f"f1 {train_m['f1']:.3f} | val loss {val_m['loss']:.3f} acc {val_m['acc']:.3f} "
              f"f1 {val_m['f1']:.3f} | {time.time() - start:.1f}s{marker}")
    print(f"best val macro-F1 {best_f1:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
