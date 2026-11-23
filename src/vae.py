"""Sequence VAE form checker (M16; an EXTENSION: VAEs are week 10 of the course).

Idea: train a VAE only on GOOD form of one exercise. It learns to rebuild good skeleton sequences. A sequence that
looks unlike the good ones rebuilds badly, so the reconstruction error is a "how far from good form" score, and the
error per joint says WHERE. Nobody has to define what "bad" means (Mendeley's "bad" mixes different faults).

Usage:
    python -m src.vae --exercise squat --seeds 0 1 2        # Mendeley, val people -> results/vae/squat_summary.csv
    python -m src.vae --exercise push_up --seeds 0 1 2

Shapes: x is (B, T, D) = (batch, 60 frames, 99 = 33 landmarks * 3), the same input as the classifiers.

The loss is the (negative) ELBO of a VAE with a Gaussian decoder:
    loss = sum of squared reconstruction errors  +  beta * KL( q(z|x) || N(0, I) )
    KL = -1/2 * sum_j (1 + logvar_j - mu_j^2 - exp(logvar_j))      (closed form for two Gaussians)
The encoder outputs mu and logvar; z = mu + exp(logvar / 2) * eps with eps ~ N(0, I) (the reparameterization trick,
so gradients flow through the sampling).

Evaluation (val people only; the test split is spent): AUROC of "bad vs good" using the reconstruction error as the
score, per window and per video (mean score of a video's windows). AUROC does not need a threshold. The macro-F1 uses
the 95th percentile of the TRAINING good windows' scores as threshold, which is optimistic for the good class
(training windows are rebuilt better than unseen ones), so it over-flags: read it together with the false-alarm rate.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from src.data import VIEWS, KeypointDataset, load_index, load_splits
from src.utils import get_device, set_seed

OUT_DIR = Path("results/vae")


class SeqVAE(nn.Module):
    """GRU encoder -> (mu, logvar) of size `latent` -> GRU decoder -> (B, T, D)."""

    def __init__(self, input_dim=99, hidden=128, latent=16):
        super().__init__()
        self.encoder = nn.GRU(input_dim, hidden, batch_first=True)    # reads the T frames in order
        self.to_mu = nn.Linear(hidden, latent)                        # (B, H) -> (B, latent)
        self.to_logvar = nn.Linear(hidden, latent)                    # (B, H) -> (B, latent)
        self.from_z = nn.Linear(latent, hidden)                       # (B, latent) -> (B, H)
        self.decoder = nn.GRU(hidden, hidden, batch_first=True)       # unrolls T steps from the latent code
        self.out = nn.Linear(hidden, input_dim)                       # (B, T, H) -> (B, T, D)

    def encode(self, x):                          # x: (B, T, D)
        _, h = self.encoder(x)                    # h: (1, B, H) hidden state after the last frame
        h = h[-1]                                 # (B, H)
        return self.to_mu(h), self.to_logvar(h)   # (B, latent), (B, latent)

    def reparameterize(self, mu, logvar):
        eps = torch.randn_like(mu)                # (B, latent) noise from N(0, I)
        return mu + torch.exp(0.5 * logvar) * eps  # (B, latent) a sample from N(mu, sigma^2)

    def decode(self, z, T):                       # z: (B, latent)
        h0 = torch.tanh(self.from_z(z))           # (B, H)
        steps = h0[:, None, :].expand(-1, T, -1)  # (B, H) -> (B, T, H) the same code is fed at every step
        out, _ = self.decoder(steps)              # (B, T, H)
        return self.out(out)                      # (B, T, D)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu   # no sampling noise when scoring
        return self.decode(z, x.shape[1]), mu, logvar


def vae_loss(recon, x, mu, logvar, beta=1.0):
    """-> (loss, reconstruction part, KL part), each averaged over the batch."""
    rec = ((recon - x) ** 2).sum(dim=(1, 2))                              # (B,) squared error summed over T and D
    kl = -0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)).sum(dim=1)     # (B,) closed-form KL per sample
    return (rec + beta * kl).mean(), rec.mean(), kl.mean()


def scores(model, loader, device):
    """Reconstruction error per window: mean squared error over (T, D). -> (N,) numpy. Higher = less like good form."""
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            recon, _, _ = model(x)                                        # uses mu, no sampling
            out.append(((recon - x) ** 2).mean(dim=(1, 2)).cpu())
    return torch.cat(out).numpy()


def joint_errors(model, x, device):
    """x: (T, D) one window -> (T, 33) squared reconstruction error per frame and landmark (where it deviates)."""
    model.eval()
    with torch.no_grad():
        recon, _, _ = model(x[None].to(device))                           # (1, T, D)
    err = ((recon[0] - x.to(device)) ** 2).reshape(x.shape[0], 33, 3).sum(dim=2)   # (T, 33)
    return err.cpu().numpy()


def train_vae(train_set, seed, device, epochs=30, batch_size=64, lr=1e-3, beta=1.0):
    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator)
    model = SeqVAE(input_dim=train_set.n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        total = rec_total = kl_total = 0.0
        for x, _ in loader:
            x = x.to(device)                                              # (B, 60, 99)
            recon, mu, logvar = model(x)
            loss, rec, kl = vae_loss(recon, x, mu, logvar, beta)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)            # GRUs: clip exploding gradients
            optimizer.step()
            total += loss.item() * len(x)
            rec_total += rec.item() * len(x)
            kl_total += kl.item() * len(x)
        scheduler.step()
        if epoch % 10 == 0 or epoch == 1:
            n = len(train_set)
            print(f"  epoch {epoch:3d} | loss {total / n:8.1f} = reconstruction {rec_total / n:8.1f} + KL {kl_total / n:6.2f}")
    return model   # the LAST epoch: nothing is picked with the val people


def evaluate_mendeley(exercise, seed, device):
    """Train on the good windows of the train people, score every window of the val people."""
    index = load_index()
    index = index[index["exercise"] == exercise]
    splits = load_splits("data/splits.json")
    good = index[index["label"] == "good"]
    train_set = KeypointDataset(good, splits["train"], "form", views=VIEWS, augment=True, seed=seed)
    val_set = KeypointDataset(index, splits["val"], "form", views=VIEWS, augment=False)
    model = train_vae(train_set, seed, device)

    # threshold: 95th percentile of the training good windows' own scores (no augmentation)
    train_plain = KeypointDataset(good, splits["train"], "form", views=VIEWS, augment=False)
    train_scores = scores(model, DataLoader(train_plain, batch_size=256), device)
    threshold = float(np.percentile(train_scores, 95))

    val_scores = scores(model, DataLoader(val_set, batch_size=256), device)                # (N_val,)
    y = np.array([val_set.video_labels[v] for v, _ in val_set.samples])                    # 0 good, 1 bad
    pred = (val_scores > threshold).astype(int)
    row = {"exercise": exercise, "seed": seed, "windows": len(y), "bad_share": float(y.mean()),
           "auroc_window": roc_auc_score(y, val_scores),
           "macro_f1_window": f1_score(y, pred, average="macro"),
           "false_alarm_rate": float(pred[y == 0].mean()),      # good windows flagged
           "bad_caught_rate": float(pred[y == 1].mean())}       # bad windows flagged

    # per video: mean score of its windows
    videos = np.array([v for v, _ in val_set.samples])
    video_ids = np.unique(videos)
    video_score = np.array([val_scores[videos == v].mean() for v in video_ids])
    video_y = np.array([val_set.video_labels[v] for v in video_ids])
    row["videos"] = len(video_ids)
    row["auroc_video"] = roc_auc_score(video_y, video_score)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", required=True, help="a Mendeley exercise, e.g. squat or push_up")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    device = get_device()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        print(f"{args.exercise} seed {seed}")
        rows.append(evaluate_mendeley(args.exercise, seed, device))
        print("  " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in rows[-1].items()))
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / f"{args.exercise}_runs.csv", index=False)
    summary = table.drop(columns=["exercise", "seed"]).agg(["mean", "std"]).T
    summary.to_csv(OUT_DIR / f"{args.exercise}_summary.csv")
    print(f"\n{args.exercise}: mean (std) over {len(rows)} seeds, val people only")
    print(summary.round(3).to_string())
    print(f"wrote {OUT_DIR}/{args.exercise}_runs.csv and _summary.csv")


if __name__ == "__main__":
    main()
