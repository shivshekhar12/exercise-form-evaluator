"""Sanity tests for the sequence VAE (random tensors, CPU, no data needed)."""
import math

import torch

from src.vae import SeqVAE, vae_loss

B, T, D = 8, 60, 99


def test_output_shapes():
    model = SeqVAE(D, hidden=32, latent=4)
    recon, mu, logvar = model(torch.randn(B, T, D))
    assert recon.shape == (B, T, D)
    assert mu.shape == (B, 4) and logvar.shape == (B, 4)


def test_kl_is_zero_for_the_prior_and_positive_otherwise():
    x, recon = torch.randn(B, T, D), torch.randn(B, T, D)
    _, _, kl = vae_loss(recon, x, torch.zeros(B, 4), torch.zeros(B, 4))     # q = N(0, I) exactly
    assert torch.isclose(kl, torch.tensor(0.0), atol=1e-6)
    _, _, kl = vae_loss(recon, x, torch.ones(B, 4), torch.zeros(B, 4))      # mean moved away from 0
    assert kl > 0


def test_eval_mode_is_deterministic_and_train_mode_samples():
    model = SeqVAE(D, hidden=32, latent=4)
    x = torch.randn(B, T, D)
    model.eval()
    assert torch.equal(model(x)[0], model(x)[0])        # eval: z = mu, no noise
    model.train()
    assert not torch.equal(model(x)[0], model(x)[0])    # train: z is sampled (reparameterization)


def test_learns_structured_sequences():
    """Smooth motion-like data (sines whose frequency differs per sequence) has structure a small latent code can
    capture. Pure random noise has none, so it cannot be used for this test: nothing can be compressed."""
    torch.manual_seed(0)
    model = SeqVAE(D, hidden=64, latent=4)
    t = torch.linspace(0, 2 * math.pi, T)[None, :, None]            # (1, T, 1)
    phase = torch.rand(1, 1, D) * 2 * math.pi                         # fixed per-feature phase
    freq = torch.rand(16, 1, 1) * 2 + 1                               # one frequency per sequence
    x = torch.sin(freq * t + phase)                                   # (16, T, D)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for step in range(300):
        recon, mu, logvar = model(x)
        loss, rec, _ = vae_loss(recon, x, mu, logvar, beta=0.01)
        if first is None:
            first = rec.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert rec.item() < 0.1 * first                      # reconstruction error cut by 90% (it reaches about 99.5%)
