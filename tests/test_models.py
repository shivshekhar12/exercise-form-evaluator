"""Sanity tests for the four models. They use random tensors, so they need no data and run on the CPU.

The overfit test is the standard "can this pipeline learn at all" check: with dropout off, a model
should memorize 16 samples. If it cannot, there is a bug (wrong shapes, a missing optimizer step, ...).
"""
import pytest
import torch
from torch import nn

from src.models import MLP, GRUClassifier, TCNClassifier, TransformerClassifier

B, T, D, C = 8, 60, 99, 7

# name -> function that builds the model with a given dropout
MODELS = {
    "mlp": lambda p: MLP(D, C, dropout=p),
    "gru": lambda p: GRUClassifier(D, C, dropout=p, cell="gru"),
    "lstm": lambda p: GRUClassifier(D, C, dropout=p, cell="lstm"),
    "transformer": lambda p: TransformerClassifier(D, C, dropout=p),
    "cnn": lambda p: TCNClassifier(D, C, dropout=p),
}


@pytest.mark.parametrize("name", MODELS)
def test_output_shape(name):
    model = MODELS[name](0.3)
    logits = model(torch.randn(B, T, D))
    assert logits.shape == (B, C)


def test_transformer_attention_weights():
    model = TransformerClassifier(D, C, num_heads=4, num_layers=2)
    model.eval()
    logits, attention = model(torch.randn(B, T, D), return_attention=True)
    assert logits.shape == (B, C)
    assert len(attention) == 2                                  # one map per layer
    for weights in attention:
        assert weights.shape == (B, 4, T, T)                    # (B, heads, T, T)
        # each row is a softmax, so it sums to 1
        assert torch.allclose(weights.sum(dim=-1), torch.ones(B, 4, T), atol=1e-5)


def test_transformer_uses_frame_order():
    """With positional encoding, shuffling the frames changes the prediction. Without it, mean pooling
    after self-attention would give exactly the same output (attention treats input as a set)."""
    torch.manual_seed(0)
    model = TransformerClassifier(D, C)
    model.eval()
    x = torch.randn(1, T, D)
    shuffled = x[:, torch.randperm(T)]
    assert not torch.allclose(model(x), model(shuffled), atol=1e-4)


@pytest.mark.parametrize("name", MODELS)
def test_overfit_small_batch(name):
    torch.manual_seed(0)
    model = MODELS[name](0.0)                                   # dropout off: we WANT to memorize
    x = torch.randn(16, T, D)
    y = torch.randint(0, C, (16,))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for step in range(300):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        if loss.item() < 0.01:
            break
    assert loss.item() < 0.05, f"{name} only got the loss down to {loss.item():.3f} in 300 steps"
    assert (model(x).argmax(dim=1) == y).all()
