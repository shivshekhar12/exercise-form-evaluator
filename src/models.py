"""The three classifiers we compare. Every one maps a window of keypoints to class logits.

Input:  x of shape (B, T, D)  B = batch size, T = frames per window (60), D = 33 landmarks * 3 = 99
Output: logits of shape (B, C) C = 7 exercises (task A) or 2 form labels (task B)

The models return RAW logits (no softmax): nn.CrossEntropyLoss applies log-softmax itself.

1. MLP                   (lecture 3) ignores frame order: it only sees the mean and max of each feature.
2. GRUClassifier         (lecture 6) reads the frames in order and keeps a hidden state. Also does LSTM.
3. TransformerClassifier (lecture 7) self-attention over all frames at once, plus positional encoding.
4. TCNClassifier         (lectures 4-5, added M13b) 1D convolutions over time, BatchNorm, residual blocks.
"""
import math

import torch
from torch import nn


class MLP(nn.Module):
    """Baseline: pool over time, then a 2-hidden-layer MLP.

    Pooling throws away the ORDER of frames, so this model cannot tell "going down" from "going up".
    It only knows which poses appear in the window and how far each feature reaches (the max).
    If it does almost as well as the sequence models, the order of frames is not adding much.
    """

    def __init__(self, input_dim=99, num_classes=7, hidden=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * input_dim, hidden),  # (B, 2D) -> (B, H)   2D because mean and max are concatenated
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),         # (B, H) -> (B, H)
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),    # (B, H) -> (B, C)
        )

    def forward(self, x):                      # x: (B, T, D)
        mean = x.mean(dim=1)                   # (B, T, D) -> (B, D)  average over frames
        peak = x.max(dim=1).values             # (B, T, D) -> (B, D)  largest value over frames
        pooled = torch.cat([mean, peak], dim=1)  # (B, 2D)
        return self.net(pooled)                # (B, C)


class GRUClassifier(nn.Module):
    """Recurrent model: a GRU (or LSTM) reads the 60 frames one by one; the final hidden state
    summarizes the whole window and a linear layer turns it into class logits.

    GRU (lecture 6):  H_t = Z_t * H_{t-1} + (1 - Z_t) * H~_t   the update gate Z_t is a shortcut through
    time, so gradients do not vanish over 60 steps as easily as in a vanilla RNN.
    """

    def __init__(self, input_dim=99, num_classes=7, hidden=128, num_layers=2, dropout=0.3, cell="gru"):
        super().__init__()
        rnn_class = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        # batch_first=True: input is (B, T, D) instead of PyTorch's default (T, B, D).
        # dropout here is applied between stacked layers (only matters when num_layers > 1).
        self.rnn = rnn_class(input_dim, hidden, num_layers=num_layers, batch_first=True,
                             dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)  # (B, H) -> (B, C)

    def forward(self, x):                      # x: (B, T, D)
        outputs, h_n = self.rnn(x)             # outputs: (B, T, H) hidden state at every frame
        if isinstance(h_n, tuple):             # LSTM returns (h_n, c_n); only h is visible outside the cell
            h_n = h_n[0]
        # h_n: (num_layers, B, H), the hidden state after the LAST frame, one per stacked layer
        last = h_n[-1]                         # (num_layers, B, H) -> (B, H)  top layer
        return self.head(self.dropout(last))   # (B, H) -> (B, C)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (lecture 7): adds P to X so the model knows which frame is which.

    P[t, 2j] = sin(t * w_j),  P[t, 2j+1] = cos(t * w_j),  w_j = 1 / 10000^(2j / d)
    Without it, self-attention treats the 60 frames as an unordered set (permutation equivariance).
    """

    def __init__(self, d_model, max_len=500):
        super().__init__()
        t = torch.arange(max_len).unsqueeze(1)                               # (max_len, 1) frame index
        w = 1.0 / (10000 ** (torch.arange(0, d_model, 2) / d_model))         # (d/2,) one frequency per pair
        P = torch.zeros(max_len, d_model)                                    # (max_len, d)
        P[:, 0::2] = torch.sin(t * w)                                        # even dims
        P[:, 1::2] = torch.cos(t * w)                                        # odd dims
        # a buffer is saved with the model and moved by .to(device), but it is not a trained parameter
        self.register_buffer("P", P)

    def forward(self, x):                      # x: (B, T, d)
        T = x.shape[1]
        return x + self.P[:T]                  # (B, T, d) + (T, d) -> (B, T, d)  broadcast over the batch


class EncoderLayer(nn.Module):
    """One transformer encoder block, written out so it can return the attention weights.

    Same block as lecture 7 (post-norm, as in the original Transformer):
        x = LayerNorm(x + MultiHeadAttention(x, x, x))
        x = LayerNorm(x + FFN(x))
    nn.TransformerEncoderLayer computes the same thing but does not hand back the attention weights.
    """

    def __init__(self, d_model=64, num_heads=4, ff_dim=128, dropout=0.1):
        super().__init__()
        # self-attention: queries, keys and values all come from x. Each head has d_model / num_heads dims.
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),        # (B, T, d) -> (B, T, ff)  applied to every frame separately
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),        # (B, T, ff) -> (B, T, d)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                      # x: (B, T, d)
        # average_attn_weights=False keeps one T x T map per head instead of averaging them
        attn_out, weights = self.attn(x, x, x, need_weights=True, average_attn_weights=False)
        # attn_out: (B, T, d)   weights: (B, heads, T, T), row t = how much frame t looks at every frame
        x = self.norm1(x + self.dropout(attn_out))      # residual + LayerNorm, (B, T, d)
        x = self.norm2(x + self.dropout(self.ff(x)))    # residual + LayerNorm, (B, T, d)
        return x, weights


class TransformerClassifier(nn.Module):
    """Linear embedding + positional encoding -> 2 encoder layers -> mean over frames -> linear head.

    forward(x) returns logits like the other models. forward(x, return_attention=True) also returns a
    list with one (B, heads, T, T) attention tensor per layer, for the attention plots (M12).
    """

    def __init__(self, input_dim=99, num_classes=7, d_model=64, num_heads=4, num_layers=2,
                 ff_dim=128, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(input_dim, d_model)     # (B, T, D) -> (B, T, d)  per-frame embedding
        self.pos = PositionalEncoding(d_model)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, ff_dim, dropout) for _ in range(num_layers)])
        self.head = nn.Linear(d_model, num_classes)    # (B, d) -> (B, C)

    def forward(self, x, return_attention=False):      # x: (B, T, D)
        h = self.pos(self.embed(x))                    # (B, T, D) -> (B, T, d)
        attention = []
        for layer in self.layers:
            h, weights = layer(h)                      # (B, T, d), (B, heads, T, T)
            attention.append(weights)
        pooled = h.mean(dim=1)                         # (B, T, d) -> (B, d)  average over frames
        logits = self.head(pooled)                     # (B, d) -> (B, C)
        if return_attention:
            return logits, attention
        return logits


class ResidualBlock(nn.Module):
    """Two 1D convolutions with BatchNorm and a skip connection (ResNet's basic block, lecture 5, in 1D):
        out = ReLU(x + BN(conv(ReLU(BN(conv(x))))))
    kernel_size=5 with padding=2 keeps the length T the same ("same" padding: T_out = T + 2*2 - 5 + 1 = T),
    so x and the conv output have the same shape and can be added.
    """

    def __init__(self, channels, kernel_size=5, dropout=0.1):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)  # (B, c, T) -> (B, c, T)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)  # (B, c, T) -> (B, c, T)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                  # x: (B, c, T)
        h = torch.relu(self.bn1(self.conv1(x)))            # (B, c, T)
        h = self.bn2(self.conv2(self.dropout(h)))          # (B, c, T)
        return torch.relu(x + h)                           # skip connection: gradient flows straight through x


class TCNClassifier(nn.Module):
    """Temporal CNN (lectures 4-5): 1D convolutions slide along TIME, not across the image.

    The 99 keypoint coordinates are the input CHANNELS (like RGB is 3 channels for an image), and a kernel of
    size 5 looks at 5 neighboring frames (1/3 s at 15 fps). Weight sharing over time means the same
    "elbow bending" detector works wherever in the window the movement happens.

        (B, T, D) -> transpose -> (B, D, T)
        stem:   Conv1d(D -> c, k=5) + BN + ReLU      (B, c, 60)
        block1: ResidualBlock(c)                     (B, c, 60)
        pool:   MaxPool1d(2)                         (B, c, 30)   halves the time axis
        block2: ResidualBlock(c)                     (B, c, 30)
        global average pool over time               (B, c)
        dropout + linear                             (B, C)

    Receptive field (how many input frames one output position sees): stem 5, block1 +4+4 = 13,
    the pool doubles every later step, block2 adds (4+4)*2 = 16 (and 1 for the pool) -> 30 frames = 2 s,
    i.e. about one rep. The global average pool then combines all positions.
    """

    def __init__(self, input_dim=99, num_classes=7, channels=64, kernel_size=5, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, channels, kernel_size, padding=kernel_size // 2),  # (B, D, T) -> (B, c, T)
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.block1 = ResidualBlock(channels, kernel_size, dropout=0.1)
        self.pool = nn.MaxPool1d(2)                                              # (B, c, T) -> (B, c, T/2)
        self.block2 = ResidualBlock(channels, kernel_size, dropout=0.1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels, num_classes)                             # (B, c) -> (B, C)

    def forward(self, x):                      # x: (B, T, D)
        h = x.transpose(1, 2)                  # (B, T, D) -> (B, D, T)  Conv1d wants channels before length
        h = self.stem(h)                       # (B, c, T)
        h = self.block1(h)                     # (B, c, T)
        h = self.pool(h)                       # (B, c, T/2)
        h = self.block2(h)                     # (B, c, T/2)
        h = h.mean(dim=2)                      # (B, c, T/2) -> (B, c)  global average pool over time
        return self.head(self.dropout(h))      # (B, c) -> (B, C)


def count_parameters(model):
    """Number of trained weights, for the model-comparison table."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
