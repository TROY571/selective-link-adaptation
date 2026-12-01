"""M3 proposer networks: causal feature history [B, L, F] -> logits [B, K] over the K MCS actions.

The input is the (normalised) feature window of ``src.sim.replay_env.FEATURE_NAMES``; features
listed in ``drop_features`` are zeroed inside the model (scenario metadata is masked by default:
the proposer is trained on the in-distribution family only, where ``family_id`` is constant and
the speed range is 3-30 km/h, so both would be out-of-distribution inputs under shift).
"""
from __future__ import annotations

import torch
from torch import nn


class GRUProposer(nn.Module):
    def __init__(self, num_features: int = 16, hidden: int = 64, layers: int = 1, num_actions: int = 26,
                 drop_features: tuple = (14, 15)):
        super().__init__()
        mask = torch.ones(num_features)
        for i in drop_features:
            mask[int(i)] = 0.0
        self.register_buffer("mask", mask)
        self.inp = nn.Linear(num_features, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, num_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.inp(x * self.mask))
        out, _ = self.gru(h)
        return self.head(out[:, -1])


class MLPProposer(nn.Module):
    """MLP over the last ``window`` feature steps, flattened. window = 1: current features only (the pilot reference
    of M3 log 2.5, ablation 'no temporal history'). window = 8: the level-1 proposer of plan 9.3, "a small learned
    model, for example a GRU or MLP over a short observation window" (M3 log 5)."""

    def __init__(self, num_features: int = 16, hidden: int = 128, num_actions: int = 26,
                 drop_features: tuple = (14, 15), window: int = 1):
        super().__init__()
        mask = torch.ones(num_features)
        for i in drop_features:
            mask[int(i)] = 0.0
        self.register_buffer("mask", mask)
        self.window = int(window)
        self.net = nn.Sequential(nn.Linear(num_features * self.window, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, num_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x[:, -self.window:] * self.mask
        if w.shape[1] < self.window:            # shorter input than the window: zero steps before it
            w = torch.cat([w.new_zeros(w.shape[0], self.window - w.shape[1], w.shape[2]), w], 1)
        return self.net(w.reshape(w.shape[0], -1))


class TransformerProposer(nn.Module):
    """Small causal transformer encoder over the feature window (plan 9.3, 'small transformer over
    recent features'): linear embedding + learned positions, ``layers`` pre-norm encoder blocks,
    read-out from the last (current) step."""

    def __init__(self, num_features: int = 16, d_model: int = 64, layers: int = 2, heads: int = 4,
                 context_len: int = 32, num_actions: int = 26, dropout: float = 0.0, drop_features: tuple = (11, 12, 14, 15)):
        super().__init__()
        mask = torch.ones(num_features)
        for i in drop_features:
            mask[int(i)] = 0.0
        self.register_buffer("mask", mask)
        self.inp = nn.Linear(num_features, d_model)
        self.pos = nn.Parameter(torch.zeros(context_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x * self.mask) + self.pos[-x.shape[1]:]
        h = self.enc(h)
        return self.head(self.norm(h[:, -1]))


def build_transformer(**kw) -> nn.Module:
    return TransformerProposer(**kw)


def build_gru(**kw) -> nn.Module:
    return GRUProposer(**kw)


def build_mlp(**kw) -> nn.Module:
    return MLPProposer(**kw)
