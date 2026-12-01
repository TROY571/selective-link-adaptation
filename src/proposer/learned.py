"""Template for M3 learned proposers in the closed-loop replay (context interface).

A learned proposer maps the causal feature history to an MCS. ``TorchProposer`` wraps any
``torch.nn.Module`` that takes features [B, L, F] (the last ``context_len`` steps, zero-padded
at the episode start) and returns logits [B, K] over the K MCS actions; it is batched over all
episodes of a roll-out, so a 2,100-episode roll-out is 1,024 forward passes.

  python scripts/rollout_policy.py data/raw/m2_munich_v2 --name m3_v1 \
      --policy src.proposer.learned:make_proposer --policy-kw '{"ckpt": "runs/m3/best.pt"}'

The checkpoint is expected to be a dict with ``model`` (a TorchScript module, or a state dict
plus ``builder`` = "module:function" that rebuilds the module), ``context_len`` and optional
feature normalisation ``mean`` / ``std`` [F].
"""
from __future__ import annotations

import importlib

import numpy as np
import torch


class TorchProposer:
    def __init__(self, model: torch.nn.Module, mcs_min: int, context_len: int = 32, mean=None, std=None,
                 device: str = "cpu", name: str = "torch_proposer"):
        self.model = model.to(device).eval()
        self.mcs_min, self.L, self.device, self.name = mcs_min, int(context_len), device, name
        self.mean = None if mean is None else torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.std = None if std is None else torch.as_tensor(std, dtype=torch.float32, device=device)

    @torch.no_grad()
    def act(self, ctx):
        h = torch.as_tensor(ctx["feature_hist"][:, -self.L:], dtype=torch.float32, device=self.device)
        if h.shape[1] < self.L:                                   # zero-pad the episode start
            h = torch.cat([h.new_zeros(h.shape[0], self.L - h.shape[1], h.shape[2]), h], 1)
        if self.mean is not None:
            h = (h - self.mean) / self.std
        logits = self.model(h)
        a = logits.argmax(-1).cpu().numpy().astype(np.int32) + self.mcs_min
        # proposer confidence = max soft-max probability; kept for the confidence gate (M4) and
        # returned as the roll-out's per-step ``ai_est_db`` channel (it is not an SINR estimate)
        self.last_conf = torch.softmax(logits, -1).max(-1).values.cpu().numpy().astype(np.float32)
        return a, self.last_conf


def make_proposer(labeler, info, device, ckpt: str, **kw):
    c = torch.load(ckpt, map_location=device, weights_only=False)
    m = c["model"]
    if not isinstance(m, torch.nn.Module):
        mod, fn = c["builder"].split(":")
        net = getattr(importlib.import_module(mod), fn)(**c.get("builder_kw", {}))
        net.load_state_dict(m)
        m = net
    return TorchProposer(m, labeler.cfg.mcs_min, context_len=c.get("context_len", 32), mean=c.get("mean"),
                         std=c.get("std"), device=device, name=c.get("name", "m3_torch"))
