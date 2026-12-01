"""Shared closed-loop evaluation for all gates (plan 8.4 "rollout interface", 10.1-10.3).

One roll-out = (stored episodes, fixed proposer, gate) -> realised outcomes with common random
numbers. ``episode_metrics`` returns per-episode counts so that any grouping (family, split) can
be aggregated exactly; ``aggregate`` turns them into the plan's metrics:
  se            realised spectral efficiency (throughput per allocated resource, Eq. 21)
  viol_trust    P(BLER_t(u_ai) > beta | kappa_t = 1)                                (Eq. 22)
  deferral      E[1 - kappa_t]                                                      (Eq. 23)
  bler          realised first-transmission BLER of the executed actions
  precision / recall of kappa against the oracle gate label d*_t (Eq. 14)
"""
from __future__ import annotations

import glob
import importlib
import os

import h5py
import numpy as np
import torch

from ..proposer.learned import TorchProposer
from ..sim.episode_io import load_episodes, make_safe
from ..sim.replay_env import ReplayRollout


def list_files(root, family, split, accepted_only=True):
    fl = sorted(glob.glob(os.path.join(root, family, split, "*.h5")))
    if not accepted_only:
        return fl
    keep = []
    for p in fl:
        with h5py.File(p, "r") as f:
            if "meta/q_accepted" not in f or bool(f["meta/q_accepted"][()]):
                keep.append(p)
    return keep


def load_set(root, families, splits):
    """All accepted episodes of the given families / splits as ONE batch + group labels."""
    files, grp = [], []
    for fam in families:
        for sp in splits:
            fl = list_files(root, fam, sp)
            files += fl
            grp += [(fam, sp)] * len(fl)
    batch, info = load_episodes(files)
    return batch, info, grp


def build_module(builder: str, kw: dict):
    mod, fn = builder.split(":")
    return getattr(importlib.import_module(mod), fn)(**kw)


def load_proposer(ckpt: str, mcs_min: int, device: str) -> TorchProposer:
    c = torch.load(ckpt, map_location=device, weights_only=False)
    net = build_module(c["builder"], c.get("builder_kw", {}))
    net.load_state_dict(c["model"])
    return TorchProposer(net, mcs_min, context_len=c.get("context_len", 32), mean=c.get("mean"), std=c.get("std"),
                         device=device, name=c.get("name", "proposer"))


def run(batch, info, proposer, gate=None, kappa_prob: float = 0.0, device: str = "cpu", seed: int = 0):
    safe, ol, lab = make_safe(info["labels_cfg"], info["baseline_cfg"], batch.bler.shape[0], device)
    r = ReplayRollout(batch, safe, proposer, kappa_prob=kappa_prob, gate=gate, rng=np.random.default_rng(seed),
                      device=device).run()
    return r, lab


def step_labels(batch, info, r, lab):
    """Per-step labels of the proposal w.r.t. the safe action of the same roll-out (Eqs. 14-17)."""
    B, N, K = batch.bler.shape
    ar, tt = np.arange(B)[:, None], np.arange(N)[None, :]
    ca, cs = r["u_ai"] - lab.mcs_min, r["u_safe"] - lab.mcs_min
    bler, se, loss = batch.bler, info["grids"]["se"], info["grids"]["loss"]
    return {"viol": bler[ar, tt, ca] > lab.bler_target, "gain": se[ar, tt, ca] - se[ar, tt, cs],
            "defer": loss[ar, tt, ca] <= loss[ar, tt, cs] - lab.margin}


def episode_metrics(batch, info, r, lab, warm: int = 128) -> dict:
    B, N, K = batch.bler.shape
    ar, tt = np.arange(B)[:, None], np.arange(N)[None, :]
    w = slice(warm, None)
    lb = step_labels(batch, info, r, lab)
    k = r["kappa"][:, w]
    ce = r["u_executed"] - lab.mcs_min
    viol_ai, d = lb["viol"][:, w], lb["defer"][:, w]
    return {"n": np.full(B, k.shape[1]), "se_sum": r["se_realized"][:, w].sum(1), "ack_sum": r["harq"][:, w].sum(1),
            "trust": k.sum(1), "viol_trust": (viol_ai & k).sum(1),
            "viol_exec": (batch.bler[ar, tt, ce][:, w] > lab.bler_target).sum(1),
            "tp": (k & d).sum(1), "fp": (k & ~d).sum(1), "fn": (~k & d).sum(1),
            "se_oracle_sum": info["grids"]["se"][ar, tt, info["grids"]["loss"].argmin(-1)][:, w].sum(1)}


def aggregate(m: dict, idx) -> dict:
    s = {k: float(np.asarray(v)[idx].sum()) for k, v in m.items()}
    n = max(s["n"], 1.0)
    return {"episodes": int(np.asarray(idx).sum()) if np.asarray(idx).dtype == bool else len(idx),
            "se": s["se_sum"] / n, "bler": 1 - s["ack_sum"] / n, "trust_rate": s["trust"] / n, "deferral": 1 - s["trust"] / n,
            "viol_trust": s["viol_trust"] / s["trust"] if s["trust"] > 0 else float("nan"),
            "viol_exec": s["viol_exec"] / n,
            "precision": s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] > 0 else float("nan"),
            "recall": s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] > 0 else float("nan"),
            "se_oracle_mcs": s["se_oracle_sum"] / n}
