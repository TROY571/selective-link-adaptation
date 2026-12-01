"""Run-time gates for the closed-loop replay: ``gate(ctx, u_ai, u_safe) -> bool[B]`` (True = execute
the AI proposal). Every gate computes a RISK SCORE (higher = riskier) and trusts when
risk <= eta, so all gates share one threshold sweep and one evaluation code (scripts/eval_gates.py).

  AlwaysGate        always-safe / always-AI (plan Table 7 bounds)
  ConfidenceGate    risk = 1 - max soft-max probability of the proposer
  HeuristicGate     hand-designed single-feature rules: MCS excess of the proposal over OLLA,
                    recent NACK rate, OLLA back-off offset
  LearnedGate       a network of src.gate.models on the window of gate inputs
                    (features, u_ai, proposer confidence); risk = P(violation) or 1 - P(defer)
"""
from __future__ import annotations

import numpy as np
import torch

from .models import apply_regime

F_NACK, F_OFFSET = 6, 11


class _Base:
    eta = 0.0

    def reset(self, B):
        pass

    def __call__(self, ctx, u_ai, u_safe):
        return self.risk(ctx, u_ai, u_safe) <= self.eta


class AlwaysGate(_Base):
    def __init__(self, trust: bool):
        self.trust, self.name = bool(trust), "always_ai" if trust else "always_safe"

    def risk(self, ctx, u_ai, u_safe):
        return np.zeros(len(u_ai), np.float32)

    def __call__(self, ctx, u_ai, u_safe):
        return np.full(len(u_ai), self.trust)


class ConfidenceGate(_Base):
    name = "confidence"

    def __init__(self, proposer, eta: float = 0.5):
        self.prop, self.eta = proposer, eta

    def risk(self, ctx, u_ai, u_safe):
        return 1.0 - np.asarray(self.prop.last_conf, np.float32)


class HeuristicGate(_Base):
    def __init__(self, kind: str, eta: float = 0.0):
        assert kind in ("excess", "nack", "offset")
        self.kind, self.eta, self.name = kind, eta, f"heuristic_{kind}"

    def risk(self, ctx, u_ai, u_safe):
        if self.kind == "excess":
            return (np.asarray(u_ai) - np.asarray(u_safe)).astype(np.float32)
        return ctx["features"][:, F_NACK if self.kind == "nack" else F_OFFSET].astype(np.float32)


class StatefulGate(_Base):
    """M5 trust-state gate at run time: one recurrent update per opportunity, the d-dimensional state
    carried for the whole episode and reset to zero at the episode start (ReplayRollout calls reset)."""

    def __init__(self, model, mean, std, proposer, eta: float = 0.5, score: str = "viol", device: str = "cpu",
                 name: str = "trust_state", regime_kmh=None):
        self.model = model.to(device).eval()
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=device)
        self.prop, self.eta, self.score, self.device, self.name = proposer, eta, score, device, name
        self.regime_kmh = regime_kmh                     # mobility-regime input (models.apply_regime); None = off
        self.h = None

    def reset(self, B):
        self.h = None

    @torch.no_grad()
    def risk(self, ctx, u_ai, u_safe):
        x = np.concatenate([ctx["features"], np.asarray(u_ai, np.float32)[:, None],
                            np.asarray(self.prop.last_conf, np.float32)[:, None]], -1)
        x = apply_regime(x, self.regime_kmh)
        x = (torch.as_tensor(x, dtype=torch.float32, device=self.device) - self.mean) / self.std
        out, self.h = self.model.step(x, self.h)
        r = torch.sigmoid(out["viol"]) if self.score == "viol" else 1 - torch.sigmoid(out["defer"])
        return r.cpu().numpy().astype(np.float32)


class EnsembleGate(_Base):
    """V4 (plan amendment A1.5): the mean violation probability of k independently trained gates of one type; each
    member keeps its own state (reset together); the threshold is chosen on ID val like any gate."""

    def __init__(self, members, name: str = "ensemble"):
        self.members, self.name = list(members), name

    @property
    def prop(self):
        return self.members[0].prop

    @prop.setter
    def prop(self, p):
        # src.eval.batched binds a lane's proposer view (its rows only) to the gate: the members must read the same view,
        # or their confidence input would span every row of a shared roll-out
        for m in self.members:
            m.prop = p

    def reset(self, B):
        for m in self.members:
            m.reset(B)

    def risk(self, ctx, u_ai, u_safe):
        return np.mean([m.risk(ctx, u_ai, u_safe) for m in self.members], 0).astype(np.float32)


class LearnedGate(_Base):
    def __init__(self, model, mean, std, context_len: int, proposer, eta: float = 0.5, score: str = "viol",
                 device: str = "cpu", name: str = "learned", regime_kmh=None):
        self.model = model.to(device).eval()
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=device)
        self.L, self.prop, self.eta, self.score, self.device, self.name = int(context_len), proposer, eta, score, device, name
        self.regime_kmh = regime_kmh                     # mobility-regime input (models.apply_regime); None = off
        self._ai, self._conf = [], []

    def reset(self, B):
        self._ai, self._conf = [], []

    @torch.no_grad()
    def risk(self, ctx, u_ai, u_safe):
        self._ai.append(np.asarray(u_ai, np.float32))
        self._conf.append(np.asarray(self.prop.last_conf, np.float32))
        L = self.L
        f = ctx["feature_hist"][:, -L:]
        extra = np.stack([np.stack(self._ai[-L:], 1), np.stack(self._conf[-L:], 1)], -1)        # [B, l, 2]
        x = torch.as_tensor(apply_regime(np.concatenate([f, extra], -1), self.regime_kmh), dtype=torch.float32, device=self.device)
        if x.shape[1] < L:
            x = torch.cat([x.new_zeros(x.shape[0], L - x.shape[1], x.shape[2]), x], 1)
        out = self.model((x - self.mean) / self.std)
        r = torch.sigmoid(out["viol"]) if self.score == "viol" else 1 - torch.sigmoid(out["defer"])
        return r.cpu().numpy().astype(np.float32)
