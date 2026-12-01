"""Gate networks (M4 baselines; the M5 trust-state gate reuses the heads).

Input: window [B, L, D] of per-step gate inputs = the 16 causal features of
``src.sim.replay_env.FEATURE_NAMES`` + the AI proposal ``u_ai`` + the proposer confidence
(D = 18, see ``GATE_INPUT_NAMES``), normalised; dims in ``drop_inputs`` are zeroed.
Output: dict of three heads for the CURRENT step (plan 5.4-5.5):
  viol  : logit of P(BLER_t(u_ai) > beta)                    (Eq. 16)
  gain  : estimate of SE_t(u_ai) - SE_t(u_safe)              (Eq. 17)
  defer : logit of P(L_t(u_ai) <= L_t(u_safe) - m)           (Eq. 14)
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..sim.replay_env import FEATURE_NAMES

GATE_INPUT_NAMES = list(FEATURE_NAMES) + ["u_ai", "ai_conf"]
REGIME_INPUT = FEATURE_NAMES.index("speed_kmh")            # 14: the scenario-metadata input that carries the regime


def apply_regime(x, regime_kmh):
    """Plan Table 4, scenario metadata as "mobility regime" (M5 log 19): the speed input (index 14, km/h, BEFORE
    normalisation) is replaced by the regime indicator 1{speed >= regime_kmh}: 1 = vehicle on the roadway,
    0 = pedestrian, the data generator's own split (configs/data/m2_munich_v3s.yaml, vehicle_min_kmh = 7).
    x: numpy array or torch tensor [..., >= 15] of raw gate inputs; a changed copy is returned.
    regime_kmh None: x is returned unchanged (every gate trained before 2026-10-06; their checkpoints have no
    "regime_kmh" entry)."""
    if regime_kmh is None:
        return x
    if isinstance(x, torch.Tensor):
        y = x.clone()
        y[..., REGIME_INPUT] = (x[..., REGIME_INPUT] >= regime_kmh).to(x.dtype)
        return y
    y = np.array(x, copy=True)
    y[..., REGIME_INPUT] = (np.asarray(x)[..., REGIME_INPUT] >= regime_kmh).astype(y.dtype)
    return y


class _Heads(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.viol, self.gain, self.defer = nn.Linear(d, 1), nn.Linear(d, 1), nn.Linear(d, 1)

    def forward(self, h):
        return {"viol": self.viol(h).squeeze(-1), "gain": self.gain(h).squeeze(-1), "defer": self.defer(h).squeeze(-1)}


def _mask(num_inputs, drop):
    m = torch.ones(num_inputs)
    for i in drop:
        m[int(i)] = 0.0
    return m


class WindowMLPGate(nn.Module):
    """Safety-probability gate: violation probability from a short observation window, no
    recurrent state (plan Table 7).

    ``proposal_current_only`` (confirmatory study, plan amendment A2.3): the proposal (input 16) is read at the current
    step only, so the window carries the observation channels of plan Table 4 and the action being scored, never past
    proposals; the proposer confidence (input 17) is removed through ``drop_inputs``. Default False = the development
    study's gate, unchanged (its checkpoints have no such entry)."""

    def __init__(self, num_inputs: int = 18, window: int = 8, hidden: int = 128, drop_inputs: tuple = (14, 15),
                 proposal_current_only: bool = False):
        super().__init__()
        self.window, self.proposal_current_only = window, bool(proposal_current_only)
        self.register_buffer("mask", _mask(num_inputs, drop_inputs))
        self.net = nn.Sequential(nn.Linear(num_inputs * window, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.heads = _Heads(hidden)

    def forward(self, x):
        x = (x * self.mask)[:, -self.window:]
        if self.proposal_current_only:
            keep = torch.zeros(x.shape[1], x.shape[2], dtype=x.dtype, device=x.device)
            keep[-1, 16] = 1.0                                          # the proposal of the current step
            keep[:, :16] = 1.0
            keep[:, 17:] = 1.0
            x = x * keep
        return self.heads(self.net(x.reshape(x.shape[0], -1)))


class GRUGate(nn.Module):
    """Raw-history gate: a large recurrent model over the observation history without a severe
    bottleneck (the empirical upper reference of plan Table 7 / 9.5). With a small ``hidden`` it is
    the M5 trust-state bottleneck: xi_t = GRU(xi_{t-1}, o_t, u_{t-1}) (Eq. 19)."""

    def __init__(self, num_inputs: int = 18, hidden: int = 128, layers: int = 2, drop_inputs: tuple = (14, 15)):
        super().__init__()
        self.register_buffer("mask", _mask(num_inputs, drop_inputs))
        self.inp = nn.Linear(num_inputs, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU())
        self.heads = _Heads(hidden)
        self.d, self.recurrent = int(hidden), True      # the state carried between opportunities in the unbounded form (V4, A1.1)

    def forward(self, x, seq: bool = False):
        """Window form (plan Table 7, 64 steps): heads of the last step of x [B, L, 18]. seq=True (V4 unbounded reference,
        plan amendment A1.1): heads of every step of a full episode x [B, T, 18], the recurrence started from zero."""
        h, _ = self.gru(torch.relu(self.inp(x * self.mask)))
        if seq:
            return self.heads(self.out(h))
        return self.heads(self.out(h[:, -1]))

    def step(self, x_t, h):
        """One opportunity of the unbounded form: x_t [B, 18], h [layers, B, hidden] or None -> (dict of [B], new h).
        Same weights and arithmetic as forward(seq=True) (tests/test_v4.py)."""
        o, h = self.gru(torch.relu(self.inp(x_t[:, None] * self.mask)), h)
        return self.heads(self.out(o[:, 0])), h


class TrustStateGate(nn.Module):
    """M5 trust-state gate (plan Eqs. 9-11, 19).

    State:  xi_t = GRU_d(xi_{t-1}, phi(o_t)), xi_0 = 0. o_t = the 16 causal features (inputs 0..15 of the
            gate input vector); phi = Linear(16 -> proj) + LayerNorm + tanh carries nothing between steps,
            so the state passed from one opportunity to the next has exactly d numbers. The current
            proposal is NOT an input of the recurrence: the state summarises the history only.
    Head:   R(xi_t, u_AI): MLP([xi_t, e(u_AI)]) with a learned embedding of the 26 MCS (Eq. 10), three
            outputs as in plan 5.4-5.5 (violation logit, gain, defer logit).
    Input:  x [B, T, 18] normalised gate inputs (GATE_INPUT_NAMES); u_AI is recovered from input 16
            (normalised as (u - u_centre) / u_scale); the proposer confidence (input 17) is not used.
    ``recurrent=False`` is the "no temporal history" ablation: xi_t = tanh(W phi(o_t)) of dimension d.
    """

    def __init__(self, d: int = 8, num_inputs: int = 18, proj: int = 32, head: int = 64, emb: int = 8, num_actions: int = 26,
                 mcs_min: int = 2, u_centre: float = 14.0, u_scale: float = 8.0, drop_inputs: tuple = (14, 15),
                 recurrent: bool = True):
        super().__init__()
        self.d, self.recurrent, self.num_actions = int(d), bool(recurrent), num_actions
        self.mcs_min, self.u_centre, self.u_scale = mcs_min, u_centre, u_scale
        m = _mask(16, [i for i in drop_inputs if int(i) < 16])
        self.register_buffer("mask", m)
        self.phi = nn.Sequential(nn.Linear(16, proj), nn.LayerNorm(proj), nn.Tanh())
        if self.recurrent:
            self.gru = nn.GRU(proj, self.d, num_layers=1, batch_first=True)
            for name, p in self.gru.named_parameters():
                if "weight_hh" in name:
                    for k in range(3):                         # orthogonal init per gate block
                        nn.init.orthogonal_(p.data[k * self.d:(k + 1) * self.d])
        else:
            self.lin = nn.Linear(proj, self.d)
        self.emb = nn.Embedding(num_actions, emb)
        self.mlp = nn.Sequential(nn.Linear(self.d + emb, head), nn.ReLU())
        self.heads = _Heads(head)

    def _action(self, x):
        u = torch.round(x[..., 16] * self.u_scale + self.u_centre).long() - self.mcs_min
        return u.clamp(0, self.num_actions - 1)

    def _head(self, xi, x):
        return self.heads(self.mlp(torch.cat([xi, self.emb(self._action(x))], -1)))

    def forward(self, x, h0=None):
        """Full sequence: x [B, T, 18] -> dict of [B, T] (state starts at zero unless h0 is given)."""
        z = self.phi(x[..., :16] * self.mask)
        if self.recurrent:
            xi, _ = self.gru(z, h0)
        else:
            xi = torch.tanh(self.lin(z))
        return self._head(xi, x)

    def step(self, x_t, h):
        """One opportunity: x_t [B, 18], h [1, B, d] or None -> (dict of [B], new h). Same weights and
        arithmetic as forward() with T = 1, so step-by-step = full-sequence (tests/test_m5.py)."""
        z = self.phi(x_t[:, None, :16] * self.mask)
        if self.recurrent:
            xi, h = self.gru(z, h)
        else:
            xi = torch.tanh(self.lin(z))
        out = self._head(xi, x_t[:, None])
        return {k: v[:, 0] for k, v in out.items()}, h


def build_trust_state(**kw):
    return TrustStateGate(**kw)


def build_window_mlp(**kw):
    return WindowMLPGate(**kw)


def build_gru(**kw):
    return GRUGate(**kw)
