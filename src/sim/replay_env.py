"""Closed-loop replay environment over precomputed oracle grids.

The physics (ray-traced channel -> per-MCS TBLER / EESM SINR) is action
independent and stored once per episode.  Everything that *does* depend on the
executed actions (HARQ, CQI reports, OLLA state, features) is produced here by
stepping the loop.  Common random numbers (``uniform``, ``cqi_noise_db``) make
roll-outs of different policies on the same episode directly comparable, and
M4/M5 closed-loop evaluation reuses exactly this class.

Timing convention at decision slot t:
  * CQI report of slot s (EESM SINR of the MCS executed in s, + noise + bias,
    quantised) becomes available at s + cqi_delay  (only s <= t - cqi_delay).
  * HARQ ACK/NACK of slot s becomes available at s + harq_delay.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

FEATURE_NAMES = [
    "cqi_db",            # latest available CQI report (dB); 0 if none yet
    "cqi_age",           # slots since the reported slot
    "cqi_delta_db",      # latest - previous report
    "cqi_mean_w",        # mean of last W available reports
    "cqi_std_w",         # std of last W available reports
    "ack_last",          # latest available HARQ (-1 none, 0 NACK, 1 ACK)
    "nack_rate_w",       # NACK rate over last W available HARQ
    "mcs_prev",          # executed MCS at t-1
    "mcs_mean_w",        # mean executed MCS over last W slots
    "se_prev_known",     # realised SE of latest slot with known HARQ
    "se_mean_w_known",   # mean realised SE over last W known slots
    "olla_offset_db",    # safe-baseline internal state at t (after update)
    "u_safe",            # safe-baseline proposal at t
    "kappa_prev",        # previous gate decision (0 in always-safe roll-outs)
    "speed_kmh",         # scenario metadata
    "family_id",         # 0 = id, 1 = mild, 2 = hard
]


# Fixed input scaling for learned models (proposer, gates): x_norm = (x - centre) / scale.
# Physical, data-independent constants on purpose. Standardising by the training-set statistics
# is unsafe here: features that are (almost) constant in the in-distribution family (cqi_age = 1,
# kappa_prev = 0 under always-safe execution) get a tiny std, and the values they take under shift
# (cqi_age 2 or 4) become +16 / +48 "standard deviations", which saturates the networks (M3/M4
# logs, 2026-10-02: gates predicted P(violation) = 0 for every slot under shift).
FEATURE_CENTRE = [15.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 14.0, 14.0, 3.0, 3.0, 0.0, 14.0, 0.0, 25.0, 0.0]
FEATURE_SCALE = [10.0, 4.0, 6.0, 10.0, 4.0, 1.0, 1.0, 8.0, 8.0, 2.5, 2.5, 10.0, 8.0, 1.0, 25.0, 1.0]
assert len(FEATURE_CENTRE) == len(FEATURE_SCALE) == len(FEATURE_NAMES)


@dataclass
class FeedbackConfig:
    cqi_delay: int = 4
    harq_delay: int = 1
    cqi_noise_std_db: float = 1.0
    cqi_bias_db: float = 0.0
    cqi_quant_db: float = 0.0      # 0 = no quantisation
    window: int = 8


@dataclass
class EpisodeBatch:
    """Precomputed, action-independent data for B episodes of N slots."""

    bler: np.ndarray          # [B, N, K]
    sinr_eff_db: np.ndarray   # [B, N, K]
    se_nominal: np.ndarray    # [K]  tb_size / num_re
    uniform: np.ndarray       # [B, N]  CRN for ACK draws
    cqi_noise_db: np.ndarray  # [B, N]
    num_re: int
    mcs_min: int
    speed_kmh: np.ndarray     # [B]
    family_id: np.ndarray     # [B]
    fb: list = field(default_factory=list)  # per-episode FeedbackConfig


class ReplayRollout:
    """Closed-loop replay of (safe baseline, proposer, gate) on stored episodes.

    Proposer interfaces (M3 learned proposers plug in here, no re-tracing needed):
      * legacy:  ``proposer(num_re, reports[B,W], report_slots[B,W], t, n_avail[B]) -> (mcs[B], est_db[B])``
      * context: an object with ``act(ctx) -> (mcs[B], est_db[B])`` (``est_db`` may be None);
        ``ctx`` = dict(t, features=[B,F] causal features at t, feature_hist=[B,t+1,F] view,
        reports, report_slots, n_avail, harq_hist=[B,t] (only entries <= t-harq_delay are
        valid, see harq_known), harq_known=[B] index of latest known HARQ, u_safe=[B],
        u_exec_hist=[B,t], num_re, speed_kmh, family_id). ``reset(B)`` is called first if present.
    Gate (M4/M5): ``gate`` callable ``gate(ctx, u_ai, u_safe) -> bool[B]`` (True = execute AI);
      otherwise kappa ~ Bernoulli(kappa_prob) (0 = always safe, the M2 behaviour policy).
    Proposed MCS are clipped to [mcs_min, mcs_min + K - 1].
    """

    def __init__(self, batch: EpisodeBatch, safe, proposer, kappa_prob: float = 0.0,
                 rng: np.random.Generator | None = None, device: str = "cpu", gate=None, cqi_mode="executed"):
        # cqi_mode: which MCS column of sinr_eff_db the CQI report is taken from.
        #   "executed" (default, dataset v2 / Sionna LA tutorial): the MCS executed in that slot;
        #   "ue": the highest MCS whose TBLER is <= 10 % in that slot (what a UE would itself report;
        #         independent of the scheduled MCS), lowest MCS in outage;
        #   int k: fixed reference column k.
        self.cqi_mode = cqi_mode
        self.b, self.safe, self.prop = batch, safe, proposer
        self.kappa_prob, self.gate = kappa_prob, gate
        self.rng = rng or np.random.default_rng(0)
        self.device = device

    def run(self) -> dict[str, np.ndarray]:
        b = self.b
        B, N, K = b.bler.shape
        fb = b.fb
        cqi_delay = np.array([f.cqi_delay for f in fb])
        harq_delay = np.array([f.harq_delay for f in fb])
        bias = np.array([f.cqi_bias_db for f in fb], dtype=np.float32)
        quant = np.array([f.cqi_quant_db for f in fb], dtype=np.float32)
        W = fb[0].window
        ar = np.arange(B)
        num_re = torch.full((B,), b.num_re, dtype=torch.int32, device=self.device)

        u_exec = np.zeros((B, N), np.int32)
        u_safe = np.zeros((B, N), np.int32)
        u_ai = np.zeros((B, N), np.int32)
        ai_est = np.zeros((B, N), np.float32)
        kappa = np.zeros((B, N), bool)
        ack = np.zeros((B, N), np.int8)
        se_real = np.zeros((B, N), np.float32)
        report = np.full((B, N), np.nan, np.float32)   # report *generated* at slot s
        offset = np.zeros((B, N), np.float32)
        feats = np.zeros((B, N, len(FEATURE_NAMES)), np.float32)

        ctx_mode = hasattr(self.prop, "act")
        if hasattr(self.prop, "reset"):
            self.prop.reset(B)
        if self.gate is not None and hasattr(self.gate, "reset"):
            self.gate.reset(B)
        for t in range(N):
            # ---------------- feedback arriving at t
            s_cqi = t - cqi_delay
            new_rep = np.where(s_cqi >= 0, report[ar, np.clip(s_cqi, 0, N - 1)], np.nan)
            s_harq = t - harq_delay
            new_harq = np.where(s_harq >= 0, ack[ar, np.clip(s_harq, 0, N - 1)], -1).astype(np.int32)

            # ---------------- safe baseline (updates its state with arrived feedback)
            us = self.safe(num_re, new_harq, new_rep)
            u_safe[:, t] = us
            offset[:, t] = self.safe.offset_db

            # ---------------- available history (causal)
            last_rep_slot = s_cqi  # latest reportable slot per episode
            rep_idx = last_rep_slot[:, None] - np.arange(W - 1, -1, -1)[None, :]  # oldest first
            rep_ok = rep_idx >= 0
            reps = np.where(rep_ok, report[ar[:, None], np.clip(rep_idx, 0, N - 1)], np.nan)

            # ---------------- features (all strictly causal: use info available at t;
            # depend on u_exec / kappa only up to t-1, so they are computed before the proposer)
            feats[:, t] = self._features(t, reps, rep_idx, rep_ok, ack, harq_delay, u_exec, se_real,
                                         offset[:, t], us, kappa, W)
            ctx = None
            if ctx_mode or self.gate is not None:
                ctx = {"t": t, "features": feats[:, t], "feature_hist": feats[:, :t + 1], "reports": reps,
                       "report_slots": rep_idx, "n_avail": rep_ok.sum(1), "harq_hist": ack[:, :t],
                       "harq_known": t - harq_delay, "u_safe": us, "u_exec_hist": u_exec[:, :t],
                       "num_re": num_re, "speed_kmh": b.speed_kmh, "family_id": b.family_id}

            # ---------------- AI proposer
            if ctx_mode:
                ua, est = self.prop.act(ctx)
            else:
                ua, est = self.prop(num_re, reps, rep_idx, t, rep_ok.sum(1))
            ua = np.clip(np.asarray(ua).astype(np.int32), b.mcs_min, b.mcs_min + K - 1)
            u_ai[:, t] = ua
            ai_est[:, t] = np.nan if est is None else est

            # ---------------- gate: learned (M4/M5) or behaviour exploration (0 => always-safe)
            if self.gate is not None:
                k = np.asarray(self.gate(ctx, ua, us), bool)
            else:
                k = self.rng.random(B) < self.kappa_prob if self.kappa_prob > 0 else np.zeros(B, bool)
            kappa[:, t] = k
            u = np.where(k, ua, us)
            u_exec[:, t] = u

            # ---------------- environment transition
            col = u - b.mcs_min
            a = (b.uniform[:, t] >= b.bler[ar, t, col]).astype(np.int8)
            ack[:, t] = a
            se_real[:, t] = a * b.se_nominal[col]
            if self.cqi_mode == "executed":
                ccol = col
            elif self.cqi_mode == "ue":
                okk = b.bler[:, t, :] <= 0.1
                ccol = np.where(okk.any(1), K - 1 - np.argmax(okk[:, ::-1], 1), 0)
            else:
                ccol = np.full(B, int(self.cqi_mode))
            r = b.sinr_eff_db[ar, t, ccol] + b.cqi_noise_db[:, t] + bias
            report[:, t] = np.where(quant > 0, np.round(r / np.where(quant > 0, quant, 1)) * quant, r)

        return {"u_executed": u_exec, "u_safe": u_safe, "u_ai": u_ai, "ai_est_db": ai_est,
                "kappa": kappa, "harq": ack, "se_realized": se_real, "cqi_report_db": report,
                "olla_offset_db": offset, "features": feats}

    def _features(self, t, reps, rep_idx, rep_ok, ack, harq_delay, u_exec, se_real, off, us, kappa, W):
        b = self.b
        B = reps.shape[0]
        ar = np.arange(B)
        f = np.zeros((B, len(FEATURE_NAMES)), np.float32)
        last = reps[:, -1]
        prev = reps[:, -2] if W >= 2 else last
        has = ~np.isnan(last)
        f[:, 0] = np.where(has, last, 0.0)
        f[:, 1] = np.where(has, t - rep_idx[:, -1], -1)
        f[:, 2] = np.where(has & ~np.isnan(prev), last - prev, 0.0)
        cnt = rep_ok.sum(1)
        with np.errstate(invalid="ignore"):
            f[:, 3] = np.where(cnt > 0, np.nanmean(np.where(rep_ok, reps, np.nan), 1), 0.0)
            f[:, 4] = np.where(cnt > 1, np.nanstd(np.where(rep_ok, reps, np.nan), 1), 0.0)
        # HARQ known up to slot t - harq_delay
        h_last = t - harq_delay
        h_idx = h_last[:, None] - np.arange(W - 1, -1, -1)[None, :]
        h_ok = h_idx >= 0
        hv = np.where(h_ok, ack[ar[:, None], np.clip(h_idx, 0, None)], 0)
        f[:, 5] = np.where(h_last >= 0, ack[ar, np.clip(h_last, 0, None)], -1)
        f[:, 6] = np.where(h_ok.sum(1) > 0, ((1 - hv) * h_ok).sum(1) / np.maximum(h_ok.sum(1), 1), 0.0)
        if t > 0:
            lo = max(0, t - W)
            f[:, 7] = u_exec[:, t - 1]
            f[:, 8] = u_exec[:, lo:t].mean(1)
            f[:, 13] = kappa[:, t - 1]
        sv = np.where(h_ok, se_real[ar[:, None], np.clip(h_idx, 0, None)], 0.0)
        f[:, 9] = np.where(h_last >= 0, se_real[ar, np.clip(h_last, 0, None)], 0.0)
        f[:, 10] = np.where(h_ok.sum(1) > 0, sv.sum(1) / np.maximum(h_ok.sum(1), 1), 0.0)
        f[:, 11] = off
        f[:, 12] = us
        f[:, 14] = b.speed_kmh
        f[:, 15] = b.family_id
        return f
