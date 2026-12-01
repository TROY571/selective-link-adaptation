"""Batched closed-loop evaluation: many (gate, threshold) roll-outs in ONE ReplayRollout.

The replay environment is vectorised over episodes and every episode carries its own OLLA state,
feedback history and common random numbers, so K roll-outs of the same B episodes can run side by side
as one roll-out of K*B rows (copy c = rows [c*B, (c+1)*B)). A roll-out step costs about the same for
600 or 10,000 rows (Python and kernel-launch overhead dominate), so evaluating all thresholds of all
gates this way is roughly K times faster than K sequential roll-outs.

Lanes (each occupies whole copies):
  FixedLane(gate)                 a gate used as is (always-safe / always-AI / oracle gate), 1 copy
  RecorderLane(gate, p, seed)     records the gate's risk while kappa ~ Bernoulli(p) decides, 1 copy
  ThresholdLane(gate, etas)       the gate at len(etas) thresholds, one copy per threshold; the gate
                                  computes its risk once on its whole block (len(etas) copies)
  RecordingThresholdLane(...)     the same, and it keeps every step's risk (M6)
Gates see only their own rows: the context is sliced, and the proposer confidence they read
(``gate.prop.last_conf``) is presented through a sliced view.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..sim.episode_io import make_safe
from ..sim.replay_env import ReplayRollout


class _PropView:
    def __init__(self, prop, sl):
        self.prop, self.sl = prop, sl

    @property
    def last_conf(self):
        return np.asarray(self.prop.last_conf)[self.sl]


def _sub(ctx, sl, n):
    out = {}
    for k, v in ctx.items():
        shp = getattr(v, "shape", None)
        out[k] = v[sl] if shp is not None and len(shp) > 0 and shp[0] == n else v
    return out


class _Lane:
    copies = 1

    def bind(self, start, B, prop):
        self.sl = slice(start, start + self.copies * B)
        self.B = B
        if hasattr(self.gate, "prop"):
            self.gate.prop = _PropView(prop, self.sl)

    def reset(self):
        if hasattr(self.gate, "reset"):
            self.gate.reset(self.copies * self.B)


class FixedLane(_Lane):
    def __init__(self, gate, name):
        self.gate, self.name = gate, name

    def decide(self, ctx, ua, us, n):
        return np.asarray(self.gate(_sub(ctx, self.sl, n), ua[self.sl], us[self.sl]), bool)


class RecorderLane(_Lane):
    def __init__(self, gate, p, seed):
        self.gate, self.p, self.seed, self.name = gate, p, seed, gate.name

    def reset(self):
        super().reset()
        self.rng, self.risks = np.random.default_rng(self.seed), []

    def decide(self, ctx, ua, us, n):
        self.risks.append(self.gate.risk(_sub(ctx, self.sl, n), ua[self.sl], us[self.sl]))
        return self.rng.random(self.B) < self.p


class ThresholdLane(_Lane):
    def __init__(self, gate, etas):
        self.gate, self.etas, self.name, self.copies = gate, list(etas), gate.name, len(etas)

    def decide(self, ctx, ua, us, n):
        r = self.gate.risk(_sub(ctx, self.sl, n), ua[self.sl], us[self.sl])
        return r <= np.repeat(np.asarray(self.etas, np.float64), self.B)


class RecordingThresholdLane(ThresholdLane):
    """A ThresholdLane that also keeps the risk of every step (M6 log 3.2: calibration on the gate's own closed loop).
    The decision is computed exactly as in ThresholdLane; only the risk array is stored as well."""

    def reset(self):
        super().reset()
        self.risks = []

    def decide(self, ctx, ua, us, n):
        r = self.gate.risk(_sub(ctx, self.sl, n), ua[self.sl], us[self.sl])
        self.risks.append(np.array(r, np.float64))
        return r <= np.repeat(np.asarray(self.etas, np.float64), self.B)


class _Composite:
    def __init__(self, lanes, n):
        self.lanes, self.n = lanes, n

    def reset(self, B):
        for ln in self.lanes:
            ln.reset()

    def __call__(self, ctx, ua, us):
        k = np.zeros(self.n, bool)
        for ln in self.lanes:
            k[ln.sl] = ln.decide(ctx, np.asarray(ua), np.asarray(us), self.n)
        return k


def tile_batch(batch, n):
    if n == 1:
        return batch
    t = lambda a: np.concatenate([a] * n, 0)  # noqa: E731
    return replace(batch, bler=t(batch.bler), sinr_eff_db=t(batch.sinr_eff_db), uniform=t(batch.uniform),
                   cqi_noise_db=t(batch.cqi_noise_db), speed_kmh=t(batch.speed_kmh), family_id=t(batch.family_id),
                   fb=list(batch.fb) * n)


def subset_batch(batch, info, mask):
    """The episodes selected by the boolean mask as a new (batch, info) pair, every per-episode array aligned (V4: the
    bisection roll-outs run on the selection family's validation episodes only; V4 log 2.8)."""
    idx = np.flatnonzero(np.asarray(mask, bool))
    sub = replace(batch, bler=batch.bler[idx], sinr_eff_db=batch.sinr_eff_db[idx], uniform=batch.uniform[idx],
                  cqi_noise_db=batch.cqi_noise_db[idx], speed_kmh=batch.speed_kmh[idx], family_id=batch.family_id[idx],
                  fb=[batch.fb[i] for i in idx])
    info2 = dict(info)
    for k in ("episode_ids", "meta", "files"):
        if k in info:
            info2[k] = [info[k][i] for i in idx]
    if "grids" in info:
        info2["grids"] = {k: v[idx] for k, v in info["grids"].items()}
    return sub, info2


def run_lanes(batch, info, prop, lanes, device, seed=0):
    """One closed-loop roll-out of all lanes. Returns (list over lanes of list over copies of roll-out dicts, lab)."""
    B = batch.bler.shape[0]
    # one gate object per roll-out: two lanes of the same (stateful) gate would share its recurrent state and proposer view
    assert len({id(ln.gate) for ln in lanes}) == len(lanes), "a gate appears in two lanes of one roll-out"
    start = 0
    for ln in lanes:
        ln.bind(start, B, prop)
        start += ln.copies * B
    n = start
    big = tile_batch(batch, n // B)
    safe, _, lab = make_safe(info["labels_cfg"], info["baseline_cfg"], n, device)
    r = ReplayRollout(big, safe, prop, gate=_Composite(lanes, n), rng=np.random.default_rng(seed), device=device).run()
    out = []
    for ln in lanes:
        copies = []
        for c in range(ln.copies):
            s = slice(ln.sl.start + c * B, ln.sl.start + (c + 1) * B)
            copies.append({k: v[s] for k, v in r.items()})
        out.append(copies)
    return out, lab


def split_lane(ln, max_copies):
    """A threshold lane with more copies than max_copies becomes consecutive lanes of the same class over slices of its
    thresholds (in order), so that one roll-out never exceeds max_copies rows x B. V4: with 4,200 evaluation episodes the
    64-step raw-history lane at 15 copies needed 33 GB; split lanes are deterministic from (etas, max_copies), and
    eval_shift.py applies the same split, so the M6 reading rule Q2 still holds. Other lanes are returned unchanged."""
    etas = getattr(ln, "etas", None)
    if etas is None or ln.copies <= max_copies or len(etas) <= 1:
        return [ln]
    k = max(1, int(max_copies))
    return [type(ln)(ln.gate, etas[i:i + k]) for i in range(0, len(etas), k)]


def chunks(lanes, max_copies, split=True):
    """Split a lane list into roll-outs of at most max_copies copies (a lane is never split below one threshold;
    threshold lanes larger than max_copies are split by split_lane first). split=False reproduces the composition of the
    first study's evaluations (before 2026-10-09: oversized lanes were kept whole, each in its own roll-out)."""
    if split:
        lanes = [p for ln in lanes for p in split_lane(ln, max_copies)]
    cur, cnt = [], 0
    for ln in lanes:
        if cur and cnt + ln.copies > max_copies:
            yield cur
            cur, cnt = [], 0
        cur.append(ln)
        cnt += ln.copies
    if cur:
        yield cur
