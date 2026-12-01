"""Non-causal oracle gate (upper bound for any gate on a fixed proposer).

Executes the AI proposal exactly when its stage-one loss in the current slot is not larger than
that of the safe action (Eq. 14 with margin m), using the stored action-independent loss grids.
It is evaluated in closed loop like any other gate, so it bounds what selective trust can gain
on a given proposer; it is not realisable (it knows the current channel).

  python scripts/rollout_policy.py data/raw/m2_munich_v2 --policy src.proposer.learned:make_proposer \
      --policy-kw '{"ckpt": "runs/m3/tf_l03/best.pt"}' --gate src.gate.oracle:make_gate --name m3_tf_l03_oraclegate
"""
from __future__ import annotations

import numpy as np


class OracleGate:
    name = "oracle_gate_noncausal"

    def __init__(self, loss: np.ndarray, mcs_min: int, margin: float = 0.0):
        self.loss, self.mcs_min, self.margin = loss, int(mcs_min), float(margin)
        self.ar = np.arange(loss.shape[0])

    def __call__(self, ctx, u_ai, u_safe):
        t = ctx["t"]
        la = self.loss[self.ar, t, np.asarray(u_ai) - self.mcs_min]
        ls = self.loss[self.ar, t, np.asarray(u_safe) - self.mcs_min]
        return la <= ls - self.margin


def make_gate(labeler, info, device, margin: float | None = None, **kw):
    m = labeler.cfg.margin if margin is None else margin
    return OracleGate(info["grids"]["loss"], labeler.cfg.mcs_min, m)
