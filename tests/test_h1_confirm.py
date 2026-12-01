"""Pieces of the confirmatory H1 analysis (scripts/h1_confirm.py, M5 log 10)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from h1_confirm import aurc, gate_metrics  # noqa: E402
from plot_h1_sweep import dstar  # noqa: E402


def test_aurc_is_mean_risk_over_upper_coverage():
    # constant risk 0.1 everywhere -> 0.1; linear risk from 0 at coverage 0.5 to 0.2 at coverage 1 -> 0.1
    assert abs(aurc(np.array([0.2, 0.6, 0.9]), np.array([0.1, 0.1, 0.1]), 0.1) - 0.1) < 1e-9
    assert abs(aurc(np.array([0.5, 0.75]), np.array([0.0, 0.1]), 0.2) - 0.1) < 1e-9


def test_gate_metrics_seed_mean_of_ratios():
    B = 4
    op = {"n": np.full((2, B), 10.0), "trust": np.full((2, B), 5.0), "viol_trust": np.array([[1.0] * B, [2.0] * B]),
          "se_sum": np.full((2, B), 20.0)}
    curve = [{"n": np.full((2, B), 10.0), "trust": np.array([[5.0] * B, [10.0] * B]), "viol_trust": np.array([[1.0] * B, [2.0] * B])}] * 2
    e3 = {"ll_sum": np.full((2, B), 3.0), "n_lab": np.full((2, B), 10.0)}
    ref = {"always_ai": {"trust": np.full(B, 10.0), "viol_trust": np.full(B, 2.0)}}
    m = gate_metrics({"op": op, "curve": curve, "e3": e3}, ref, np.arange(B), np.array([0, 1]))
    assert abs(m["E1"] - 0.3) < 1e-9 and abs(m["SE"] - 2.0) < 1e-9 and abs(m["E3"] - 0.3) < 1e-9
    assert abs(m["E2"] - 0.2) < 1e-9          # risk 0.2 at coverage 0.5 and 1.0


def test_sweep_title_follows_the_deciding_verdict():
    # plot_h1_sweep.dstar must agree with h1_confirm.py: an unpowered deciding endpoint -> "untestable" (M5 log 22)
    import pandas as pd
    rows = []
    for d in (2, 4, 8, 16, 32, 64, 128):
        for e, q in (("E1", 0.9), ("E2", 0.85 if d >= 32 else 0.7), ("E3", 0.9)):
            rows.append(dict(family="id", d=d, quantity=f"R_{e}", q05=q, powered=True))
        rows.append(dict(family="id", d=d, quantity="S", q95=0.001, powered=True))
    t = pd.DataFrame(rows)
    assert dstar(t, "id", ("E1", "E2", "E3")) == 32
    t.loc[t.quantity == "R_E1", "powered"] = False
    assert dstar(t, "id", ("E1", "E2", "E3")) == "untestable"
    assert dstar(t, "id", ("E2", "E3")) == 32          # E1 not deciding (shift families)
    t.loc[(t.quantity == "R_E2") & (t.d == 64), "q05"] = 0.79
    assert dstar(t, "id", ("E2", "E3")) is None        # 64 fails -> no d passes
