"""Operating-point rules (src/eval/operating.py): alpha rule and the plan-10.7 retention rule."""
import numpy as np
import pandas as pd

from src.eval.operating import operating_points


def _sweep():
    rows = []
    for fam in ("id", "hard"):
        for sp in ("val", "test"):
            rows += [dict(gate="always_safe", eta=np.nan, family=fam, split=sp, se=3.0, viol_trust=np.nan, viol_exec=0.12),
                     dict(gate="always_ai", eta=np.nan, family=fam, split=sp, se=4.0, viol_trust=0.30, viol_exec=0.30),
                     dict(gate="oracle_gate", eta=np.nan, family=fam, split=sp, se=5.0, viol_trust=0.10, viol_exec=0.10)]
            # thresholds: (eta, se, viol); hard val is shifted so that selection on hard picks differently
            pts = [(0.1, 3.2, 0.05), (0.2, 3.6, 0.08), (0.3, 3.9, 0.11), (0.4, 4.0, 0.25)]
            if fam == "hard" and sp == "val":
                pts = [(0.1, 3.1, 0.04), (0.2, 3.4, 0.06), (0.3, 3.7, 0.09), (0.4, 4.0, 0.25)]
            rows += [dict(gate="g", eta=e, family=fam, split=sp, se=se, viol_trust=v, viol_exec=v) for e, se, v in pts]
    return pd.DataFrame(rows)


def test_alpha_rule_picks_highest_se_below_alpha():
    op = operating_points(_sweep(), "alpha", "id")          # alpha = 0.12 (OLLA on ID val)
    assert op[(op.gate == "g")].eta.unique().tolist() == [0.3]


def test_retention_rule_picks_lowest_violation_with_half_the_gain():
    op = operating_points(_sweep(), "ret", "id")            # retention (se-3)/(4-3) >= 0.5 -> eta 0.2 (0.6), 0.3, 0.4
    assert op[(op.gate == "g")].eta.unique().tolist() == [0.2]
    assert bool(op[op.gate == "g"].feasible_on_id_val.all())


def test_selection_family_moves_the_choice():
    op = operating_points(_sweep(), "ret", "hard")          # on hard val: 0.2 keeps 0.4 only -> eta 0.3
    assert op[(op.gate == "g")].eta.unique().tolist() == [0.3]
    assert (op.select_family == "hard").all()


def test_infeasible_retention_falls_back_to_max_retention():
    op = operating_points(_sweep(), "ret", "id", min_retention=1.5)
    g = op[op.gate == "g"]
    assert g.eta.unique().tolist() == [0.4] and not g.feasible_on_id_val.any()
