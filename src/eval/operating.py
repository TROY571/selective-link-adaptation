"""Operating points from a closed-loop threshold sweep (plan 9.8, 10.7; M5 log 1.4 and 5a).

Rules, applied on the validation split of the selection family only (plan 10.5):
  alpha  highest SE among thresholds with Viol_trust <= alpha (M4 / M5 main protocol)
  ret    lowest Viol_trust among thresholds keeping >= min_retention of the AI's SE gain over OLLA (plan 10.7)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCES = ("always_safe", "always_ai", "oracle_gate", "salad", "salad_cqi", "lts", "lts_v")   # salad / lts: V4 proposer-free policy rows (A1.5), no threshold


def choose(dv, rule, alpha, se_safe, se_ai, min_retention=0.5):
    """(eta, feasible) for one gate's selection-validation rows."""
    if rule == "alpha":
        ok = dv[dv.viol_trust <= alpha]
        if len(ok):
            return float(ok.sort_values("se").eta.iloc[-1]), True
        return float(dv.sort_values("viol_trust").eta.iloc[0]), False
    ret = (dv.se - se_safe) / (se_ai - se_safe)
    ok = dv[ret >= min_retention]
    if len(ok):
        return float(ok.sort_values(["viol_trust", "se"], ascending=[True, False]).eta.iloc[0]), True
    return float(dv.loc[ret.idxmax()].eta), False


def operating_points(df, rule, select_family="id", alpha=None, min_retention=0.5, etas=None):
    """One row per gate x (family, split) of the sweep table df, at the gate's operating threshold.
    etas: optional {gate: (eta, feasible)} chosen outside (V4 A1.6: scripts/operating_ub.py, the tile-bootstrap
    upper-bound rule); gates without an entry fall back to `rule`."""
    key = lambda f, s, g: df[(df.family == f) & (df.split == s) & (df.gate == g)]  # noqa: E731
    if alpha is None:
        alpha = float(key(select_family, "val", "always_safe").viol_exec.iloc[0])
    sv_safe, sv_ai = key(select_family, "val", "always_safe").se.iloc[0], key(select_family, "val", "always_ai").se.iloc[0]
    groups = df[["family", "split"]].drop_duplicates().itertuples(index=False)
    groups = list(groups)
    ops = []
    for gname in df.gate.unique():
        if gname in REFERENCES:
            eta, feasible = np.nan, True
        elif etas is not None and gname in etas:
            eta, feasible = float(etas[gname][0]), bool(etas[gname][1])
        else:
            eta, feasible = choose(key(select_family, "val", gname), rule, alpha, sv_safe, sv_ai, min_retention)
        for f, sp in groups:
            d = key(f, sp, gname)
            d = d if np.isnan(eta) else d[np.isclose(d.eta, eta, rtol=1e-9, atol=0.0)]   # csv round trips may drop a digit
            x = d.iloc[0].to_dict()
            s, a, o = (key(f, sp, r).iloc[0] for r in REFERENCES[:3])
            x.update({"feasible_on_id_val": feasible, "rule": rule, "select_family": select_family, "alpha": alpha,
                      "se_safe": s.se, "se_ai": a.se, "se_oracle_gate": o.se, "se_gain_rel": x["se"] / s.se - 1,
                      "gain_retention": (x["se"] - s.se) / (a.se - s.se) if a.se - s.se > 1e-6 else np.nan,
                      "oracle_gate_share": (x["se"] - s.se) / (o.se - s.se), "viol_trust_always_ai": a.viol_trust})
            ops.append(x)
    return pd.DataFrame(ops)
