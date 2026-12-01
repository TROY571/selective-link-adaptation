#!/usr/bin/env python
"""Post hoc diagnostic beyond A2 (V5 log 73-74, E52): the distance of every bound of the independent check from its
registered threshold, in Monte Carlo errors of the registered draw. Inputs: the independent recomputation (runs/v5/independent/<L>/independent_<L>.csv:
bound and mc_se, the standard deviation of the bound over 1,000 resamples of the 2,000 bootstrap replicates) and the
registered thresholds in runs/v5/analysis/<L>/summary.json (rule 1: H2.threshold; rule 2: H3.threshold; rule 3:
share_min for R_E, s_max for S, v_max for V; the memory benefits and the H4 contrasts: 0, "positive" in A2). Writes
runs/v5/independent/posthoc_mc_margins.csv (one row per bound of the check's scope, sorted by the distance margin_mc;
side_mc is the same distance signed, positive on the passing side: a q05 bound above, a q95 bound below its threshold) and
prints the closest rows. The scope is the independent check's (V5 log 73-74): rules 1 and 2, the memory benefits, the H1
quantities at d = 16, 24, 32 (level 2) and 32, 48 (level 1), the H4 contrasts; the larger walked sizes are not in it.
Changes no number and no verdict: the registered draw decides.
  python scripts/v5_mc_margins.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "v5" / "independent" / "posthoc_mc_margins.csv"


def thresholds(summary):
    return {"rule1": summary["H2"]["threshold"], "rule2": summary["H3"]["threshold"], "H1_memory": 0.0,
            "H1_R": summary["share_min"], "H1_S": summary["s_max"], "H1_V": summary["v_max"], "H4_contrast": 0.0}


def main():
    rows = []
    for lv in ("L2", "L1"):
        d = pd.read_csv(ROOT / "runs" / "v5" / "independent" / lv / f"independent_{lv}.csv")
        thr = thresholds(json.load(open(ROOT / "runs" / "v5" / "analysis" / lv / "summary.json")))
        for r in d[~d.quantity.str.startswith("main_")].itertuples():
            t = [v for k, v in thr.items() if r.quantity.startswith(k)]
            assert len(t) == 1, r.quantity
            side = (t[0] - r.bound) if r.bound_kind == "q95" else (r.bound - t[0])   # positive: the passing side
            rows.append({"level": lv, "quantity": r.quantity, "family": r.family, "d_or_gate": r.d_or_gate,
                         "bound_kind": r.bound_kind, "bound": r.bound, "threshold": t[0], "mc_se": r.mc_se,
                         "margin_mc": abs(r.bound - t[0]) / r.mc_se, "side_mc": side / r.mc_se})
    m = pd.DataFrame(rows).sort_values("margin_mc", kind="stable").reset_index(drop=True)
    m.to_csv(OUT, index=False, lineterminator="\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(m)} bounds; Monte Carlo error {m.mc_se.min():.2e} to "
          f"{m.mc_se.max():.4f}")
    print(m.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
