#!/usr/bin/env python
"""Mean predicted and observed violation rate per gate and family, from the registered reliability bins
(runs/v5/analysis/L<level>/reliability.csv), pooled over seeds and test episodes as the bins are.

A descriptive reading added after the results were known (V5 log 105, post hoc; no evaluation is run and no stored
output changes). The step sets are those of scripts/v5_analysis.py: a = every post-warm-up step of the gate's own
closed loop at its operating point, b = the steps on which the gate trusted the proposal, c = the behaviour roll-out;
ts_* = the same after temperature scaling. predicted = sum(p_sum) / sum(n), observed = sum(y_sum) / sum(n).

  python scripts/v5_trusted_risk.py [--levels L2,L1]   ->  runs/v5/report/trusted_risk_<level>.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def table(level: str) -> pd.DataFrame:
    r = pd.read_csv(ROOT / "runs/v5/analysis" / level / "reliability.csv")
    g = r.groupby(["family", "gate", "set"], sort=True)[["n", "p_sum", "y_sum"]].sum().reset_index()
    g = g[g.n > 0].copy()
    g["predicted"] = g.p_sum / g.n
    g["observed"] = g.y_sum / g.n
    return g[["family", "gate", "set", "n", "predicted", "observed"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="L2,L1")
    args = ap.parse_args(argv)
    for level in args.levels.split(","):
        t = table(level)
        out = ROOT / "runs/v5/report" / f"trusted_risk_{level}.csv"
        with open(out, "w", newline="\n", encoding="utf-8") as f:
            t.to_csv(f, index=False, lineterminator="\n")
        b = t[(t.set == "b") & (t.gate == "trust_d16") & (t.family.isin(["id", "f_cqi"]))]
        print(level, "rows", len(t), "->", out.relative_to(ROOT).as_posix())
        print(b.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
