#!/usr/bin/env python
"""Summary of the closed-loop gate evaluation over training seeds with confidence intervals. PILOT-ERA (episode
bootstrap); the confirmatory tables use scripts/table_twolevel.py (tile bootstrap, M5 log 13.7); `ep` is shared.
(plan 10.6: >= 5 gate training seeds, >= 20 scenario seeds, 95 % intervals; method fixed here).

Input: an eval directory of scripts/eval_gates.py with one tag per training seed (``s0``..``s4``;
learned gates) and optionally ``refs`` (training-free gates). For every gate the operating point of
each seed is the one chosen on ID validation (operating_<tag>.csv).
Statistics per (gate, family, split):
  mean and std over training seeds;
  95 % percentile bootstrap interval over EPISODES (1,000 resamples, paired with the always-safe and
  always-AI roll-outs on the same resampled episodes; for learned gates the statistic is averaged
  over the seeds inside each resample).
Output: <dir>/summary.csv and a printed table.

  python scripts/summarize_gates.py runs/m4/eval_seeds
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

KEYS = ("n", "se_sum", "ack_sum", "trust", "viol_trust", "viol_exec", "tp", "fp", "fn")


def load(d, tag):
    z = np.load(os.path.join(d, f"episodes_{tag}.npz"))
    op = pd.read_csv(os.path.join(d, f"operating_{tag}.csv"))
    return z, op


def ep(z, gate, eta):
    key = f"{gate}|{eta!r}|"
    if key + "n" not in z.files:                       # float formatting of the csv round trip
        cand = [k for k in z.files if k.startswith(gate + "|") and k.endswith("|n")]
        et = np.array([float(k.split("|")[1]) for k in cand])
        key = cand[int(np.nanargmin(np.abs(et - eta)))][:-1] if not np.isnan(eta) else cand[0][:-1]
    return {k: z[key + k].astype(np.float64) for k in KEYS}


def stat(m, s, a, o, idx):
    """Metrics of one roll-out m on the episodes idx, with safe s, always-AI a, oracle gate o."""
    f = lambda x, k: x[k][idx].sum()  # noqa: E731
    n = f(m, "n")
    se, ses, sea, seo = f(m, "se_sum") / n, f(s, "se_sum") / n, f(a, "se_sum") / n, f(o, "se_sum") / n
    tr = f(m, "trust")
    return {"se_gain_rel": se / ses - 1, "gain_retention": (se - ses) / (sea - ses) if abs(sea - ses) > 1e-9 else np.nan,
            "oracle_gate_share": (se - ses) / (seo - ses), "viol_trust": f(m, "viol_trust") / tr if tr > 0 else np.nan,
            "trust_rate": tr / n, "bler": 1 - f(m, "ack_sum") / n}


REFS = ("always_safe", "always_ai", "oracle_gate", "salad", "salad_cqi", "lts", "lts_v")
FAMILY_ORDER = ("id", "mild", "hard", "f_delay", "f_cqi", "f_mobility", "f_load")   # pubstyle.FAMILY_ORDER (no plotting import here)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tags = sorted(os.path.basename(f)[9:-4] for f in glob.glob(os.path.join(args.dir, "episodes_*.npz")))
    data = {t: load(args.dir, t) for t in tags}
    z0 = data[tags[0]][0]
    fam, split = z0["family"], z0["split"]
    rng = np.random.default_rng(args.seed)
    gates = {}
    for t, (z, op) in data.items():
        for g in op.gate.unique():
            if g in REFS and g in gates:
                continue
            eta = float(op[(op.gate == g) & (op.family == "id") & (op.split == "val")].eta.iloc[0])
            gates.setdefault(g, []).append((t, eta))
    refs = {g: ep(data[gates[g][0][0]][0], g, np.nan) for g in REFS if g in gates}
    rows = []
    for (fm, sp) in sorted(set(zip(fam, split)), key=lambda x: (FAMILY_ORDER.index(x[0]) if x[0] in FAMILY_ORDER else 99, x[1] != "val")):
        base = np.flatnonzero((fam == fm) & (split == sp))
        boots = [rng.choice(base, len(base), replace=True) for _ in range(args.boot)]
        for g, runs in gates.items():
            ms = [ep(data[t][0], g, eta) for t, eta in runs]
            per_seed = [stat(m, refs["always_safe"], refs["always_ai"], refs["oracle_gate"], base) for m in ms]
            bs = [[stat(m, refs["always_safe"], refs["always_ai"], refs["oracle_gate"], b) for m in ms] for b in boots]
            row = {"gate": g, "family": fm, "split": sp, "seeds": len(ms), "episodes": len(base)}
            for k in per_seed[0]:
                v = np.array([p[k] for p in per_seed])
                bm = np.array([np.nanmean([x[k] for x in bb]) for bb in bs])
                row[k] = float(np.nanmean(v))
                row[k + "_std"] = float(np.nanstd(v)) if len(v) > 1 else 0.0
                row[k + "_lo"], row[k + "_hi"] = (float(np.nanpercentile(bm, 2.5)), float(np.nanpercentile(bm, 97.5))) if np.isfinite(bm).any() else (np.nan, np.nan)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.dir, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    fmt = lambda r, k, p=1, s=100: f"{s * r[k]:.{p}f} ±{s * r[k + '_std']:.{p}f} [{s * r[k + '_lo']:.{p}f}, {s * r[k + '_hi']:.{p}f}]"  # noqa: E731
    out = pd.DataFrame({"gate": df.gate, "family": df.family, "split": df.split, "seeds": df.seeds,
                        "SE gain % (±seed std) [95% CI]": [fmt(r, "se_gain_rel") for _, r in df.iterrows()],
                        "gain kept %": [fmt(r, "gain_retention", 0) for _, r in df.iterrows()],
                        "Viol_trust": [fmt(r, "viol_trust", 3, 1) for _, r in df.iterrows()],
                        "trust rate": [f"{r.trust_rate:.2f}" for _, r in df.iterrows()], "BLER": [f"{r.bler:.3f}" for _, r in df.iterrows()]})
    print(out[out.split == "test"].to_string(index=False))


if __name__ == "__main__":
    main()
