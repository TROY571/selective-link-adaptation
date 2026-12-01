#!/usr/bin/env python
"""Result tables with the two-level bootstrap of M5 log 10 (plan 10.6: one method, fixed in advance, reused).

For every gate of an evaluation directory (seeds = the tags s0, s1, ... of its eval_gates runs) and every family
(test split): SE gain over OLLA, gain retention (Eq. 24), Viol_trust, deferral, BLER of executed actions, violation
rate of executed actions, and precision / recall of the trust decision against the oracle gate label (Eq. 14; plan
10.3; the estimator of shift_tables.py, added in V4 log 22), at the operating point of --op (plan 9.8). Each metric
is the mean over the resampled seeds of the per-seed ratio on the resampled episodes (episodes paired across gates,
seeds resampled per gate); 95 % percentile intervals. The heuristic gate of the main table is the rule with the highest ID-val SE among those
feasible at alpha (ties: lower Viol_trust), as in M4 / M5 log 7. --cluster tile resamples start tiles instead of
episodes, with the same unit as h1_confirm.py (M5 log 13.7).

  python scripts/table_twolevel.py runs/v3s/l_main/eval --out runs/v3s/l_main/table_m4
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_gates import ep  # noqa: E402
from h1_confirm import cluster_ids, resampler  # noqa: E402  (one resampling unit for every table, plan 10.6)

FAMILIES = ("id", "mild", "hard")
REFS = ("always_safe", "always_ai", "oracle_gate", "salad", "salad_cqi", "lts", "lts_v")   # salad / lts: V4 proposer-free policy rows (A1.5), no threshold
HEURISTICS = ("heuristic_excess", "heuristic_nack", "heuristic_offset")


def load(d, op_name):
    tags = sorted((os.path.basename(f)[9:-4] for f in glob.glob(os.path.join(d, "episodes_s*.npz"))), key=lambda t: int(t[1:]))
    data, at, fam, split, ops = {}, {}, None, None, []
    for ti, t in enumerate(tags):
        z = np.load(os.path.join(d, f"episodes_{t}.npz"))
        op = pd.read_csv(os.path.join(d, f"{op_name}_{t}.csv"))
        ops.append(op)
        if fam is None:
            fam, split = z["family"], z["split"]
        assert (z["family"] == fam).all() and (z["split"] == split).all(), "episode order differs"
        for g in op.gate.unique():
            row = op[(op.gate == g) & (op.family == "id") & (op.split == "val")]
            eta = float(row.eta.iloc[0]) if g not in REFS else np.nan
            data.setdefault(g, []).append(ep(z, g, eta))
            at.setdefault(g, []).append(ti)              # gates may be evaluated in a subset of the tags
    stack = {g: {**{k: np.stack([m[k] for m in v]) for k in v[0]}, "tags": np.array(at[g])} for g, v in data.items()}
    return stack, fam, split, tags, pd.concat(ops)


def select_heuristic(ops):
    v = ops[(ops.family == "id") & (ops.split == "val") & ops.gate.isin(HEURISTICS)].groupby("gate").agg(
        se=("se", "mean"), viol=("viol_trust", "mean"), feasible=("feasible_on_id_val", "all")).reset_index()
    if v.empty:
        return None
    f = v[v.feasible]
    f = f if len(f) else v
    return f.sort_values(["se", "viol"], ascending=[False, True]).gate.iloc[0]


def metrics(m, ref, idx, seeds):
    """seeds index the gate's own runs; references are taken from the same evaluation tags."""
    s = lambda a: a[seeds][:, idx].sum(-1)  # noqa: E731
    tg = m["tags"][seeds]
    n = s(m["n"])
    se, trust = s(m["se_sum"]) / n, s(m["trust"]) / n
    viol = s(m["viol_trust"]) / np.maximum(s(m["trust"]), 1)
    tp, fp, fn = s(m["tp"]), s(m["fp"]), s(m["fn"])     # counts; undefined ratios (no trust / no oracle trust) are left out
    rs = lambda g: ref[g]["se_sum"][:, idx].sum(-1) / ref[g]["n"][:, idx].sum(-1)  # noqa: E731  per evaluation tag
    se_safe, se_ai = rs("always_safe")[tg], rs("always_ai")[tg]
    return {"se": se.mean(), "gain": (se / se_safe - 1).mean(), "retention": ((se - se_safe) / (se_ai - se_safe)).mean(),
            "viol_trust": np.nanmean(np.where(s(m["trust"]) > 0, viol, np.nan)), "deferral": (1 - trust).mean(),
            "bler": (1 - s(m["ack_sum"]) / n).mean(), "viol_exec": (s(m["viol_exec"]) / n).mean(),
            "precision": np.nanmean(np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)),
            "recall": np.nanmean(np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), np.nan))}


def main():
    global FAMILIES
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--op", default="operating")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cluster", choices=("episode", "tile"), default="episode",
                    help="bootstrap unit: episodes (M5 log 10) or start tiles (M5 log 13.7)")
    ap.add_argument("--data", default=None, help="--cluster tile: dataset root of the evaluated episodes")
    ap.add_argument("--families", default=",".join(FAMILIES), help="families to report (comma list; V4 adds f_delay,f_cqi,f_mobility,f_load)")
    args = ap.parse_args()
    FAMILIES = tuple(args.families.split(","))
    if args.cluster == "tile" and not args.data:
        ap.error("--cluster tile needs --data")
    data, fam, split, tags, ops = load(args.eval_dir, args.op)
    clusters = cluster_ids(args.data, fam, split) if args.cluster == "tile" else None
    S = len(tags)
    heur = select_heuristic(ops)
    ref = {g: data[g] for g in ("always_safe", "always_ai")}
    rng = np.random.default_rng(args.seed)
    rows = []
    for f in FAMILIES:
        base = np.flatnonzero((fam == f) & (split == "test"))
        if len(base) == 0:
            continue
        boots = {g: [] for g in data}
        draw = resampler(base, clusters, rng)
        for _ in range(args.boot):
            idx = draw()
            for g in data:
                Sg = len(data[g]["tags"])
                boots[g].append(metrics(data[g], ref, idx, rng.integers(0, Sg, Sg)))
        for g in data:
            pt = metrics(data[g], ref, base, np.arange(len(data[g]["tags"])))
            b = pd.DataFrame(boots[g])
            row = {"family": f, "gate": g, "main_table": g in REFS or g == heur or not g.startswith("heuristic_"),
                   "seeds": len(data[g]["tags"])}
            for k, v in pt.items():
                row[k] = float(v)
                row[k + "_lo"], row[k + "_hi"] = float(np.nanpercentile(b[k], 2.5)), float(np.nanpercentile(b[k], 97.5))
            rows.append(row)
    t = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    t.to_csv(os.path.join(args.out, f"table_twolevel{'_tile' if args.cluster == 'tile' else ''}.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    show = t.copy()
    for k, sc in (("gain", 100), ("retention", 100), ("viol_trust", 1), ("bler", 1)):
        show[k] = [f"{sc * a:.3g} [{sc * lo:.3g}, {sc * hi:.3g}]" for a, lo, hi in zip(t[k], t[k + "_lo"], t[k + "_hi"])]
    print(f"seeds {S}, bootstrap {args.boot} (two-level, {args.cluster} resampling), operating point '{args.op}', heuristic in the main table: {heur}")
    print(show[["family", "gate", "main_table", "gain", "retention", "viol_trust", "deferral", "bler"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
