#!/usr/bin/env python
"""V4 (plan amendment A1.6; V4 log 2.9): the tile-bootstrap upper-bound threshold rule, a pre-registered sensitivity next
to the primary alpha rule of plan 9.8.

For every learned gate of one evaluation tag: among its threshold candidates on the selection family's validation split
(the 15 risk quantiles and the refined point of eval_gates.py --refine), the operating threshold is the one with the
highest ID-val SE whose one-sided 95 % tile-bootstrap upper bound of Viol_trust is <= alpha (start tiles resampled with
replacement, the per-tile counts summed: a learn-then-test style guarantee under exchangeability of tiles). If no
candidate passes, the candidate with the lowest upper bound is taken and marked infeasible. Writes
operating_ub_<tag>.csv with the columns of operating_<tag>.csv (rule "ub"), to be tabled by
table_twolevel.py --op operating_ub.

  python scripts/operating_ub.py runs/v4/l_main/eval --tag s0 --data data/raw/m2_v4_eval
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from h1_confirm import cluster_ids, etas_of  # noqa: E402
from src.eval.operating import REFERENCES, operating_points  # noqa: E402
from summarize_gates import ep  # noqa: E402


def upper_bounds(z, gate, idx, onehot, W):
    """{eta: (point Viol_trust, one-sided 95 % upper bound)} on the episodes idx (tile one-hot [n, T], weights W [R, T])."""
    out = {}
    for eta in etas_of(z, gate):
        m = ep(z, gate, eta)
        tr, vi = m["trust"][idx] @ onehot, m["viol_trust"][idx] @ onehot          # per-tile sums [T]
        with np.errstate(divide="ignore", invalid="ignore"):
            point = float(vi.sum() / tr.sum()) if tr.sum() > 0 else np.nan
            res = (W @ vi) / (W @ tr)
        out[eta] = (point, float(np.nanquantile(res, 0.95)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", required=True, help="dataset root of the evaluated episodes (start tiles)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tile-m", type=float, default=20.0)
    ap.add_argument("--out", default=None, help="default: the evaluation folder")
    args = ap.parse_args()
    out = args.out or args.eval_dir
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(args.eval_dir, f"meta_{args.tag}.json")))
    alpha, sel = float(meta["alpha"]), meta["select_family"]
    df = pd.read_csv(os.path.join(args.eval_dir, f"sweep_{args.tag}.csv"))
    z = np.load(os.path.join(args.eval_dir, f"episodes_{args.tag}.npz"))
    fam, split = z["family"], z["split"]
    idx = np.flatnonzero((fam == sel) & (split == "val"))
    clusters = cluster_ids(args.data, fam, split, args.tile_m)
    lab = {}
    tid = np.array([lab.setdefault(clusters[i], len(lab)) for i in idx])
    T = len(lab)
    onehot = np.zeros((len(idx), T))
    onehot[np.arange(len(idx)), tid] = 1.0
    rng = np.random.default_rng(args.seed)
    W = np.stack([np.bincount(rng.integers(0, T, T), minlength=T) for _ in range(args.boot)]).astype(np.float64)
    gates = [g for g in df.gate.unique() if g not in REFERENCES]
    chosen, rows = {}, []
    for g in gates:
        ub = upper_bounds(z, g, idx, onehot, W)
        dv = df[(df.gate == g) & (df.family == sel) & (df.split == "val")]
        se = {float(r.eta): float(r.se) for r in dv.itertuples()}

        def se_of(e):                                                 # the csv round trip may differ in the last digit
            k = min(se, key=lambda x: abs(x - e)) if se else None
            return se[k] if k is not None and abs(k - e) <= 1e-9 * max(1.0, abs(e)) else None
        cands = [(e, se_of(e), p, u) for e, (p, u) in ub.items() if se_of(e) is not None]
        if not cands:
            print(f"[ub] {g}: no threshold candidate matches the sweep rows (npz etas {sorted(ub)[:3]}..., csv etas {sorted(se)[:3]}...)")
            continue
        ok = [c for c in cands if c[3] <= alpha]
        if ok:
            e, s_, p, u = max(ok, key=lambda c: c[1])
            chosen[g] = (e, True)
        else:
            e, s_, p, u = min(cands, key=lambda c: c[3])
            chosen[g] = (e, False)
        for c in cands:
            rows.append({"gate": g, "eta": c[0], "se_idval": c[1], "viol_point": c[2], "viol_ub95": c[3], "chosen": c[0] == e})
    op = operating_points(df, "ub", sel, alpha, etas=chosen)
    op.to_csv(os.path.join(out, f"operating_ub_{args.tag}.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, f"ub_candidates_{args.tag}.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["gate", "family", "split", "eta", "se", "se_gain_rel", "viol_trust", "trust_rate", "feasible_on_id_val"]
    print(f"[ub] tag {args.tag}: alpha {alpha:.4f}, {len(idx)} {sel}-val episodes in {T} tiles, {args.boot} resamples")
    print(op[(op.family == sel) & (op.split == "val")][cols].round(4).to_string(index=False))
    a = pd.read_csv(os.path.join(args.eval_dir, f"operating_{args.tag}.csv"))
    moved = [(g, float(a[(a.gate == g) & (a.family == sel) & (a.split == "val")].eta.iloc[0]), chosen[g][0]) for g in gates]
    print("[ub] alpha-rule eta -> ub-rule eta:", [(g, round(x, 5), round(y, 5)) for g, x, y in moved if x != y] or "no change")


if __name__ == "__main__":
    main()
