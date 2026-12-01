#!/usr/bin/env python
"""Record D3 check on the real records (A2.15 item 6: "from these records alone, the registered bootstrap reproduces a
sample of the reported intervals exactly"; V5 log 36).

From the evaluation files (the per-episode sufficient statistics) and the bootstrap draws that scripts/v5_analysis.py
wrote (runs/v5/eval/L<level>/records/draws.npz), this script recomputes, with its own code, a sample of the reported
numbers on the ID test set (tile bootstrap) and compares them with the written tables:
  main.csv  the trust state d = 16: the 95 % interval of SE
  h2h3.csv  rule 1 (relative reduction of Viol_trust against always-AI) and rule 2 (gain retention): 5th percentiles
  h1.csv    at d = 16: the shares R_E1, R_E2, R_E3 (5th percentiles), S and V (95th percentiles)
These cover the operating-point sums, the 15 quantile candidates (E2), the behaviour roll-out (E3), the shared references
and the seed draws of the trust state, the reference and the anchor. Agreement to a relative 1e-9 is required (the
summation order differs from the analysis's). Exit 0 = D3 CHECK PASSED.

  python scripts/v5_d3_check.py --level L2
  (tests: --manifest, --eval, --out and --records point to another tree)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml


def ratio(a, b):
    """a / b; NaN where b == 0 (an undefined rate is not 0)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=(b != 0) & np.isfinite(b))
    return out


def seed_mean(v, counts):
    """Count-weighted mean over the drawn seeds of one resample, undefined seeds left out; NaN if all are undefined."""
    ok = np.isfinite(v)
    den = float((counts * ok).sum())
    return float((np.where(ok, v, 0.0) * counts).sum() / den) if den > 0 else float("nan")


def aurc(cov, risk, ai, lo=0.5):
    """Normalised area under the risk-coverage curve over [lo, 1]: the defined candidate points closed by always-AI at
    coverage 1, linear between points and flat below the lowest, trapezoid rule on 101 grid points."""
    if not np.isfinite(ai):
        return float("nan")
    ok = np.isfinite(cov) & np.isfinite(risk)
    c = np.concatenate([cov[ok], [1.0]])
    r = np.concatenate([risk[ok], [float(ai)]])
    o = np.argsort(c, kind="stable")
    g = np.linspace(lo, 1.0, 101)
    y = np.interp(g, c[o], r[o])
    return float(np.sum(np.diff(g) * (y[1:] + y[:-1]) / 2.0) / (1.0 - lo))


def pct(x, p):
    x = np.asarray(x, np.float64)
    return float(np.nanpercentile(x, p)) if np.isfinite(x).any() else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--manifest", default="configs/v5/study.yaml")
    ap.add_argument("--eval", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--records", default=None)
    args = ap.parse_args(argv)
    m = yaml.safe_load(open(args.manifest))
    L = m["levels"][args.level]
    E = args.eval or L["eval_dir"]
    out = args.out or os.path.join(m["out"], "analysis", args.level)
    rec = args.records or os.path.join(E, "records")
    G16, REF, ANCHOR = m["gate_h2_h3_h4"], m["h1"]["reference"], m["h1"]["anchor"]

    dr = np.load(os.path.join(rec, "draws.npz"))
    sh = np.load(os.path.join(E, "shared", "episodes.npz"))
    pos = {e: i for i, e in enumerate(sh["episode_id"])}
    eps, uoe, cnt = dr["tile|id|episodes"], dr["tile|id|unit_of_episode"], dr["tile|id|counts"]
    rows = np.array([pos[e] for e in eps])
    unit_rows = [rows[uoe == u] for u in range(cnt.shape[1])]
    R = cnt.shape[0]
    idx = [np.concatenate([np.repeat(unit_rows[u], c) for u, c in enumerate(cnt[r]) if c > 0]) for r in range(R)]

    def ref_rate(g, num, den, r):
        return float(ratio(sh[f"{g}|op|{num}"][idx[r]].sum(), sh[f"{g}|op|{den}"][idx[r]].sum()))

    se_ai = np.array([ref_rate("always_ai", "se_sum", "n", r) for r in range(R)])
    se_safe = np.array([ref_rate("always_safe", "se_sum", "n", r) for r in range(R)])
    vt_ai = np.array([ref_rate("always_ai", "viol_trust", "trust", r) for r in range(R)])
    se_olla = float(ratio(sh["always_safe|op|se_sum"][rows].sum(), sh["always_safe|op|n"][rows].sum()))   # full split

    X = {}
    for t in (G16, REF, ANCHOR):
        S = int(L["gates"][t])
        files = [np.load(os.path.join(E, f"s{k}", "episodes.npz")) for k in range(S)]
        qs = sorted({k.split("|")[1] for k in files[0].files if k.startswith(f"{t}|q") and k.endswith("|n")})
        op = {k: np.stack([f[f"{t}|op|{k}"] for f in files]) for k in ("se_sum", "n", "viol_trust", "trust")}
        qa = {k: np.stack([[f[f"{t}|{q}|{k}"] for q in qs] for f in files]) for k in ("n", "trust", "viol_trust")}
        e3 = {k: np.stack([f[f"{t}|rec|{k}"] for f in files]) for k in ("ll_sum", "n_lab")}
        C = dr[f"seeds|{t}"]
        se, vt, e2, ll = (np.full(R, np.nan) for _ in range(4))
        for r in range(R):
            i = idx[r]
            se_s = ratio(op["se_sum"][:, i].sum(1), op["n"][:, i].sum(1))
            vt_s = ratio(op["viol_trust"][:, i].sum(1), op["trust"][:, i].sum(1))
            qn, qt, qv = (qa[k][:, :, i].sum(2) for k in ("n", "trust", "viol_trust"))
            e2_s = np.array([aurc(ratio(qt[s], qn[s]), ratio(qv[s], qt[s]), vt_ai[r]) for s in range(S)])
            ll_s = ratio(e3["ll_sum"][:, i].sum(1), e3["n_lab"][:, i].sum(1))
            se[r], vt[r], e2[r], ll[r] = (seed_mean(v, C[r]) for v in (se_s, vt_s, e2_s, ll_s))
        X[t] = {"se": se, "vt": vt, "E1": -se, "E2": e2, "E3": ll}
        print(f"[d3] {t}: {S} seeds, {len(qs)} candidates, {R} resamples recomputed", flush=True)

    a, g, rf = X[ANCHOR], X[G16], X[REF]
    got = {
        ("main", "se_lo"): pct(g["se"], 2.5),
        ("main", "se_hi"): pct(g["se"], 97.5),
        ("h2h3", "1 / H2"): pct(ratio(vt_ai - g["vt"], vt_ai), 5),
        ("h2h3", "2 / H3"): pct(ratio(g["se"] - se_safe, se_ai - se_safe), 5),
        ("h1", "R_E1_q05"): pct(ratio(a["E1"] - g["E1"], a["E1"] - rf["E1"]), 5),
        ("h1", "R_E2_q05"): pct(ratio(a["E2"] - g["E2"], a["E2"] - rf["E2"]), 5),
        ("h1", "R_E3_q05"): pct(ratio(a["E3"] - g["E3"], a["E3"] - rf["E3"]), 5),
        ("h1", "S_q95"): pct((rf["se"] - g["se"]) / se_olla, 95),
        ("h1", "V_q95"): pct(g["vt"] - rf["vt"], 95),
    }
    mt = pd.read_csv(os.path.join(out, "main.csv")).set_index(["family", "gate"])
    h23 = pd.read_csv(os.path.join(out, "h2h3.csv"))
    h1 = pd.read_csv(os.path.join(out, "h1.csv"))
    h1r = h1[(h1.bootstrap == "tile") & (h1.family == "id") & (h1.d == 16)]
    want = {
        ("main", "se_lo"): float(mt.loc[("id", G16), "se_lo"]),
        ("main", "se_hi"): float(mt.loc[("id", G16), "se_hi"]),
        ("h2h3", "1 / H2"): float(h23[(h23.bootstrap == "tile") & (h23.rule == "1 / H2")].q05.iloc[0]),
        ("h2h3", "2 / H3"): float(h23[(h23.bootstrap == "tile") & (h23.rule == "2 / H3")].q05.iloc[0]),
        **{("h1", c): float(h1r[c].iloc[0]) for c in ("R_E1_q05", "R_E2_q05", "R_E3_q05", "S_q95", "V_q95")},
    }
    bad = 0
    for k in got:
        x, y = got[k], want[k]
        ok = (np.isnan(x) and np.isnan(y)) or bool(np.isclose(x, y, rtol=1e-9, atol=1e-12))
        rel = abs(x - y) / max(abs(y), 1e-300) if np.isfinite(x) and np.isfinite(y) else float("nan")
        print(f"{'PASS' if ok else 'FAIL'} {k[0]} {k[1]}: recomputed {x!r}, table {y!r}, relative difference {rel:.1e}", flush=True)
        bad += 0 if ok else 1
    print(f"D3 CHECK {'PASSED' if not bad else 'FAILED'} ({bad} of {len(got)} differ; level {args.level}, ID test, tile bootstrap, {R} resamples)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
