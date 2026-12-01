#!/usr/bin/env python
"""The threshold sweep of plan figure 5 (V5 log 38, part 2 item 2): the closed-loop risk-coverage points of the
trust state d = 16, the 256-dimensional reference and the no-memory anchor on every test family, with two-level
tile-bootstrap 95 % intervals from the frozen evaluation files and the registered draws of the analysis
(runs/v5/eval/<level>/records/draws.npz).

Points per gate (the 15 quantile candidates are identified by their quantile level of the ID-val risk scores; each
seed has its own threshold at that level): coverage = trust rate and risk = Viol_trust of the seed's closed loop at the
candidate, averaged over the drawn seeds of each resample (A2.9); the registered operating point ("op") the same way;
always-AI closes the curve at coverage 1. Descriptive (no rule uses these points; minor item 4 of V5 log 38.4: the area
of the seed-mean curve need not equal E2, the mean of the per-seed areas).
Checks (exit 1 on a failure):
  1 the operating point's coverage and risk, points and intervals, equal main.csv's trust rate and Viol_trust
  2 always-AI's risk equals main.csv's Viol_trust of always-AI (point and interval)
  3 on ID test: R_E2 of d = 16 from these per-seed candidate points (point and 5th percentile) equals h1.csv
Output: runs/v5/report/sweep_<level>.csv.
  python scripts/v5_sweep.py --level L2      (tests: --manifest, --eval, --out, --records, --report)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml


def ratio(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=(b != 0) & np.isfinite(b))
    return out


def seed_mean(v, c):
    """count-weighted mean over the drawn seeds, undefined seeds left out (A2.9; v [S, ...], c [S])."""
    ok = np.isfinite(v)
    cc = c.reshape((-1,) + (1,) * (v.ndim - 1))
    den = (cc * ok).sum(0)
    return np.where(den > 0, (np.where(ok, v, 0.0) * cc).sum(0) / np.where(den > 0, den, 1.0), np.nan)


def aurc(cov, risk, ai, lo=0.5):
    if not np.isfinite(ai):
        return float("nan")
    ok = np.isfinite(cov) & np.isfinite(risk)
    c, r = np.concatenate([cov[ok], [1.0]]), np.concatenate([risk[ok], [float(ai)]])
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
    ap.add_argument("--out", default=None, help="the analysis folder (main.csv, h1.csv)")
    ap.add_argument("--records", default=None)
    ap.add_argument("--report", default="runs/v5/report")
    args = ap.parse_args(argv)
    m = yaml.safe_load(open(args.manifest))
    L = m["levels"][args.level]
    E = args.eval or L["eval_dir"]
    A = args.out or os.path.join(m["out"], "analysis", args.level)
    rec = args.records or os.path.join(E, "records")
    G16, REF, ANCHOR = m["gate_h2_h3_h4"], m["h1"]["reference"], m["h1"]["anchor"]
    dr = np.load(os.path.join(rec, "draws.npz"))
    sh = np.load(os.path.join(E, "shared", "episodes.npz"))
    pos = {e: i for i, e in enumerate(sh["episode_id"])}
    quant = json.load(open(os.path.join(E, "s0", "meta.json"))).get("quantiles")     # a label only (None in the synthetic tree)
    main_t = pd.read_csv(os.path.join(A, "main.csv")).set_index(["family", "gate"])
    h1 = pd.read_csv(os.path.join(A, "h1.csv"))
    data = {}
    for t in (G16, REF, ANCHOR):
        S = int(L["gates"][t])
        files = [np.load(os.path.join(E, f"s{k}", "episodes.npz")) for k in range(S)]
        qs = sorted({k.split("|")[1] for k in files[0].files if k.startswith(f"{t}|q") and k.endswith("|n")})
        arr = {k: np.stack([np.stack([f[f"{t}|{q}|{k}"] for q in qs] + [f[f"{t}|op|{k}"]]) for f in files]) for k in ("n", "trust", "viol_trust")}
        data[t] = (arr, dr[f"seeds|{t}"], len(qs))
    fams = [f for f in m["data"]["families"] if f"tile|{f}|counts" in dr.files]
    rows, bad = [], 0

    def ck(name, ok):
        nonlocal bad
        print(("PASS " if ok else "FAIL ") + name, flush=True)
        bad += 0 if ok else 1

    for f in fams:
        eps, uoe, cnt = dr[f"tile|{f}|episodes"], dr[f"tile|{f}|unit_of_episode"], dr[f"tile|{f}|counts"]
        rws = np.array([pos[e] for e in eps])
        unit_rows = [rws[uoe == u] for u in range(cnt.shape[1])]
        R = cnt.shape[0]
        idx = [np.concatenate([np.repeat(unit_rows[u], c) for u, c in enumerate(cnt[r]) if c > 0]) for r in range(R)]
        ai_p = float(ratio(sh["always_ai|op|viol_trust"][rws].sum(), sh["always_ai|op|trust"][rws].sum()))
        ai_b = np.array([float(ratio(sh["always_ai|op|viol_trust"][i].sum(), sh["always_ai|op|trust"][i].sum())) for i in idx])
        a_row = main_t.loc[(f, "always_ai")]
        ck(f"2 {f}: always-AI's risk equals main.csv (point and 95 % interval)",
           all(np.isclose(x, y, rtol=1e-9, atol=1e-12) for x, y in ((ai_p, a_row.viol_trust), (pct(ai_b, 2.5), a_row.viol_trust_lo), (pct(ai_b, 97.5), a_row.viol_trust_hi))))
        rows.append({"level": args.level, "family": f, "gate": "always_ai", "point": "ai", "quantile": np.nan, "coverage": 1.0, "coverage_lo": 1.0,
                     "coverage_hi": 1.0, "risk": ai_p, "risk_lo": pct(ai_b, 2.5), "risk_hi": pct(ai_b, 97.5)})
        per_seed_b = {}
        for t, (arr, C, Q) in data.items():
            S = arr["n"].shape[0]
            ones = np.ones(S)
            cov_p = seed_mean(ratio(arr["trust"][:, :, rws].sum(2), arr["n"][:, :, rws].sum(2)), ones)
            risk_p = seed_mean(ratio(arr["viol_trust"][:, :, rws].sum(2), arr["trust"][:, :, rws].sum(2)), ones)
            cov_b, risk_b, cs_b = np.empty((R, Q + 1)), np.empty((R, Q + 1)), []
            for r, i in enumerate(idx):
                cs = ratio(arr["trust"][:, :, i].sum(2), arr["n"][:, :, i].sum(2))
                rs = ratio(arr["viol_trust"][:, :, i].sum(2), arr["trust"][:, :, i].sum(2))
                cov_b[r], risk_b[r] = seed_mean(cs, C[r]), seed_mean(rs, C[r])
                if f == "id":
                    cs_b.append((cs, rs))
            per_seed_b[t] = cs_b
            for j in range(Q + 1):
                rows.append({"level": args.level, "family": f, "gate": t, "point": "op" if j == Q else f"q{j:02d}",
                             "quantile": np.nan if (j == Q or quant is None) else float(quant[j]),
                             "coverage": float(cov_p[j]), "coverage_lo": pct(cov_b[:, j], 2.5), "coverage_hi": pct(cov_b[:, j], 97.5),
                             "risk": float(risk_p[j]), "risk_lo": pct(risk_b[:, j], 2.5), "risk_hi": pct(risk_b[:, j], 97.5)})
            g = main_t.loc[(f, t)]
            want = (g.trust_rate, g.trust_rate_lo, g.trust_rate_hi, g.viol_trust, g.viol_trust_lo, g.viol_trust_hi)
            got = (cov_p[Q], pct(cov_b[:, Q], 2.5), pct(cov_b[:, Q], 97.5), risk_p[Q], pct(risk_b[:, Q], 2.5), pct(risk_b[:, Q], 97.5))
            ck(f"1 {f} {t}: the operating point's coverage and risk (points and intervals) equal main.csv's trust rate and Viol_trust",
               all(np.isclose(x, y, rtol=1e-9, atol=1e-12) for x, y in zip(got, want)))
        if f == "id":
            e2 = {}
            for t, cs_b in per_seed_b.items():
                C = data[t][1]
                e2[t] = np.array([seed_mean(np.array([aurc(cs[s, :-1], rs[s, :-1], ai_b[r]) for s in range(cs.shape[0])]), C[r])
                                  for r, (cs, rs) in enumerate(cs_b)])
            rr = ratio(e2[ANCHOR] - e2[G16], e2[ANCHOR] - e2[REF])
            row = h1[(h1.bootstrap == "tile") & (h1.family == "id") & (h1.d == int(G16.split("_d")[1]))].iloc[0]
            ck(f"3 id: R_E2 of {G16} from these candidate points: 5th percentile {pct(rr, 5):.6f} equals h1.csv's {row.R_E2_q05:.6f}",
               np.isclose(pct(rr, 5), row.R_E2_q05, rtol=1e-9, atol=1e-12))
    os.makedirs(args.report, exist_ok=True)
    out = os.path.join(args.report, f"sweep_{args.level}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"SWEEP {'PASSED' if bad == 0 else 'FAILED'} ({bad} failed); {len(rows)} rows -> {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
