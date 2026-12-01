#!/usr/bin/env python
"""Confirmatory H1 test of M5 log section 10 (pre-registered 2026-10-02).

Share of the memory benefit a d-dimensional trust state keeps, relative to the current-observation gate
(plan 9.7 ablation 4) and the raw-history gate (plan Table 7):

    M_X = X(current) - X(raw GRU),   R_X(d) = (X(current) - X(d)) / M_X,     X lower = better

  E1  Viol_trust at the operating point (plan 9.8: highest ID-val SE with Viol_trust <= alpha)
  E2  area under the closed-loop risk-coverage curve over coverage [0.5, 1] (mean risk; always-AI closes it at 1)
  E3  log-loss of the violation head on the fixed behaviour roll-out (eval_gates.py "<gate>|rec|ll_sum")
  S   (SE(raw GRU) - SE(d)) / SE_OLLA at the operating point

Two-level percentile bootstrap: episodes resampled (paired across gates), seeds resampled independently per
gate. --cluster tile (M5 log 13.7) resamples start tiles instead of episodes (all episodes of a drawn tile, paired across
gates): the splits are spatially clustered (ID test: 500 episodes from 43 tiles), so episodes are not independent. Pass(d): q05 of R_E1, R_E2, R_E3 >= RET and q95 of S <= 0.01, given q05 of every M_X > 0 (power).
Fixed sequence d = 64 .. 2; H1 supported if d* <= 16 on ID test. Also: n_test needed for a one-sided 95 %
half-width <= 0.1 on R (power analysis for the scale-up).

  python scripts/h1_confirm.py runs/v3/l1/h1dry/eval --out runs/v3/l1/h1dry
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

SEQUENCE = [64, 32, 16, 8, 4, 2]
DIMS = [2, 4, 8, 16, 32, 64, 128]
RET, DELTA_SE, COV_LO = 0.8, 0.01, 0.5
REF, ANCHOR = "raw_gru", "current_only"
FAMILIES = ("id", "mild", "hard")


def etas_of(z, gate):
    return sorted({float(k.split("|")[1]) for k in z.files if k.startswith(gate + "|") and k.endswith("|n")
                   and k.split("|")[1] not in ("nan", "rec")})


def load(eval_dir, gates, op_name="operating"):
    """Per gate: dict of arrays [S, B] (operating point), [S, E, B] (curve) and [S, B] (E3); references."""
    tags = sorted(os.path.basename(f)[9:-4] for f in glob.glob(os.path.join(eval_dir, "episodes_s*.npz")))
    data, ref, fam, split = {g: {"op": [], "curve": [], "e3": []} for g in gates}, None, None, None
    for t in tags:
        z = np.load(os.path.join(eval_dir, f"episodes_{t}.npz"))
        op = pd.read_csv(os.path.join(eval_dir, f"{op_name}_{t}.csv"))
        if fam is None:
            fam, split = z["family"], z["split"]
            ref = {g: ep(z, g, np.nan) for g in ("always_safe", "always_ai")}
        assert (z["family"] == fam).all() and (z["split"] == split).all(), "episode order differs"
        for g in gates:
            eta = float(op[(op.gate == g) & (op.family == "id") & (op.split == "val")].eta.iloc[0])
            data[g]["op"].append(ep(z, g, eta))
            ce = [ep(z, g, e) for e in etas_of(z, g)]
            data[g]["curve"].append({k: np.stack([c[k] for c in ce]) for k in ("n", "trust", "viol_trust")})
            data[g]["e3"].append({k: z[f"{g}|rec|{k}"].astype(np.float64) for k in ("ll_sum", "brier_sum", "n_lab")}
                                 if f"{g}|rec|ll_sum" in z.files else None)
    out = {}
    for g, d in data.items():                               # curves stay per seed: thresholds may differ in number
        out[g] = {"op": {k: np.stack([m[k] for m in d["op"]]) for k in ("n", "trust", "viol_trust", "se_sum")},
                  "curve": d["curve"],
                  "e3": ({k: np.stack([m[k] for m in d["e3"]]) for k in ("ll_sum", "n_lab")} if all(d["e3"]) else None)}
    return out, ref, fam, split, tags


def cluster_ids(root, fam, split, tile_m=20.0):
    """Start tile of every evaluated episode. The evaluation rows follow eval_gates.load_set: per family, per split, the
    sorted accepted files (src.eval.closed_loop.list_files); the row counts are checked against it."""
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.eval.closed_loop import list_files
    ids = np.empty(len(fam), dtype=object)
    k = 0
    while k < len(fam):
        f, sp = fam[k], split[k]
        n = int(np.argmax((fam[k:] != f) | (split[k:] != sp))) or (len(fam) - k)
        files = list_files(root, str(f), str(sp))
        assert len(files) == n, f"{f}/{sp}: {len(files)} accepted files vs {n} evaluated rows"
        for j, path in enumerate(files):
            with h5py.File(path, "r") as h:
                x, y = h["env/ue_pos"][0][:2]
            ids[k + j] = (str(f), int(np.floor(x / tile_m)), int(np.floor(y / tile_m)))
        k += n
    return ids


def resampler(base, clusters, rng):
    """Bootstrap index draw within `base`: episodes (clusters None) or whole start tiles."""
    if clusters is None:
        return lambda: rng.choice(base, len(base), replace=True)
    groups = {}
    for i in base:
        groups.setdefault(clusters[i], []).append(i)
    groups = [np.array(v) for v in groups.values()]
    return lambda: np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])


def aurc(cov, risk, ai_risk, lo=COV_LO):
    """Mean risk over coverage [lo, 1]; points sorted by coverage, always-AI at coverage 1."""
    c = np.concatenate([cov, [1.0]])
    r = np.concatenate([risk, [ai_risk]])
    o = np.argsort(c)
    c, r = c[o], r[o]
    grid = np.linspace(lo, 1.0, 101)
    return float(np.trapezoid(np.interp(grid, c, r), grid) / (1.0 - lo))


def gate_metrics(d, ref, idx, seeds):
    """Seed-mean of per-seed metrics on episodes idx, for the seed indices `seeds`."""
    sm = lambda a: a[:, idx].sum(-1)  # noqa: E731
    op = {k: sm(v)[seeds] for k, v in d["op"].items()}
    viol = np.mean(op["viol_trust"] / np.maximum(op["trust"], 1))
    se = np.mean(op["se_sum"] / op["n"])
    ai = ref["always_ai"]
    ai_risk = ai["viol_trust"][idx].sum() / max(ai["trust"][idx].sum(), 1)
    au = []
    for s in seeds:
        c = {k: v[:, idx].sum(-1) for k, v in d["curve"][s].items()}           # [E] per threshold
        au.append(aurc(c["trust"] / c["n"], c["viol_trust"] / np.maximum(c["trust"], 1), ai_risk))
    au = np.mean(au)
    ll = np.nan
    if d["e3"] is not None:
        e = {k: v[seeds][:, idx].sum(-1) for k, v in d["e3"].items()}
        ll = float(np.mean(e["ll_sum"] / e["n_lab"]))
    return {"E1": float(viol), "SE": float(se), "E2": float(au), "E3": ll}


def power_decomp(args):
    """n_test and seeds for a one-sided 95 % half-width <= 0.1 on R(d), d <= 16:
    var(R) ~ v_ep * n0 / n + v_seed * S0 / S (independent levels)."""
    gates = [f"trust_d{d}" for d in DIMS] + [REF, ANCHOR]
    data, ref, fam, split, tags = load(args.eval_dir, gates)
    S0 = len(tags)
    rng = np.random.default_rng(args.seed)
    clusters = cluster_ids(args.data, fam, split) if args.cluster == "tile" else None
    rows = []
    for f in FAMILIES:
        base = np.flatnonzero((fam == f) & (split == "test"))
        n0 = len(base)
        draw = resampler(base, clusters, rng)
        b_ep = {g: [] for g in gates}
        b_sd = {g: [] for g in gates}
        for _ in range(args.power_decomp):
            idx = draw()
            for g in gates:                 # seeds resampled independently per gate, as in the deciding bootstrap
                b_ep[g].append(gate_metrics(data[g], ref, idx, np.arange(S0)))
                b_sd[g].append(gate_metrics(data[g], ref, base, rng.integers(0, S0, S0)))
        E, Sd = ({g: pd.DataFrame(v) for g, v in b.items()} for b in (b_ep, b_sd))
        h2 = (0.1 / 1.645) ** 2
        for d in [2, 4, 8, 16]:
            g = f"trust_d{d}"
            for e in ("E1", "E2", "E3"):
                r = lambda B: (B[ANCHOR][e] - B[g][e]) / (B[ANCHOR][e] - B[REF][e])  # noqa: E731
                ve, vs = float(np.nanvar(r(E))), float(np.nanvar(r(Sd)))
                # smallest n with S = S0, and smallest S with n = 500 (plan) and n = 1000
                n_need = int(np.ceil(n0 * ve / (h2 - vs))) if h2 > vs else None
                s_need = {nn: (int(np.ceil(S0 * vs / (h2 - ve * n0 / nn))) if h2 > ve * n0 / nn else None) for nn in (500, 1000)}
                rows.append({"family": f, "d": d, "endpoint": e, "unit": args.cluster, "n_units": len(set(clusters[base])) if clusters is not None else n0,
                             "sd_episode": round(ve ** 0.5, 4), "sd_seed": round(vs ** 0.5, 4),
                             f"n_needed_at_{S0}_seeds": n_need, "seeds_needed_at_500": s_need[500], "seeds_needed_at_1000": s_need[1000]})
    t = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    t.to_csv(os.path.join(args.out, f"h1c_power_decomp{'_tile' if args.cluster == 'tile' else ''}.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(t.to_string(index=False))


def main():
    global REF, DIMS, SEQUENCE, FAMILIES
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ret", type=float, default=RET)
    ap.add_argument("--shift-endpoints", default="E2,E3",
                    help="M5 log 13.2: endpoints that decide H1-mild / H1-hard (E1 under shift measures threshold transfer; "
                         "reported, not deciding). ID (primary) always uses E1, E2, E3 and the throughput condition")
    ap.add_argument("--power-decomp", type=int, default=0,
                    help="N > 0: split the bootstrap variance of R(d) into an episode part (seeds fixed) and a seed part "
                         "(episodes fixed), N resamples each, and size the scale-up (episodes AND seeds)")
    ap.add_argument("--cluster", choices=("episode", "tile"), default="episode",
                    help="bootstrap unit: episodes (pre-registered M5 log 10) or start tiles (M5 log 13.7)")
    ap.add_argument("--data", default=None, help="--cluster tile: dataset root of the evaluated episodes (start positions)")
    ap.add_argument("--ref", default=REF, help="raw-history reference gate (V4 / plan amendment A1.1: raw_full, the unbounded recurrence)")
    ap.add_argument("--dims", default=",".join(map(str, DIMS)), help="trust-state sizes present in the evaluation (comma list; 128 = the same-architecture reference)")
    ap.add_argument("--sequence", default=None, help="fixed test sequence, descending (default: every size below 128, descending)")
    ap.add_argument("--families", default=",".join(FAMILIES), help="test families (comma list; the first is the primary, id)")
    args = ap.parse_args()
    REF, FAMILIES = args.ref, tuple(args.families.split(","))
    DIMS = [int(x) for x in args.dims.split(",")]
    SEQUENCE = [int(x) for x in args.sequence.split(",")] if args.sequence else sorted((d for d in DIMS if d < 128), reverse=True)
    if args.cluster == "tile" and not args.data:
        ap.error("--cluster tile needs --data")
    if args.power_decomp:
        return power_decomp(args)
    gates = [f"trust_d{d}" for d in DIMS] + [REF, ANCHOR]
    data, ref, fam, split, tags = load(args.eval_dir, gates)
    S = len(tags)
    rng = np.random.default_rng(args.seed)
    clusters = cluster_ids(args.data, fam, split) if args.cluster == "tile" else None
    rows, tests, power, untestable = [], [], [], {}
    for f in FAMILIES:
        base = np.flatnonzero((fam == f) & (split == "test"))
        n_ep = len(base)
        draw = resampler(base, clusters, rng)
        se_safe = ref["always_safe"]["se_sum"][base].sum() / ref["always_safe"]["n"][base].sum()
        point = {g: gate_metrics(data[g], ref, base, np.arange(S)) for g in gates}
        boot = {g: [] for g in gates}
        for _ in range(args.boot):
            idx = draw()
            for g in gates:
                boot[g].append(gate_metrics(data[g], ref, idx, rng.integers(0, S, S)))
        B = {g: pd.DataFrame(v) for g, v in boot.items()}
        for g in gates:
            rows.append({"family": f, "gate": g, **{k: round(v, 5) for k, v in point[g].items()}})
        M = {e: B[ANCHOR][e] - B[REF][e] for e in ("E1", "E2", "E3")}
        powered = {e: float(np.nanpercentile(M[e], 5)) > 0 for e in M}
        dec_f = ("E1", "E2", "E3") if f == "id" else tuple(args.shift_endpoints.split(","))
        untestable[f] = [e for e in dec_f if not powered[e]]      # M log 10: memory benefit not significant -> untestable
        stop = False
        for d in SEQUENCE + [d for d in DIMS if d not in SEQUENCE]:      # the sizes outside the sequence (128) as reference rows
            g = f"trust_d{d}"
            r = {e: (B[ANCHOR][e] - B[g][e]) / M[e] for e in M}
            s = (B[REF]["SE"] - B[g]["SE"]) / se_safe
            q = {e: float(np.nanpercentile(r[e], 5)) for e in r}
            dec = ("E1", "E2", "E3") if f == "id" else tuple(args.shift_endpoints.split(","))
            ok = (all(powered[e] for e in dec) and all(q[e] >= args.ret for e in dec)
                  and (f != "id" or float(np.percentile(s, 95)) <= DELTA_SE))
            in_seq = d in SEQUENCE and not stop
            tests.append({"family": f, "d": d, **{f"R_{e}": round((point[ANCHOR][e] - point[g][e]) / (point[ANCHOR][e] - point[REF][e]), 3)
                                                  for e in r},
                          **{f"R_{e}_q05": round(q[e], 3) for e in q}, "S_q95": round(float(np.percentile(s, 95)), 4),
                          "pass": ok, "in_sequence": in_seq})
            if d in SEQUENCE and not ok:
                stop = True
            for e in r:                     # power analysis: n_test for a one-sided 95 % half-width <= 0.1
                sd = float(np.nanstd(r[e]))
                power.append({"family": f, "d": d, "endpoint": e, "n_test": n_ep, "sd_R": round(sd, 4),
                              "n_needed": int(np.ceil(n_ep * (1.645 * sd / 0.1) ** 2)) if np.isfinite(sd) else None})
        print(f"[h1c] {f:5s} power: " + ", ".join(f"M_{e} = {float((point[ANCHOR][e] - point[REF][e])):.4f} "
                                                   f"(q05 {float(np.nanpercentile(M[e], 5)):.4f}) {'ok' if powered[e] else 'NOT POWERED'}"
                                                   for e in M), flush=True)
    res, tst, pw = pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(power)
    os.makedirs(args.out, exist_ok=True)
    sfx = "_tile" if args.cluster == "tile" else ""
    res.to_csv(os.path.join(args.out, f"h1c_metrics{sfx}.csv"), index=False)
    tst.to_csv(os.path.join(args.out, f"h1c_tests{sfx}.csv"), index=False)
    pw.to_csv(os.path.join(args.out, f"h1c_power{sfx}.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(f"\nseeds {S} ({', '.join(tags)}), bootstrap {args.boot} ({args.cluster} resampling), retention threshold {args.ret}")
    print(res.to_string(index=False))
    print(tst.to_string(index=False))
    for f in FAMILIES:
        t = tst[(tst.family == f) & tst.in_sequence & tst["pass"]]
        dstar = int(t.d.min()) if len(t) else None
        dec = "E1+E2+E3, S" if f == "id" else args.shift_endpoints.replace(",", "+")
        if untestable.get(f):
            verdict = f"UNTESTABLE (memory benefit not significant for {'+'.join(untestable[f])})"
        else:
            verdict = 'supported' if dstar is not None and dstar <= 16 else 'NOT supported'
        print(f"[h1c] {f:5s}: d* = {dstar} -> H1{'' if f == 'id' else '-' + f} {verdict}"
              f"  (deciding: {dec})" + ("  (primary)" if f == "id" else ""))
    need = pw[pw.d.isin([2, 4, 8, 16])].groupby(["family", "endpoint"]).n_needed.max()
    print("\n[h1c] test episodes needed per family for a half-width <= 0.1 on R(d), d <= 16 (max over d):")
    print(need.to_string())


if __name__ == "__main__":
    main()
