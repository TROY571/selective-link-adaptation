#!/usr/bin/env python
"""A2.9's two-sided 95 % intervals for the H1 quantities (V5 log 52). A2.9: "decisions use one-sided 95 % bounds; tables show two-sided 95 % intervals". The analysis
(scripts/v5_analysis.py) kept only the point and the deciding one-sided bound of the shares R_E1..R_E3(d), of S(d) and
V(d) (h1.csv) and of the memory benefits M_E1..M_E3 (h1_memory.csv). This script recomputes those quantities in every
resample of the tile bootstrap, from the frozen evaluation files and record D3's registered draws, with the analysis's
own functions (load_eval, Ctx, bundle, e2_values, e3_values, seed_counts, st.share, st._pct, ci) in the analysis's order
of operations, and adds the two-sided 95 % interval (2.5th and 97.5th percentiles of the same resamples). Nothing is
decided here: the verdicts stay those of summary.json, and the one-sided bounds written are checked to be the
analysis's exactly.

Checks (exit 1 on any failure; nothing is written then):
  1 the evaluation files read are the frozen ones (runs/v5/eval/SHA256_EVAL.csv and record D3's input list), and so are
    the meta.json and operating.csv files next to them (as scripts/v5_gain.py);
  2 record D3's draws and the environment fit: the test episodes of every family in the shared order, one seed-count
    column per seed of every H1 type, the resamples of bootstrap.json, this run's numpy equal to the analysis's, the
    analysis folder equal to bootstrap.json's analysis_out; the H1 sequence, reference and anchor of the manifest equal
    summary.json's (and, in a production run, A2.8's sequence);
  3 for every family and size: R_E1..R_E3, their 5th percentiles, S and V with their 95th percentiles, and the numbers of
    undefined draws equal h1.csv's tile rows exactly (NaN equal to NaN), and the (family, d) rows are exactly h1.csv's;
  4 for every family and endpoint: the memory benefit, its 5th percentile and the power condition equal h1_memory.csv's
    tile rows exactly, and the rows are exactly h1_memory.csv's;
  5 the intervals are consistent with the bounds of the same resamples: lo <= the 5th percentile (R, M), hi >= the 95th
    percentile (S, V), lo <= hi.
Outputs (written last, after every check; an existing file is never overwritten), in <report>:
  h1ci_<L>.csv         family, d, R_E<k> with _lo, _hi, _q05 and nan_R_E<k>; S and V with _lo, _hi, _q95 and nan_S, nan_V
  h1ci_memory_<L>.csv  family, endpoint, point, lo, hi, q05, powered
  h1ci_<L>.json        provenance: this run's commit, the analysis's commit, seed, resamples and numpy (bootstrap.json),
                       the inputs with the sha256 of the h1.csv, h1_memory.csv and summary.json compared, this run's numpy
                       and threads, the families, the check results, the elapsed time
--families (trial and tests only, and only with --report) restricts the run to a subset of record D3's families;
checks 3 and 4 then cover those families' rows. Run on lab245 in the analysis's environment (the venv; OMP/MKL/OPENBLAS/NUMEXPR threads 8, as
runs/v5_analysis.sh), because the matrix products must repeat the analysis's arithmetic:
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 python scripts/v5_h1ci.py --level L2
  (tests: --manifest, --eval, --out, --records, --report, --frozen, --families)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ENDPOINTS = ("E1", "E2", "E3")
OP_READ = ("n", "se_sum", "trust", "viol_trust")             # what SE and Viol_trust read (analysis per_seed)


def same(a, b):
    """exact equality; NaN equal to NaN (an undefined value)."""
    a, b = float(a), float(b)
    return (np.isnan(a) and np.isnan(b)) or a == b


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--families", default=None, help="trial and tests only: a comma list, a subset of record D3's families")
    ap.add_argument("--manifest", default=None, help="tests only (default: configs/v5/study.yaml)")
    ap.add_argument("--eval", default=None, help="tests only (default: the manifest's eval_dir)")
    ap.add_argument("--out", default=None, help="tests only: the analysis folder with h1.csv")
    ap.add_argument("--records", default=None, help="tests only: record D3's folder")
    ap.add_argument("--report", default=None, help="default: <out of the manifest>/report")
    ap.add_argument("--frozen", default="runs/v5/eval/SHA256_EVAL.csv")
    args = ap.parse_args(argv)
    if args.families is not None and args.report is None:            # a subset never goes to the production file names
        print("STOP: --families writes a partial result and needs its own --report folder (trial and tests only)", flush=True)
        return 1
    import v5_analysis as va
    import v5_paths
    from src.eval import v5_stats as st
    t0 = time.time()
    production = args.manifest is None
    if production:                                                   # the process name
        from src.utils.proc import set_title
        set_title(f"v5h1ci-{args.level}")
    m = v5_paths.load(args.manifest or v5_paths.MANIFEST)
    lv = m["levels"][args.level]
    eval_dir = args.eval or lv["eval_dir"]
    out = args.out or os.path.join(m["out"], "analysis", args.level)
    rec = args.records or os.path.join(eval_dir, "records")
    report = args.report or os.path.join(m["out"], "report")
    dst = {"h1": os.path.join(report, f"h1ci_{args.level}.csv"), "mem": os.path.join(report, f"h1ci_memory_{args.level}.csv"),
           "prov": os.path.join(report, f"h1ci_{args.level}.json")}
    for p in dst.values():
        if os.path.exists(p):
            print(f"STOP: {p} exists: nothing is overwritten", flush=True)
            return 1
    fails = []

    def fail(msg):
        fails.append(msg)
        print(f"FAIL {msg}", flush=True)

    def stop_if_failed():
        if fails:
            print(f"H1CI FAILED ({len(fails)} failures); nothing written", flush=True)
            return True
        return False

    def log(s):
        print(f"[h1ci {args.level}] {s} ({time.time() - t0:.0f}s)", flush=True)

    # check 1: the frozen evaluation files (as scripts/v5_gain.py)
    ids, fam, split, src, used = va.load_eval(eval_dir, lv)
    with open(args.frozen, encoding="utf-8") as fh:
        frozen = {r["path"]: r["sha256"] for r in csv.DictReader(fh)}
    boot = json.load(open(os.path.join(rec, "bootstrap.json"), encoding="utf-8"))
    for p, h in used.items():
        if frozen.get(p) != h:
            fail(f"1 {p}: sha256 {h} is not the frozen one ({frozen.get(p)})")
    if boot.get("inputs_sha256") != used:
        fail("1 the files read differ from record D3's input list (bootstrap.json inputs_sha256)")
    side = [os.path.join(os.path.dirname(p), n) for p in used for n in ("meta.json", "operating.csv")]
    for p in side:
        if os.path.exists(p) and frozen.get(p) != sha256(p):
            fail(f"1 {p}: not the frozen file")
    log(f"check 1: {len(used)} evaluation array files and {sum(os.path.exists(p) for p in side)} meta/operating files, "
        f"{'all frozen' if not fails else 'NOT all frozen'}")
    if stop_if_failed():
        return 1

    # check 2: record D3's draws, the environment and the H1 settings
    draws = np.load(os.path.join(rec, "draws.npz"))
    R = int(boot["resamples"])
    if boot.get("numpy") != np.__version__:
        fail(f"2 numpy {np.__version__} differs from the analysis's {boot.get('numpy')}")
    if os.path.normpath(str(boot.get("analysis_out"))) != os.path.normpath(out):
        fail(f"2 the analysis folder {out} is not bootstrap.json's analysis_out {boot.get('analysis_out')}")
    summ = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
    h1c = m["h1"]
    seq, REF, ANCHOR = [int(d) for d in h1c["sequence"]], h1c["reference"], h1c["anchor"]
    if seq != [int(d) for d in summ["sequence"]] or REF != summ["reference"] or ANCHOR != summ["anchor"]:
        fail(f"2 the manifest's H1 settings ({seq}, {REF}, {ANCHOR}) differ from summary.json's")
    if production and seq != va.A2_SEQUENCE:
        fail(f"2 the H1 sequence {seq} is not A2.8's")
    types = [ANCHOR, REF] + [f"trust_d{d}" for d in seq]
    C = {}
    for g in types:
        if g not in src:
            fail(f"2 {g}: no evaluation files")
            continue
        d = draws[f"seeds|{g}"]
        if d.shape != (R, src[g].S):
            fail(f"2 {g}: seed draws {d.shape}, expected ({R}, {src[g].S})")
            continue
        C[g] = va.seed_counts(src[g].S, d)
    for g in ("always_safe", "always_ai"):
        C[g] = np.ones((R + 1, 1))
    fams = list(boot["families"])
    if args.families is not None:
        sub = args.families.split(",")
        if not sub or any(f not in fams for f in sub) or len(set(sub)) != len(sub):
            fail(f"2 --families {sub} is not a subset of record D3's families {fams}")
        fams = [f for f in fams if f in sub]
    ctxs = {}
    for f in fams:
        base = np.flatnonzero((fam == f) & (split == "test"))
        if not np.array_equal(np.asarray(ids[base]).astype(str), draws[f"tile|{f}|episodes"]):
            fail(f"2 {f}: the test episodes differ from record D3's draws (membership or order)")
            continue
        ctx = va.Ctx(base, draws[f"tile|{f}|unit_of_episode"], draws[f"tile|{f}|counts"], draws[f"tile|{f}|units"])
        if ctx.W.shape[0] != R + 1:
            fail(f"2 {f}: {ctx.W.shape[0] - 1} resamples in the draws, bootstrap.json says {R}")
            continue
        for g in types:
            if g in src and not src[g].covers(ctx.base):
                fail(f"2 {f} {g}: the evaluation files do not cover the family's test episodes")
        ctxs[f] = ctx
    log(f"check 2: {R} resamples, families {fams}, {len(types)} H1 types, sequence {seq}, reference {REF}, anchor {ANCHOR}")
    if stop_if_failed():
        return 1

    # the analysis's values in every resample (tile bootstrap), type by type to bound the memory
    ai_vt, se_scale = {}, {}
    for f, ctx in ctxs.items():
        ai, _, _ = va.bundle({k: src["always_ai"].arr(f"op|{k}") for k in OP_READ}, ctx, C["always_ai"])
        sf, _, _ = va.bundle({k: src["always_safe"].arr(f"op|{k}") for k in OP_READ}, ctx, C["always_safe"])
        ai_vt[f], se_scale[f] = ai["viol_trust"], float(sf["se"][0])  # E2's closing point; S's fixed scale
    X = {f: {} for f in ctxs}
    for g in types:
        s = src[g]
        arrs = {k: s.arr(f"op|{k}") for k in OP_READ}
        qc = [c[0] for c in s.candidates(va.CAND_KEYS)]              # the quantile candidates only
        e3 = {k: s.arr(f"rec|{k}") for k in ("ll_sum", "n_lab")}
        for f, ctx in ctxs.items():
            vals, _, _ = va.bundle(arrs, ctx, C[g])
            e2, _ = va.e2_values(qc, ctx, C[g], ai_vt[f])
            e3v, _ = va.e3_values(e3, ctx, C[g])
            X[f][g] = {"E1": -vals["se"], "E2": e2, "E3": e3v, "SE": vals["se"], "VT": vals["viol_trust"]}
        del arrs, qc, e3
        log(f"{g}: {s.S} seeds, {len(ctxs)} families")

    # the H1 quantities with their bounds (as h1_rule) and the two-sided intervals of the same resamples
    rows, mrows = [], []
    for f in ctxs:
        x = X[f]
        for e in ENDPOINTS:
            Mx = x[ANCHOR][e] - x[REF][e]
            lo, hi = va.ci(Mx)
            mrows.append({"family": f, "endpoint": e, "point": float(Mx[0]), "lo": lo, "hi": hi, "q05": va.q05(Mx),
                          "powered": bool(st.powered(Mx[1:]))})
        for d in seq:
            t = f"trust_d{d}"
            r = {"family": f, "d": d}
            for e in ENDPOINTS:
                Re = st.share(x[ANCHOR][e], x[t][e], x[REF][e])
                r[f"R_{e}"] = float(Re[0])
                r[f"R_{e}_lo"], r[f"R_{e}_hi"] = va.ci(Re)
                r[f"R_{e}_q05"] = st._pct(Re[1:], 5)
                r[f"nan_R_{e}"] = int(np.isnan(Re[1:]).sum())
            for k, v in (("S", (x[REF]["SE"] - x[t]["SE"]) / se_scale[f]), ("V", x[t]["VT"] - x[REF]["VT"])):
                r[k] = float(v[0])
                r[f"{k}_lo"], r[f"{k}_hi"] = va.ci(v)
                r[f"{k}_q95"] = st._pct(v[1:], 95)
                r[f"nan_{k}"] = int(np.isnan(v[1:]).sum())
            rows.append(r)

    # check 3: the analysis's h1.csv, exactly
    h1 = pd.read_csv(os.path.join(out, "h1.csv"), float_precision="round_trip")
    h1 = h1[(h1.bootstrap == "tile") & h1.family.isin(list(ctxs))].set_index(["family", "d"])
    cols3 = [f"R_{e}" for e in ENDPOINTS] + [f"R_{e}_q05" for e in ENDPOINTS] + ["S", "S_q95", "V", "V_q95"] + \
            [f"nan_R_{e}" for e in ENDPOINTS] + ["nan_S", "nan_V"]
    got = {(r["family"], r["d"]) for r in rows}
    if got != set(h1.index):
        fail(f"3 the rows differ from h1.csv's tile rows: {len(set(h1.index) - got)} missing, {len(got - set(h1.index))} extra")
    for r in rows:
        k = (r["family"], r["d"])
        if k in h1.index:
            for c in cols3:
                if not same(r[c], h1.loc[k, c]):
                    fail(f"3 {k[0]} d={k[1]} {c}: recomputed {r[c]!r}, h1.csv {h1.loc[k, c]!r}")
    # check 4: the analysis's h1_memory.csv, exactly
    hm = pd.read_csv(os.path.join(out, "h1_memory.csv"), float_precision="round_trip")
    hm = hm[(hm.bootstrap == "tile") & hm.family.isin(list(ctxs))].set_index(["family", "endpoint"])
    gotm = {(r["family"], r["endpoint"]) for r in mrows}
    if gotm != set(hm.index):
        fail(f"4 the rows differ from h1_memory.csv's tile rows: {len(set(hm.index) - gotm)} missing, {len(gotm - set(hm.index))} extra")
    for r in mrows:
        k = (r["family"], r["endpoint"])
        if k in hm.index:
            for c in ("point", "q05"):
                if not same(r[c], hm.loc[k, c]):
                    fail(f"4 {k[0]} {k[1]} {c}: recomputed {r[c]!r}, h1_memory.csv {hm.loc[k, c]!r}")
            if bool(r["powered"]) != bool(hm.loc[k, "powered"]):
                fail(f"4 {k[0]} {k[1]} powered: recomputed {r['powered']}, h1_memory.csv {hm.loc[k, 'powered']}")
    # check 5: the intervals against the bounds of the same resamples
    for r in rows:
        for e in ENDPOINTS:
            lo, hi, q = r[f"R_{e}_lo"], r[f"R_{e}_hi"], r[f"R_{e}_q05"]
            if np.isfinite(q) and not (lo <= q <= hi):
                fail(f"5 {r['family']} d={r['d']} R_{e}: interval [{lo}, {hi}] and the 5th percentile {q} are inconsistent")
        for k in ("S", "V"):
            lo, hi, q = r[f"{k}_lo"], r[f"{k}_hi"], r[f"{k}_q95"]
            if np.isfinite(q) and not (lo <= q <= hi):
                fail(f"5 {r['family']} d={r['d']} {k}: interval [{lo}, {hi}] and the 95th percentile {q} are inconsistent")
    for r in mrows:
        if np.isfinite(r["q05"]) and not (r["lo"] <= r["q05"] <= r["hi"]):
            fail(f"5 {r['family']} {r['endpoint']} M: interval [{r['lo']}, {r['hi']}] and the 5th percentile {r['q05']} are inconsistent")
    log(f"checks 3-5: {len(rows)} H1 rows and {len(mrows)} memory rows compared with h1.csv and h1_memory.csv")
    if stop_if_failed():
        return 1

    ok = not fails                                                   # True here: every failure returned above
    os.makedirs(report, exist_ok=True)
    compared = {p: sha256(p) for p in (os.path.join(out, n) for n in ("h1.csv", "h1_memory.csv", "summary.json"))}
    prov = {"level": args.level, "script": "scripts/v5_h1ci.py (A2.9 two-sided intervals of the H1 quantities; V5 log 52)",
            "code_version": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "analysis": {k: boot.get(k) for k in ("code_version", "generator", "seed", "resamples", "numpy", "analysis_out")},
            "bootstrap": "tile (A2.9: the tile result decides; the episode bootstrap is a sensitivity and not repeated here)",
            "families": list(ctxs), "sequence": seq, "reference": REF, "anchor": ANCHOR,
            "inputs": {"evaluation_files": len(used), "frozen_list": args.frozen, "records": rec,
                       "compared_sha256": compared},                    # the analysis outputs of checks 2-4
            "numpy": np.__version__,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "rows": len(rows), "memory_rows": len(mrows),
            "checks": {k: ok for k in ("1_frozen_inputs", "2_draws_environment_settings", "3_h1_csv_exactly",
                                        "4_h1_memory_csv_exactly", "5_intervals_consistent_with_bounds")},
            "elapsed_s": round(time.time() - t0)}
    pd.DataFrame(rows).to_csv(dst["h1"], index=False, lineterminator="\n")
    pd.DataFrame(mrows).to_csv(dst["mem"], index=False, lineterminator="\n")
    json.dump(prov, open(dst["prov"], "w", encoding="utf-8"), indent=1)
    print(f"H1CI PASSED: {len(rows)} H1 rows and {len(mrows)} memory rows (points and bounds equal to the analysis's exactly) "
          f"-> {dst['h1']}, {dst['mem']} ({time.time() - t0:.0f}s; threads {os.environ.get('OMP_NUM_THREADS')})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
