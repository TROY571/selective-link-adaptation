#!/usr/bin/env python
"""E46 (V5 log 45, 47): the gain over OLLA, SE(g) / SE(OLLA) - 1, computed inside each resample (A2.9: "Ratios (R,
retention, relative reduction) are computed inside each resample"), for every row of the analysis's main table, from the
frozen evaluation files and record D3's registered draws, with the analysis's own functions (load_eval, Ctx, bundle,
seed_counts, ci). The ratio is formed from the seed-mean SEs inside each resample, the analysis's convention for the
retention (add_reference_ratios); OLLA has no seed level, so this equals the seed mean of the per-seed ratios. Until this
fix the report scripts printed the SE interval divided by OLLA's point SE (scripts/v5_tables.py, scripts/plot_v5.py). No
decision depends on the gain (H3 uses the retention, which the analysis computes per resample); the result only
replaces those printed intervals.

Checks (exit 1 on any failure; nothing is written then):
  1 the evaluation files read are the frozen ones: the sha256 of every evaluation array file (episodes.npz) that load_eval
    reads equals the frozen list (runs/v5/eval/SHA256_EVAL.csv) and record D3's input list (bootstrap.json
    inputs_sha256), and so does the sha256 of every meta.json and operating.csv it reads;
  2 record D3's draws and environment fit: the test episodes of every family in the shared order, one seed-count column
    per seed of every learned type, the number of resamples of bootstrap.json, this run's numpy version equal to the
    analysis's, and the analysis folder equal to bootstrap.json's analysis_out;
  3 the recomputed SE (point and two-sided 95 % interval) equals main.csv's exactly for every row (NaN equal to NaN), and
    the rows are exactly main.csv's rows;
  4 OLLA's gain is exactly 0 in the point and in every resample.
Output (written last, after every check): <report>/gain_<L>.csv with family, gate, seeds, se, se_lo, se_hi, gain,
gain_lo, gain_hi; <report>/gain_<L>.json, the provenance (commit, the analysis's commit, seed, resamples and numpy from
bootstrap.json, the inputs, this run's numpy and threads, the check results). An existing gain_<L>.csv is never
overwritten. The frozen list's path is fixed (--frozen), as in scripts/v5_sweep.py; the other paths come from the manifest.
Run on lab245 in the analysis's environment (the venv; OMP/MKL/OPENBLAS/NUMEXPR threads 8, as runs/v5_analysis.sh):
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 python scripts/v5_gain.py --level L2
  (tests: --manifest, --eval, --out, --records, --report, --frozen)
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
    ap.add_argument("--manifest", default=None, help="tests only (default: configs/v5/study.yaml)")
    ap.add_argument("--eval", default=None, help="tests only (default: the manifest's eval_dir)")
    ap.add_argument("--out", default=None, help="tests only: the analysis folder with main.csv")
    ap.add_argument("--records", default=None, help="tests only: record D3's folder")
    ap.add_argument("--report", default=None, help="default: <out of the manifest>/report")
    ap.add_argument("--frozen", default="runs/v5/eval/SHA256_EVAL.csv")
    args = ap.parse_args(argv)
    import v5_analysis as va
    import v5_paths
    from src.eval import v5_stats as st
    t0 = time.time()
    if args.manifest is None:                                          # production run: the process name
        from src.utils.proc import set_title
        set_title(f"v5gain-{args.level}")
    m = v5_paths.load(args.manifest or v5_paths.MANIFEST)
    lv = m["levels"][args.level]
    eval_dir = args.eval or lv["eval_dir"]
    out = args.out or os.path.join(m["out"], "analysis", args.level)
    rec = args.records or os.path.join(eval_dir, "records")
    report = args.report or os.path.join(m["out"], "report")
    csv_path = os.path.join(report, f"gain_{args.level}.csv")
    if os.path.exists(csv_path):
        print(f"STOP: {csv_path} exists: nothing is overwritten", flush=True)
        return 1
    fails = []

    def fail(msg):
        fails.append(msg)
        print(f"FAIL {msg}", flush=True)

    def stop_if_failed():
        if fails:
            print(f"GAIN FAILED ({len(fails)} failures); nothing written", flush=True)
            return True
        return False

    # check 1: the frozen evaluation files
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
    print(f"check 1: {len(used)} evaluation array files and {sum(os.path.exists(p) for p in side)} meta/operating files, "
          f"{'all frozen' if not fails else 'NOT all frozen'} ({time.time() - t0:.0f}s)", flush=True)
    if stop_if_failed():
        return 1

    # check 2: record D3's draws and the environment
    draws = np.load(os.path.join(rec, "draws.npz"))
    R = int(boot["resamples"])
    if boot.get("numpy") != np.__version__:
        fail(f"2 numpy {np.__version__} differs from the analysis's {boot.get('numpy')}")
    if os.path.normpath(str(boot.get("analysis_out"))) != os.path.normpath(out):
        fail(f"2 the analysis folder {out} is not bootstrap.json's analysis_out {boot.get('analysis_out')}")
    learned = list(lv["gates"]) + list(lv.get("ablations") or {})
    C = {}
    for g, s in src.items():
        if g in learned:
            d = draws[f"seeds|{g}"]
            if d.shape != (R, s.S):
                fail(f"2 {g}: seed draws {d.shape}, expected ({R}, {s.S})")
                continue
            C[g] = va.seed_counts(s.S, d)
        else:
            C[g] = np.ones((R + 1, 1))
    ctxs = {}
    for f in boot["families"]:
        base = np.flatnonzero((fam == f) & (split == "test"))
        if not np.array_equal(np.asarray(ids[base]).astype(str), draws[f"tile|{f}|episodes"]):
            fail(f"2 {f}: the test episodes differ from record D3's draws (membership or order)")
            continue
        ctx = va.Ctx(base, draws[f"tile|{f}|unit_of_episode"], draws[f"tile|{f}|counts"], draws[f"tile|{f}|units"])
        if ctx.W.shape[0] != R + 1:
            fail(f"2 {f}: {ctx.W.shape[0] - 1} resamples in the draws, bootstrap.json says {R}")
            continue
        ctxs[f] = ctx
    if stop_if_failed():
        return 1

    # checks 3 and 4, per family and row
    main_t = pd.read_csv(os.path.join(out, "main.csv"), float_precision="round_trip")
    rows, done = [], set()
    for f, ctx in ctxs.items():
        def se_of(g):
            s = src[g]
            vals, _, _ = va.bundle({"se_sum": s.arr("op|se_sum"), "n": s.arr("op|n")}, ctx, C[g])
            return vals["se"]

        safe = se_of("always_safe")
        g0 = st.ratio(safe, safe) - 1.0
        if not (np.isfinite(g0).all() and (g0 == 0.0).all()):
            fail(f"4 {f}: OLLA's own gain is not 0 in every resample")
        for _, mr in main_t[main_t.family == f].iterrows():
            g = mr.gate
            if g not in src or not src[g].covers(ctx.base):
                fail(f"3 {f} {g}: a main.csv row without evaluation files for this family")
                continue
            se = se_of(g)
            lo, hi = va.ci(se)
            if not (same(se[0], mr.se) and same(lo, mr.se_lo) and same(hi, mr.se_hi)):
                fail(f"3 {f} {g}: SE {se[0]!r} [{lo!r}, {hi!r}] differs from main.csv {mr.se!r} [{mr.se_lo!r}, {mr.se_hi!r}]")
                continue
            gain = st.ratio(se, safe) - 1.0                          # inside each resample (A2.9)
            glo, ghi = va.ci(gain)
            rows.append({"family": f, "gate": g, "seeds": int(src[g].S), "se": float(se[0]), "se_lo": lo, "se_hi": hi,
                         "gain": float(gain[0]), "gain_lo": glo, "gain_hi": ghi})
            done.add((f, g))
    want = set(zip(main_t.family, main_t.gate))
    if done != want and not fails:
        fail(f"3 the rows differ from main.csv's: {len(want - done)} missing, {len(done - want)} extra")
    if stop_if_failed():
        return 1
    os.makedirs(report, exist_ok=True)
    prov = {"level": args.level, "script": "scripts/v5_gain.py (E46; V5 log 47)",
            "code_version": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "analysis": {k: boot.get(k) for k in ("code_version", "generator", "seed", "resamples", "numpy", "analysis_out")},
            "inputs": {"evaluation_files": len(used), "frozen_list": args.frozen, "main_csv": os.path.join(out, "main.csv"),
                       "records": rec}, "numpy": np.__version__,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "rows": len(rows), "checks": {"1_frozen_inputs": True, "2_draws_and_environment": True,
                                           "3_se_equals_main_csv_exactly": True, "4_olla_gain_zero": True},
            "elapsed_s": round(time.time() - t0)}
    json.dump(prov, open(os.path.join(report, f"gain_{args.level}.json"), "w", encoding="utf-8"), indent=1)
    pd.DataFrame(rows).to_csv(csv_path, index=False, lineterminator="\n")
    print(f"GAIN PASSED: {len(rows)} rows (every row of main.csv; SE equal to main.csv exactly; OLLA's gain 0) -> {csv_path} "
          f"({time.time() - t0:.0f}s; threads {os.environ.get('OMP_NUM_THREADS')})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
