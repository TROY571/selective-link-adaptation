#!/usr/bin/env python
"""POST HOC ADDITION BEYOND A2 (V5 log 106). The gated system against one proposer candidate run WITHOUT a gate, as PAIRED differences on record D3's
registered resamples. No hypothesis, verdict or registered number depends on it or changes.

What is compared, per level and test family:
  candidate  the M3 candidate with the lowest always-AI stage-one loss on the in-distribution VALIDATION split
             (<proposers>/sweep_summary.csv, family id, split val, column loss_ai; equal to record D2's
             best_val_loss_ai), always executed: its always-AI lane of the registered proposer table (A2.2;
             runs/v5/m3/test/<L>/<candidate>.npz). The rule reads validation data only (plan 10.5); it was written
             after the test table had been read (V5 log 105 and 106.1), which is part of the post hoc label.
  gated      the trust-state gate with d = 16 (A2.8: "the trust-state gate" of H2 to H4; the manifest's
             gate_h2_h3_h4) at its registered operating point, the mean over its training seeds, from the frozen
             evaluation files. The two sides differ in the proposer AND in the gate (plan 9.1): the difference is one
             between two systems, not the effect of the gate.
  metrics    gain over OLLA (SE / SE(OLLA) - 1, formed inside each resample, A2.9 and E46), violation rate of the
             executed actions, realised BLER; the stage-one loss per opportunity is written to the table as well (the
             candidate's test loss has no registered counterpart; its file is tied to its validation loss in check 3).
  statistic  d = candidate - gated in every resample; the point is row 0 (every episode and seed once); the interval is
             the two-sided 95 % percentile interval over the R registered resamples (scripts/v5_analysis.py: Ctx, bundle,
             seed_counts, ci; src/eval/v5_stats.py). The tile draw of a resample is the same for both sides, so the
             difference is paired over the test tiles; the gate's training seeds follow record D3's seed draws for
             trust_d16, and the candidate has no seed level. No new random number is drawn. The interval covers the
             test tiles and the gate's training seeds, given the two proposer checkpoints; it does not cover the
             training variability of either proposer, nor the choice of the candidate on the validation sample.

Checks (any failure: exit 1, nothing written):
  0 the candidate rule: 15 ID-val rows, a unique lowest loss, the same candidate by record D2's best_val_loss_ai, not the
    selected proposer; the gate is the manifest's gate_h2_h3_h4; HEAD is a commit and no tracked file is modified;
  1 every evaluation array file read (the shared file and the seed files of the gate) and the meta.json and
    operating.csv next to it equal the frozen list (runs/v5/eval/SHA256_EVAL.csv, the path scripts/v5_gain.py uses) by
    sha256, and the array files equal record D3's input list (bootstrap.json inputs_sha256);
  2 record D3 fits: the manifest's families and number of resamples, the test episodes of every family in the shared
    order, the seed draws [R, seeds];
  3 the candidate is record D2's, its file equals the sha256 in the proposer table's meta.json, lists the shared file's
    episodes in the same order, its always-safe lane equals the shared file's always_safe|op counts exactly on every
    proposer-independent key (the same OLLA on both sides), and its ID-val loss equals the sweep summary's (1e-6; the
    summary stores float32);
  4 reproduction of the registered values, point and two-sided interval, 36 values per family: the gated system's SE,
    violation rate of the executed actions, BLER and loss equal main.csv's trust_d16 row and its gain equals
    gain_<L>.csv; the candidate's SE, Viol_trust, trust rate, violation rate, BLER and gain equal proposers_test.csv;
    OLLA's SE equals main.csv's always_safe row. Every value must agree within --tol (at most 1e-12, absolute); the
    number of values equal bit for bit and the largest difference are recorded. With the analysis's numpy every value
    must be equal bit for bit (this branch can only fail falsely: the BLAS kernel may matter as well).
Outputs, written last through .part files and never overwritten: <out>/paired_<L>.csv (one row per family: candidate,
gate, seeds, and for gain, viol_exec, bler and loss the candidate's and the gated system's value with interval, the
difference d_<metric> with interval, d_<metric>_excl0 = 1 if the interval excludes zero, and d_<metric>_clear = 1 if it
excludes zero by more than 5 % of its width, the margin of V5 log 106.5 for the Monte Carlo error of a percentile),
<out>/paired_<L>.json (provenance: commit, numpy versions, threads, the candidate with its validation loss, the
runner-up and its checkpoint, the inputs, the check results).

  python scripts/v5_posthoc_ungated_paired.py --level L2 --eval-root <folder holding L2/shared, L2/s0 ...> [--checks-only]
  (--checks-only: checks 0 to 4, no difference formed, nothing written: a read-only trial.
   default --eval-root: the manifest's evaluation folder; on the development machine the verified copy of record D3's
   evaluation files. --out default: <manifest out>/posthoc/ungated_paired)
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

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GATE = "trust_d16"
METRICS = ("gain", "viol_exec", "bler", "loss")
SAFE_KEYS = ("n", "se_sum", "ack_sum", "trust", "viol_trust", "viol_exec", "tp", "fp", "se_oracle_sum", "loss_sum")
GATED_COLS = ("se", "viol_exec", "bler", "loss")                       # main.csv, trust_d16
CAND_COLS = ("se", "viol_trust", "trust_rate", "viol_exec", "bler", "gain")   # proposers_test.csv
VALUES_PER_FAMILY = 3 * (len(GATED_COLS) + 1 + 1 + len(CAND_COLS))    # + the gated gain and OLLA's SE: 36
TOL_MAX = 1e-12
CLEAR_MARGIN = 0.05                                                    # of the interval's width (V5 log 106.5)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rows_of(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True, choices=("L2", "L1"))
    ap.add_argument("--eval-root", default=None, help="folder that holds <L>/shared and <L>/s<k> with episodes.npz")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tol", type=float, default=TOL_MAX)
    ap.add_argument("--checks-only", action="store_true", help="checks 0 to 4; no difference formed, nothing written")
    args = ap.parse_args(argv)
    import v5_analysis as va
    import v5_paths
    from src.eval import v5_stats as st
    t0 = time.time()
    L = args.level
    eval_root = os.path.abspath(args.eval_root) if args.eval_root else None   # before the change of directory
    out_arg = os.path.abspath(args.out) if args.out else None
    os.chdir(ROOT)                                                     # the manifest's paths are relative to the repository
    fails = []

    def fail(msg):
        fails.append(msg)
        print(f"FAIL {msg}", flush=True)

    def stopped():
        if fails:
            print(f"UNGATED PAIRED FAILED ({len(fails)} failures); nothing written", flush=True)
        return bool(fails)

    if not 0.0 <= args.tol <= TOL_MAX:
        fail(f"0 --tol {args.tol!r} is outside [0, {TOL_MAX}], the criterion of V5 log 106.4")
    m = v5_paths.load(v5_paths.MANIFEST)
    lv = m["levels"][L]
    repo_eval = lv["eval_dir"]                                         # runs/v5/eval/<L>: the keys of the frozen list
    eval_dir = os.path.join(eval_root, L) if eval_root else repo_eval
    out = out_arg or os.path.join(m["out"], "posthoc", "ungated_paired")
    csv_path, json_path = os.path.join(out, f"paired_{L}.csv"), os.path.join(out, f"paired_{L}.json")
    if not args.checks_only and any(os.path.exists(p) for p in (csv_path, json_path, csv_path + ".part", json_path + ".part")):
        fail(f"0 {csv_path} or its json exists: nothing is overwritten")
    if m["gate_h2_h3_h4"] != GATE:
        fail(f"0 the manifest's gate_h2_h3_h4 is {m['gate_h2_h3_h4']}, this script compares {GATE}")
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if len(head) != 40 or dirty:
        fail(f"0 HEAD {head!r}; uncommitted changes to tracked files: {dirty[:300]!r}")
    if stopped():
        return 1

    # check 0: the candidate, lowest always-AI stage-one loss on ID validation (a validation quantity, plan 10.5)
    sweep = pd.read_csv(os.path.join(lv["proposers"], "sweep_summary.csv"), float_precision="round_trip")
    val = sweep[(sweep.family == "id") & (sweep.split == "val")].sort_values("loss_ai", kind="stable").reset_index(drop=True)
    d2 = {r["name"]: r for r in rows_of(os.path.join(lv["proposers"], "checkpoints.csv"))}
    if len(val) != 15 or val.name.nunique() != 15 or sorted(val.name) != sorted(d2):
        fail(f"0 {len(val)} ID-val rows in the sweep summary, A2.2 and record D2 list 15 candidates")
    elif not val.loss_ai.iloc[0] < val.loss_ai.iloc[1]:
        fail("0 the lowest validation loss is not unique")
    if stopped():
        return 1
    cand = str(val.name.iloc[0])
    selected = os.path.basename(os.path.dirname(v5_paths.proposer(m, L)))
    d2loss = {n: float(r["best_val_loss_ai"]) for n, r in d2.items()}
    if min(d2loss, key=d2loss.get) != cand or d2loss[cand] != float(val.loss_ai.iloc[0]):
        fail(f"0 record D2's best_val_loss_ai does not name {cand} with the sweep summary's loss")
    if cand == selected:
        fail(f"0 the candidate {cand} is the selected proposer: nothing to compare")
    if stopped():
        return 1
    print(f"{L}: candidate {cand} (ID-val loss_ai {val.loss_ai.iloc[0]:.4f}; next {val.name.iloc[1]} {val.loss_ai.iloc[1]:.4f}); "
          f"selected proposer {selected}; gate {GATE}; commit {head[:7]}", flush=True)

    # check 1: the frozen evaluation files (only the shared file and the gate's seed files are read)
    lv_gate = dict(lv, gates={GATE: lv["gates"][GATE]}, ablations={})
    ids, fam, split, src, used = va.load_eval(eval_dir, lv_gate)
    frozen = {r["path"]: r["sha256"] for r in rows_of("runs/v5/eval/SHA256_EVAL.csv")}
    rec = os.path.join(repo_eval, "records")                           # record D3, committed with the repository
    boot = json.load(open(os.path.join(rec, "bootstrap.json"), encoding="utf-8"))

    def key(p):
        return os.path.join(repo_eval, os.path.relpath(p, eval_dir)).replace("\\", "/")

    for p, h in used.items():
        if frozen.get(key(p)) != h:
            fail(f"1 {key(p)}: sha256 {h} is not the frozen one ({frozen.get(key(p))})")
        if boot["inputs_sha256"].get(key(p)) != h:
            fail(f"1 {key(p)}: not the file of record D3's input list")
        for n in ("meta.json", "operating.csv"):
            q = os.path.join(os.path.dirname(p), n)
            if frozen.get(key(q)) != sha256(q):
                fail(f"1 {key(q)}: not the frozen file")
    S = src[GATE].S
    if len(used) != S + 1 or S != int(lv["gates"][GATE]):
        fail(f"1 {len(used)} array files read for {S} seeds (expected the shared file and {lv['gates'][GATE]} seed files)")
    print(f"check 1: {len(used)} evaluation array files with their meta and operating files, "
          f"{'all frozen' if not fails else 'NOT all frozen'} ({time.time() - t0:.0f}s)", flush=True)
    if stopped():
        return 1

    # check 2: record D3
    draws = np.load(os.path.join(rec, "draws.npz"))
    R = int(boot["resamples"])
    if list(boot["families"]) != list(m["data"]["families"]) or R != int(m["bootstrap"]["resamples"]):
        fail(f"2 record D3 has families {boot['families']} and {R} resamples, not the manifest's")
    sd = draws[f"seeds|{GATE}"]
    if sd.shape != (R, S):
        fail(f"2 seed draws {sd.shape}, expected ({R}, {S})")
    if stopped():
        return 1
    Cg, C1 = va.seed_counts(S, sd), np.ones((R + 1, 1))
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
    if stopped():
        return 1

    # check 3: the candidate's file
    table_dir = os.path.join(m["proposer_table"], L)
    meta = json.load(open(os.path.join(table_dir, "meta.json"), encoding="utf-8"))
    mc = [c for c in meta["candidates"] if c["name"] == cand]
    if len(mc) != 1 or mc[0]["sha256"] != d2[cand]["sha256"] or mc[0]["selected"]:
        fail(f"3 {cand}: not one unselected candidate of record D2 in the proposer table's meta.json")
        stopped()
        return 1
    cfile = os.path.join(table_dir, mc[0]["file"])
    if sha256(cfile) != mc[0]["file_sha256"]:
        fail(f"3 {cfile} differs from the sha256 in its meta.json")
        stopped()
        return 1
    z = np.load(cfile)
    if not (np.array_equal(z["episode_id"], ids) and np.array_equal(z["family"], fam) and np.array_equal(z["split"], split)):
        fail(f"3 {cand}: episodes, families or splits differ from the shared evaluation file (membership or order)")
        stopped()
        return 1
    sh = src["always_safe"].files[0][0]
    for k in SAFE_KEYS:
        if not np.array_equal(np.asarray(z[f"always_safe|{k}"]), np.asarray(sh[f"always_safe|op|{k}"])):
            fail(f"3 {cand}: its always-safe lane differs from the shared file's on {k}")
    bv = np.flatnonzero((fam == "id") & (split == "val"))
    val_loss = float(np.asarray(z["always_ai|loss_sum"], np.float64)[bv].sum() / np.asarray(z["always_ai|n"], np.float64)[bv].sum())
    if not abs(val_loss - float(val.loss_ai.iloc[0])) <= 1e-6:        # the sweep summary stores float32
        fail(f"3 {cand}: the ID-val loss of its table file ({val_loss!r}) is not the sweep summary's ({float(val.loss_ai.iloc[0])!r})")
    if stopped():
        return 1
    print(f"check 2 and 3: record D3 fits ({R} resamples, {S} seeds, {len(ctxs)} families); {cand} is record D2's, "
          f"its file unchanged and tied to its validation loss, the same OLLA on both sides ({time.time() - t0:.0f}s)", flush=True)

    # check 4 per family, then the comparison
    main_t = pd.read_csv(os.path.join(m["out"], "analysis", L, "main.csv"), float_precision="round_trip")
    gain_t = pd.read_csv(os.path.join(m["out"], "report", f"gain_{L}.csv"), float_precision="round_trip")
    prop_t = pd.read_csv(os.path.join(m["proposer_table"], "proposers_test.csv"), float_precision="round_trip")
    same_numpy = boot.get("numpy") == np.__version__
    worst = {"value": 0.0, "what": "", "compared": 0, "bitwise": 0}

    def one(t, what):
        if len(t) != 1:
            raise SystemExit(f"4 {what}: {len(t)} registered rows, expected 1 -> stop (nothing written)")
        return t.iloc[0]

    def agree(what, got, want):
        got, want = float(got), float(want)
        d = abs(got - want)
        worst["compared"] += 1
        worst["bitwise"] += int(got == want)
        if d > worst["value"]:
            worst["value"], worst["what"] = d, what
        if not (d <= args.tol):                                        # a NaN fails here as well
            fail(f"4 {what}: {got!r} differs from the registered {want!r}")

    def triple(what, x, row, col):
        lo, hi = va.ci(x)
        agree(f"{what} {col}", x[0], row[col])
        agree(f"{what} {col}_lo", lo, row[col + "_lo"])
        agree(f"{what} {col}_hi", hi, row[col + "_hi"])

    gated_arr = src[GATE].op()
    safe_arr = src["always_safe"].op()
    cand_arr = {k: np.asarray(z[f"always_ai|{k}"], np.float64)[None, :] for k in va.OP_KEYS}
    rows = []
    for f, ctx in ctxs.items():
        vg, und, _ = va.bundle(gated_arr, ctx, Cg)
        vs, _, _ = va.bundle(safe_arr, ctx, C1)
        vc, _, _ = va.bundle(cand_arr, ctx, C1)
        if any(int(np.asarray(und[k]).sum()) for k in GATED_COLS):
            fail(f"4 {f}: undefined per-seed values of the gate in a resample")
        vg["gain"] = st.ratio(vg["se"], vs["se"]) - 1.0                # inside each resample (A2.9, E46)
        vc["gain"] = st.ratio(vc["se"], vs["se"]) - 1.0
        mg = one(main_t[(main_t.family == f) & (main_t.gate == GATE)], f"{f} {GATE} in main.csv")
        ms = one(main_t[(main_t.family == f) & (main_t.gate == "always_safe")], f"{f} always_safe in main.csv")
        gg = one(gain_t[(gain_t.family == f) & (gain_t.gate == GATE)], f"{f} {GATE} in gain_{L}.csv")
        pc = one(prop_t[(prop_t.level == L) & (prop_t.candidate == cand) & (prop_t.family == f)], f"{f} {cand} in proposers_test.csv")
        for col in GATED_COLS:
            triple(f"{f} {GATE}", vg[col], mg, col)
        triple(f"{f} {GATE}", vg["gain"], gg, "gain")
        triple(f"{f} always_safe", vs["se"], ms, "se")
        for col in CAND_COLS:
            triple(f"{f} {cand}", vc[col], pc, col)
        if args.checks_only:
            rows.append({"family": f})
            continue
        r = {"family": f, "candidate": cand, "gate": GATE, "seeds": S}
        for k in METRICS:
            d = vc[k] - vg[k]                                          # candidate - gated, resample by resample
            if not np.isfinite(d).all():
                fail(f"4 {f} {k}: an undefined difference")
            for name, x in (("cand", vc[k]), ("gated", vg[k]), ("d", d)):
                lo, hi = va.ci(x)
                r[f"{name}_{k}"], r[f"{name}_{k}_lo"], r[f"{name}_{k}_hi"] = float(x[0]), lo, hi
            lo, hi = r[f"d_{k}_lo"], r[f"d_{k}_hi"]
            r[f"d_{k}_excl0"] = int(lo > 0.0 or hi < 0.0)
            r[f"d_{k}_clear"] = int(lo > CLEAR_MARGIN * (hi - lo) or hi < -CLEAR_MARGIN * (hi - lo))
        rows.append(r)
    if len(rows) != len(m["data"]["families"]) or worst["compared"] != VALUES_PER_FAMILY * len(rows):
        fail(f"4 {len(rows)} families and {worst['compared']} compared values, expected {len(m['data']['families'])} and "
             f"{VALUES_PER_FAMILY} per family")
    if same_numpy and worst["bitwise"] != worst["compared"]:
        fail(f"4 the analysis's numpy, yet {worst['compared'] - worst['bitwise']} values are not equal bit for bit "
             f"(largest difference {worst['value']!r} at {worst['what']})")
    if stopped():
        return 1
    summary = (f"{worst['compared']} registered values reproduced within {args.tol:g} ({worst['bitwise']} bit for bit; largest "
               f"difference {worst['value']:.3g} at {worst['what'] or 'none'}; numpy {np.__version__}, the analysis's {boot.get('numpy')})")
    if args.checks_only:
        print(f"UNGATED PAIRED CHECKS PASSED ({L}, {len(rows)} families): {summary}; no difference formed, nothing written "
              f"({time.time() - t0:.0f}s)", flush=True)
        return 0
    prov = {"level": L, "script": "scripts/v5_posthoc_ungated_paired.py (post hoc addition beyond A2; V5 log 106)",
            "code_version": head,
            "candidate": {"name": cand, "rule": "lowest always-AI stage-one loss on ID validation (sweep_summary.csv loss_ai = record D2 best_val_loss_ai)",
                          "loss_ai": float(val.loss_ai.iloc[0]), "loss_ai_from_its_table_file": val_loss,
                          "runner_up": str(val.name.iloc[1]), "runner_up_loss_ai": float(val.loss_ai.iloc[1]),
                          "lambda": float(mc[0]["lam"]), "seed": int(mc[0]["seed"]), "checkpoint_sha256": mc[0]["sha256"],
                          "file": cfile.replace("\\", "/"), "file_sha256": mc[0]["file_sha256"],
                          "note": "the candidate's test loss has no registered counterpart; check 3 ties its file to its validation loss"},
            "selected_proposer": selected, "gate": GATE, "seeds": S,
            "analysis": {k: boot.get(k) for k in ("code_version", "generator", "seed", "resamples", "numpy", "analysis_out")},
            "numpy": np.__version__, "eval_dir": str(eval_dir).replace("\\", "/"),
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "inputs": {"evaluation_array_files": len(used), "frozen_list": "runs/v5/eval/SHA256_EVAL.csv", "records": rec.replace("\\", "/"),
                       "main_csv": os.path.join(m["out"], "analysis", L, "main.csv").replace("\\", "/"),
                       "gain_csv": os.path.join(m["out"], "report", f"gain_{L}.csv").replace("\\", "/"),
                       "proposers_test_csv": os.path.join(m["proposer_table"], "proposers_test.csv").replace("\\", "/"),
                       "sweep_summary": os.path.join(lv["proposers"], "sweep_summary.csv").replace("\\", "/"),
                       "record_d2": os.path.join(lv["proposers"], "checkpoints.csv").replace("\\", "/")},
            "checks": {"0_candidate_rule_gate_and_clean_tree": True, "1_frozen_inputs": True, "2_record_d3_fits": True,
                       "3_candidate_file_and_same_olla": True, "4_registered_values_reproduced": True,
                       "4_values_compared": worst["compared"], "4_values_bitwise_equal": worst["bitwise"],
                       "4_largest_abs_difference": worst["value"], "4_largest_at": worst["what"], "4_tolerance": args.tol},
            "interval": "two-sided 95 % percentile interval over record D3's resamples; difference = candidate - gated; it covers "
                        "the test tiles and the gate's training seeds given the two proposer checkpoints",
            "clear_margin": CLEAR_MARGIN, "elapsed_s": round(time.time() - t0)}
    texts = {json_path: json.dumps(prov, indent=1) + "\n", csv_path: pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")}
    os.makedirs(out, exist_ok=True)
    for p, t in texts.items():
        with open(p + ".part", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(t)
    for p in texts:
        os.replace(p + ".part", p)
    print(f"UNGATED PAIRED PASSED ({L}, {len(rows)} families): {summary} -> {csv_path} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
