#!/usr/bin/env python
"""One summary row per run (plan 7.7) for the confirmatory v3s runs.

Plan 7.7: "Each run should also write a compact summary table in CSV or Parquet. One row should correspond to one
run. The row should include the experiment ID, code commit hash, config path, average throughput, conditional
violation rate, fallback rate, gain retention, calibration metrics, and latency quantiles."

The runs already store these items separately (plan 8.5: config.json with the code commit and seed, gate.pt with the
training summary, the evaluation tables of eval_gates.py). This script collects them into one row per run.
Nothing is trained, evaluated or changed.

Rows (column `kind`):
  proposer    the 15 proposer runs of runs/v3s/m3 (level 2, the transformer) and, once it exists, of the level-1 study
              (runs/v3s_lvl1/m3, the MLP over 8 steps; plan 9.3, M3 log 5) (always-AI closed loop, from
              sweep_summary.csv; the selected proposer of each level has selected = True)
  gate        every gate training run, with the closed-loop test evaluation of its own seed tag (the evaluation whose
              meta_<tag>.json lists the run's checkpoint) at the alpha operating point frozen from ID val
  gate_lrsel  the learning-rate selection runs (training only; seeds 0-2 at the chosen lr are copied to the main runs)
Columns:
  run_id, kind, type, proposer (gates: the proposer checkpoint whose roll-outs trained the gate), d, seed, lr,
  regime_kmh (gates with the mobility-regime input of M5 log 19; empty = scenario
  metadata masked), params, commit (the run's code version), config (YAML), run_dir, created,
  steps, early_stopped, best_val_bce (ID val, violation head), eval_dir, eval_tag, eval_commit (the evaluating chain's
  commit, from its log), and per family f in id / mild / hard on the test split:
    se_f [b/s/Hz], gain_f (SE gain over OLLA), retention_f (Eq. 24), viol_trust_f (Eq. 22), deferral_f (Eq. 23),
    bler_f (executed actions), precision_f / recall_f (against the oracle gate label, Eq. 14),
    logloss_f / brier_f (violation head on the shared behaviour roll-out, kappa ~ Bernoulli(0.5): E3 of M5 log 10),
  ece_f, brier_a_f, logloss_a_f: calibration error (ECE, 15 bins), Brier score and log-loss of the violation head on the
    gate's own closed loop at its operating point (M6 log 3.4, step set a), from the M6 pass (scripts/eval_shift.py) where it
    exists (--m6-map); latency_p50/p95/p99_ms: the forward-pass latency of the gate's ARCHITECTURE (type) from the M7 profile
    (--m7-latency <latency.csv>, M7 log 3.5: GPU, CUDA-event time of one gate call, batch 1, median over repeats of the per-call
    median / p95 / p99); the same for every run of a type, because the time depends on the architecture, not on the weights.
A cross-check compares the gate rows with runs/v3s/l_main/diag/per_seed_endpoints.csv (log-loss, SE, Viol_trust,
trust rate).

--v4 (V4 log 9 change 7, 19): the extension study (plan amendment A1). One row per gate run whose checkpoint is evaluated
in a V4 evaluation folder (the extension's own trainings and the first study's gates re-evaluated on the seven families at
the bisection-refined operating point; merged files of scripts/eval_extend.py), plus the extension's learning-rate selection
runs; per-family columns for id, mild, hard, f_delay, f_cqi, f_mobility, f_load; calibration from the V4 M6 passes, latency
from the V4 M7 table. The proposers were not retrained (their rows are in the first study's summary) and the seed
ensembles are not single runs (their members are rows). Cross-check: Viol_trust and deferral of every evaluated row against
the per-seed table of the M6 pass (an independent re-run that reproduced every count, reading rule Q2).

  python scripts/run_summary.py --out runs/v3s/run_summary.csv
  python scripts/run_summary.py --v4 --out runs/v4/run_summary.csv
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMS = ("id", "mild", "hard")
# (evaluation directory, log of the chain that wrote it) of the 2026-10-05 runs; the plan-compliant rerun with the
# mobility-regime input (M5 log 19) has its own root (--meta-root, default runs/v3s_meta) and is listed once it exists
EVALS = (("runs/v3s/l_main/eval", "runs/v3s/confirm.log"), ("runs/v3s/l_abl/eval", "runs/v3s/l_abl/ablation.log"))
GATE_ROOTS = ("runs/v3s/gates", "runs/v3s/l_abl/gates")
M3 = "runs/v3s/m3"


def with_meta(meta):
    """Evaluation directories and gate roots including those of the rerun under the root ``meta``."""
    return (EVALS + ((f"{meta}/l_main/eval", f"{meta}/meta.log"), (f"{meta}/l_abl/eval", f"{meta}/meta.log")),
            GATE_ROOTS + (f"{meta}/gates", f"{meta}/l_abl/gates"))


def chain_commit(log):
    with open(log) as f:
        m = re.search(r"commit (\w+)", f.readline())
    return m.group(1) if m else ""


def tag_key(t):
    return int(t[1:])


def eval_index(evals=EVALS):
    """checkpoint path -> (eval_dir, tag, gate name, eval commit)."""
    idx = {}
    for d, log in evals:
        if not os.path.isdir(d):
            continue
        c = chain_commit(log)
        tags = sorted((os.path.basename(p)[5:-5] for p in glob.glob(os.path.join(d, "meta_s*.json"))), key=tag_key)
        for t in tags:
            gl = json.load(open(os.path.join(d, f"meta_{t}.json")))["gates"]
            gl = ast.literal_eval(gl) if isinstance(gl, str) else gl
            for g in gl:
                if "=" in g:
                    name, ck = g.split("=", 1)
                    key = os.path.normpath(os.path.dirname(ck))
                    assert key not in idx, f"checkpoint evaluated twice: {ck}"
                    idx[key] = (d, t, name, c)
    return idx


class EvalCache:
    """Per (eval_dir, tag): the operating table and the per-family test sums of the recorded calibration terms."""

    def __init__(self, m6_map=None):
        self.op, self.rec, self.m6 = {}, {}, {}
        self.m6_map = m6_map or {}

    def load_m6(self, d, t):
        """The M6 calibration arrays (step set a) of an evaluation tag, or None (M6 log 3.2). A pass that did not
        reproduce the M5 evaluation exactly (reading rule Q2, M6 log 3.8) is never read."""
        if (d, t) not in self.m6:
            md = self.m6_map.get(os.path.normpath(d))
            path = os.path.join(md, f"m6_{t}.npz") if md else None
            if path and os.path.isfile(path):
                checks = json.load(open(os.path.join(md, f"m6meta_{t}.json")))["checks"]
                assert checks["q2_mismatches"] == 0 and checks["episode_order"], f"{md} {t}: Q2 failed, not read"
                self.m6[(d, t)] = np.load(path)
            else:
                self.m6[(d, t)] = None
        return self.m6[(d, t)]

    def load(self, d, t):
        if (d, t) not in self.op:
            self.op[(d, t)] = pd.read_csv(os.path.join(d, f"operating_{t}.csv"))
            z = np.load(os.path.join(d, f"episodes_{t}.npz"))
            fam, split = z["family"], z["split"]
            rec = {}
            for k in z.files:
                if "|rec|" in k:
                    g, _, what = k.split("|")
                    rec.setdefault(g, {})[what] = z[k].astype(np.float64)
            self.rec[(d, t)] = (rec, fam, split)
        return self.op[(d, t)], self.rec[(d, t)]


def eval_columns(cache, d, t, gate):
    op, (rec, fam, split) = cache.load(d, t)
    out = {}
    for f in FAMS:
        r = op[(op.gate == gate) & (op.family == f) & (op.split == "test")]
        assert len(r) == 1, (d, t, gate, f, len(r))
        r = r.iloc[0]
        out.update({f"se_{f}": r.se, f"gain_{f}": r.se_gain_rel, f"retention_{f}": r.gain_retention,
                    f"viol_trust_{f}": r.viol_trust, f"deferral_{f}": r.deferral, f"bler_{f}": r.bler,
                    f"precision_{f}": r.precision, f"recall_{f}": r.recall})
        if gate in rec:
            m = (fam == f) & (split == "test")
            n = rec[gate]["n_lab"][m].sum()
            out[f"logloss_{f}"] = rec[gate]["ll_sum"][m].sum() / n
            out[f"brier_{f}"] = rec[gate]["brier_sum"][m].sum() / n if "brier_sum" in rec[gate] else np.nan
        z6 = cache.load_m6(d, t)
        if z6 is not None and f"{gate}|cal_a|steps" in z6.files:
            m = (z6["family"] == f) & (z6["split"] == "test")
            n = z6[f"{gate}|cal_a|steps"][m].sum()
            out[f"ece_{f}"] = np.abs(z6[f"{gate}|cal_a|p"][m].sum(0) - z6[f"{gate}|cal_a|y"][m].sum(0)).sum() / n
            out[f"brier_a_{f}"] = z6[f"{gate}|cal_a|brier"][m].sum() / n
            out[f"logloss_a_{f}"] = z6[f"{gate}|cal_a|ll"][m].sum() / n
    return out


def latency_by_type(path):
    """{gate type: {median, p95, p99}} of T_gate on the GPU (CUDA-event time) from the M7 latency table, or {}."""
    if not path or not os.path.isfile(path):
        return {}
    t = pd.read_csv(path)
    t = t[(t.device == "cuda") & (t.quantity == "T_gate") & (t.clock == "event")]
    return {r.gate: {"median": float(r["median"]), "p95": float(r.p95), "p99": float(r.p99)} for _, r in t.iterrows()}


def latency_type(typ):
    """The profiled architecture of a gate type (M7 log 8.1): the input ablations (no_harq_d*, no_olla_d*, no_safe_state_d*,
    add_speed_d*) are TrustStateGate with a different input mask (--drop-inputs), the same network, so they take the
    trust_d* profile; the lr-selection type trust_d32_lr002 is trust_d32."""
    m = re.match(r"^(?:no_harq|no_olla|no_safe_state|add_speed)_d(\d+)$", typ)
    if m:
        return f"trust_d{m.group(1)}"
    return re.sub(r"_lr[0-9.]+$", "", typ)


def gate_row(run_dir, kind):
    import torch
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    ck = torch.load(os.path.join(run_dir, "gate.pt"), map_location="cpu", weights_only=False)
    name = os.path.basename(run_dir)
    typ = re.sub(r"_s\d+$", "", name)
    if kind == "gate_lrsel":
        typ = re.sub(r"_lr[0-9.]+$", "", typ)
    reg = ck.get("regime_kmh")                  # mobility-regime input (M5 log 19); empty = metadata masked
    return dict(run_id=f"{os.path.relpath(run_dir, 'runs')}", kind=kind, type=typ, proposer=cfg.get("proposer", ""),
                d=ck.get("d", np.nan), seed=cfg.get("seed"),
                lr=cfg.get("lr"), regime_kmh=np.nan if reg is None else reg,
                params=ck.get("params", np.nan), commit=cfg.get("code_version", ""), config=cfg.get("config", ""),
                run_dir=run_dir, created=cfg.get("created", ""), steps=ck.get("steps_run", np.nan),
                early_stopped=ck.get("early_stopped", np.nan), best_val_bce=ck.get("best_val_bce_viol", np.nan))


def proposer_rows(m3=M3, log="runs/v3s/confirm.log", pat="tf_l*_s*", sel_re=r"selected main proposer (\S+)"):
    """The proposer runs of one M3 sweep; default: the level-2 transformer of runs/v3s_confirm.sh (plan 9.3)."""
    sw = pd.read_csv(os.path.join(m3, "sweep_summary.csv"))
    with open(log) as f:              # "M3: selected main proposer tf_l03_s0"
        m = re.search(sel_re, f.read())
    sel = m.group(1) if m else ""
    rows = []
    for rd in sorted(glob.glob(os.path.join(m3, pat))):
        name = os.path.basename(rd)
        cfg = json.load(open(os.path.join(rd, "config.json")))
        r = dict(run_id=os.path.relpath(rd, "runs"), kind="proposer", type=re.sub(r"_s\d+$", "", name), d=np.nan,
                 seed=cfg.get("seed"), lr=cfg.get("lr"), params=np.nan, commit=cfg.get("code_version", ""),
                 config=cfg.get("config", ""), run_dir=rd, created=cfg.get("created", ""), steps=np.nan, early_stopped=np.nan,
                 best_val_bce=np.nan, eval_dir=m3, eval_tag="", eval_commit=chain_commit(log),
                 lambda_prop=cfg.get("lambda_prop"), selected=(name == sel))
        for f in FAMS:
            s = sw[(sw.name == name) & (sw.family == f) & (sw.split == "test")]
            assert len(s) == 1, (name, f, len(s))
            s = s.iloc[0]
            r.update({f"se_{f}": s.se_ai, f"gain_{f}": s.se_gain_rel, f"retention_{f}": 1.0, f"viol_trust_{f}": s.viol_ai_exec,
                      f"deferral_{f}": 0.0, f"bler_{f}": s.bler_ai})
        rows.append(r)
    return rows


def cross_check(df, path):
    """Gate rows against the per-seed endpoints of the M5 training diagnostics (same definitions).

    Tolerances: log-loss, Viol_trust and the trust rate come from the same float64 sums or integer counts, so they
    agree to 1e-9. SE is accumulated in float32 in the operating tables (src/eval/closed_loop.py, aggregate), and
    in another order in the diagnostics, so it agrees only to float32 precision: relative 1e-6.
    """
    if not os.path.exists(path):
        print(f"[summary] cross-check skipped: {path} not found", flush=True)
        return 0
    ps = pd.read_csv(path)
    g = df[(df.kind == "gate") & df.eval_dir.eq("runs/v3s/l_main/eval")]
    bad = n = 0
    worst = {"logloss": 0.0, "viol_trust": 0.0, "trust_rate": 0.0, "se (relative)": 0.0}
    for _, p in ps.iterrows():
        r = g[(g.type == p.gate) & (g.seed == p.seed)]
        if len(r) != 1:
            bad += 1
            continue
        r = r.iloc[0]
        n += 1
        f = p.family
        checks = (("logloss", r[f"logloss_{f}"], p.E3, 0.0, 1e-9), ("viol_trust", r[f"viol_trust_{f}"], p.E1, 0.0, 1e-9),
                  ("trust_rate", 1.0 - r[f"deferral_{f}"], p.trust_rate, 0.0, 1e-9), ("se (relative)", r[f"se_{f}"], p.SE, 1e-6, 0.0))
        ok = True
        for name, a, b, rtol, atol in checks:
            diff = abs(a - b) / abs(b) if rtol else abs(a - b)
            worst[name] = max(worst[name], diff)
            ok &= bool(np.isclose(a, b, rtol=rtol, atol=atol))
        bad += not ok
    print(f"[summary] cross-check against {path}: {n} rows compared, {bad} mismatches; largest difference: "
          + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()), flush=True)
    return bad


V4_FAMS = ("id", "mild", "hard", "f_delay", "f_cqi", "f_mobility", "f_load")
V4_EVALS = (("runs/v4/l_main/eval", "runs/v4/eval.log"), ("runs/v4/l_abl/eval_d16", "runs/v4/eval.log"),
            ("runs/v4_lvl1/l_main/eval", "runs/v4_lvl1/eval.log"))
V4_NEW_ROOTS = ("runs/v4/gates", "runs/v4/l_abl/gates", "runs/v4_lvl1/gates")          # trained by the extension
V4_OLD_ROOTS = ("runs/v3s_meta/gates", "runs/v3s_meta/l_abl/gates", "runs/v3s_lvl1/gates")  # first study, re-evaluated
V4_M6 = {"runs/v4/l_main/eval": "runs/v4/m6", "runs/v4_lvl1/l_main/eval": "runs/v4_lvl1/m6"}


def cross_check_v4(df):
    """Viol_trust and deferral of the gate rows against the M6 per-seed table (same counts, reproduced exactly by the M6
    pass; the values agree to the precision of the csv round trip)."""
    bad = n = 0
    worst = {"viol_trust": 0.0, "deferral": 0.0}
    for ev, m6 in V4_M6.items():
        ps_path = os.path.join(m6, "per_seed.csv")
        if not os.path.isfile(ps_path):
            print(f"[summary] cross-check skipped for {ev}: {ps_path} not found", flush=True)
            continue
        ps = pd.read_csv(ps_path)
        g = df[(df.kind == "gate") & df.eval_dir.eq(ev)].set_index(["type", "eval_tag"])
        for _, p in ps.iterrows():
            if (p.gate, p.tag) not in g.index:
                continue
            r = g.loc[(p.gate, p.tag)]
            n += 1
            ok = True
            for k in ("viol_trust", "deferral"):
                a, b = float(r[f"{k}_{p.family}"]), float(p[k])
                if np.isnan(a) and np.isnan(b):
                    continue
                worst[k] = max(worst[k], abs(a - b))
                ok &= bool(np.isclose(a, b, rtol=1e-9, atol=1e-12))
            bad += not ok
    print(f"[summary] V4 cross-check against the M6 per-seed tables: {n} (gate, seed, family) values compared, {bad} mismatches; "
          f"largest difference: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()), flush=True)
    return bad


def main():
    global FAMS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/v3s/run_summary.csv")
    ap.add_argument("--meta-root", default="runs/v3s_meta", help="root of the plan-compliant rerun (M5 log 19), if it exists")
    ap.add_argument("--lvl1-root", default="runs/v3s_lvl1", help="root of the level-1 proposer study (M5 log 21), if it exists")
    ap.add_argument("--m7-latency", default="runs/v3s_meta/m7/latency.csv",
                    help="M7 latency table (scripts/profile_gate.py --tables); latency columns per gate type where it exists")
    ap.add_argument("--m6-map", nargs="*", default=["runs/v3s_meta/l_main/eval=runs/v3s_meta/m6/eval", "runs/v3s_lvl1/l_main/eval=runs/v3s_lvl1/m6/eval"],
                    help="M5 evaluation folder = its M6 pass folder (M6 log 3.2); calibration columns where the M6 files exist")
    ap.add_argument("--v4", action="store_true", help="the extension study (V4 log 19); see the module docstring")
    args = ap.parse_args()
    if args.v4:
        return main_v4(args)
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    from src.utils.proc import set_title
    set_title("runsummary")
    evals, gate_roots = with_meta(args.meta_root)
    L1 = args.lvl1_root                       # level-1 proposer study (plan 9.3): its proposers, gates and evaluation
    evals += ((f"{L1}/l_main/eval", f"{L1}/lvl1.log"),)
    gate_roots += (f"{L1}/gates",)
    idx = eval_index(evals)
    cache = EvalCache({os.path.normpath(a.split("=")[0]): a.split("=")[1] for a in args.m6_map})
    rows = proposer_rows()
    if os.path.isfile(f"{L1}/m3/sweep_summary.csv"):
        rows += proposer_rows(f"{L1}/m3", f"{L1}/lvl1.log", "mlp_w8_l*_s*", r"selected level-1 proposer (\S+)")
    for gr in gate_roots:
        for rd in sorted(p for p in glob.glob(os.path.join(gr, "*_s*")) if os.path.isfile(os.path.join(p, "gate.pt"))):
            r = gate_row(rd, "gate")
            ev = idx.get(os.path.normpath(rd))
            if ev is not None:
                d, t, name, c = ev
                assert name == r["type"], (rd, name)
                r.update(eval_dir=d, eval_tag=t, eval_commit=c, **eval_columns(cache, d, t, name))
            rows.append(r)
        for rd in sorted(glob.glob(os.path.join(gr, "lrsel", "*_s*"))):
            if os.path.isfile(os.path.join(rd, "gate.pt")):
                rows.append(gate_row(rd, "gate_lrsel"))
    df = pd.DataFrame(rows)
    for f in FAMS:
        for c in (f"ece_{f}", f"brier_a_{f}", f"logloss_a_{f}"):    # plan 10.3 calibration (M6); NaN where no M6 pass exists
            if c not in df:
                df[c] = np.nan
    lat = latency_by_type(args.m7_latency)
    for q, col in (("p50", "median"), ("p95", "p95"), ("p99", "p99")):   # plan 10.2 gate latency (M7); NaN without a profile
        df[f"latency_{q}_ms"] = [lat.get(latency_type(t), {}).get(col, np.nan) if k != "proposer" else np.nan
                                 for t, k in zip(df.type, df.kind)]
    first = ["run_id", "kind", "type", "proposer", "d", "seed", "lr", "regime_kmh", "params", "commit", "config", "run_dir", "created", "steps",
             "early_stopped", "best_val_bce", "eval_dir", "eval_tag", "eval_commit", "lambda_prop", "selected"]
    per = [f"{m}_{f}" for f in FAMS for m in ("se", "gain", "retention", "viol_trust", "deferral", "bler", "precision",
                                                "recall", "logloss", "brier", "ece", "brier_a", "logloss_a")]
    df = df[first + per + ["latency_p50_ms", "latency_p95_ms", "latency_p99_ms"]]
    bad = cross_check(df, "runs/v3s/l_main/diag/per_seed_endpoints.csv")
    df.to_csv(args.out, index=False)
    n_eval = int(df.eval_tag.fillna("").ne("").sum())
    print(f"[summary] wrote {args.out}: {len(df)} runs ({(df.kind == 'proposer').sum()} proposers, {(df.kind == 'gate').sum()} gates, "
          f"{(df.kind == 'gate_lrsel').sum()} lr-selection runs); {n_eval} rows with a closed-loop evaluation", flush=True)
    if bad:
        raise SystemExit(f"[summary] {bad} cross-check mismatches")


def main_v4(args):
    global FAMS
    FAMS = V4_FAMS
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    from src.utils.proc import set_title
    set_title("runsummary-v4")
    idx = eval_index(V4_EVALS)
    cache = EvalCache({os.path.normpath(k): f"{v}/eval" for k, v in V4_M6.items()})
    rows = []
    for gr in V4_NEW_ROOTS + V4_OLD_ROOTS:
        new = gr in V4_NEW_ROOTS
        for rd in sorted(p for p in glob.glob(os.path.join(gr, "*_s*")) if os.path.isfile(os.path.join(p, "gate.pt"))):
            ev = idx.get(os.path.normpath(rd))
            if ev is None and not new:
                continue                                   # a first-study run that no V4 evaluation uses
            r = gate_row(rd, "gate")
            r["study"] = "extension" if new else "first study, re-evaluated"
            if ev is not None:
                d, t, name, c = ev
                assert name == r["type"], (rd, name)
                r.update(eval_dir=d, eval_tag=t, eval_commit=c, **eval_columns(cache, d, t, name))
            rows.append(r)
        if new:
            for rd in sorted(glob.glob(os.path.join(gr, "lrsel", "*_s*"))):
                if os.path.isfile(os.path.join(rd, "gate.pt")):
                    rows.append({**gate_row(rd, "gate_lrsel"), "study": "extension"})
    df = pd.DataFrame(rows)
    per = [f"{m}_{f}" for f in FAMS for m in ("se", "gain", "retention", "viol_trust", "deferral", "bler", "precision",
                                                "recall", "logloss", "brier", "ece", "brier_a", "logloss_a")]
    for c in per:
        if c not in df:
            df[c] = np.nan
    lat = latency_by_type(args.m7_latency if args.m7_latency != "runs/v3s_meta/m7/latency.csv" else "runs/v4/m7/latency.csv")
    for q, col in (("p50", "median"), ("p95", "p95"), ("p99", "p99")):
        df[f"latency_{q}_ms"] = [lat.get(latency_type(t), {}).get(col, np.nan) for t in df.type]
    first = ["run_id", "kind", "study", "type", "proposer", "d", "seed", "lr", "regime_kmh", "params", "commit", "config", "run_dir",
             "created", "steps", "early_stopped", "best_val_bce", "eval_dir", "eval_tag", "eval_commit"]
    df = df[first + per + ["latency_p50_ms", "latency_p95_ms", "latency_p99_ms"]]
    bad = cross_check_v4(df)
    out = args.out if args.out != "runs/v3s/run_summary.csv" else "runs/v4/run_summary.csv"
    df.to_csv(out, index=False)
    n_eval = int(df.eval_tag.fillna("").ne("").sum())
    print(f"[summary] wrote {out}: {len(df)} runs ({(df.kind == 'gate').sum()} gates, {(df.kind == 'gate_lrsel').sum()} lr-selection runs; "
          f"{(df.study == 'extension').sum()} trained by the extension); {n_eval} rows with a closed-loop evaluation", flush=True)
    if bad:
        raise SystemExit(f"[summary] {bad} cross-check mismatches")


if __name__ == "__main__":
    main()
