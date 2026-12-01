#!/usr/bin/env python
"""One summary row per run (plan 7.7; A2.14; V5 log 38, part 2 item 5) for the confirmatory study.

Plan 7.7: "One row should correspond to one run. The row should include the experiment ID, code commit hash, config path,
average throughput, conditional violation rate, fallback rate, gain retention, calibration metrics, and latency quantiles."
Rows (column kind):
  gate        every gate training run of both levels (record D2: type, d, seed, learning rate, steps, early stop, best
              ID-val BCE, parameters, the training commit, the configuration and checkpoint with its sha256), with the
              closed-loop test evaluation of its own seed tag (the evaluation commit; per test family: SE, gain over OLLA,
              gain retention, Viol_trust and fallback rate from the analysis's per_seed.csv; BLER of the executed actions,
              precision and recall against the oracle label, ECE (15 bins), Brier score and log-loss of the violation head
              on its own closed loop at the operating point, and the log-loss on the behaviour roll-out (E3), recomputed
              per seed from the frozen evaluation files with the analysis's formulas)
  proposer    the 15 proposer runs of each level (M3 record D2; selected = the M3 selection)
  seed-free   references, validated classical rows and training-free gates (one row each per level, from main.csv)
Latency columns: the per-call T_gate of the run's TYPE (architecture) from part 3 (runs/v5/m7/<level>/prof/latency.csv:
median over repeats of the per-call median / p95 / p99; GPU CUDA-event time and CPU one-thread host time); the same for
every run of a type, because the time depends on the architecture, not on the weights.
Checks (exit 1 on a failure): per level, family and learned type, the mean over seeds of BLER, precision, recall, ECE,
Brier and log-loss equals the analysis's point value (main.csv; cal.csv set a), and every latency column equals part 3's
table.
  python scripts/v5_run_summary.py [--out runs/v5/report/run_summary.csv]   (tests: --manifest --analysis --m7 --eval-root)
"""
from __future__ import annotations

import argparse
import csv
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


def per_seed_extra(a, c, e, rows):
    """BLER, precision, recall at the operating point (a); ECE, Brier, log-loss of set a (c); behaviour-roll-out log-loss (e)."""
    s = {k: v[rows].sum() for k, v in a.items()}
    cs = {k: v[rows].sum(0) for k, v in c.items()}
    es = {k: v[rows].sum() for k, v in e.items()}
    return {"bler": float(1.0 - ratio(s["ack_sum"], s["n"])), "precision": float(ratio(s["tp"], s["tp"] + s["fp"])),
            "recall": float(ratio(s["tp"], s["tp"] + s["fn"])),
            "ece": float(ratio(np.abs(cs["p"] - cs["y"]).sum(), cs["n"].sum())), "brier": float(ratio(cs["brier"], cs["steps"])),
            "logloss": float(ratio(cs["ll"], cs["steps"])), "logloss_behaviour": float(ratio(es["ll_sum"], es["n_lab"]))}


def latency(m7, lv):
    p = os.path.join(m7, lv, "prof", "latency.csv")
    if not os.path.isfile(p):
        return None
    t = pd.read_csv(p)
    t = t[t.quantity == "T_gate"]
    out = {}
    for _, r in t.iterrows():
        if r.device == "cuda" and r.clock == "event":
            out.setdefault(r.gate, {}).update({"lat_gpu_p50_ms": r["median"], "lat_gpu_p95_ms": r.p95, "lat_gpu_p99_ms": r.p99})
        if r.device == "cpu" and r.clock == "wall":
            out.setdefault(r.gate, {}).update({"lat_cpu_p50_ms": r["median"], "lat_cpu_p95_ms": r.p95, "lat_cpu_p99_ms": r.p99})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/v5/study.yaml")
    ap.add_argument("--analysis", default=None, help="folder with L<level>/ analysis outputs (default runs/v5/analysis)")
    ap.add_argument("--m7", default="runs/v5/m7")
    ap.add_argument("--eval-root", default=None, help="tests: folder with L<level>/ evaluation folders")
    ap.add_argument("--out", default="runs/v5/report/run_summary.csv")
    ap.add_argument("--allow-no-latency", action="store_true", help="tests only: no part-3 table")
    args = ap.parse_args(argv)
    m = yaml.safe_load(open(args.manifest))
    rows, bad = [], 0

    def ck(name, ok):
        nonlocal bad
        print(("PASS " if ok else "FAIL ") + name, flush=True)
        bad += 0 if ok else 1

    for lv, L in m["levels"].items():
        A = os.path.join(args.analysis or os.path.join(m["out"], "analysis"), lv)
        E = os.path.join(args.eval_root, lv) if args.eval_root else L["eval_dir"]
        main_t = pd.read_csv(os.path.join(A, "main.csv")).set_index(["family", "gate"])
        cal_t = pd.read_csv(os.path.join(A, "cal.csv"))
        cal_t = cal_t[cal_t.set == "a"].set_index(["family", "gate"])
        ps = pd.read_csv(os.path.join(A, "per_seed.csv"))
        lat = latency(args.m7, lv)
        if lat is None and not args.allow_no_latency:
            raise SystemExit(f"no part-3 latency table for {lv} -> stop")
        d2 = {(r["type"], int(r["seed"])): r for r in csv.DictReader(open(os.path.join(L["gates_dir"], "checkpoints.csv")))}
        sh = np.load(os.path.join(E, "shared", "episodes.npz"))
        famsh, splsh = np.array([str(x) for x in sh["family"]]), np.array([str(x) for x in sh["split"]])
        possh = {e: i for i, e in enumerate(sh["episode_id"])}
        se_olla = {f: main_t.loc[(f, "always_safe"), "se"] for f in pd.unique(famsh[splsh == "test"])}
        folders = sorted([d for d in os.listdir(E) if d.startswith(("s", "abl_s")) and d != "shared"],
                         key=lambda d: (d.startswith("abl"), int(d.rsplit("s", 1)[1])))
        extra = {}
        for d in folders:
            z = np.load(os.path.join(E, d, "episodes.npz"))
            meta = json.load(open(os.path.join(E, d, "meta.json")))
            k = int(d.rsplit("s", 1)[1])
            sel = np.array([possh[e] for e in z["episode_id"]])
            fam_rows = {f: np.where((famsh[sel] == f) & (splsh[sel] == "test"))[0] for f in pd.unique(famsh[sel][splsh[sel] == "test"])}
            for g in (meta["gates"] if "gates" in meta else meta.get("candidates", {})):     # the synthetic tree: candidates only
                a = {kk: z[f"{g}|op|{kk}"] for kk in ("n", "ack_sum", "tp", "fp", "fn")}           # each array read once
                c = {kk: z[f"{g}|cal_a|{kk}"] for kk in ("n", "p", "y", "brier", "ll", "steps")}
                e = {kk: z[f"{g}|rec|{kk}"] for kk in ("ll_sum", "n_lab")}
                for f, rows_f in fam_rows.items():
                    extra[(g, k, f)] = per_seed_extra(a, c, e, rows_f)
                extra[(g, k, "_eval")] = {"eval_folder": f"{E}/{d}", "eval_commit": str(meta.get("code_version", ""))[:8]}
        for (g, k), r in sorted(d2.items()):
            row = {"level": lv, "run_id": f"{lv}/{g}_s{k}", "kind": "gate", "type": g,
                   "d": int(g.split("_d")[1]) if "_d" in g else np.nan, "seed": k, "lr": float(r["lr"]), "steps": int(r["steps"]),
                   "early_stopped": r["early_stopped"], "best_val_bce": float(r["best_val_bce"]), "params": int(r["params"]),
                   "commit": r["code_version"], "config": os.path.join(os.path.dirname(r["path"]), "config.json"),
                   "checkpoint": r["path"], "sha256": r["sha256"], **extra.get((g, k, "_eval"), {})}
            sub = ps[(ps.gate == g) & (ps.seed == k)].set_index("family")
            for f in sub.index:
                x = sub.loc[f]
                row.update({f"se_{f}": x.se, f"gain_{f}": x.se / se_olla[f] - 1.0, f"retention_{f}": x.retention,
                            f"viol_trust_{f}": x.viol_trust, f"fallback_{f}": 1.0 - x.trust_rate})
                row.update({f"{kk}_{f}": v for kk, v in extra.get((g, k, f), {}).items()})
            if lat is not None:
                row.update(lat.get(g, {}))
            rows.append(row)
        # seed-free rows and the proposers
        for (f, g), x in main_t.iterrows():
            if x.seeds == 1 and not any(r_["type"] == g and r_["level"] == lv for r_ in rows if r_["kind"] == "seed-free"):
                rr = {"level": lv, "run_id": f"{lv}/{g}", "kind": "seed-free", "type": g}
                for ff in pd.unique(main_t.index.get_level_values(0)):
                    if (ff, g) in main_t.index:
                        y = main_t.loc[(ff, g)]
                        rr.update({f"se_{ff}": y.se, f"gain_{ff}": y.se / se_olla[ff] - 1.0, f"retention_{ff}": y.get("retention", np.nan),
                                   f"viol_trust_{ff}": y.viol_trust, f"fallback_{ff}": y.fallback, f"bler_{ff}": y.bler,
                                   f"precision_{ff}": y.precision, f"recall_{ff}": y.recall})
                if lat is not None:
                    rr.update(lat.get(g, {}))
                rows.append(rr)
        m3dir = os.path.dirname(L["selection"]) if "selection" in L else os.path.join(m["out"], "m3", lv)
        sel_name = open(L["selection"]).read().split()[-1] if os.path.isfile(L.get("selection", "")) else None
        p3 = os.path.join(m3dir, "checkpoints.csv")
        if os.path.isfile(p3):
            for r in csv.DictReader(open(p3)):
                pr = {"level": lv, "run_id": f"{lv}/{r['name']}", "kind": "proposer", "type": "proposer", "seed": int(r["seed"]),
                      "lambda": float(r["lam"]), "best_iter": r["best_iter"], "best_val_loss_ai": float(r["best_val_loss_ai"]),
                      "commit": r["code_version"], "checkpoint": r["path"], "sha256": r["sha256"], "selected": r["name"] == sel_name}
                if lat is not None:
                    pr.update(lat.get("proposer", {}))
                rows.append(pr)
        # checks: the seed means reproduce the analysis's point values
        gate_rows = pd.DataFrame([r for r in rows if r["level"] == lv and r["kind"] == "gate"])
        nchk = nbad = 0
        for (f, g) in cal_t.index:
            sub = gate_rows[gate_rows.type == g]
            for col, want in (("bler", main_t.loc[(f, g), "bler"]), ("precision", main_t.loc[(f, g), "precision"]),
                              ("recall", main_t.loc[(f, g), "recall"]), ("ece", cal_t.loc[(f, g), "ece"]),
                              ("brier", cal_t.loc[(f, g), "brier"]), ("logloss", cal_t.loc[(f, g), "logloss"])):
                if f"{col}_{f}" not in sub:
                    continue
                v = sub[f"{col}_{f}"].to_numpy(np.float64)
                got = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                nchk += 1
                if not ((np.isnan(got) and np.isnan(want)) or np.isclose(got, want, rtol=1e-9, atol=1e-12)):
                    nbad += 1
                    if nbad <= 5:
                        print(f"   {lv} {f} {g} {col}: seed mean {got!r} vs analysis {want!r}")
        ck(f"{lv}: {nchk} seed means of BLER, precision, recall, ECE, Brier and log-loss equal the analysis's point values ({nbad} differ)", nbad == 0)
        if lat is not None:
            lbad = sum(1 for r in rows if r["level"] == lv and r["kind"] == "gate" and r["type"] in lat
                       and any(r.get(k) != v for k, v in lat[r["type"]].items()))
            ck(f"{lv}: every latency column equals part 3's latency table ({lbad} rows differ)", lbad == 0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    kinds = pd.Series([r["kind"] for r in rows]).value_counts().to_dict()
    print(f"RUN SUMMARY {'PASSED' if bad == 0 else 'FAILED'} ({bad} failed); {len(rows)} rows {kinds} -> {args.out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
