#!/usr/bin/env python
"""M3 selection for one proposer level of the confirmatory study (plan amendment A2.2; M3 log 4.2).

Reads every <dir>/<name>/eval.csv, config.json and train_log.csv of one level and writes into <dir>:
  * sweep_summary.csv  - every evaluation row with its lambda_prop and seed;
  * selection.txt      - the seed-0 ID-val table and "SELECTED <name>" or "SELECTED NONE";
  * checkpoints.csv    - record D2 (A2.14): name, lambda, seed, best DAgger iteration, best ID-val loss, checkpoint
                         path, sha256, bytes, code version, creation time;
  * with --alpha-out:  alpha = OLLA's violation rate on ID val (A2.5), written once for the study.
Rule (plan 12.2): among the seed-0 proposers on ID val, the largest lambda_prop whose
always-AI SE is above OLLA's and whose always-AI violation rate is at least 1.5 times OLLA's.
Checks (exit 1): exactly the expected (lambda, seed) runs exist; no test split was evaluated (A2.1, "test results
last"; --allow-test only for the regression on the development study's folders); OLLA's ID-val metrics are identical in
every run, because OLLA does not depend on the proposer, so alpha is a single number. Exit 2: no lambda passes
(A2.2: the chain stops and reports the result).

  python scripts/v5_m3_select.py runs/v5/m3/L2 --lams "10 3 1 0.3 0.1" --seeds "0 1 2" --alpha-out runs/v5/alpha.txt
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import pandas as pd

FACTOR = 1.5          # M3 log 4.2: "useful but imperfect" = at least 1.5 times OLLA's violation rate


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--lams", default="10 3 1 0.3 0.1")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--alpha-out", default=None)
    ap.add_argument("--allow-test", action="store_true", help="regression on the development study only")
    args = ap.parse_args()
    lams = [float(x) for x in args.lams.split()]
    seeds = [int(x) for x in args.seeds.split()]
    rows, ck, errs = [], [], []
    for f in sorted(glob.glob(os.path.join(args.dir, "*", "eval.csv"))):
        d = os.path.dirname(f)
        name = os.path.basename(d)
        c = json.load(open(os.path.join(d, "config.json")))
        e = pd.read_csv(f)
        for _, v in e.iterrows():
            rows.append(dict(name=name, lam=float(c["lambda_prop"]), seed=int(c["seed"]), **v.to_dict()))
        tl = pd.read_csv(os.path.join(d, "train_log.csv"))
        i = int(tl.val_loss_ai.values.argmin())                     # the training keeps the first strict minimum
        p = os.path.join(d, "best.pt")
        ck.append(dict(name=name, lam=float(c["lambda_prop"]), seed=int(c["seed"]), best_iter=int(tl.iter.iloc[i]),
                       best_val_loss_ai=float(tl.val_loss_ai.iloc[i]), path=p, sha256=sha256(p), bytes=os.path.getsize(p),
                       code_version=c.get("code_version"), created=c.get("created")))
    r = pd.DataFrame(rows)
    if r.empty:
        print(f"no eval.csv under {args.dir}")
        return 1
    got = sorted({(a, b) for a, b in zip(r.lam, r.seed)})
    want = sorted({(a, b) for a in lams for b in seeds})
    if got != want:
        errs.append(f"runs present {got} != expected {want}")
    if not args.allow_test and (r.split == "test").any():
        errs.append("a test split was evaluated (A2.1: no test result before the analysis code has passed its tests)")
    v = r[(r.family == "id") & (r.split == "val")]
    for col in ("se_safe", "viol_safe", "bler_safe"):
        if v[col].max() != v[col].min():
            errs.append(f"OLLA's ID-val {col} differs between runs ({v[col].min()} .. {v[col].max()}); it cannot depend on the proposer")
    r.to_csv(os.path.join(args.dir, "sweep_summary.csv"), index=False)
    pd.DataFrame(ck).sort_values(["lam", "seed"], ascending=[False, True]).to_csv(os.path.join(args.dir, "checkpoints.csv"), index=False)
    s0 = v[v.seed == 0].sort_values("lam", ascending=False)
    ok = s0[(s0.se_ai > s0.se_safe) & (s0.viol_ai_exec >= FACTOR * s0.viol_safe)]
    sel = ok.name.iloc[0] if len(ok) and not errs else "NONE"     # with an error no proposer is named (v5_paths reads this line)
    lines = [f"M3 selection, {args.dir} ({time.strftime('%F %T')}); rule: largest lambda_prop with se_ai > se_safe and "
             f"viol_ai_exec >= {FACTOR} * viol_safe on ID val, seed 0 (plan 12.2, M3 log 4.2; A2.2)",
             s0[["name", "lam", "se_safe", "se_ai", "viol_safe", "viol_ai_exec", "loss_safe", "loss_ai"]].to_string(index=False)]
    lines += [f"ERROR {x}" for x in errs]
    lines.append(f"SELECTED {sel}")
    open(os.path.join(args.dir, "selection.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if errs:
        return 1
    if args.alpha_out:
        alpha = float(v.viol_safe.iloc[0])
        if os.path.exists(args.alpha_out):
            old = float(open(args.alpha_out).read().split()[0])
            if old != alpha:
                print(f"ERROR alpha in {args.alpha_out} is {old}, this level gives {alpha}")
                return 1
        else:
            open(args.alpha_out, "w").write(f"{alpha!r}\n# OLLA's violation rate on ID val (A2.5): viol_safe of the id/val rows of "
                                            f"{args.dir}/*/eval.csv, identical in all {len(ck)} runs; written {time.strftime('%F %T')}\n")
        print(f"alpha {alpha!r} ({args.alpha_out})")
    return 0 if sel != "NONE" else 2


if __name__ == "__main__":
    sys.exit(main())
