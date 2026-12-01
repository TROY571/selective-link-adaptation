#!/usr/bin/env python
"""Paired-seed sensitivity of H1 (V5 log 68): the registered H1 results next to the paired ones.
Post hoc addition beyond A2; the registered verdicts stand. Read only on the
committed outputs of runs/v5/analysis/<L>/ (registered) and runs/v5/sensitivity/paired_seeds/<L>/ (paired). It takes
d* and the verdicts from each run's summary.json (never re-applying the rule) and the bounds from each run's h1.csv and
h1_memory.csv. Writes into the paired folder:
  dstar_compare.csv   level, family, bootstrap kind: d*, the share-0.7 and share-0.9 d*, the verdict, registered and paired
  h1_compare.csv      level, family, kind, d: R_E1..R_E3 lower bounds (q05), S and V upper bounds (q95), pass, both runs
  memory_compare.csv  level, family, kind, endpoint: the memory benefit and its q05, both runs
Each CSV starts with one '#' line naming the analysis as the post hoc sensitivity.
  python scripts/v5_paired_compare.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "runs" / "v5" / "analysis"
PAR = ROOT / "runs" / "v5" / "sensitivity" / "paired_seeds"
NOTE = ("# post hoc addition beyond A2: paired-seed sensitivity of H1 (V5 log 68); "
        "the registered verdicts stand")
H1_COLS = ["R_E1_q05", "R_E2_q05", "R_E3_q05", "S_q95", "V_q95", "pass"]
D_KEYS = ("d_star", "d_star_share_0.7", "d_star_share_0.9", "verdict")


def write(df, path):
    with open(path, "w", newline="") as fh:
        fh.write(NOTE + "\n")
        df.to_csv(fh, index=False, lineterminator="\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="L2,L1")
    ap.add_argument("--registered", default=str(REG), help="tests only")
    ap.add_argument("--paired", default=str(PAR), help="tests only")
    args = ap.parse_args(argv)
    reg, par = Path(args.registered), Path(args.paired)
    rows_d, rows_h, rows_m = [], [], []
    for lv in args.levels.split(","):
        sr, sp = (json.load(open(d / lv / "summary.json")) for d in (reg, par))
        if "paired_seeds" not in sp or "paired_seeds" in sr:
            raise SystemExit(f"{lv}: the summaries are not the registered and the paired run -> stop")
        for fam in sr["families"]:
            for kind in ("tile", "episode"):
                gr = sr["H1"][fam] if kind == "tile" else sr["H1"][fam]["episode_bootstrap"]
                gp = sp["H1"][fam] if kind == "tile" else sp["H1"][fam]["episode_bootstrap"]
                rows_d.append({"level": lv, "family": fam, "bootstrap": kind,
                               **{f"{x}_registered": gr.get(x) for x in D_KEYS},
                               **{f"{x}_paired": gp.get(x) for x in D_KEYS}})
        hr, hp = (pd.read_csv(d / lv / "h1.csv") for d in (reg, par))
        key = ["bootstrap", "family", "d"]
        m = hr[key + H1_COLS].merge(hp[key + H1_COLS], on=key, suffixes=("_registered", "_paired"), validate="one_to_one")
        if len(m) != len(hr) or len(m) != len(hp):
            raise SystemExit(f"{lv}: the H1 tables do not cover the same rows -> stop")
        m.insert(0, "level", lv)
        rows_h.append(m)
        mr, mp = (pd.read_csv(d / lv / "h1_memory.csv") for d in (reg, par))
        key = ["bootstrap", "family", "endpoint"]
        mm = mr.merge(mp, on=key, suffixes=("_registered", "_paired"), validate="one_to_one")
        mm.insert(0, "level", lv)
        rows_m.append(mm)
    d = pd.DataFrame(rows_d)
    for c in [c for c in d.columns if c.startswith("d_star")]:      # sizes as integers; no d* stays empty
        d[c] = d[c].astype("Int64")
    write(d, par / "dstar_compare.csv")
    write(pd.concat(rows_h, ignore_index=True), par / "h1_compare.csv")
    write(pd.concat(rows_m, ignore_index=True), par / "memory_compare.csv")
    for r in d.itertuples(index=False):
        same = (pd.isna(r.d_star_registered) and pd.isna(r.d_star_paired)) or r.d_star_registered == r.d_star_paired
        if r.family == "id" or not same:
            print(f"{r.level} {r.family:10s} {r.bootstrap:7s} d* registered {r.d_star_registered} paired {r.d_star_paired}; "
                  f"verdict registered {r.verdict_registered}, paired {r.verdict_paired}")
    print(f"written to {par}: dstar_compare.csv, h1_compare.csv, memory_compare.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
