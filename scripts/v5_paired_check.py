#!/usr/bin/env python
"""Check a --paired-seeds run of scripts/v5_analysis.py against the registered analysis and record D3 (V5 log 68).
Read only. Passes if
  1. the paired record says what it is (bootstrap.json "paired_seeds": the anchor and the H1 types), its summary is
     marked as the sensitivity, the registered ones are not, and resamples, bootstrap seed and the inputs' sha256 are
     the registered ones;
  2. every draw except the H1 types' seed draws is byte-identical to the registered draw (the tile and episode draws of
     every family, ID val, and the seed draws of the other learned types), with the same keys;
  3. every H1 type's seed draw equals the anchor's registered seed draw;
  4. the by-products are the registered ones: per_seed, ub_seed, temperature and reliability.csv byte for byte, and in
     main, shift, ub and cal.csv every row of a gate that is not an H1 type other than the anchor.
The registered paths come from the manifest (configs/v5/study.yaml); --registered-out / --registered-records are for the
tests. Prints "PAIRED DRAWS CHECK PASSED" or "PAIRED DRAWS CHECK FAILED" (exit 1).
  python scripts/v5_paired_check.py --level L2 --out runs/v5/sensitivity/paired_seeds/L2 --records runs/v5/sensitivity/paired_seeds/L2/records
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

BYTEWISE = ["per_seed.csv", "ub_seed.csv", "temperature.csv", "reliability.csv"]
BY_ROW = ["main.csv", "shift.csv", "ub.csv", "cal.csv"]


def rows_without(path, gates):
    """The lines of a CSV whose 'gate' is not in gates, in file order (header first)."""
    text = open(path, encoding="utf-8").read()
    rd = list(csv.reader(io.StringIO(text)))
    gi = rd[0].index("gate")
    lines = text.splitlines()
    return [lines[0]] + [ln for ln, r in zip(lines[1:], rd[1:]) if r[gi] not in gates]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--out", required=True, help="the paired run's analysis folder")
    ap.add_argument("--records", required=True, help="the paired run's records folder")
    ap.add_argument("--manifest", default=None, help="default: configs/v5/study.yaml")
    ap.add_argument("--registered-out", default=None, help="tests only")
    ap.add_argument("--registered-records", default=None, help="tests only")
    args = ap.parse_args(argv)
    import v5_paths
    m = v5_paths.load(args.manifest or v5_paths.MANIFEST)
    reg_out = args.registered_out or os.path.join(m["out"], "analysis", args.level)
    reg_rec = args.registered_records or os.path.join(m["levels"][args.level]["eval_dir"], "records")
    s_reg = json.load(open(os.path.join(reg_out, "summary.json")))
    s = json.load(open(os.path.join(args.out, "summary.json")))
    b_reg = json.load(open(os.path.join(reg_rec, "bootstrap.json")))
    b = json.load(open(os.path.join(args.records, "bootstrap.json")))
    h1 = [s["anchor"], s["reference"]] + [f"trust_d{d}" for d in s["sequence"]]
    changed = set(h1) - {s["anchor"]}
    bad = []
    if "paired_seeds" not in s or "paired_seeds" in s_reg:
        bad.append("the summaries are not marked as sensitivity / registered")
    if b.get("paired_seeds", {}).get("anchor") != s["anchor"] or b.get("paired_seeds", {}).get("types") != h1 or "paired_seeds" in b_reg:
        bad.append("bootstrap.json does not describe the paired draws (or the registered one does)")
    for k in ("boot", "bootstrap_seed"):
        if s.get(k) != s_reg.get(k):
            bad.append(f"{k} differs from the registered run")
    if b.get("inputs_sha256") != b_reg.get("inputs_sha256"):
        bad.append("the inputs' sha256 differ from the registered run's")
    d_reg, d_par = np.load(os.path.join(reg_rec, "draws.npz")), np.load(os.path.join(args.records, "draws.npz"))
    if sorted(d_reg.files) != sorted(d_par.files):
        bad.append(f"draw keys differ: {sorted(set(d_reg.files) ^ set(d_par.files))[:5]}")
    other = [k for k in d_reg.files if not (k.startswith("seeds|") and k.split("|", 1)[1] in h1)]
    for k in other:
        if k in d_par.files and not np.array_equal(d_reg[k], d_par[k]):
            bad.append(f"{k} differs from the registered draw")
    anchor = d_reg[f"seeds|{s['anchor']}"]
    for t in h1:
        if not np.array_equal(d_par[f"seeds|{t}"], anchor):
            bad.append(f"seeds|{t} is not the anchor's registered draw")
    for name in BYTEWISE:
        if open(os.path.join(reg_out, name), "rb").read() != open(os.path.join(args.out, name), "rb").read():
            bad.append(f"{name} differs from the registered table")
    n_rows = 0
    for name in BY_ROW:
        a, c = rows_without(os.path.join(reg_out, name), changed), rows_without(os.path.join(args.out, name), changed)
        n_rows += len(a) - 1
        if a != c:
            bad.append(f"{name}: rows of gates outside the paired H1 types differ from the registered table")
    print(f"{args.level}: {len(other)} registered draws compared, {len(h1)} H1 types on the anchor's draw "
          f"({anchor.shape[0]} resamples x {anchor.shape[1]} seeds); {len(BYTEWISE)} tables byte for byte and "
          f"{n_rows} rows of other gates compared")
    for x in bad:
        print("  " + x)
    print(f"PAIRED DRAWS CHECK {'PASSED' if not bad else 'FAILED'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
