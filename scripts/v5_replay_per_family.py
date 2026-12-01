#!/usr/bin/env python
"""A2.1's trace check as registered: "a bit-exact replay of 30 episodes per family" of the final data set (V5 log 60). The data stage replayed 30 episodes per validation pass, spread over the seven families
(V5 log 25); this script completes the registered check. It only reads the data.

Selection (fixed before the run, blind to every outcome): per family of the manifest (configs/v5/study.yaml,
data.families) the episode files of all its splits are listed in sorted path order, and every k-th is taken from the
first, k = max(1, n // per_family), the first per_family of them.

Each episode is replayed with replay_check of scripts/validate_traces.py, the data stage's own check, unchanged: the
Sionna OLLA baseline is re-run on the stored per-MCS grids on the data stage's device, and u_safe and the HARQ
outcomes must equal the stored ones exactly and the features within 1e-4.

Writes <out>/replay.csv (one row per episode) and <out>/summary.json, and prints "REPLAY PER FAMILY PASSED" or
"REPLAY PER FAMILY FAILED" (exit 1). Refuses an existing <out>.
  python scripts/v5_replay_per_family.py --out runs/v5/data/replay_per_family [--per-family 30] [--families id,mild]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import v5_paths  # noqa: E402


def select(files, per_family):
    """Every k-th file from the first, k = max(1, n // per_family); the first per_family of them."""
    k = max(1, len(files) // per_family)
    return files[::k][:per_family], k


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=30)
    ap.add_argument("--families", default="", help="comma-separated subset (the trial); default: every family")
    args = ap.parse_args(argv)
    from src.utils.proc import set_title                     # the process name
    set_title("v5replay")
    m = v5_paths.load()
    root = m["data"]["root"]
    fams = [f for f in args.families.split(",") if f] or list(m["data"]["families"])
    unknown = [f for f in fams if f not in m["data"]["families"]]
    if unknown:
        print(f"unknown families {unknown}")
        return 1
    if os.path.exists(args.out):
        print(f"{args.out} exists -> refused (move it to the archive first)")
        return 1

    from validate_traces import replay_check                 # the data stage's check, unchanged
    import torch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"  # replay_check's own choice, recorded
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()

    picks = {}
    for fam in fams:                                          # every family is listed and checked before any replay
        files = sorted(glob.glob(os.path.join(root, fam, "*", "*.h5")))
        expect = sum(int(v) for v in m["data"]["sizes"][fam].values())
        if len(files) != expect:
            print(f"{fam}: {len(files)} episode files under {root}, the manifest expects {expect} -> refused")
            return 1
        pick, k = select(files, args.per_family)
        if len(pick) != args.per_family:
            print(f"{fam}: only {len(pick)} episodes selectable -> refused")
            return 1
        picks[fam] = (pick, k, len(files))

    os.makedirs(args.out)
    t0 = time.time()
    start = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"replay per family: {len(fams)} families x {args.per_family} episodes from {root}, device {device} {gpu}, "
          f"commit {commit}, start {start}", flush=True)
    rows, bad = [], 0
    for fam in fams:
        pick, k, n = picks[fam]
        print(f"{fam}: {n} episodes, replaying {len(pick)} (every {k}th from the first)", flush=True)
        for f in pick:
            b = int(replay_check([f], device=device))      # prints the data stage's line for the episode
            rows.append({"family": fam, "split": Path(f).parent.name, "file": os.path.relpath(f, root),
                         "identical": int(b == 0)})
            bad += b
    sec = time.time() - t0
    with open(os.path.join(args.out, "replay.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["family", "split", "file", "identical"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    per_fam = {f: {"replayed": sum(r["family"] == f for r in rows),
                   "identical": sum(r["identical"] for r in rows if r["family"] == f),
                   "splits": sorted({r["split"] for r in rows if r["family"] == f})} for f in fams}
    summary = {"registration": "A2.1: a bit-exact replay of 30 episodes per family", "root": root, "families": fams,
               "per_family": args.per_family,
               "selection": "per family, sorted paths of all splits, every k-th from the first, k = max(1, n // per_family)",
               "check": "scripts/validate_traces.py replay_check (u_safe and HARQ exact, features within 1e-4)",
               "device": device, "gpu": gpu, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
               "commit": commit, "start": start,
               "end": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(sec, 1),
               "replayed": len(rows), "identical": len(rows) - bad, "per_family_result": per_fam}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
        fh.write("\n")
    ok = bad == 0 and len(rows) == len(fams) * args.per_family
    print(f"REPLAY PER FAMILY {'PASSED' if ok else 'FAILED'} ({len(rows) - bad} of {len(rows)} identical; "
          f"{len(fams)} families x {args.per_family}; {sec:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
