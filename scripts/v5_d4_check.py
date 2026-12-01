#!/usr/bin/env python
"""Record D4 check (A2.15 item 6: "the samples reproduce the reported latency quantiles"; V5 log 38, part 3).

For every timing file the M7 profilers wrote under runs/v5/m7/<level>/{prof, batch, floor, e2e}, the raw per-call samples
(raw_*.npz, rawfloor_*.npz, rawe2e_*.npz) must exist, and the median, p95, p99, mean, min, max and n recomputed from them
(numpy percentiles, linear interpolation, as src/profiling/timing.quantiles) must equal every reported value exactly.
Exit 0 = D4 CHECK PASSED.
  python scripts/v5_d4_check.py [--root runs/v5/m7]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

KEYS = ("median", "p95", "p99", "mean", "min", "max", "n")


def q(x):
    t = np.asarray(x, np.float64)
    return {"median": float(np.percentile(t, 50)), "p95": float(np.percentile(t, 95)), "p99": float(np.percentile(t, 99)),
            "mean": float(t.mean()), "min": float(t.min()), "max": float(t.max()), "n": int(t.size)}


def pairs(d):
    """(json file, raw file, {raw key: reported key}) for every timing file of folder d."""
    out = []
    for f in sorted(glob.glob(os.path.join(d, "profile_*.json"))):
        out.append((f, os.path.join(d, "raw_" + os.path.basename(f)[len("profile_"):-5] + ".npz"), None))
    for f in sorted(glob.glob(os.path.join(d, "floor_*.json"))):
        out.append((f, os.path.join(d, "rawfloor_" + os.path.basename(f)[len("floor_"):-5] + ".npz"), None))
    for f in sorted(glob.glob(os.path.join(d, "e2e_*.json"))):
        out.append((f, os.path.join(d, "rawe2e_" + os.path.basename(f)[len("e2e_"):-5] + ".npz"), "e2e"))
    return out


def reported_key(raw_key, kind):
    if kind == "e2e":
        return f"T_{raw_key}"                      # profile_e2e: comp[k] -> res["T_<k>"]
    return raw_key                                 # profile_gate: T_gate_event ...; profile_floor: T_floor_net ...


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/v5/m7")
    args = ap.parse_args(argv)
    files = quantities = bad = 0
    for lvdir in sorted(glob.glob(os.path.join(args.root, "L*"))):
        for sub in ("prof", "batch", "floor", "e2e"):
            for jf, rf, kind in pairs(os.path.join(lvdir, sub)):
                res = json.load(open(jf))
                if "error" in res:
                    continue                       # a floor that failed: no timing reported (counted by the chain's log)
                rep = {k: v for k, v in res.items() if isinstance(v, dict) and "median" in v}
                if not rep:
                    continue                       # e.g. a floor without parity: no timing reported
                files += 1
                if not os.path.isfile(rf):
                    print(f"FAIL {jf}: no raw samples ({os.path.basename(rf)})")
                    bad += 1
                    continue
                z = np.load(rf)
                seen = set()
                for rk in z.files:
                    k = reported_key(rk, kind)
                    if k not in rep:
                        continue
                    seen.add(k)
                    quantities += 1
                    got, want = q(z[rk]), rep[k]
                    diff = [s for s in KEYS if s in want and got[s] != want[s]]
                    if diff:
                        print(f"FAIL {jf} {k}: {diff} differ (recomputed {[got[s] for s in diff]}, reported {[want[s] for s in diff]})")
                        bad += 1
                missing = sorted(set(rep) - seen)
                if missing:
                    print(f"FAIL {jf}: reported quantities without raw samples {missing}")
                    bad += 1
    print(f"D4 CHECK {'PASSED' if bad == 0 and files > 0 else 'FAILED'} ({files} timing files, {quantities} quantities recomputed "
          f"from their raw samples, {bad} problems)")
    return 0 if bad == 0 and files > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
