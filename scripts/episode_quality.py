#!/usr/bin/env python
"""Per-episode quality statistics of generated M2 episodes (post warm-up):
  outage_frac      share of opportunities where even MCS 2 misses the BLER target
                   (oracle grid TBLER(MCS2) > beta) = physical outage
  outage_run_ms    longest continuous outage [ms]
  orc_dom_share    share of the most frequent ORACLE (loss-argmin) MCS
  orc_dom_mcs      that MCS
  beh_dom_share    share of the most frequent executed (behaviour / OLLA) MCS
  orc_eff_levels   exp(entropy) of the oracle-MCS histogram (effective number of MCS levels)
  sinr_med_db      median EESM SINR at MCS 2

  python scripts/episode_quality.py data/raw/m2_munich_v1 [--out runs/quality/m2_munich_v1]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def episode_stats(f, warm=128):
    with h5py.File(f, "r") as h:
        bler0 = h["/oracle/grid/bler"][:, 0]
        beta = float(h.attrs.get("bler_target", 0.1)) if "bler_target" in h.attrs else 0.1
        orc = h["/oracle/oracle_action"][:]
        beh = h["/rollout/u_executed"][:] if "/rollout/u_executed" in h else h["/baseline/u_safe"][:]
        sinr = h["/oracle/grid/sinr_eff_db"][:, 0]
        meta = h["/meta"]
        g = lambda k, d=None: (meta[k][()] if k in meta else d)  # noqa: E731
        step_s = float(g("step_duration_s", 0.005))
        fam = g("scenario_family"); split = g("split")
        fam = fam.decode() if isinstance(fam, bytes) else str(fam)
        split = split.decode() if isinstance(split, bytes) else str(split)
        a3 = g("a3_ok", None)
    w = slice(warm, None)
    out = bler0[w] > beta
    vals, cnt = np.unique(orc[w], return_counts=True)
    p = cnt / cnt.sum()
    bv, bc = np.unique(beh[w], return_counts=True)
    return {"episode": Path(f).stem, "family": fam, "split": split,
            "outage_frac": float(out.mean()), "outage_run_ms": longest_run(out) * step_s * 1e3,
            "orc_dom_share": float(p.max()), "orc_dom_mcs": int(vals[p.argmax()]),
            "orc_eff_levels": float(np.exp(-(p * np.log(p)).sum())),
            "beh_dom_share": float(bc.max() / bc.sum()), "beh_dom_mcs": int(bv[bc.argmax()]),
            "sinr_med_db": float(np.median(sinr)), "a3_ok": bool(a3) if a3 is not None else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--warmup", type=int, default=128)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.root, "*", "*", "*.h5")))
    df = pd.DataFrame([episode_stats(f, args.warmup) for f in files])
    out = args.out or os.path.join("runs", "quality", os.path.basename(os.path.normpath(args.root)))
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "episode_quality.csv"), index=False)
    q = [5, 25, 50, 75, 90, 95, 99]
    print(f"{len(df)} episodes")
    for fam, g in df.groupby("family"):
        print(f"\n== {fam} (n={len(g)})")
        for c in ("outage_frac", "outage_run_ms", "orc_dom_share", "beh_dom_share", "orc_eff_levels", "sinr_med_db"):
            print(f"  {c:15s} mean {g[c].mean():7.3f} | pct {q}: {np.percentile(g[c], q).round(3).tolist()}")
        print("  dominant oracle MCS (episodes):", g.orc_dom_mcs.value_counts().head(6).to_dict())
        for thr_o in (0.02, 0.05, 0.10, 0.20):
            for thr_d in (0.40, 0.45, 0.50, 0.60):
                acc = ((g.outage_frac <= thr_o) & (g.orc_dom_share <= thr_d)).mean()
                print(f"  accept if outage<={thr_o:.2f} & orc_dom<={thr_d:.2f}: {acc:.1%}", end=" |")
            print()
    print("\npooled: outage", round(df.outage_frac.mean(), 4), "orc_dom", round(df.orc_dom_share.mean(), 3),
          "beh_dom", round(df.beh_dom_share.mean(), 3), "eff_levels", round(df.orc_eff_levels.mean(), 2))


if __name__ == "__main__":
    main()
