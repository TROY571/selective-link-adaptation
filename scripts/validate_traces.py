#!/usr/bin/env python
"""Validate M2 HDF5 traces (schema + label consistency) and print a dataset report.

  python scripts/validate_traces.py data/raw/m2_munich_v1
  python scripts/validate_traces.py data/raw/m2_munich_v1 --replay 5   # also re-run OLLA on 5 episodes
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.io.hdf5_schema import read_episode, validate_episode  # noqa: E402


def replay_check(files, device=None):
    """Re-run the Sionna OLLA baseline on the stored grids and require an exact
    match of u_safe / HARQ: proves the files are closed-loop replayable."""
    import json

    import torch
    from src.labels.oracle import OracleLabeler, LabelConfig
    from src.proposer.safe_wrappers import OLLABaseline, ILLAOnReport, TrendILLAProposer
    from src.sim.replay_env import EpisodeBatch, FeedbackConfig, ReplayRollout
    import ast

    # same device as the generator (CPU vs GPU float differences can flip ILLA table look-ups)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    bad = 0
    for f in files:
        d = read_episode(f)
        a = d["attrs"]
        if "labels_cfg" in a:  # full label/PHY-abstraction config (BLER table, EESM beta, SNR grid)
            lab = LabelConfig(**json.loads(a["labels_cfg"]))
        else:
            lab = LabelConfig(mcs_table_index=int(a["mcs_table_index"]), mcs_category=int(a["mcs_category"]),
                              mcs_min=int(d["/oracle/grid/mcs"].min()), mcs_max=int(d["/oracle/grid/mcs"].max()),
                              bler_target=float(a["bler_target"]), lambda_bler=float(a["lambda_bler"]))
        ol = OracleLabeler(lab, device=device)
        fb = FeedbackConfig(**ast.literal_eval(d["/meta/feedback"]))
        b = EpisodeBatch(bler=d["/oracle/grid/bler"][None], sinr_eff_db=d["/oracle/grid/sinr_eff_db"][None],
                         se_nominal=d["/oracle/grid/se_nominal"], uniform=d["/env/uniform"][None],
                         cqi_noise_db=d["/env/cqi_noise_db"][None], num_re=int(a["num_re"]), mcs_min=lab.mcs_min,
                         speed_kmh=np.array([d["/meta/speed_kmh"]], np.float32),
                         family_id=np.array([d["/obs/features"][0, -1]], np.float32), fb=[fb])
        bc = json.loads(a.get("baseline_cfg", "{}"))
        pc = json.loads(a.get("proposer_cfg", "{}"))
        safe = OLLABaseline(ol.phy_abs, 1, lab.bler_target, lab.mcs_table_index, lab.mcs_category,
                            delta_up=float(bc.get("delta_up", 1.0)), offset_min=float(bc.get("offset_min", -20.0)),
                            offset_max=float(bc.get("offset_max", 20.0)), device=device)
        prop = TrendILLAProposer(ILLAOnReport(ol.phy_abs, lab.bler_target, lab.mcs_table_index, lab.mcs_category,
                                              device=device), window=fb.window,
                                 optimism_db=float(pc.get("optimism_db", 0.0)),
                                 max_extrapolation_db=float(pc.get("max_extrapolation_db", 3.0)))
        r = ReplayRollout(b, safe, prop, kappa_prob=0.0, device=device).run()
        same = np.array_equal(r["u_safe"][0], d["/baseline/u_safe"]) and np.array_equal(r["harq"][0], d["/rollout/harq"])
        feat = np.allclose(r["features"][0], d["/obs/features"], atol=1e-4)
        print(f"  replay {os.path.basename(f)}: u_safe/harq identical={same}, features identical={feat}")
        bad += (not same) or (not feat)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--replay", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=32)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.root, "*", "*", "*.h5")))
    print(f"{len(files)} episode files under {args.root}")
    n_bad, rows = 0, []
    for f in files:
        errs = validate_episode(f)
        if errs:
            n_bad += 1
            print(f"INVALID {f}: {errs[:5]}")
            continue
        d = read_episode(f)
        w = slice(args.warmup, None)
        beta = float(d["attrs"]["bler_target"])
        mcs0 = int(d["/oracle/grid/mcs"].min())
        orc = d["/oracle/oracle_action"][w] - mcs0
        t = np.arange(len(d["/oracle/oracle_action"]))[w]
        rows.append({
            "family": d["/meta/scenario_family"], "split": d["/meta/split"],
            "snr_db": d["/env/snr_wideband_db"].mean(), "los": d["/env/los"].mean(),
            "se_safe": d["/oracle/se_safe"][w].mean(), "se_ai": d["/oracle/se_ai"][w].mean(),
            "se_oracle": d["/oracle/grid/se"][t, orc].mean(),
            "viol_safe": (d["/oracle/bler_safe"][w] > beta).mean(), "viol_ai": d["/oracle/viol_ai"][w].mean(),
            "trust_label": d["/oracle/defer_label"][w].mean(),
            "realized_bler_safe": 1 - d["/rollout/harq"][w].mean(),
            "mcs_safe": d["/baseline/u_safe"][w].mean(), "mcs_ai": d["/proposer/u_ai"][w].mean(),
        })
    print(f"schema/label check: {len(files) - n_bad} valid, {n_bad} invalid")
    if rows:
        df = pd.DataFrame(rows)
        pd.set_option("display.width", 200)
        print("\nPer family / split means (post warm-up):")
        print(df.groupby(["family", "split"]).mean(numeric_only=True).round(3).to_string())
        print("\nCounts:")
        print(df.groupby(["family", "split"]).size().to_string())
    if args.replay:
        print(f"\nClosed-loop replay check on {args.replay} episodes:")
        # spread over all families / splits (sorted order would pick only hard/test first)
        n_bad += replay_check(files[::max(1, len(files) // args.replay)][:args.replay])
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
