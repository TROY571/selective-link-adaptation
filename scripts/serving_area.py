#!/usr/bin/env python
"""Best-server street area of every network drop vs distance to the serving BS.

Uses the cached RadioMapSolver maps. For each drop: accessible outdoor cells where
the serving TRxP is best server by >= margin (RSRP) and the serving PG is inside
the family PG window, WITHOUT any distance cap; area per distance bin.

  python scripts/serving_area.py --config configs/data/m2_munich.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.utils.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/m2_munich.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--bins", default="0,35,100,150,200,250,350,500,2000")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    from src.utils.proc import set_title
    set_title("m2area")
    from src.sim.env import TraceGenerator

    gen = TraceGenerator(cfg, log=lambda m: None)
    ue = gen.cfg["families"]["id"]["ue"]
    bins = np.array([float(b) for b in args.bins.split(",")])
    cell = float(gen.cfg.get("radio_map", {}).get("cell_size_m", 2.0))
    r = gen.roads
    tot = {m: np.zeros(len(bins) - 1) for m in (3.0, 0.0, -3.0)}
    print("area of accessible best-server cells [m2] per distance bin " + str(bins.astype(int).tolist()))
    for site in range(len(gen.cfg["scene"]["serving_sites"])):
        gen._use_site(site)
        centers, pg = gen.site_radio_map()
        c = centers.reshape(-1, 3)[:, :2]
        d = np.hypot(c[:, 0] - gen.sim.bs_pos[0], c[:, 1] - gen.sim.bs_pos[1])
        p = pg[0].reshape(-1)
        rs = pg.reshape(pg.shape[0], -1) + gen.sim.tx_power_dbm[:, None]
        rs = np.where(np.isfinite(rs), rs, -np.inf)
        base = (p >= ue["pg_min_db"]) & (p <= ue["pg_max_db"]) & r.lookup(r.accessible, c).astype(bool)
        for m in (3.0, 0.0, -3.0):
            ok = base & (rs[0] >= rs[1:].max(0) + m)
            h = np.histogram(d[ok], bins)[0] * cell * cell
            tot[m] += h
            print(f"drop {site} margin {m:+.0f} dB: " + " ".join(f"{x:7.0f}" for x in h) + f" | max d {d[ok].max() if ok.any() else 0:.0f} m")
    for m in (3.0, 0.0, -3.0):
        f = tot[m] / tot[m].sum()
        print(f"ALL margin {m:+.0f} dB: " + " ".join(f"{x:7.0f}" for x in tot[m]) + "  share: " + " ".join(f"{x:.1%}" for x in f))


if __name__ == "__main__":
    main()
