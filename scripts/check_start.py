#!/usr/bin/env python
"""Start condition of every episode on its traced channels (M2 log 18.9): serving path gain inside the spec window,
distance inside [min_dist, max_dist] and start margin (serving RSRP - strongest neighbour RSRP) >= scene.association_margin_db.
Prints, per (family, split), the accepted episodes, how many of them violate the condition and the fallback routes.

  python scripts/check_start.py configs/data/m2_munich_v3s.yaml data/raw/m2_munich_v3s
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py  # noqa: E402
import numpy as np  # noqa: E402

from src.utils.config import load_config  # noqa: E402


def main():
    cfg, root = load_config(sys.argv[1]), sys.argv[2]
    m_start = float(cfg["scene"].get("association_margin_db", 0.0))
    bad_acc = 0
    for fam, f in cfg["families"].items():
        ue = f.get("ue", {})
        lo, hi = float(ue.get("pg_min_db", -np.inf)), float(ue.get("pg_max_db", np.inf))
        dmin, dmax = float(ue.get("min_dist_m", 0)), float(ue.get("max_dist_m", np.inf))
        for sp in f["splits"]:
            acc = viol = fb = fb_acc = 0
            for p in glob.glob(os.path.join(root, fam, sp, "*.h5")):
                with h5py.File(p, "r") as h:
                    a = bool(h["meta/q_accepted"][()])
                    P = h["meta/tx_power_dbm"][:]
                    pg0 = float(h["env/path_gain_db"][0])
                    m0 = pg0 + P[0] - float(np.max(h["env/int_pg_db"][0] + P[1:]))
                    d0 = float(np.linalg.norm(h["env/ue_pos"][0][:2] - h["meta/bs_pos"][:2]))
                    v = not (lo <= pg0 <= hi and dmin <= d0 <= dmax and m0 >= m_start)
                    f_ = not bool(h["meta/route_verified"][()])
                acc += a
                viol += a and v
                fb += f_
                fb_acc += a and f_
            bad_acc += viol
            print(f"{fam}/{sp}: {acc} accepted, {viol} accepted violate the start condition; fallback routes {fb} ({fb_acc} accepted)")
    print(f"accepted episodes violating the start condition: {bad_acc} (margin >= {m_start} dB)")


if __name__ == "__main__":
    main()
