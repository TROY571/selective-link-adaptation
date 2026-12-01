#!/usr/bin/env python
"""Top-up list for exact dataset sizes (M2 log 18.10): after generation, every (family, split) whose number of accepted
episodes is below acceptance.target_accepted[split] (or families.<fam>.target_accepted) gets that many NEW episodes, numbered after the largest existing
index (episode seeds depend only on the index, so nothing existing changes). Printed as 'episode_id route_attempt'
lines for generate_traces.py --redo; attempt 1 = live route planning, as for episodes without a frozen route.
Empty output = every target reached.

  python scripts/topup_list.py configs/data/m2_munich_v3s.yaml data/raw/m2_munich_v3s
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py  # noqa: E402

from src.utils.config import load_config  # noqa: E402


def main():
    cfg, root = load_config(sys.argv[1]), sys.argv[2]
    target = (cfg.get("acceptance") or {}).get("target_accepted")
    if not target:
        raise SystemExit("acceptance.target_accepted is not set in the config")
    scene = cfg["scene"]["name"]
    for fam, f in cfg["families"].items():
        tf = {**target, **(f.get("target_accepted") or {})}     # per-family override (v3s: ID val 500)
        for sp in f["splits"]:
            if sp not in tf:
                continue
            files = glob.glob(os.path.join(root, fam, sp, "*.h5"))
            acc, top = 0, -1
            for p in files:
                top = max(top, int(Path(p).stem.split("_")[-1]))
                with h5py.File(p, "r") as h:
                    acc += bool(h["meta/q_accepted"][()])
            need = int(tf[sp]) - acc
            for k in range(max(0, need)):
                print(f"{scene}_{fam}_{sp}_{top + 1 + k:05d} 1")
            print(f"{fam}/{sp}: {acc} accepted, target {tf[sp]}, top-up {max(0, need)}", file=sys.stderr)


if __name__ == "__main__":
    main()
