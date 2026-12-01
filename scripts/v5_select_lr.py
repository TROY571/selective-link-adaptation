#!/usr/bin/env python
"""Learning rate per gate type of one level (plan amendment A2.4; the rule of M5 log 13): the rate with the lowest mean
best ID-val violation BCE over the three selection seeds; a tie goes to the lower rate.

Reads <gates_dir>/lrsel/<type>_lr<lr>_s<seed>/gate.pt for every type of the level (gates and ablations of
configs/v5/study.yaml), every rate of scripts/v5_train_gates.LRS and every selection seed; writes
<gates_dir>/lrsel/chosen_lr.csv (type, lr, mean BCE, median steps, early-stopped share) and selection.txt (the whole
table and one CHOSEN line per type). Exit 1 if a checkpoint is missing.

  python scripts/v5_select_lr.py --level L2
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v5_paths  # noqa: E402
from v5_train_gates import LRS, LRSEL_SEEDS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--manifest", default=v5_paths.MANIFEST)
    ap.add_argument("--gates-dir", default=None, help="tests only")
    args = ap.parse_args()
    m = v5_paths.load(args.manifest)
    gdir = args.gates_dir or m["levels"][args.level]["gates_dir"]
    types = list(v5_paths.gate_types(m, args.level))
    rows, missing = [], []
    for t in types:
        for lr in LRS:
            for s in LRSEL_SEEDS:
                p = os.path.join(gdir, "lrsel", f"{t}_lr{lr}_s{s}", "gate.pt")
                if not os.path.exists(p):
                    missing.append(p)
                    continue
                c = torch.load(p, map_location="cpu", weights_only=False)
                rows.append(dict(type=t, lr=lr, seed=s, bce=float(c["best_val_bce_viol"]), steps=int(c["steps_run"]),
                                 stopped=bool(c["early_stopped"])))
    if missing:
        print(f"MISSING {len(missing)} learning-rate checkpoints, e.g. {missing[:3]}")
        return 1
    r = pd.DataFrame(rows)
    g = r.groupby(["type", "lr"]).agg(bce=("bce", "mean"), steps=("steps", "median"), stopped=("stopped", "mean")).reset_index()
    chosen = g.sort_values(["type", "bce", "lr"]).groupby("type", sort=False).head(1)
    chosen = chosen.set_index("type").loc[types].reset_index()
    out = os.path.join(gdir, "lrsel")
    chosen.to_csv(os.path.join(out, "chosen_lr.csv"), index=False)
    lines = [f"learning rate per type, {args.level} ({gdir}): lowest mean best ID-val violation BCE over seeds {list(LRSEL_SEEDS)} "
             f"(A2.4, M5 log 13); ties to the lower rate", g.round(6).to_string(index=False)]
    lines += [f"CHOSEN {x.type} {x.lr}" for x in chosen.itertuples()]
    open(os.path.join(out, "selection.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
