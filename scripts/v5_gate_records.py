#!/usr/bin/env python
"""Record D2 for the gates of one level (plan amendment A2.14, revision 3) and the checks that guard the gate stage.

For every <gates_dir>/<type>_s<k>/gate.pt of the level (configs/v5/study.yaml: gates and ablations with their seed counts)
writes <gates_dir>/checkpoints.csv (type, seed, learning rate, steps, early stopped, best ID-val BCE, parameters, regime,
inputs masked, proposal-current-only, proposer, code version, sha256, bytes) and convergence.txt (per type: seeds,
early-stopped share, median and largest step count, mean best BCE). Checks (exit 1 if any fails):
  * every pre-registered seed of every type exists (no more, no fewer);
  * every checkpoint was trained with the level's selected proposer;
  * every checkpoint's inputs equal the type's definition in scripts/v5_train_gates.type_args: masked inputs, regime,
    recurrence, state size, the safety MLP's current-proposal-only window;
  * every checkpoint used the chosen learning rate of lrsel/chosen_lr.csv;
  * every checkpoint was trained on all of ID train of the v5 data set, nothing else (plan 10.5).

  python scripts/v5_gate_records.py --level L2
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_gate as tg  # noqa: E402
import v5_paths  # noqa: E402
from src.utils.cli import parse_with_config  # noqa: E402
from v5_train_gates import type_args  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def expected(t):
    a = parse_with_config(tg.build_parser(), shlex.split(f"/nonexistent {type_args(t)} --proposer x.pt --name {t}"))
    Lc, drop, kw, clip = tg.derive(a)
    return a, kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--manifest", default=v5_paths.MANIFEST)
    ap.add_argument("--gates-dir", default=None, help="tests only")
    ap.add_argument("--proposer", default=None, help="tests only")
    args = ap.parse_args()
    m = v5_paths.load(args.manifest)
    gdir = args.gates_dir or m["levels"][args.level]["gates_dir"]
    prop = os.path.normpath(args.proposer or v5_paths.proposer(m, args.level))
    chosen = pd.read_csv(os.path.join(gdir, "lrsel", "chosen_lr.csv")).set_index("type").lr.to_dict()
    rows, errs = [], []
    for t, n in v5_paths.gate_types(m, args.level).items():
        a, kw = expected(t)
        have = sorted(glob.glob(os.path.join(gdir, f"{t}_s*", "gate.pt")))
        seeds = sorted(int(Path(p).parent.name.rsplit("_s", 1)[1]) for p in have)
        if seeds != list(range(int(n))):
            errs.append(f"{t}: seeds {seeds[:5]}... ({len(seeds)}) != 0..{int(n) - 1}")
        for p in have:
            c = torch.load(p, map_location="cpu", weights_only=False)
            cfg = json.load(open(os.path.join(os.path.dirname(p), "config.json")))
            k = int(Path(p).parent.name.rsplit("_s", 1)[1])
            bkw = dict(c["builder_kw"])
            if os.path.normpath(c["proposer"]) != prop:
                errs.append(f"{p}: proposer {c['proposer']} != selected {prop}")
            if tuple(bkw.get("drop_inputs", ())) != tuple(kw["drop_inputs"]) or c.get("regime_kmh") != a.regime_kmh \
                    or {kk: v for kk, v in bkw.items() if kk != "drop_inputs"} != {kk: v for kk, v in kw.items() if kk != "drop_inputs"}:
                errs.append(f"{p}: inputs {bkw}, regime {c.get('regime_kmh')} != type definition {kw}, regime {a.regime_kmh}")
            if float(cfg["lr"]) != float(chosen[t]):
                errs.append(f"{p}: learning rate {cfg['lr']} != chosen {chosen[t]}")
            if cfg.get("train_family") != "id" or int(cfg.get("limit", 0)) != 0 or os.path.normpath(cfg["root"]) != os.path.normpath(m["data"]["root"]):
                errs.append(f"{p}: trained on {cfg.get('root')} / {cfg.get('train_family')} (limit {cfg.get('limit')}), "
                            f"not on all of ID train of {m['data']['root']} (plan 10.5)")
            rows.append(dict(type=t, seed=k, lr=float(cfg["lr"]), steps=int(c["steps_run"]), early_stopped=bool(c["early_stopped"]),
                             best_val_bce=float(c["best_val_bce_viol"]), params=int(c["params"]), regime_kmh=c.get("regime_kmh"),
                             drop_inputs=",".join(str(x) for x in bkw.get("drop_inputs", ())),
                             proposal_current_only=bool(bkw.get("proposal_current_only", False)), proposer=c["proposer"],
                             deterministic=bool(cfg.get("deterministic", False)),
                             code_version=c.get("code_version"), path=p, sha256=sha256(p), bytes=os.path.getsize(p)))
    r = pd.DataFrame(rows)
    if len(r) and r.deterministic.nunique() > 1:      # V5 log 29: one kind of GPU kernels for every checkpoint of a level
        errs.append(f"checkpoints trained with deterministic kernels ({int(r.deterministic.sum())}) and without "
                    f"({int((~r.deterministic).sum())}) are mixed")
    r.to_csv(os.path.join(gdir, "checkpoints.csv"), index=False)
    conv = r.groupby("type").agg(seeds=("seed", "size"), lr=("lr", "first"), stopped_share=("early_stopped", "mean"),
                                 steps_median=("steps", "median"), steps_max=("steps", "max"), best_bce=("best_val_bce", "mean"),
                                 params=("params", "first"))
    lines = [f"D2 gates {args.level} ({gdir}): {len(r)} checkpoints; proposer {prop}", conv.round(5).to_string()]
    lines += [f"ERROR {e}" for e in errs[:50]] + ([f"ERROR ... {len(errs) - 50} more"] if len(errs) > 50 else [])
    lines.append("D2 GATE RECORDS " + ("OK" if not errs else f"FAILED ({len(errs)} problems)"))
    open(os.path.join(gdir, "convergence.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
