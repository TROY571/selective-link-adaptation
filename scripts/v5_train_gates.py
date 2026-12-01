#!/usr/bin/env python
"""Train several gate types of the confirmatory study on ONE collection of behaviour roll-outs (plan amendment A2.4;
V5 log section 11).

A gate's training data are the three behaviour roll-outs of the selected proposer on ID train (kappa = 0, Bernoulli(0.5),
1; roll-out seeds s, s+1, s+2) and one on ID val (Bernoulli(0.5), seed s+100), where s is the gate's seed. They depend on
the seed and the proposer only, not on the gate type, yet the development chains collected them anew for every gate
(more than half of each training's time). This driver collects them once per (level, seed) and trains every requested
type on them with scripts/train_gate.py's own functions: the model is initialised under the run's seed and the training
batches are re-seeded from it (train_gate.train_type), exactly as in a one-type run, so each
checkpoint equals the one-type run's (tested: tests/v5_gate_regression.sh, V5 log section 13).

Modes:
  --mode lrsel --types T1,T2 --seed s : every type at each learning rate of A2.4 -> <gates_dir>/lrsel/<type>_lr<lr>_s<s>/
  --mode main  --group h1|abl --seed s: the group's types whose seed count exceeds s, each at its chosen learning rate
                                        (<gates_dir>/lrsel/chosen_lr.csv) -> <gates_dir>/<type>_s<s>/; the selection seeds'
                                        checkpoints at the chosen rate are copied, not retrained (as in the development chains)
Each type's folder holds gate.pt, config.json, train_log.csv and train.log; a type whose gate.pt exists is skipped.
The job writes <gates_dir>/jobs/<job>.done at the end (the done file of scripts/v5_jobs.py).
Every path comes from configs/v5/study.yaml; --root / --proposer / --gates-dir / --extra exist for the tests only.

  python scripts/v5_train_gates.py --level L2 --mode main --group h1 --seed 7
"""
from __future__ import annotations

import argparse
import contextlib
import os
import shlex
import shutil
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import train_gate as tg  # noqa: E402
import v5_paths  # noqa: E402
from src.eval.closed_loop import list_files, load_proposer  # noqa: E402
from src.gate.models import apply_regime  # noqa: E402
from src.sim.episode_io import load_episodes  # noqa: E402

LRS = (0.0005, 0.001, 0.002)                 # A2.4
LRSEL_SEEDS = (0, 1, 2)                       # A2.4: three selection seeds
MAX_STEPS = 40000                             # A2.4: cap
REGIME = "--regime-kmh 7"                     # A2.3: scenario metadata as the mobility regime 1{speed >= 7 km/h}
TRUST = "--config configs/gate/trust_state.yaml"


def type_args(t):
    """Gate inputs and architecture of every v5 type (A2.3, A2.4). Input indices: src.gate.models.GATE_INPUT_NAMES
    (0-15 the features of src.sim.replay_env, 16 the proposal, 17 the proposer confidence)."""
    if t.startswith("trust_d"):
        return f"{TRUST} --hidden {int(t[7:])} --drop-inputs 15 {REGIME}"
    if t == "current_only":       # section 9.7 ablation 4: the latest values only (window statistics 2,3,4,6,8,10 masked), no recurrence
        return f"{TRUST} --hidden 8 --drop-inputs 2,3,4,6,8,10,15 --no-recurrence {REGIME}"
    if t == "safety_mlp":         # 8 steps of the Table 4 channels plus the current proposal; no confidence (A2.3)
        return f"--config configs/gate/safety_mlp.yaml --drop-inputs 15,17 --proposal-current-only {REGIME}"
    for pfx, drop in (("no_harq_d", "5,6,9,10,15"), ("no_olla_d", "11,15"), ("no_safe_state_d", "11,12,15")):
        if t.startswith(pfx):
            return f"{TRUST} --hidden {int(t[len(pfx):])} --drop-inputs {drop} {REGIME}"
    if t.startswith("no_meta_d"):  # ablation 3: regime and family identifier masked (no regime input at all)
        return f"{TRUST} --hidden {int(t[9:])} --drop-inputs 14,15"
    raise ValueError(f"unknown gate type {t}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", choices=["lrsel", "main"], required=True)
    ap.add_argument("--types", default="", help="lrsel: comma list of types")
    ap.add_argument("--group", default="", choices=["", "h1", "abl"], help="main: h1 = gates of the level, abl = its ablations")
    ap.add_argument("--manifest", default=v5_paths.MANIFEST)
    ap.add_argument("--root", default=None, help="tests only")
    ap.add_argument("--proposer", default=None, help="tests only")
    ap.add_argument("--gates-dir", default=None, help="tests only")
    ap.add_argument("--extra", default="", help="tests only: extra train_gate arguments, e.g. '--limit 6 --max-steps 40'")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic GPU kernels (torch.use_deterministic_algorithms; cuBLAS workspace; cuDNN deterministic): "
                         "the same run gives the same checkpoint on the GPU too (V5 log 29); recorded in config.json")
    args = ap.parse_args()
    if args.deterministic:                        # before the first CUDA call, so that cuBLAS reads the workspace setting
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    m = v5_paths.load(args.manifest)
    lv = m["levels"][args.level]
    root = args.root or m["data"]["root"]
    prop_path = args.proposer or v5_paths.proposer(m, args.level)
    gdir = args.gates_dir or lv["gates_dir"]
    s = args.seed
    if args.mode == "lrsel":
        types = [t for t in args.types.split(",") if t]
        runs = [(t, lr, os.path.join(gdir, "lrsel", f"{t}_lr{lr}_s{s}")) for t in types for lr in LRS]
        job = f"lrsel_{'+'.join(types)}_s{s}"
    else:
        counts = dict(lv["gates"]) if args.group == "h1" else dict(lv.get("ablations") or {})
        chosen = pd.read_csv(os.path.join(gdir, "lrsel", "chosen_lr.csv")).set_index("type").lr.to_dict()
        runs = [(t, float(chosen[t]), os.path.join(gdir, f"{t}_s{s}")) for t, n in counts.items() if s < int(n)]
        job = f"main_{args.group}_s{s}"
    os.makedirs(os.path.join(gdir, "jobs"), exist_ok=True)
    from src.utils.proc import set_title
    set_title(f"v5gates-{args.level}-{job}"[:60])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    t0 = time.time()
    todo = []
    for t, lr, out in runs:
        if os.path.exists(os.path.join(out, "gate.pt")):
            continue
        sel = os.path.join(gdir, "lrsel", f"{t}_lr{lr}_s{s}")
        if args.mode == "main" and s in LRSEL_SEEDS and os.path.exists(os.path.join(sel, "gate.pt")):
            shutil.copytree(sel, out, dirs_exist_ok=True)           # the selection seed at the chosen rate is this checkpoint
            print(f"[v5gates] {t} s{s}: copied from {sel}", flush=True)
            continue
        name = out[len("runs/"):] if out.startswith("runs/") else out      # as the development chains: path without runs/
        argv = shlex.split(f"{root} {type_args(t)} --proposer {prop_path} --seed {s} --lr {lr} --converge "
                           f"--max-steps {MAX_STEPS} --name {name} --out {out} {args.extra}")
        from src.utils.cli import parse_with_config
        a = parse_with_config(tg.build_parser(), argv)
        a.deterministic = bool(args.deterministic)                          # written into config.json (provenance)
        todo.append((t, lr, out, a))
    if todo:
        kappas = {a.kappas for *_, a in todo}
        regs = {a.train_family for *_, a in todo}
        lims = {a.limit for *_, a in todo}
        assert len(kappas) == 1 and len(regs) == 1 and len(lims) == 1, "the types of one job must share the behaviour roll-outs"
        a0 = todo[0][3]
        kap = [float(x) for x in a0.kappas.split(",")]
        tr = list_files(root, a0.train_family, "train")
        if a0.limit:
            tr = tr[:a0.limit]
        btr, itr = load_episodes(tr)
        bva, iva = load_episodes(list_files(root, a0.train_family, "val"))
        mcs_min = int(itr["labels_cfg"]["mcs_min"])
        prop = load_proposer(prop_path, mcs_min, device)
        X, Y, _ = tg.collect(btr, itr, prop, device, kap, s, None)            # raw inputs; the regime transform is per type
        Xv, Yv, _ = tg.collect(bva, iva, prop, device, [0.5], s + 100, None)
        print(f"[v5gates] {args.level} {job}: collected {X.shape} / {Xv.shape} in {time.time() - t0:.0f}s on {device}; "
              f"{len(todo)} trainings", flush=True)
        code = tg.code_version()
        for t, lr, out, a in todo:
            Lc, drop, kw, clip = tg.derive(a)
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "train.log"), "w") as fh, contextlib.redirect_stdout(fh):
                torch.manual_seed(a.seed)                                  # the one-type run's model initialisation;
                np.random.seed(a.seed)                                     # train_type re-seeds the batches itself (E36)
                model = tg.make_model(a, kw, device)
                tg.write_config(a, out, Lc, kw, code)
                t1 = time.time()
                tg.train_type(a, model, device, apply_regime(X, a.regime_kmh), Y, apply_regime(Xv, a.regime_kmh), Yv,
                              kap, Lc, drop, kw, clip, out, code)
            print(f"[v5gates] {t} lr {lr} s{s}: {time.time() - t1:.0f}s", flush=True)
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    missing = [out for _, _, out in runs if not os.path.exists(os.path.join(out, "gate.pt"))]
    if missing:
        print(f"[v5gates] MISSING {missing}", flush=True)
        return 1
    with open(os.path.join(gdir, "jobs", f"{job}.done"), "w") as fh:
        fh.write(f"{time.strftime('%F %T')} {len(runs)} checkpoints in {time.time() - t0:.0f}s on {device}: "
                 + " ".join(os.path.basename(o) for _, _, o in runs) + "\n")
    print(f"[v5gates] {args.level} {job} done: {len(runs)} checkpoints, {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
