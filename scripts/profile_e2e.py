#!/usr/bin/env python
"""M7 additional analysis D (M7 log 9.4, beyond the plan): the end-to-end opportunity time inside one real closed-loop
roll-out at B = 1: per step, the feature builder (ReplayRollout._features, numpy), the proposer (act), the gate (risk)
and their per-step sum T_e2e; the OLLA fallback update (safe) and the rest of the roll-out loop (simulator work:
PHY-abstraction lookup, HARQ bookkeeping) are reported separately. The roll-out code is not changed: the four callables
are wrapped with perf_counter_ns timers; --check verifies that the wrapped roll-out reproduces the unwrapped one bit for bit.

  python scripts/profile_e2e.py runs/v3s_meta/l_main/eval --tag s0 --out runs/v3s_meta/m7/e2e --device cpu --repeat 0 --check
  python scripts/profile_e2e.py --tables runs/v3s_meta/m7/e2e
"""
from __future__ import annotations

import argparse
import glob
import json
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import profile_gate as pg  # noqa: E402
from src.profiling.timing import quantiles, versions  # noqa: E402
from src.sim.episode_io import make_safe  # noqa: E402
from src.sim.replay_env import ReplayRollout  # noqa: E402

DEFAULT_GATES = ["trust_d16", "trust_d64", "raw_gru", "safety_mlp", "current_only", "confidence"]


class Timed:
    """Wraps a callable: the same return value, one wall-clock time [ms] appended per call. Attribute access
    (e.g. OLLABaseline.offset_db) is forwarded to the wrapped object."""

    def __init__(self, fn, sync=False):
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "_sync", sync)
        object.__setattr__(self, "times", [])

    def __call__(self, *a, **k):
        t0 = time.perf_counter_ns()
        out = self._fn(*a, **k)
        if self._sync:
            torch.cuda.synchronize()
        self.times.append((time.perf_counter_ns() - t0) / 1e6)
        return out

    def __getattr__(self, name):
        return getattr(self._fn, name)


def rollout(batch, info, prop, gate, device, seed=0, timed=False):
    """One roll-out of the episode; with timed=True the four callables carry timers. Returns (result, timers)."""
    safe, _, _ = make_safe(info["labels_cfg"], info["baseline_cfg"], batch.bler.shape[0], device)
    sync = str(device).startswith("cuda")
    timers = {}
    if timed:
        safe = Timed(safe)
        timers["safe"] = safe
    roll = ReplayRollout(batch, safe, prop, kappa_prob=0.0, gate=gate, rng=np.random.default_rng(seed), device=device)
    if timed:
        feats = Timed(roll._features)
        roll._features = feats
        timers["feat"] = feats
        prop_act = Timed(prop.act, sync=sync)
        prop.act = prop_act
        timers["prop"] = prop_act
        risk = Timed(gate.risk, sync=sync)
        gate.risk = risk
        timers["gate"] = risk
    t0 = time.perf_counter_ns()
    r = roll.run()
    total_ms = (time.perf_counter_ns() - t0) / 1e6
    if timed:
        prop.act = prop_act._fn
        gate.risk = risk._fn
    return r, timers, total_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("m5_eval_dir", nargs="?")
    ap.add_argument("--tag", default="s0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--gates", nargs="*", default=None)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1, help="untimed roll-outs before the timed one (process warm-up)")
    ap.add_argument("--check", action="store_true", help="the wrapped roll-out must reproduce the unwrapped one bit for bit")
    ap.add_argument("--tables", default=None)
    ap.add_argument("--raw", action="store_true", help="also write the per-step times to rawe2e_<gate>_<device>_r<repeat>.npz (record D4)")
    args = ap.parse_args()
    if args.tables:
        return tables(args.tables)
    assert args.m5_eval_dir and args.out
    from src.utils.proc import set_title
    set_title(f"m7e2e-{args.device}-r{args.repeat}")
    torch.set_num_threads(args.threads)
    device = "cuda:0" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and device == "cpu":
        raise SystemExit("no CUDA device")
    meta5 = json.load(open(os.path.join(args.m5_eval_dir, f"meta_{args.tag}.json")))
    a5 = meta5["args"]
    files = pg.list_files(a5["root"], "id", "test")
    batch, info = pg.load_episodes([files[args.episode]])
    N = batch.bler.shape[1]
    specs = list(a5["gates"])
    names = [s.split("=")[0] for s in specs]
    os.makedirs(args.out, exist_ok=True)
    code = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    prov = {"m5_eval_dir": args.m5_eval_dir, "tag": args.tag, "proposer": a5["proposer"], "episode": os.path.basename(files[args.episode]),
            "code_version": code, "versions": versions(), "args": vars(args), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    bad = 0
    for name in args.gates or DEFAULT_GATES:
        t0 = time.time()
        prop = pg.load_proposer(a5["proposer"], int(info["labels_cfg"]["mcs_min"]), device)
        spec = specs[names.index(name)]
        gate = pg.make_gate(spec, prop, device)
        for _ in range(args.warmup):
            rollout(batch, info, prop, gate, device)
        r, tm, total = rollout(batch, info, prop, gate, device, timed=True)
        res = {"gate": name, "device": args.device, "repeat": args.repeat, "steps": N, "threads": torch.get_num_threads(),
               "total_ms": total, "sim_overhead_per_step": (total - sum(sum(t.times) for t in tm.values())) / N}
        comp = {k: np.asarray(v.times) for k, v in tm.items()}
        assert all(len(v) == N for v in comp.values()), {k: len(v) for k, v in comp.items()}
        comp["e2e"] = comp["feat"] + comp["prop"] + comp["gate"]
        comp["e2e_with_fallback"] = comp["e2e"] + comp["safe"]
        for k, v in comp.items():
            res[f"T_{k}"] = quantiles(v)
        if args.raw:                                             # record D4 (V5 log 38): the raw per-step times
            np.savez_compressed(os.path.join(args.out, f"rawe2e_{name}_{args.device}_r{args.repeat}.npz"),
                                **{k: np.asarray(v, np.float64) for k, v in comp.items()})
        if args.check:
            prop2 = pg.load_proposer(a5["proposer"], int(info["labels_cfg"]["mcs_min"]), device)
            gate2 = pg.make_gate(spec, prop2, device)
            r2, _, _ = rollout(batch, info, prop2, gate2, device)
            same = all(np.array_equal(r[k], r2[k], equal_nan=True) for k in ("u_executed", "kappa", "features", "u_ai", "ai_est_db"))
            res["check_same_as_unwrapped"] = bool(same)
            bad += not same
            print(f"[m7b] check {name}: wrapped roll-out {'=' if same else '!='} unwrapped roll-out", flush=True)
        res["provenance"] = prov
        json.dump(res, open(os.path.join(args.out, f"e2e_{name}_{args.device}_r{args.repeat}.json"), "w"), indent=1, default=str)
        print(f"[m7b] {name:12s} {args.device} r{args.repeat}: per step median feat {res['T_feat']['median']:.4f} prop {res['T_prop']['median']:.4f} "
              f"gate {res['T_gate']['median']:.4f} = e2e {res['T_e2e']['median']:.4f} ms (p99 {res['T_e2e']['p99']:.4f}); "
              f"fallback {res['T_safe']['median']:.4f}; simulator {res['sim_overhead_per_step']:.4f}; {time.time() - t0:.0f}s", flush=True)
    if args.check and bad:
        print(f"[m7b] CHECK FAILED for {bad} gates", flush=True)
        sys.exit(1)


def tables(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "e2e_*.json"))):
        r = json.load(open(f))
        for k in ("feat", "prop", "gate", "safe", "e2e", "e2e_with_fallback"):
            rows.append({"gate": r["gate"], "device": r["device"], "repeat": r["repeat"], "quantity": "T_" + k, **r["T_" + k],
                         "sim_overhead_per_step": r["sim_overhead_per_step"]})
    t = pd.DataFrame(rows)
    agg = t.groupby(["gate", "device", "quantity"]).agg(
        repeats=("repeat", "nunique"), steps=("n", "first"),
        median=("median", "median"), median_min=("median", "min"), median_max=("median", "max"),
        p95=("p95", "median"), p99=("p99", "median"), p99_min=("p99", "min"), p99_max=("p99", "max"),
        sim_overhead_per_step=("sim_overhead_per_step", "median")).reset_index()
    order = {g: i for i, g in enumerate(pg.GATE_ORDER)}
    agg["order"] = agg.gate.map(order).fillna(99)
    agg = agg.sort_values(["order", "device", "quantity"]).drop(columns="order")
    agg.to_csv(os.path.join(d, "e2e.csv"), index=False)
    lines = ["M7 log 9.4 (beyond the plan): end-to-end opportunity time per step inside one closed-loop roll-out at B = 1 (ms; median over",
             "repeats of the per-step median [p99] over 1,024 steps); e2e = features + proposer + gate; fallback = the OLLA update; sim = the rest of the loop",
             f"{'gate':12s} {'device':6s} | {'features':>8s} | {'proposer':>8s} | {'gate':>8s} | {'e2e':>8s} {'[p99]':>8s} | {'+fallback':>9s} | {'sim/step':>8s}"]
    for g in pg.ordered(agg.gate):
        for dev in ("cpu", "cuda"):
            s = agg[(agg.gate == g) & (agg.device == dev)].set_index("quantity")
            if s.empty:
                continue
            m = lambda k: float(s.loc["T_" + k, "median"])  # noqa: E731
            lines.append(f"{g:12s} {dev:6s} | {m('feat'):8.4f} | {m('prop'):8.4f} | {m('gate'):8.4f} | {m('e2e'):8.4f} {float(s.loc['T_e2e', 'p99']):8.4f} | "
                         f"{m('e2e_with_fallback'):9.4f} | {float(s.sim_overhead_per_step.iloc[0]):8.4f}")
    lines.append("references (M7 log 3.6): PDSCH slot 0.5 ms; transmission opportunity 5 ms. Descriptive; beyond the plan (M7 log 9).")
    open(os.path.join(d, "table_e2e.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[m7b] wrote {d}/e2e.csv, table_e2e.txt")


if __name__ == "__main__":
    main()
