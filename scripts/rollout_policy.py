#!/usr/bin/env python
"""Roll out any MCS proposer (and optionally a gate) on the stored M2 episodes - the same
environment (channel grids, CRN, feedback delays, OLLA safe baseline) - and store the result
in HDF5. This is how M3/M4/M5 produce "AI MCS for the 2,100 episodes" without re-tracing.

  python scripts/rollout_policy.py data/raw/m2_munich_v2 --policy placeholder --name placeholder_check
  python scripts/rollout_policy.py data/raw/m2_munich_v2 --policy src.proposer.m3_model:make_proposer \
         --policy-kw '{"ckpt": "runs/m3/best.pt"}' --name m3_gru_v1 [--gate mod:make_gate] [--inplace]

--policy: placeholder | safe (AI = OLLA) | oracle (non-causal upper bound, oracle action) |
          module:factory   factory(labeler, info, device, **kw) -> proposer
          (legacy __call__ or context ``act(ctx)`` interface, see src.sim.replay_env.ReplayRollout)
--gate:   module:factory   factory(labeler, info, device, **kw) -> gate(ctx, u_ai, u_safe) -> bool[B]
          (omitted: kappa ~ Bernoulli(--kappa-prob), default 0 = safe always executed, AI only proposes)

Output (default, sidecar; the dataset files are not modified):
  data/policies/<dataset>/<name>.h5
    /episode_id [E], /split [E], /family [E]
    /u_ai /ai_est_db /u_safe /u_executed /kappa /harq /se_realized /cqi_report_db /olla_offset_db  [E, N]
    /features [E, N, F] (unless --no-features)
    /labels/{bler_ai, bler_safe, se_ai, se_safe, loss_ai, loss_safe, viol_ai, defer_label, safe_label, gain,
             bler_exec, se_exec}  [E, N]
    /summary/* [E]  post-warm-up realised BLER / SE, expected BLER/SE of AI and executed actions
    attrs: policy, policy_kw, gate, kappa_prob, dataset, labels_cfg, warmup, created, code_version
--inplace additionally writes /policies/<name>/... into every episode file.
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

KEYS = ("u_ai", "ai_est_db", "u_safe", "u_executed", "kappa", "harq", "se_realized", "cqi_report_db", "olla_offset_db")
DT = {"u_ai": np.int16, "u_safe": np.int16, "u_executed": np.int16, "kappa": bool, "harq": np.int8}


def _load(spec):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


class OracleProposer:
    """Non-causal reference: proposes the per-step oracle action (upper bound / sanity check)."""
    name = "oracle_noncausal"

    def __init__(self, loss, mcs_min):
        self.a = np.argmin(loss, -1) + mcs_min        # [B, N]

    def act(self, ctx):
        return self.a[:, ctx["t"]], None


class SafeProposer:
    name = "safe_copy"

    def act(self, ctx):
        return ctx["u_safe"], None


def build_policy(args, ol, lab, info, batch, device):
    kw = json.loads(args.policy_kw)
    if args.policy == "placeholder":
        from src.proposer.safe_wrappers import ILLAOnReport, TrendILLAProposer
        pc = kw or {}
        illa = ILLAOnReport(ol.phy_abs, lab.bler_target, lab.mcs_table_index, lab.mcs_category, device=device)
        return TrendILLAProposer(illa, window=batch.fb[0].window, optimism_db=float(pc.get("optimism_db", 0.0)),
                                 max_extrapolation_db=float(pc.get("max_extrapolation_db", 3.0)))
    if args.policy == "safe":
        return SafeProposer()
    if args.policy == "oracle":
        return OracleProposer(info["grids"]["loss"], lab.mcs_min)
    return _load(args.policy)(ol, info, device, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--policy", default="placeholder")
    ap.add_argument("--policy-kw", default="{}")
    ap.add_argument("--gate", default=None)
    ap.add_argument("--gate-kw", default="{}")
    ap.add_argument("--kappa-prob", type=float, default=0.0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default=None, help="only this split (train/val/test)")
    ap.add_argument("--family", default=None, help="only this scenario family (id/mild/hard)")
    ap.add_argument("--chunk", type=int, default=1100)
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--inplace", action="store_true")
    ap.add_argument("--no-features", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from src.labels.oracle import action_labels
    from src.sim.episode_io import load_episodes, make_safe
    from src.sim.replay_env import FEATURE_NAMES, ReplayRollout
    from src.utils.proc import set_title
    set_title(f"m3rollout-{args.name}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    files = sorted(glob.glob(os.path.join(args.root, "*", "*", "*.h5")))
    if args.split:
        files = [f for f in files if f.split(os.sep)[-2] == args.split]
    if args.family:
        files = [f for f in files if f.split(os.sep)[-3] == args.family]
    if args.limit:
        files = files[:args.limit]
    ds = os.path.basename(os.path.normpath(args.root))
    out = args.out or str(ROOT / "data" / "policies" / ds / f"{args.name}.h5")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        code = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        code = "unknown"
    E = len(files)
    t0 = time.time()
    tmp = out + ".tmp"
    with h5py.File(tmp, "w") as fo:
        first = True
        for c0 in range(0, E, args.chunk):
            fl = files[c0:c0 + args.chunk]
            batch, info = load_episodes(fl)
            B, N, K = batch.bler.shape
            safe, ol, lab = make_safe(info["labels_cfg"], info["baseline_cfg"], B, device)
            prop = build_policy(args, ol, lab, info, batch, device)
            gate = _load(args.gate)(ol, info, device, **json.loads(args.gate_kw)) if args.gate else None
            r = ReplayRollout(batch, safe, prop, kappa_prob=args.kappa_prob, gate=gate,
                              rng=np.random.default_rng(args.seed + c0), device=device).run()
            pair = ("bler_ai", "bler_safe", "se_ai", "se_safe", "loss_ai", "loss_safe", "viol_ai", "defer_label",
                    "safe_label", "gain")                 # plan Table 5: BLER, SE and loss of both actions
            labs = {k: [] for k in pair + ("bler_exec", "se_exec")}
            for i in range(B):
                g = {"bler": batch.bler[i], "se": info["grids"]["se"][i], "loss": info["grids"]["loss"][i]}
                la = action_labels(g, r["u_ai"][i], r["u_safe"][i], lab)
                for k in pair:
                    labs[k].append(la[k])
                ce = r["u_executed"][i] - lab.mcs_min
                labs["bler_exec"].append(batch.bler[i][np.arange(N), ce])
                labs["se_exec"].append(info["grids"]["se"][i][np.arange(N), ce])
            labs = {k: np.stack(v) for k, v in labs.items()}
            w = slice(args.warmup, None)
            summ = {"realized_bler": 1 - r["harq"][:, w].mean(1), "realized_se": r["se_realized"][:, w].mean(1),
                    "exp_bler_ai": labs["bler_ai"][:, w].mean(1), "exp_se_ai": labs["se_ai"][:, w].mean(1),
                    "exp_bler_exec": labs["bler_exec"][:, w].mean(1), "exp_se_exec": labs["se_exec"][:, w].mean(1),
                    "viol_rate_ai": labs["viol_ai"][:, w].mean(1), "kappa_rate": r["kappa"][:, w].mean(1)}
            data = {**{k: r[k].astype(DT.get(k, np.float32)) for k in KEYS},
                    **{f"labels/{k}": v.astype(bool if v.dtype == bool else np.float32) for k, v in labs.items()},
                    **{f"summary/{k}": v.astype(np.float32) for k, v in summ.items()}}
            if not args.no_features:
                data["features"] = r["features"].astype(np.float32)
            meta = {"episode_id": np.array(info["episode_ids"], object),
                    "split": np.array([m["split"] for m in info["meta"]], object),
                    "family": np.array([m["family"] for m in info["meta"]], object)}
            if first:
                for k, v in data.items():
                    fo.create_dataset(k, shape=(E,) + v.shape[1:], dtype=v.dtype,
                                      chunks=(1,) + v.shape[1:] if v.ndim > 1 else None,
                                      **({"compression": "gzip", "compression_opts": 4, "shuffle": True}
                                         if v.ndim > 1 else {}))
                for k in meta:
                    fo.create_dataset(k, shape=(E,), dtype=h5py.string_dtype())
                fo.attrs.update({"policy": args.policy, "policy_kw": args.policy_kw,
                                 "policy_name": getattr(prop, "name", type(prop).__name__),
                                 "gate": args.gate or "", "gate_kw": args.gate_kw, "kappa_prob": args.kappa_prob,
                                 "dataset": os.path.abspath(args.root), "labels_cfg": json.dumps(info["labels_cfg"]),
                                 "baseline_cfg": json.dumps(info["baseline_cfg"]), "warmup": args.warmup,
                                 "seed": args.seed, "num_slots": N, "mcs_min": lab.mcs_min,
                                 "feature_names": json.dumps(FEATURE_NAMES), "code_version": code,
                                 "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
                first = False
            sl = slice(c0, c0 + B)
            for k, v in data.items():
                fo[k][sl] = v
            for k, v in meta.items():
                fo[k][sl] = v
            if args.inplace:
                for i, p in enumerate(fl):
                    with h5py.File(p, "r+") as f:
                        grp = f"policies/{args.name}"
                        if grp in f:
                            del f[grp]
                        for k, v in data.items():
                            if k == "features":
                                continue
                            f.create_dataset(f"{grp}/{k}", data=v[i])
                        f[grp].attrs.update({"policy": args.policy, "policy_kw": args.policy_kw,
                                             "gate": args.gate or "", "kappa_prob": args.kappa_prob,
                                             "code_version": code})
            print(f"[rollout] {min(c0 + B, E)}/{E} episodes, {time.time() - t0:.0f}s, "
                  f"realized BLER {summ['realized_bler'].mean():.4f} AI exp-BLER {summ['exp_bler_ai'].mean():.4f} "
                  f"AI exp-SE {summ['exp_se_ai'].mean():.3f}", flush=True)
    os.replace(tmp, out)
    print(f"[rollout] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
