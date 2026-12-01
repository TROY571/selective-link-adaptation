#!/usr/bin/env python
"""M3: train the fixed AI proposer on the stored M2 episodes and evaluate it in closed loop.

Design (docs/M3_research_log.md):
  * model: small transformer (or GRU / MLP) over the last ``context_len`` causal feature steps ->
    logits over the 26 MCS; the safe baseline's internal state (OLLA offset, u_safe) and the scenario
    metadata are masked, so the proposer is a CQI/HARQ-history predictor, not an OLLA add-on;
  * objective ``exp_loss``: minimise the expected stage-one loss (Eq. 13) under the policy,
        J = E_t [ sum_k pi(k | h_t) * L_t(k) ],  L_t(k) = -SE_t(k) + lambda_prop [BLER_t(k) - beta]_+,
    with the stored action-independent grids (``ce``: cross-entropy to the per-step loss-argmin);
  * DAgger: the stored features come from always-safe execution. When AI actions are executed the
    CQI / HARQ / MCS history changes, so the current policy is rolled out in closed loop on the
    training episodes (kappa = 1 and 0.5; no ray tracing, the grids are action independent), the
    new feature histories are added to the buffer with the same per-step targets and training
    continues;
  * protocol (plan 10.5): train on the ID training split (accepted episodes only), model selection
    on the ID validation split (closed-loop always-AI loss), report val / test of all families.

  python scripts/train_proposer.py data/raw/m2_munich_v2 --name gru_v1
  python scripts/train_proposer.py data/raw/m2_munich_v2 --name gru_v1 --eval-only

Outputs (runs/m3/<name>/): best.pt (checkpoint for scripts/rollout_policy.py via
src.proposer.learned:make_proposer), config.json, train_log.csv, eval.csv.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

# shared server: bound the CPU threads of one training process (nine unbounded runs drove the
# load average to ~180 on 48 cores on 2026-10-02); must be set before numpy / torch are imported
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.proposer.learned import TorchProposer  # noqa: E402
from src.sim.episode_io import load_episodes, make_safe  # noqa: E402
from src.sim.replay_env import ReplayRollout  # noqa: E402

BUILDERS = {"transformer": "src.proposer.models:build_transformer", "gru": "src.proposer.models:build_gru",
            "mlp": "src.proposer.models:build_mlp"}


class SafeCopy:
    name = "safe_copy"

    def act(self, ctx):
        return ctx["u_safe"], None


def list_files(root, family, split, accepted_only=True):
    fl = sorted(glob.glob(os.path.join(root, family, split, "*.h5")))
    if not accepted_only:
        return fl
    keep = []
    for p in fl:
        with h5py.File(p, "r") as f:
            if "meta/q_accepted" not in f or bool(f["meta/q_accepted"][()]):
                keep.append(p)
    return keep


def rollout(batch, info, prop, kappa_prob, device, seed=0):
    safe, ol, lab = make_safe(info["labels_cfg"], info["baseline_cfg"], batch.bler.shape[0], device)
    r = ReplayRollout(batch, safe, prop or SafeCopy(), kappa_prob=kappa_prob, rng=np.random.default_rng(seed),
                      device=device).run()
    return r, lab


def make_proposer(model, lab, args, mean, std, device):
    return TorchProposer(model, lab.mcs_min, context_len=args.context_len, mean=mean, std=std, device=device,
                         name=args.name)


def closed_loop_metrics(batch, info, r, lab, warm):
    """Post-warm-up metrics of a roll-out r on its episodes (means over episodes and steps)."""
    B, N, K = batch.bler.shape
    ar = np.arange(B)[:, None]
    tt = np.arange(N)[None, :]
    w = slice(warm, None)
    ce = r["u_executed"] - lab.mcs_min
    ca = r["u_ai"] - lab.mcs_min
    cs = r["u_safe"] - lab.mcs_min
    se, loss, bler = info["grids"]["se"], info["grids"]["loss"], batch.bler
    orc = loss.argmin(-1)
    out = {"se_real": r["se_realized"][:, w].mean(), "bler_real": 1 - r["harq"][:, w].mean(),
           "se_exec": se[ar, tt, ce][:, w].mean(), "bler_exec": bler[ar, tt, ce][:, w].mean(),
           "loss_exec": loss[ar, tt, ce][:, w].mean(), "viol_exec": (bler[ar, tt, ce][:, w] > lab.bler_target).mean(),
           "mcs_exec": r["u_executed"][:, w].mean(), "mcs_ai": r["u_ai"][:, w].mean(), "mcs_safe": r["u_safe"][:, w].mean(),
           "se_oracle": se[ar, tt, orc][:, w].mean(), "loss_oracle": loss[ar, tt, orc][:, w].mean(),
           # proposal-level labels w.r.t. the safe action of the same roll-out (Eqs. 14-17)
           "viol_ai": (bler[ar, tt, ca][:, w] > lab.bler_target).mean(),
           "trust_rate": (loss[ar, tt, ca][:, w] <= loss[ar, tt, cs][:, w] - lab.margin).mean(),
           "gain_ai": (se[ar, tt, ca][:, w] - se[ar, tt, cs][:, w]).mean(),
           "ai_eq_safe": (ca == cs)[:, w].mean(), "ai_above_safe": (ca > cs)[:, w].mean()}
    return {k: float(v) for k, v in out.items()}


def evaluate(args, model, mean, std, device, families=("id", "mild", "hard"), splits=("val", "test")):
    rows = []
    for fam in families:
        for split in splits:
            files = list_files(args.root, fam, split)
            batch, info = load_episodes(files)
            _, _, lab = make_safe(info["labels_cfg"], info["baseline_cfg"], 1, device)
            prop = make_proposer(model, lab, args, mean, std, device)
            r_safe, lab = rollout(batch, info, prop, 0.0, device)        # safe executed, AI proposes
            r_ai, _ = rollout(batch, info, prop, 1.0, device)            # AI always executed
            ms = closed_loop_metrics(batch, info, r_safe, lab, args.warmup)
            ma = closed_loop_metrics(batch, info, r_ai, lab, args.warmup)
            gain = ma["se_real"] - ms["se_real"]
            rows.append({"family": fam, "split": split, "episodes": len(files),
                         "se_safe": ms["se_real"], "bler_safe": ms["bler_real"], "viol_safe": ms["viol_exec"],
                         "se_ai": ma["se_real"], "bler_ai": ma["bler_real"], "viol_ai_exec": ma["viol_exec"],
                         "loss_safe": ms["loss_exec"], "loss_ai": ma["loss_exec"], "loss_oracle": ms["loss_oracle"],
                         "se_oracle": ms["se_oracle"], "se_gain": gain, "se_gain_rel": gain / ms["se_real"],
                         "gap_closed": gain / max(ms["se_oracle"] - ms["se_real"], 1e-9),
                         "mcs_safe": ms["mcs_exec"], "mcs_ai": ma["mcs_exec"],
                         # proposal labels under always-safe execution (the M2 behaviour policy; gate training data)
                         "prop_viol_rate": ms["viol_ai"], "prop_trust_rate": ms["trust_rate"], "prop_gain": ms["gain_ai"],
                         "prop_eq_safe": ms["ai_eq_safe"], "prop_above_safe": ms["ai_above_safe"]})
            print("[eval]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="transformer", choices=list(BUILDERS))
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--context-len", type=int, default=32)
    ap.add_argument("--objective", default="exp_loss", choices=["exp_loss", "ce"])
    ap.add_argument("--lambda-prop", type=float, default=None, help="BLER penalty of the proposer loss (default: label lambda)")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--mlp-window", type=int, default=1,
                    help="arch mlp: number of recent steps the MLP reads (1 = current features only, the pilot reference; "
                         "8 = the level-1 proposer of plan 9.3, M3 log 5); must not exceed --context-len")
    ap.add_argument("--drop-features", default="11,12,14,15",
                    help="feature indices masked in the model input (default: OLLA offset, u_safe, speed, family id: "
                         "the proposer has no access to the safe baseline's internal state or to scenario metadata)")
    ap.add_argument("--train-family", default="id")
    ap.add_argument("--dagger-iters", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3000, help="optimiser steps per DAgger iteration")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many training episodes")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-families", default="id,mild,hard", help="families of the final closed-loop evaluation")
    ap.add_argument("--eval-splits", default="val,test",
                    help="splits of the final closed-loop evaluation; the v5 chain passes 'val' (plan amendment A2.1: no test "
                         "result before the analysis code has passed its tests)")
    ap.add_argument("--out", default=None)
    from src.utils.cli import parse_with_config
    args = parse_with_config(ap)
    from src.utils.proc import set_title
    set_title(f"m3train-{args.name}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    out = args.out or str(ROOT / "runs" / "m3" / args.name)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    drop = tuple(int(x) for x in args.drop_features.split(",") if x != "")
    if args.arch == "mlp" and not 1 <= args.mlp_window <= args.context_len:
        ap.error(f"--mlp-window {args.mlp_window} must be between 1 and --context-len {args.context_len}")
    kw = {"transformer": {"d_model": args.hidden, "layers": args.layers, "context_len": args.context_len, "drop_features": drop},
          "gru": {"hidden": args.hidden, "layers": args.layers, "drop_features": drop},
          "mlp": {"hidden": 2 * args.hidden, "drop_features": drop, "window": args.mlp_window}}[args.arch]
    import importlib
    mod, fn = BUILDERS[args.arch].split(":")
    model = getattr(importlib.import_module(mod), fn)(**kw).to(device)
    ckpt_path = os.path.join(out, "best.pt")
    if args.eval_only:
        c = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(c["model"])
        df = evaluate(args, model, c["mean"], c["std"], device, args.eval_families.split(","), args.eval_splits.split(","))
        df.to_csv(os.path.join(out, "eval.csv"), index=False)
        return
    try:
        code = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        code = "unknown"
    json.dump({**vars(args), "code_version": code, "builder": BUILDERS[args.arch], "builder_kw": kw,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(out, "config.json"), "w"), indent=1)

    # ---------------------------------------------------------------- data
    tr_files = list_files(args.root, args.train_family, "train")
    if args.limit:
        tr_files = tr_files[:args.limit]
    va_files = list_files(args.root, args.train_family, "val")
    btr, itr = load_episodes(tr_files)
    bva, iva = load_episodes(va_files)
    E, N, K = btr.bler.shape
    _, _, lab = make_safe(itr["labels_cfg"], itr["baseline_cfg"], 1, device)
    lam = lab.lambda_bler if args.lambda_prop is None else args.lambda_prop
    se = torch.as_tensor(itr["grids"]["se"], device=device)
    bler = torch.as_tensor(btr.bler, device=device)
    L_prop = -se + lam * torch.clamp(bler - lab.bler_target, min=0.0)            # [E, N, K]
    target = torch.as_tensor(itr["grids"]["loss"], device=device).argmin(-1)      # label-loss argmin (ce objective)
    print(f"[m3] {E} train / {len(va_files)} val episodes ({args.train_family}), N={N}, K={K}, lambda_prop={lam}, device={device}", flush=True)

    # iteration-0 features: always-safe execution (features do not depend on the proposer when kappa = 0)
    r0, _ = rollout(btr, itr, None, 0.0, device)
    feats = [r0["features"]]
    F = feats[0].shape[-1]
    # fixed physical input scaling (src.sim.replay_env): NOT training-set statistics, see there
    from src.sim.replay_env import FEATURE_CENTRE, FEATURE_SCALE
    mean = np.array(FEATURE_CENTRE, np.float32)
    std = np.array(FEATURE_SCALE, np.float32)
    mean[list(drop)] = 0.0
    std[list(drop)] = 1.0
    mean_t, std_t = torch.as_tensor(mean, device=device), torch.as_tensor(std, device=device)
    Lc = args.context_len
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    log, best = [], (np.inf, -1)
    t0 = time.time()
    for it in range(args.dagger_iters + 1):
        # buffer: [R, E, N + Lc - 1, F] raw features, zero-padded at the episode start (as TorchProposer.act)
        buf = torch.as_tensor(np.stack(feats), device=device)
        buf = torch.cat([buf.new_zeros(buf.shape[0], E, Lc - 1, F), buf], 2)
        R = buf.shape[0]
        model.train()
        # The batches of every DAgger phase follow the run's seed (V5 log section 13): the first
        # Sionna PHY object (make_safe -> the oracle labeler) re-seeds torch's default generators from the operating
        # system when sionna.phy.config.seed is None, so the seed set at the start no longer controls them.
        torch.manual_seed(1_000_003 + 1000 * it + int(args.seed))
        run = 0.0
        for step in range(args.steps):
            ri = torch.randint(0, R, (args.batch,), device=device)
            ei = torch.randint(0, E, (args.batch,), device=device)
            ti = torch.randint(8, N, (args.batch,), device=device)
            x = buf[ri[:, None], ei[:, None], ti[:, None] + torch.arange(Lc, device=device)[None, :]]
            logits = model((x - mean_t) / std_t)
            if args.objective == "exp_loss":
                loss = (torch.softmax(logits, -1) * L_prop[ei, ti]).sum(-1).mean()
            else:
                loss = torch.nn.functional.cross_entropy(logits, target[ei, ti])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += float(loss)
        model.eval()
        # closed-loop validation (always-AI) and the safe reference on the same episodes
        prop = make_proposer(model, lab, args, mean, std, device)
        rv, _ = rollout(bva, iva, prop, 1.0, device)
        mv = closed_loop_metrics(bva, iva, rv, lab, args.warmup)
        row = {"iter": it, "buffers": R, "train_obj": run / args.steps, "val_loss_ai": mv["loss_exec"], "val_se_ai": mv["se_real"],
               "val_bler_ai": mv["bler_real"], "val_viol_ai": mv["viol_exec"], "val_se_oracle": mv["se_oracle"],
               "val_loss_oracle": mv["loss_oracle"], "elapsed_s": round(time.time() - t0)}
        log.append(row)
        print("[m3]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if mv["loss_exec"] < best[0]:
            best = (mv["loss_exec"], it)
            torch.save({"model": model.state_dict(), "builder": BUILDERS[args.arch], "builder_kw": kw,
                        "context_len": Lc, "mean": mean, "std": std, "name": args.name, "iter": it,
                        "objective": args.objective, "lambda_prop": lam, "code_version": code, "seed": args.seed}, ckpt_path)
        if it < args.dagger_iters:
            # DAgger: roll the current policy out on the training episodes and aggregate the visited histories
            for kp in (1.0, 0.5):
                r, _ = rollout(btr, itr, prop, kp, device, seed=args.seed + 17 * it + int(10 * kp))
                feats.append(r["features"])
    pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)
    print(f"[m3] best iteration {best[1]} (val closed-loop loss {best[0]:.4f}) -> {ckpt_path}", flush=True)
    c = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(c["model"])
    model.eval()
    df = evaluate(args, model, mean, std, device, args.eval_families.split(","), args.eval_splits.split(","))
    df.to_csv(os.path.join(out, "eval.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df[["family", "split", "se_safe", "se_ai", "se_oracle", "se_gain_rel", "gap_closed", "bler_safe", "bler_ai",
              "viol_safe", "viol_ai_exec", "prop_viol_rate", "prop_trust_rate"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
