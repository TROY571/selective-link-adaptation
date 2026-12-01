#!/usr/bin/env python
"""M4/M5: train a learned gate on roll-outs of the FIXED proposer (plan 9.1, 5.4-5.5).

Data: the in-distribution training episodes are rolled out with the fixed proposer under three
behaviour policies, kappa ~ Bernoulli(p) for p in {0, 0.5, 1} (safe executed / mixed / AI executed),
so the gate sees the histories that any gate can induce. Per step the gate input is the causal
feature vector + the proposal u_ai + the proposer confidence; the targets are the simulator labels
of that proposal: violation (Eq. 16), gain (Eq. 17), oracle gate label (Eq. 14).
Loss (Eq. 18): BCE(viol) + lambda_g * SmoothL1(gain) + lambda_d * BCE(defer).

  python scripts/train_gate.py data/raw/m2_munich_v2 --proposer runs/m3/tf_l03/best.pt --arch gru --name raw_gru128
  python scripts/train_gate.py ... --arch window_mlp --name safety_mlp

Outputs (runs/m4/<name>/): gate.pt (for scripts/eval_gates.py), config.json, train_log.csv.
"""
from __future__ import annotations

import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.eval.closed_loop import build_module, list_files, load_proposer, run, step_labels  # noqa: E402
from src.gate.models import REGIME_INPUT, apply_regime  # noqa: E402
from src.sim.episode_io import load_episodes  # noqa: E402

TRAIN_SEED_OFFSET = 1_000_003      # training-batch seed = offset + run seed (E36)
BUILDERS = {"gru": "src.gate.models:build_gru", "window_mlp": "src.gate.models:build_window_mlp",
            "trust": "src.gate.models:build_trust_state",
            "raw_full": "src.gate.models:build_gru"}      # V4 (A1.1): the raw-history network as an unbounded recurrence


def gate_inputs(r):
    """[B, N, 18]: features + u_ai + proposer confidence (the roll-out's ai_est_db channel)."""
    return np.concatenate([r["features"], r["u_ai"][..., None].astype(np.float32), r["ai_est_db"][..., None]], -1).astype(np.float32)


def collect(batch, info, prop, device, kappas, seed, regime_kmh=None):
    X, Y = [], []
    for j, kp in enumerate(kappas):
        r, lab = run(batch, info, prop, None, kp, device, seed + j)
        lb = step_labels(batch, info, r, lab)
        X.append(apply_regime(gate_inputs(r), regime_kmh))     # the same transform as src.gate.gates at evaluation
        Y.append(np.stack([lb["viol"].astype(np.float32), lb["gain"].astype(np.float32), lb["defer"].astype(np.float32)], -1))
    return np.stack(X), np.stack(Y), lab


def auc(score, y):
    o = np.argsort(score)
    y = y[o].astype(np.float64)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    rank = np.arange(1, len(y) + 1)
    return float((rank[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def train_trust(args, model, X, Y, Xv, Yv, mt, st, clip, out, kw, mean, std, code):
    """M5: full-episode BPTT with a zero initial state, as the gate runs at deployment (M5 log 1.2).
    Checkpoint = best ID-validation violation BCE (evaluated every 250 steps on full validation episodes)."""
    device = mt.device
    R, E, N, D = X.shape
    Xt = (torch.as_tensor(X, device=device) - mt) / st            # [R, E, N, D], normalised once
    Yt = torch.as_tensor(Y, device=device)
    Xvt = (torch.as_tensor(Xv, device=device) - mt) / st
    Yvt = torch.as_tensor(Yv, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    sl1 = torch.nn.functional.smooth_l1_loss
    B = args.episodes_per_batch
    t_from = 8
    log, best, best_state, t0, runl, since = [], np.inf, None, time.time(), 0.0, 0
    max_steps, ve, stopped = args.max_steps_eff, args.val_every_eff, False
    nparam = int(sum(p.numel() for p in model.parameters()))
    print(f"[m5] trust-state gate '{args.name}': d = {model.d}, recurrent = {model.recurrent}, {nparam} parameters; "
          f"{E} episodes x {R} roll-outs, full-episode BPTT ({N} steps), batch {B} episodes", flush=True)

    def total_loss(o, y):
        w = slice(t_from, None)
        return (bce(o["viol"][:, w], y[:, w, 0]) + args.lambda_gain * sl1(o["gain"][:, w], y[:, w, 1])
                + args.lambda_defer * bce(o["defer"][:, w], y[:, w, 2]))

    def validate():
        model.eval()
        with torch.no_grad():
            qs, tot, cnt = [], 0.0, 0
            for e0 in range(0, Xvt.shape[1], 32):
                o = model(Xvt[0, e0:e0 + 32])
                lv = o["viol"][:, args.warmup:]
                yv = Yvt[0, e0:e0 + 32, args.warmup:, 0]
                tot += float(bce(lv, yv, reduction="sum"))
                cnt += lv.numel()
                qs.append(torch.sigmoid(lv).cpu().numpy())
        q = np.concatenate(qs).ravel()
        yv = Yv[0][:, args.warmup:, 0].ravel()
        model.train()
        return {"val_bce_viol": tot / cnt, "val_auc_viol": auc(q[::4], yv[::4]), "val_brier_viol": float(np.mean((q - yv) ** 2))}

    model.train()
    for step in range(1, max_steps + 1):
        ri = torch.randint(0, R, (B,), device=device)
        ei = torch.randint(0, E, (B,), device=device)
        loss = total_loss(model(Xt[ri, ei]), Yt[ri, ei])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        runl += float(loss.detach())
        if step % ve == 0 or step == max_steps:
            v = validate()
            row = {"step": step, "train_loss": runl / (ve if step % ve == 0 else step % ve), **v, "elapsed_s": round(time.time() - t0)}
            runl = 0.0
            if v["val_bce_viol"] < best - args.min_delta:
                best, best_state, since = v["val_bce_viol"], {k: t.detach().clone() for k, t in model.state_dict().items()}, 0
                row["best"] = True
            else:
                since += 1
            log.append(row)
            print("[m5]", json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()}), flush=True)
            if args.patience and since >= args.patience:
                stopped = True
                break
    pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)
    torch.save({"model": best_state, "builder": BUILDERS[args.arch], "builder_kw": kw, "context_len": 0, "mean": mean, "std": std,
                "name": args.name, "arch": args.arch, "d": model.d, "proposer": args.proposer, "code_version": code, "seed": args.seed,
                "params": nparam, "best_val_bce_viol": best, "steps_run": step, "early_stopped": stopped,
                "converge_rule": bool(args.converge), "regime_kmh": args.regime_kmh}, os.path.join(out, "gate.pt"))
    print(f"[m5] wrote {os.path.join(out, 'gate.pt')} (best val BCE {best:.4f}; {step} steps, early stopped: {stopped})", flush=True)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--proposer", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="gru", choices=list(BUILDERS))
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--context-len", type=int, default=None, help="default: 64 (gru), 8 (window_mlp)")
    ap.add_argument("--drop-inputs", default="14,15", help="masked gate inputs (default: speed, family id; constant / OOD on ID training)")
    ap.add_argument("--regime-kmh", type=float, default=None,
                    help="plan Table 4 scenario metadata as the mobility regime (M5 log 19): gate input 14 (speed) is replaced "
                         "by 1{speed >= this value} (vehicle = 1, pedestrian = 0) and must not be dropped; default: off")
    ap.add_argument("--no-recurrence", action="store_true", help="trust arch: ablation without temporal history")
    ap.add_argument("--proposal-current-only", action="store_true",
                    help="window_mlp: read the proposal (input 16) at the current step only (plan amendment A2.3); the "
                         "confidence (input 17) is removed with --drop-inputs")
    ap.add_argument("--episodes-per-batch", type=int, default=32, help="trust arch: full episodes per optimiser step")
    ap.add_argument("--clip", type=float, default=None, help="gradient-norm clip (default 5 for windowed gates, 1 for trust)")
    ap.add_argument("--kappas", default="0,0.5,1")
    ap.add_argument("--lambda-gain", type=float, default=0.5)
    ap.add_argument("--lambda-defer", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--converge", action="store_true",
                    help="M5 log 13: one rule for every gate - validate every --val-every steps on ALL post-warm-up ID-val steps, "
                         "keep the best violation-BCE checkpoint, stop after --patience validations without improvement, "
                         "at most --max-steps")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--min-delta", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-family", default="id")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    return ap


def derive(args):
    """Settings that follow from the arguments; they consume no random numbers. Returns (Lc, drop, kw, clip)."""
    if args.converge:
        args.max_steps_eff, args.val_every_eff = args.max_steps, args.val_every
    else:                                   # unchanged behaviour of the M4 / M5 runs
        args.max_steps_eff, args.val_every_eff, args.patience = args.steps, (250 if args.arch in ("trust", "raw_full") else 1000), 0
    Lc = args.context_len or {"gru": 64, "window_mlp": 8, "trust": 1, "raw_full": 1}[args.arch]
    drop = tuple(int(x) for x in args.drop_inputs.split(",") if x != "")
    if args.regime_kmh is not None and REGIME_INPUT in drop:
        raise SystemExit(f"--regime-kmh replaces input {REGIME_INPUT}; it must not be in --drop-inputs")
    kw = {"gru": {"hidden": args.hidden, "layers": args.layers, "drop_inputs": drop},
          "raw_full": {"hidden": args.hidden, "layers": args.layers, "drop_inputs": drop},
          "window_mlp": {"hidden": args.hidden, "window": Lc, "drop_inputs": drop},
          "trust": {"d": args.hidden, "drop_inputs": drop, "recurrent": not args.no_recurrence}}[args.arch]
    if getattr(args, "proposal_current_only", False):
        if args.arch != "window_mlp":
            raise SystemExit("--proposal-current-only applies to the window_mlp architecture only")
        kw["proposal_current_only"] = True
    clip = args.clip if args.clip is not None else (1.0 if args.arch in ("trust", "raw_full") else 5.0)
    return Lc, drop, kw, clip


def make_model(args, kw, device):
    model = build_module(BUILDERS[args.arch], kw).to(device)
    if args.arch == "raw_full":                     # V4 (A1.1): the raw-history network trained as an unbounded recurrence
        model.forward = (lambda m: (lambda x: type(m).forward(m, x, seq=True)))(model)
    return model


def code_version():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def write_config(args, out, Lc, kw, code):
    json.dump({**vars(args), "context_len": Lc, "code_version": code, "builder": BUILDERS[args.arch], "builder_kw": kw,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(out, "config.json"), "w"), indent=1)


def train_type(args, model, device, X, Y, Xv, Yv, kappas, Lc, drop, kw, clip, out, code):
    """From the collected behaviour roll-outs (X, Y: [R, E, N, ...]; Xv, Yv: validation) to gate.pt. The arithmetic is
    the single-type script's, moved here unchanged so that scripts/v5_train_gates.py can train several types on one
    collection (V5 log section 11)."""
    R, E, N, D = X.shape
    # The training batches follow the run's own seed (V5 log section 13): the first Sionna PHY object
    # (the oracle labeler, built in collect()) re-seeds torch's default generators from the operating system when
    # sionna.phy.config.seed is None (sionna/phy/config.py), so the seed set in main() no longer controls them here.
    # The model was initialised before that, under the seed itself; the offset keeps the two streams apart.
    torch.manual_seed(TRAIN_SEED_OFFSET + int(args.seed))
    # fixed physical input scaling (src.sim.replay_env) + u_ai (MCS) + proposer confidence
    from src.sim.replay_env import FEATURE_CENTRE, FEATURE_SCALE
    mean = np.array(FEATURE_CENTRE + [14.0, 1.0], np.float32)
    std = np.array(FEATURE_SCALE + [8.0, 0.1], np.float32)
    mean[list(drop)], std[list(drop)] = 0.0, 1.0
    if args.regime_kmh is not None:                 # the regime indicator enters as 0 / 1, unscaled
        mean[REGIME_INPUT], std[REGIME_INPUT] = 0.0, 1.0
    mt, st = torch.as_tensor(mean, device=device), torch.as_tensor(std, device=device)
    pad = lambda a: torch.cat([torch.zeros(a.shape[0], a.shape[1], Lc - 1, D, device=device), torch.as_tensor(a, device=device)], 2)  # noqa: E731
    buf, bufv = pad(X), pad(Xv)
    Yt = torch.as_tensor(Y, device=device)
    print(f"[m4] {args.arch} gate '{args.name}': {E} train episodes x {R} behaviour roll-outs (kappa {kappas}), context {Lc}, "
          f"label rates viol {Y[..., 0].mean():.3f} defer {Y[..., 2].mean():.3f}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    win = torch.arange(Lc, device=device)[None, :]
    log, t0, runl = [], time.time(), 0.0

    def validate():
        model.eval()
        qs, ds = [], []
        with torch.no_grad():
            for e0 in range(0, Xv.shape[1], 16):
                ee = torch.arange(e0, min(e0 + 16, Xv.shape[1]), device=device)
                ti = torch.arange(args.warmup, N, 4, device=device)
                eg, tg = torch.meshgrid(ee, ti, indexing="ij")
                x = bufv[0][eg.reshape(-1)[:, None], tg.reshape(-1)[:, None] + win]
                o = model((x - mt) / st)
                qs.append(torch.sigmoid(o["viol"]).cpu().numpy().reshape(len(ee), -1))
                ds.append(torch.sigmoid(o["defer"]).cpu().numpy().reshape(len(ee), -1))
        q, dd = np.concatenate(qs).ravel(), np.concatenate(ds).ravel()
        yv = Yv[0][:, args.warmup::4]
        res = {"val_auc_viol": auc(q, yv[..., 0].ravel()), "val_brier_viol": float(np.mean((q - yv[..., 0].ravel()) ** 2)),
               "val_auc_defer": auc(dd, yv[..., 2].ravel()), "val_brier_defer": float(np.mean((dd - yv[..., 2].ravel()) ** 2))}
        if args.converge:                   # same criterion as the trust path: BCE on ALL post-warm-up ID-val steps
            tot, cnt = 0.0, 0
            with torch.no_grad():
                for e0 in range(0, Xv.shape[1], 8):
                    ee = torch.arange(e0, min(e0 + 8, Xv.shape[1]), device=device)
                    ti = torch.arange(args.warmup, N, device=device)
                    eg, tg = torch.meshgrid(ee, ti, indexing="ij")
                    x = bufv[0][eg.reshape(-1)[:, None], tg.reshape(-1)[:, None] + win]
                    o = model((x - mt) / st)
                    yy = torch.as_tensor(Yv[0][e0:e0 + len(ee), args.warmup:, 0].reshape(-1), device=device)
                    tot += float(bce(o["viol"], yy, reduction="sum"))
                    cnt += yy.numel()
            res["val_bce_viol"] = tot / cnt
        model.train()
        return res

    if args.arch in ("trust", "raw_full"):
        del buf, bufv
        train_trust(args, model, X, Y, Xv, Yv, mt, st, clip, out, kw, mean, std, code)
        return

    model.train()
    best, best_state, since, stopped = np.inf, None, 0, False
    for step in range(1, args.max_steps_eff + 1):
        ri = torch.randint(0, R, (args.batch,), device=device)
        ei = torch.randint(0, E, (args.batch,), device=device)
        ti = torch.randint(8, N, (args.batch,), device=device)
        x = buf[ri[:, None], ei[:, None], ti[:, None] + win]
        y = Yt[ri, ei, ti]
        o = model((x - mt) / st)
        loss = bce(o["viol"], y[:, 0]) + args.lambda_gain * torch.nn.functional.smooth_l1_loss(o["gain"], y[:, 1]) \
            + args.lambda_defer * bce(o["defer"], y[:, 2])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        runl += float(loss.detach())
        ve = args.val_every_eff
        if step % ve == 0 or step == args.max_steps_eff:
            row = {"step": step, "train_loss": runl / (ve if step % ve == 0 else step % ve), **validate(), "elapsed_s": round(time.time() - t0)}
            runl = 0.0
            if args.converge:
                if row["val_bce_viol"] < best - args.min_delta:
                    best, best_state, since = row["val_bce_viol"], {k: t.detach().clone() for k, t in model.state_dict().items()}, 0
                    row["best"] = True
                else:
                    since += 1
            log.append(row)
            print("[m4]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            if args.converge and args.patience and since >= args.patience:
                stopped = True
                break
    pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)
    torch.save({"model": best_state if args.converge else model.state_dict(), "builder": BUILDERS[args.arch], "builder_kw": kw,
                "context_len": Lc, "mean": mean, "std": std,
                "name": args.name, "arch": args.arch, "proposer": args.proposer, "code_version": code, "seed": args.seed,
                "params": int(sum(p.numel() for p in model.parameters())), "steps_run": step, "early_stopped": stopped,
                "converge_rule": bool(args.converge), "best_val_bce_viol": best, "regime_kmh": args.regime_kmh},
               os.path.join(out, "gate.pt"))
    print(f"[m4] wrote {os.path.join(out, 'gate.pt')} ({sum(p.numel() for p in model.parameters())} parameters)", flush=True)


def main():
    from src.utils.cli import parse_with_config
    args = parse_with_config(build_parser())
    Lc, drop, kw, clip = derive(args)
    from src.utils.proc import set_title
    set_title(f"m4train-{args.name}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.out or str(ROOT / "runs" / "m4" / args.name)
    os.makedirs(out, exist_ok=True)
    model = make_model(args, kw, device)
    code = code_version()
    write_config(args, out, Lc, kw, code)
    kappas = [float(x) for x in args.kappas.split(",")]
    tr = list_files(args.root, args.train_family, "train")
    if args.limit:
        tr = tr[:args.limit]
    btr, itr = load_episodes(tr)
    bva, iva = load_episodes(list_files(args.root, args.train_family, "val"))
    prop = load_proposer(args.proposer, int(itr["labels_cfg"]["mcs_min"]), device)
    X, Y, lab = collect(btr, itr, prop, device, kappas, args.seed, args.regime_kmh)
    Xv, Yv, _ = collect(bva, iva, prop, device, [0.5], args.seed + 100, args.regime_kmh)
    train_type(args, model, device, X, Y, Xv, Yv, kappas, Lc, drop, kw, clip, out, code)


if __name__ == "__main__":
    main()
