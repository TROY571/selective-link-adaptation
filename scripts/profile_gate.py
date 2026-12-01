#!/usr/bin/env python
"""M7 profiling pass (M7 log 3.2-3.4; the plan's 8.2 name): per-call forward-pass latency and memory of every gate of one
M5 evaluation tag, as the gates run in the closed-loop evaluation (src/gate/gates.py risk paths), batch 1 = one link.

Per gate and execution setting:
  T_gate   the whole gate call (normalisation, host <-> device copies, network, sigmoid), replaying the stored features of
           one ID-test episode step by step (state reset at the episode start), N timed calls after the warm-up;
  T_phi    the state update of plan Eq. 25 (trust state: phi + GRU step; raw-history GRU: input layer + GRU over its
           window; safety MLP, no-memory gate, confidence, heuristics: none) on one fixed normalised input;
  T_R      the head (trust state: action embedding + MLP + heads; windowed gates: out + heads; safety MLP: its whole net);
  memory   parameters, state-dict bytes, checkpoint bytes, the state carried between opportunities, CUDA peak / overhead
           of the timed loop, host RSS before / after loading and the process peak.
Timing: src/profiling/timing.py (CUDA events + host wall clock on the GPU; host clock on the CPU).
The proposers are profiled the same way (TorchProposer.act) as context (M7 log 3.4); the level-1 proposer comes from the
level-1 evaluation folder with --gates proposer --label proposer_lvl1. --throughput (context, M7 log 3.4): the same gate
call over every ID-test episode at once (the batch of the M5 evaluation, B episodes per call), device label cuda_b<B>.

  python scripts/profile_gate.py runs/v3s_meta/l_main/eval --tag s0 --device cuda --repeat 0 --out runs/v3s_meta/m7
  python scripts/profile_gate.py --tables runs/v3s_meta/m7          # latency.csv, memory.csv, table_m7.txt, figure
--check: the risks of the replayed path must equal those of the same gate recorded inside a real closed-loop roll-out on
the same episode (the profiled path is the evaluated path); exits 1 otherwise.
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

try:                                   # the profiling path needs torch and the simulator; --tables / --batch-tables need pandas only
    import torch  # noqa: E402
    from src.eval.closed_loop import list_files, load_proposer, run  # noqa: E402
    from src.gate.gates import LearnedGate, StatefulGate  # noqa: E402
    from src.gate.models import GRUGate, TrustStateGate, WindowMLPGate, apply_regime  # noqa: E402
    from src.profiling.timing import CudaPeak, param_count, peak_rss_bytes, quantiles, rss_bytes, state_dict_bytes, time_calls, versions  # noqa: E402
    from src.sim.episode_io import load_episodes  # noqa: E402
    from eval_gates import make_gate  # noqa: E402
except ImportError as _e:              # tables-only use on a machine without torch (figure regeneration)
    torch = None
    _IMPORT_ERROR = _e

GATE_ORDER = ["confidence", "heuristic_excess", "heuristic_nack", "heuristic_offset", "safety_mlp", "safety_mlp64", "raw_gru", "raw_full",
              "current_only", "trust_d2", "trust_d4", "trust_d8", "trust_d12", "trust_d16", "trust_d20", "trust_d24", "trust_d32", "trust_d48",
              "trust_d64", "trust_d128", "ens_d16", "proposer", "proposer_lvl1"]


def ordered(names):
    """Every gate present, in GATE_ORDER first, then any other name sorted (no measured gate is left out of a table)."""
    names = set(names)
    return [g for g in GATE_ORDER if g in names] + sorted(names - set(GATE_ORDER))


class Recorder:
    """Records a gate's risk at every step of a real closed-loop roll-out; the safe action is always executed."""

    def __init__(self, gate):
        self.gate, self.risks = gate, []

    def reset(self, B):
        self.gate.reset(B)
        self.risks = []

    def __call__(self, ctx, u_ai, u_safe):
        self.risks.append(self.gate.risk(ctx, u_ai, u_safe))
        return np.zeros(len(u_ai), bool)


def replay_inputs(batch, info, prop, device):
    """One always-safe roll-out of the episode (B = 1): the features, proposals, safe actions and confidences that the
    gates read at every step (the same inputs for every gate; timing does not depend on the gate's own decisions)."""
    r, lab = run(batch, info, prop, None, 0.0, device, 0)
    return {"features": r["features"], "u_ai": r["u_ai"], "u_safe": r["u_safe"], "conf": r["ai_est_db"]}, lab


def gate_call(gate, prop, rep, N):
    """A closure that makes one gate call per invocation, cycling through the episode's steps; resets at t = 0."""
    st = {"t": 0}
    feats = rep["features"]
    B = feats.shape[0]

    def call():
        t = st["t"]
        if t == 0:
            gate.reset(B)
        prop.last_conf = rep["conf"][:, t]
        ctx = {"t": t, "features": feats[:, t], "feature_hist": feats[:, :t + 1]}
        gate.risk(ctx, rep["u_ai"][:, t], rep["u_safe"][:, t])
        st["t"] = (t + 1) % N
    return call


def proposer_call(prop, rep, N):
    st = {"t": 0}
    feats = rep["features"]

    def call():
        t = st["t"]
        prop.act({"feature_hist": feats[:, :t + 1]})
        st["t"] = (t + 1) % N
    return call


def split_parts(gate, rep, device):
    """(phi_fn, head_fn) on one fixed normalised input of the gate's network, or (None, head_fn) for gates without a
    state update, or (None, None) for the training-free gates. Each closure runs the exact modules of the forward pass."""
    net = getattr(gate, "model", None)
    if net is None:
        return None, None
    t = 100
    with torch.no_grad():
        if isinstance(gate, StatefulGate):                           # TrustStateGate.step: phi -> gru -> _head
            x = np.concatenate([rep["features"][:, t], rep["u_ai"][:, t][:, None].astype(np.float32),
                                rep["conf"][:, t][:, None]], -1)
            x = (torch.as_tensor(apply_regime(x, gate.regime_kmh), dtype=torch.float32, device=device) - gate.mean) / gate.std
            if isinstance(net, GRUGate):                              # V4 raw_full: GRUGate.step (unbounded recurrence)
                h0 = torch.zeros(net.gru.num_layers, x.shape[0], net.d, device=device)
                o, _ = net.gru(torch.relu(net.inp(x[:, None] * net.mask)), h0)
                phi_fn = lambda: net.gru(torch.relu(net.inp(x[:, None] * net.mask)), h0)  # noqa: E731
                head_fn = lambda: net.heads(net.out(o[:, 0]))  # noqa: E731
                return phi_fn, head_fn
            z = net.phi(x[:, None, :16] * net.mask)
            if net.recurrent:
                h0 = torch.zeros(1, 1, net.d, device=device)
                xi, _ = net.gru(z, h0)
                phi_fn = lambda: net.gru(net.phi(x[:, None, :16] * net.mask), h0)  # noqa: E731
            else:
                xi = torch.tanh(net.lin(z))
                phi_fn = lambda: torch.tanh(net.lin(net.phi(x[:, None, :16] * net.mask)))  # noqa: E731
            head_fn = lambda: net._head(xi, x[:, None])  # noqa: E731
            return phi_fn, head_fn
        L = gate.L                                                    # LearnedGate: window [1, L, 18]
        f = rep["features"][:, max(0, t + 1 - L):t + 1]
        extra = np.stack([rep["u_ai"][:, max(0, t + 1 - L):t + 1].astype(np.float32), rep["conf"][:, max(0, t + 1 - L):t + 1]], -1)
        x = torch.as_tensor(apply_regime(np.concatenate([f, extra], -1), gate.regime_kmh), dtype=torch.float32, device=device)
        if x.shape[1] < L:
            x = torch.cat([x.new_zeros(x.shape[0], L - x.shape[1], x.shape[2]), x], 1)
        x = (x - gate.mean) / gate.std
        if isinstance(net, GRUGate):
            h, _ = net.gru(torch.relu(net.inp(x * net.mask)))
            hl = h[:, -1]
            return (lambda: net.gru(torch.relu(net.inp(x * net.mask)))), (lambda: net.heads(net.out(hl)))
        if isinstance(net, WindowMLPGate):
            return None, (lambda: net(x))
    return None, None


def carried_state_bytes(gate):
    net = getattr(gate, "model", None)
    if isinstance(net, TrustStateGate):
        return 4 * net.d if net.recurrent else 0
    if isinstance(net, GRUGate) and isinstance(gate, StatefulGate):   # V4 raw_full: layers x hidden carried
        return 4 * net.gru.num_layers * net.d
    if isinstance(gate, LearnedGate):
        return 4 * gate.L * 18                                        # the input window it keeps
    if hasattr(gate, "members"):                                      # V4 ensemble: every member's state
        return sum(carried_state_bytes(m) for m in gate.members)
    return 0


def profile_one(name, gate, prop, rep, N, args, device, is_proposer=False):
    rss0 = rss_bytes()
    net = gate if is_proposer else getattr(gate, "model", None)
    if is_proposer:
        net = gate.model
    nets = [m.model for m in gate.members] if hasattr(gate, "members") else [net]       # V4 ensemble: k member networks
    nets = [n for n in nets if isinstance(n, torch.nn.Module)]
    mem = {"params": sum(param_count(n) for n in nets),
           "state_dict_bytes": sum(state_dict_bytes(n) for n in nets),
           "carried_state_bytes": 0 if is_proposer else carried_state_bytes(gate), "rss_before": rss0}
    call = proposer_call(gate, rep, N) if is_proposer else gate_call(gate, prop, rep, N)
    with torch.no_grad(), CudaPeak(device) as pk:
        tg = time_calls(call, args.n, device, args.warmup)
    raw = {f"T_gate_{k}": v for k, v in tg.items()}                  # record D4 (V5 log 38): the raw per-call times
    mem.update({"cuda_baseline": pk.baseline, "cuda_peak": pk.peak, "cuda_overhead": pk.overhead, "cuda_reserved_peak": pk.reserved,
                "rss_after": rss_bytes(), "rss_peak": peak_rss_bytes()})
    B = int(rep["features"].shape[0])
    out = {"gate": name, "device": args.device + (f"_b{B}" if B > 1 else ""), "torch_device": device, "batch": B, "repeat": args.repeat, "n": args.n, "warmup": args.warmup, "threads": torch.get_num_threads(),
           "T_gate_event": quantiles(tg["event"]) if "event" in tg else None, "T_gate_wall": quantiles(tg["wall"]), "memory": mem}
    phi_fn, head_fn = (None, None) if (is_proposer or B > 1) else split_parts(gate, rep, device)
    for key, fn in (("T_phi", phi_fn), ("T_R", head_fn)):
        if fn is None:
            out[key + "_event"], out[key + "_wall"] = None, None
            continue
        with torch.no_grad():
            tp = time_calls(fn, args.n, device, args.warmup)
        raw.update({f"{key}_{k}": v for k, v in tp.items()})
        out[key + "_event"] = quantiles(tp["event"]) if "event" in tp else None
        out[key + "_wall"] = quantiles(tp["wall"])
    if getattr(args, "raw", False):
        out["_raw"] = raw
    return out


def check_gate(name, gate, prop, rep, batch, info, device):
    """The replayed path must give the risks of the same gate inside a real roll-out on the same episode (kappa = 0)."""
    rec = Recorder(gate)
    run(batch, info, prop, rec, 0.0, device, 0)
    ref = np.stack(rec.risks, 1)[0]
    N = rep["features"].shape[1]
    gate.reset(1)
    got = []
    for t in range(N):
        prop.last_conf = rep["conf"][:, t]
        got.append(gate.risk({"t": t, "features": rep["features"][:, t], "feature_hist": rep["features"][:, :t + 1]},
                             rep["u_ai"][:, t], rep["u_safe"][:, t])[0])
    d = float(np.abs(np.asarray(got) - ref).max())
    print(f"[m7] check {name}: max |risk difference| replayed vs real roll-out = {d:.2e}", flush=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("m5_eval_dir", nargs="?", help="an M5 evaluation folder (eval_gates.py output) with meta_<tag>.json")
    ap.add_argument("--tag", default="s0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (M7 log 3.1: one, the DU-side setting)")
    ap.add_argument("--n", type=int, default=10000, help="timed calls per quantity (M7 log 3.2)")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=0, help="repeat index (one fresh process per repeat, runs/m7.sh)")
    ap.add_argument("--gates", nargs="*", default=None, help="subset of gate names (default: every gate of the tag + the proposer)")
    ap.add_argument("--episode", type=int, default=0, help="index of the ID-test episode whose features are replayed")
    ap.add_argument("--check", action="store_true", help="verify the replayed path against a real roll-out (M7 log 5)")
    ap.add_argument("--label", default=None, help="name under which the proposer is stored (proposer_lvl1 for the level-1 folder)")
    ap.add_argument("--throughput", action="store_true",
                    help="context: time the gate call over every ID-test episode at once (the M5 evaluation batch), T_gate only")
    ap.add_argument("--batch", type=int, default=1, help="M7 log 9.3 (beyond the plan): replay the first B ID-test episodes at once, T_gate only")
    ap.add_argument("--batch-tables", default=None, help="aggregate the --batch profiles of <dir> into batch.csv and fig_m7_batch")
    ap.add_argument("--tables", default=None, help="aggregate <dir>/profile_*.json into latency.csv, memory.csv, table_m7.txt, figure")
    ap.add_argument("--raw", action="store_true", help="also write every per-call time to raw_<gate>_<device>_r<repeat>.npz (record D4, V5 log 38)")
    args = ap.parse_args()
    if args.tables:
        return tables(args.tables)
    if args.batch_tables:
        return batch_tables(args.batch_tables)
    assert args.m5_eval_dir and args.out, "m5_eval_dir and --out are required"
    if torch is None:
        raise SystemExit(f"profiling needs torch and the simulator: {_IMPORT_ERROR}")
    from src.utils.proc import set_title
    set_title(f"m7prof-{args.device}-r{args.repeat}")
    torch.set_num_threads(args.threads)
    device = "cuda:0" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and device == "cpu":
        raise SystemExit("no CUDA device")
    meta5 = json.load(open(os.path.join(args.m5_eval_dir, f"meta_{args.tag}.json")))
    a5 = meta5["args"]
    files = list_files(a5["root"], "id", "test")
    batch, info = load_episodes(select_files(files, args.batch, args.episode, args.throughput))
    N = batch.bler.shape[1]
    B = batch.bler.shape[0]
    prop = load_proposer(a5["proposer"], int(info["labels_cfg"]["mcs_min"]), device)
    rep, _ = replay_inputs(batch, info, prop, device)
    specs = list(a5["gates"])
    names = [s.split("=")[0] for s in specs]
    wanted = args.gates or (names + ["proposer"])
    os.makedirs(args.out, exist_ok=True)
    code = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    prov = {"m5_eval_dir": args.m5_eval_dir, "tag": args.tag, "proposer": a5["proposer"],
            "episode": f"first {B} ID-test episodes" if B > 1 else os.path.basename(files[args.episode]),
            "code_version": code, "versions": versions(), "args": vars(args), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    bad = 0
    for name in wanted:
        t0 = time.time()
        if name == "proposer":
            name = args.label or "proposer"
            res = profile_one(name, prop, prop, rep, N, args, device, is_proposer=True)
            res["checkpoint"] = a5["proposer"]
        else:
            spec = specs[names.index(name)]
            gate = make_gate(spec, prop, device)
            if args.check and B == 1:
                bad += check_gate(name, gate, prop, rep, batch, info, device) > 1e-6
            res = profile_one(name, gate, prop, rep, N, args, device)
            res["checkpoint"] = spec.split("=", 1)[1] if "=" in spec else ""
            if "=" in spec:
                ck = res["checkpoint"]
                files = ck.split(":", 1)[1].split("+") if ck.startswith("ensemble:") else [ck.split(":")[0]]   # V4 ensemble: k member files
                res["memory"]["checkpoint_bytes"] = sum(os.path.getsize(f) for f in files)
        res["provenance"] = prov
        raw = res.pop("_raw", None)
        json.dump(res, open(os.path.join(args.out, f"profile_{name}_{res['device']}_r{args.repeat}.json"), "w"), indent=1, default=str)
        if raw:
            np.savez_compressed(os.path.join(args.out, f"raw_{name}_{res['device']}_r{args.repeat}.npz"),
                                **{k: np.asarray(v, np.float64) for k, v in raw.items()})
        q = res["T_gate_event"] or res["T_gate_wall"]
        print(f"[m7] {name:17s} {res['device']} r{args.repeat}: T_gate median {q['median']:.4f} ms, p95 {q['p95']:.4f}, p99 {q['p99']:.4f}"
              f" ({'event' if res['T_gate_event'] else 'wall'}); {time.time() - t0:.0f}s", flush=True)
    if args.check and bad:
        print(f"[m7] CHECK FAILED for {bad} gates", flush=True)
        sys.exit(1)


def select_files(files, batch, episode, throughput=False):
    """The episode files replayed: the first B ID-test files in index order for a batched measurement (B = all with
    --throughput), else the one episode of --episode."""
    if throughput:
        return list(files)
    if batch > 1:
        return list(files[:batch])
    return [files[episode]]


def batch_tables(d):
    """M7 log 9.3: batch.csv (gate, device, B, T_gate quantiles over repeats, us per link) and fig_m7_batch from the
    profile_*.json files of d (device labels cuda / cpu for B = 1 and cuda_b<B> / cpu_b<B> otherwise)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "profile_*.json"))):
        r = json.load(open(f))
        dev = r["device"].split("_b")[0]
        q = r["T_gate_event"] if dev == "cuda" else r["T_gate_wall"]
        rows.append({"gate": r["gate"], "device": dev, "batch": int(r.get("batch", 1)), "repeat": r["repeat"], **q})
    t = pd.DataFrame(rows)
    agg = t.groupby(["gate", "device", "batch"]).agg(
        repeats=("repeat", "nunique"), n=("n", "first"), median=("median", "median"), median_min=("median", "min"),
        median_max=("median", "max"), p95=("p95", "median"), p99=("p99", "median")).reset_index()
    agg["us_per_link"] = 1e3 * agg["median"] / agg.batch
    agg["order"] = agg.gate.map({g: i for i, g in enumerate(GATE_ORDER)}).fillna(99)
    agg = agg.sort_values(["order", "device", "batch"]).drop(columns="order")
    agg.to_csv(os.path.join(d, "batch.csv"), index=False)
    from src.plotting import pubstyle
    pubstyle.apply()
    plt = pubstyle.plt
    fig, axes = pubstyle.figure("double", 66, 1, 2, sharey=True)
    series = ["trust_d16", "trust_d128", "raw_gru", "safety_mlp", "current_only", "proposer"]
    for ax, (dev, title) in zip(axes, (("cuda", "GPU (RTX 5090), CUDA-event time"), ("cpu", "CPU, one thread"))):
        s = agg[agg.device == dev]
        for g in series:
            x = s[s.gate == g].sort_values("batch")
            if len(x):
                name, col, mk = pubstyle.role(g)
                hero = g.startswith("trust_")
                ax.plot(x.batch, x.us_per_link, marker=mk, ms=3.5, lw=1.1 if hero else 0.8, color=col, label=name, zorder=3 if hero else 2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        bs = sorted(agg.batch.unique())
        ax.set_xticks(bs)
        ax.set_xticklabels([str(int(b)) for b in bs])
        pubstyle.plain_log(ax, "y")
        ax.xaxis.set_minor_formatter(pubstyle.plt.NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
        ax.set_xlabel("links per call (batch size B)")
        ax.set_title(title)
        pubstyle.grid(ax)
    axes[0].set_ylabel("T_gate per link [µs]")
    pubstyle.label_panels(axes)
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    pubstyle.save(fig, os.path.join(d, "fig_m7_batch"))
    plt.close(fig)
    print(agg.to_string())
    print(f"[m7] wrote {d}/batch.csv, fig_m7_batch.png/pdf")


def tables(d):
    """latency.csv, memory.csv, table_m7.txt and fig_m7_latency from the profile_*.json files of d (M7 log 3.5)."""
    rows, mrows = [], []
    for f in sorted(glob.glob(os.path.join(d, "profile_*.json"))):
        r = json.load(open(f))
        for qty in ("T_gate", "T_phi", "T_R"):
            for how in ("event", "wall"):
                q = r.get(f"{qty}_{how}")
                if q:
                    rows.append({"gate": r["gate"], "device": r["device"], "repeat": r["repeat"], "quantity": qty, "clock": how, **q})
        m = r["memory"]
        mrows.append({"gate": r["gate"], "device": r["device"], "repeat": r["repeat"], **m})
    t = pd.DataFrame(rows)
    # over repeats: the median of each quantile, with the min-max spread (M7 log 3.2 step 5)
    agg = t.groupby(["gate", "device", "quantity", "clock"]).agg(
        repeats=("repeat", "nunique"), n=("n", "first"),
        median=("median", "median"), median_min=("median", "min"), median_max=("median", "max"),
        p95=("p95", "median"), p95_min=("p95", "min"), p95_max=("p95", "max"),
        p99=("p99", "median"), p99_min=("p99", "min"), p99_max=("p99", "max"), mean=("mean", "median")).reset_index()
    agg["order"] = agg.gate.map({g: i for i, g in enumerate(GATE_ORDER)}).fillna(99)
    agg = agg.sort_values(["order", "device", "quantity", "clock"]).drop(columns="order")
    agg.to_csv(os.path.join(d, "latency.csv"), index=False)
    m = pd.DataFrame(mrows).groupby(["gate", "device"]).agg(
        params=("params", "first"), state_dict_bytes=("state_dict_bytes", "first"), checkpoint_bytes=("checkpoint_bytes", "first"),
        carried_state_bytes=("carried_state_bytes", "first"), cuda_baseline=("cuda_baseline", "median"), cuda_peak=("cuda_peak", "median"),
        cuda_overhead=("cuda_overhead", "max"), rss_after=("rss_after", "median"), rss_peak=("rss_peak", "max")).reset_index()
    m["order"] = m.gate.map({g: i for i, g in enumerate(GATE_ORDER)}).fillna(99)
    m = m.sort_values(["order", "device"]).drop(columns="order")
    m.to_csv(os.path.join(d, "memory.csv"), index=False)
    # the plan's second table (10.4): latency and model size, one row per gate
    lines = ["plan 10.4, second table: forward-pass latency (T_gate, one link, batch 1; ms) and model size; median over repeats of the",
             "per-call median / p95 / p99 of N calls (M7 log 3.2); GPU = CUDA-event time of the call, CPU = host clock, 1 thread",
             f"{'gate':17s} {'params':>8s} {'state B':>8s} | {'GPU median':>10s} {'p95':>8s} {'p99':>8s} | {'CPU median':>10s} {'p95':>8s} {'p99':>8s} | {'GPU peak MB':>11s}"]
    for g in ordered(agg.gate):
        def q(dev, clock):
            s = agg[(agg.gate == g) & (agg.device == dev) & (agg.quantity == "T_gate") & (agg.clock == clock)]
            return (s.iloc[0]["median"], s.iloc[0].p95, s.iloc[0].p99) if len(s) else (np.nan,) * 3
        gq, cq = q("cuda", "event"), q("cpu", "wall")
        mm = m[(m.gate == g) & (m.device == "cuda")]
        mc = m[(m.gate == g)].iloc[0]
        peak = mm.iloc[0].cuda_peak / 2 ** 20 if len(mm) else np.nan
        lines.append(f"{g:17s} {int(mc.params):8d} {int(mc.carried_state_bytes):8d} | {gq[0]:10.4f} {gq[1]:8.4f} {gq[2]:8.4f} | "
                     f"{cq[0]:10.4f} {cq[1]:8.4f} {cq[2]:8.4f} | {peak:11.1f}")
    bt = agg[agg.device.str.startswith("cuda_b") & (agg.quantity == "T_gate") & (agg.clock == "event")]
    if len(bt):
        B = int(bt.iloc[0].device.split("_b")[1])
        lines.append(f"context (M7 log 3.4): batched evaluation throughput on the GPU, one gate call over all {B} ID-test episodes "
                     f"(the M5 evaluation batch); median ms per call / us per episode: "
                     + "; ".join(f"{r.gate} {r['median']:.3f} / {1e3 * r['median'] / B:.2f}" for _, r in bt.iterrows()))
    lines.append("references (M7 log 3.6): PDSCH slot 0.5 ms; transmission opportunity 5 ms. Descriptive; no decision rule uses latency.")
    open(os.path.join(d, "table_m7.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    figure(agg, d)
    print(f"[m7] wrote {d}/latency.csv, memory.csv, table_m7.txt, fig_m7_latency.png/pdf")


def figure(agg, d):
    """fig_m7_latency: T_gate against d on both settings, reference gates and both proposers as lines, the 0.5 ms slot
    and the 5 ms opportunity as reference lines (publication style of src/plotting/pubstyle.py, presentation only)."""
    from src.plotting import pubstyle
    pubstyle.apply()
    plt = pubstyle.plt
    fig, axes = pubstyle.figure("double", 80, 1, 2, sharey=True)
    dims = [2, 4, 8, 16, 32, 64, 128]
    ref_style = {"raw_gru": "--", "safety_mlp": ":", "current_only": "-.", "confidence": ":", "proposer": "--", "proposer_lvl1": ":"}
    for ax, (dev, clock, title) in zip(axes, (("cuda", "event", "GPU (RTX 5090), CUDA-event time"), ("cpu", "wall", "CPU, one thread"))):
        s = agg[(agg.device == dev) & (agg.quantity == "T_gate") & (agg.clock == clock)].set_index("gate")
        if s.empty:
            continue
        for qn, col, lab, z in (("p99", pubstyle.TRUST_BLUE[4], "p99", 3), ("p95", pubstyle.TRUST_BLUE[16], "p95", 4), ("median", pubstyle.TRUST_BLUE[64], "median", 5)):
            y = [s.loc[f"trust_d{k}", qn] if f"trust_d{k}" in s.index else np.nan for k in dims]
            ax.plot(dims, y, marker="o", ms=3, lw=1.1, color=col, label=f"Trust state, {lab}", zorder=z)
        for g, ls in ref_style.items():
            if g in s.index:
                name, col, _ = pubstyle.role(g)
                if g == "confidence":
                    name = "Confidence / heuristic rules"
                ax.axhline(s.loc[g, "median"], color=col, lw=0.8, ls=ls, label=f"{name} (median)" if g == "raw_gru" else name)
        for y, lab, ls in ((0.5, "0.5 ms PDSCH slot", "-."), (5.0, "5 ms transmission opportunity", (0, (4, 2, 1, 2, 1, 2)))):
            ax.axhline(y, color=pubstyle.PALETTE["green"], lw=0.8, ls=ls, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(dims)
        ax.set_xticklabels([str(k) for k in dims])
        ax.set_xlim(1.6, 200)
        ax.set_ylim(1e-3, 10)
        pubstyle.plain_log(ax, "y")
        ax.xaxis.set_minor_formatter(pubstyle.plt.NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
        ax.set_xlabel("trust-state dimension d")
        ax.set_title(title)
        pubstyle.grid(ax)
    axes[0].set_ylabel("T_gate per call [ms]")
    pubstyle.label_panels(axes)
    h, l = axes[0].get_legend_handles_labels()
    h, l = h[2::-1] + h[3:], l[2::-1] + l[3:]              # legend order: median, p95, p99
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.045), handlelength=2.2, columnspacing=1.0)
    pubstyle.caption_line(fig, "median over 5 repeats of the per-call median / p95 / p99 of 10,000 calls at batch 1; the GPU column of the host-only gates is host time")
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    pubstyle.save(fig, os.path.join(d, "fig_m7_latency"))
    plt.close(fig)


if __name__ == "__main__":
    main()
