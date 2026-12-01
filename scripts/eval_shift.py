#!/usr/bin/env python
"""M6 evaluation pass (M6 log 3.2; the plan's 8.2 name): the gates of one M5 evaluation tag again, at their frozen ID-val
operating thresholds, with what the M5 evaluation did not store:
  - the stage-one loss (plan Eq. 13) of every executed action, summed per episode (loss_sum);
  - calibration statistics of the violation head (learned gates): per episode and per probability bin the count, the sum of
    predictions and the sum of labels, plus the Brier and log-loss sums, for three step sets:
      (a) all post-warm-up steps of the gate's own closed loop at its operating point (label: violation of the proposed u_AI),
      (b) the trusted steps of that roll-out (kappa = 1),
      (c) the fixed behaviour roll-out of the M5 evaluation (kappa ~ Bernoulli(0.5), seed 7; the same steps for every gate).
Every setting is read from the M5 evaluation's meta_<tag>.json (data, proposer, gates, warm-up, families, lane size), and the
exact thresholds from the keys of its episodes_<tag>.npz. Reading rule Q2: the per-episode counts of the operating point and
the behaviour roll-out's Brier / log-loss sums must reproduce the stored M5 values exactly; otherwise the script exits 1.

  python scripts/eval_shift.py runs/v3s_meta/l_main/eval --tag s0 --out runs/v3s_meta/m6/eval

Layout (M6 log 5.1). The default, m5, runs each gate at all its M5 thresholds, in the roll-out chunks of the M5 evaluation,
so every network sees the batch shapes it saw in M5 and Q2 holds bit for bit. --layout single runs one copy per gate (about
six times faster), but the GPU rounding of a network depends on the batch shape (the kernel, and so the order in which
it adds numbers, is chosen by shape): a few risks right at the threshold then fall on the other side, those episodes
take another path, and Q2 fails. Use it for quick looks only.

Outputs: <out>/m6_<tag>.npz (per-episode arrays; keys '<gate>|op|<k>' and '<gate>|cal_<set>|<k>'), <out>/m6meta_<tag>.json.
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.eval.batched import FixedLane, RecorderLane, RecordingThresholdLane, chunks, run_lanes  # noqa: E402
from src.eval.closed_loop import episode_metrics, load_proposer, load_set, step_labels  # noqa: E402
from src.gate.gates import AlwaysGate  # noqa: E402
from src.gate.oracle import OracleGate  # noqa: E402
from src.sim.episode_io import make_safe  # noqa: E402
from eval_gates import make_gate  # noqa: E402

REFS = ("always_safe", "always_ai", "oracle_gate", "salad", "salad_cqi", "lts", "lts_v")   # salad / lts: V4 proposer-free policy rows (A1.5), no threshold
COUNT_KEYS = ("n", "se_sum", "ack_sum", "trust", "viol_trust", "viol_exec", "tp", "fp", "fn", "se_oracle_sum")


def stored_etas(z, gate):
    """The exact thresholds of a gate in an M5 episodes file (keys '<gate>|<repr(eta)>|n'), ascending."""
    return sorted(float(k.split("|")[1]) for k in z.files if k.startswith(gate + "|") and k.endswith("|n") and k.split("|")[1] != "rec")


def operating_eta(z, ops, gate):
    """The stored threshold nearest to the operating csv value (the csv round trip may drop digits; summarize_gates.ep)."""
    row = ops[(ops.gate == gate) & (ops.family == "id") & (ops.split == "val")]
    eta_csv = float(row.eta.iloc[0])
    et = np.array(stored_etas(z, gate))
    eta = float(et[int(np.argmin(np.abs(et - eta_csv)))])
    assert abs(eta - eta_csv) <= 1e-9 * max(1.0, abs(eta_csv)), (gate, eta, eta_csv)
    return eta


def loss_sum(info, batch, r, lab, warm):
    """Per-episode sum over post-warm-up steps of the stored stage-one loss (plan Eq. 13) of the executed action."""
    B, N, _ = batch.bler.shape
    ar, tt = np.arange(B)[:, None], np.arange(N)[None, :]
    ce = r["u_executed"] - lab.mcs_min
    return info["grids"]["loss"][ar, tt, ce][:, warm:].astype(np.float64).sum(1)


def scale(p, T):
    """Temperature scaling of probabilities: sigmoid(logit(p) / T); monotone, so trust decisions at a rescaled
    threshold are unchanged (plan amendment A1.6)."""
    q = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return 1.0 / (1.0 + np.exp(-(np.log(q) - np.log1p(-q)) / T))


def fit_temperature(p, y, lo=-3.0, hi=3.0, iters=60):
    """The T > 0 minimising the log-loss of scale(p, T) on the given steps (golden-section search on log T)."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(p, 1e-6, 1 - 1e-6))
    yy = np.asarray(y, np.float64)

    def nll(logT):
        q = 1.0 / (1.0 + np.exp(-z / np.exp(logT)))
        q = np.clip(q, 1e-9, 1 - 1e-9)
        return float(-(yy * np.log(q) + (1 - yy) * np.log1p(-q)).mean())
    g = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a); fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a); fd = nll(d)
    return float(np.exp(0.5 * (a + b)))


def calib(p, y, mask, bins):
    """Per-episode calibration statistics of probabilities p [B, T] against labels y [B, T] on the steps in mask [B, T]:
    bin counts, sums of p and of y per bin (equal-width bins on [0, 1], p = 1 in the last bin), Brier and log-loss sums."""
    B = p.shape[0]
    p = np.asarray(p, np.float64)
    y = np.asarray(y, np.float64)
    m = np.asarray(mask, bool)
    b = np.clip((p * bins).astype(np.int64), 0, bins - 1)
    row = np.broadcast_to(np.arange(B)[:, None], p.shape)
    key = (row * bins + b)[m]
    cnt = np.bincount(key, minlength=B * bins).reshape(B, bins)
    sp = np.bincount(key, weights=np.clip(p, 1e-6, 1 - 1e-6)[m], minlength=B * bins).reshape(B, bins)
    sy = np.bincount(key, weights=y[m], minlength=B * bins).reshape(B, bins)
    pc = np.clip(p, 1e-6, 1 - 1e-6)                        # as eval_gates.py for E3
    brier = np.where(m, (pc - y) ** 2, 0.0).sum(1)
    ll = np.where(m, -(y * np.log(pc) + (1 - y) * np.log1p(-pc)), 0.0).sum(1)
    return {"n": cnt.astype(np.float64), "p": sp, "y": sy, "brier": brier, "ll": ll, "steps": m.sum(1).astype(np.float64)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("m5_eval_dir", help="an M5 evaluation folder (eval_gates.py output) with meta_/operating_/episodes_<tag>")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bins", type=int, default=15, help="calibration bins (M6 log 3.4, decision D4)")
    ap.add_argument("--temperature", action="store_true",
                    help="V4 (A1.6): temperature scaling of the violation head, one scalar per gate fitted on the ID-val steps of set (c); "
                         "the same statistics (cal_ts_a/b/c) after scaling; T stored as <gate>|T")
    ap.add_argument("--layout", choices=("m5", "single"), default="m5",
                    help="m5: every M5 threshold in M5's roll-out chunks (exact, Q2); single: one copy per gate (faster, not exact)")
    args = ap.parse_args()
    from src.utils.proc import set_title
    set_title(f"m6eval-{args.tag}")
    t0 = time.time()
    meta5 = json.load(open(os.path.join(args.m5_eval_dir, f"meta_{args.tag}.json")))
    a5 = meta5["args"]
    z5 = np.load(os.path.join(args.m5_eval_dir, f"episodes_{args.tag}.npz"))
    ops = pd.read_csv(os.path.join(args.m5_eval_dir, f"operating_{args.tag}.csv"))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    os.makedirs(args.out, exist_ok=True)
    fams, warm = a5["families"].split(","), int(a5["warmup"])
    batch, info, grp = load_set(a5["root"], fams, ("val", "test"))
    fam = np.array([g[0] for g in grp])
    split = np.array([g[1] for g in grp])
    checks = {"episode_order": bool((fam == z5["family"]).all() and (split == z5["split"]).all())}
    prop = load_proposer(a5["proposer"], int(info["labels_cfg"]["mcs_min"]), device)
    store, diffs, keep_c, keep_ab = {}, {}, {}, {}

    def check(name, key5_prefix, m):
        for k in COUNT_KEYS:
            mine = np.asarray(m[k], np.float32).astype(np.float64)      # eval_gates.py stores these counts as float32
            d = float(np.max(np.abs(mine - z5[key5_prefix + k].astype(np.float64))))
            diffs[f"{name}|{k}"] = d

    # 1) references (as in eval_gates.py: the three fixed lanes in one roll-out)
    _, _, lab0 = make_safe(info["labels_cfg"], info["baseline_cfg"], 1, device)
    lanes = [FixedLane(AlwaysGate(False), "always_safe"), FixedLane(AlwaysGate(True), "always_ai"),
             FixedLane(OracleGate(info["grids"]["loss"], lab0.mcs_min, lab0.margin), "oracle_gate")]
    res, lab = run_lanes(batch, info, prop, lanes, device)
    for ln, rr in zip(lanes, res):
        m = episode_metrics(batch, info, rr[0], lab, warm)
        check(ln.name, f"{ln.name}|nan|", m)
        for k in COUNT_KEYS:                                      # float32, as eval_gates.py stores them
            store[f"{ln.name}|op|{k}"] = np.asarray(m[k], np.float32)
        store[f"{ln.name}|op|loss_sum"] = loss_sum(info, batch, rr[0], lab, warm)
    for name in meta5.get("policies", []):                       # V4 (A1.5): the classical rows, re-run exactly as eval_gates.py did
        from src.proposer.classical import make_policy
        _, ol0, _ = make_safe(info["labels_cfg"], info["baseline_cfg"], 1, device)
        pol = make_policy(name, ol0, int(batch.num_re))
        r = run_lanes(batch, info, pol, [FixedLane(AlwaysGate(True), name)], device)[0][0][0]
        m = episode_metrics(batch, info, r, lab, warm)
        check(name, f"{name}|nan|", m)
        for k in COUNT_KEYS:
            store[f"{name}|op|{k}"] = np.asarray(m[k], np.float32)
        store[f"{name}|op|loss_sum"] = loss_sum(info, batch, r, lab, warm)
    print(f"[m6] references done, {time.time() - t0:.0f}s", flush=True)

    # 2) the fixed behaviour roll-out of eval_gates.py (kappa ~ Bernoulli(0.5), seed 7), same lane chunks
    specs = list(a5["gates"])
    gates = [make_gate(spec, prop, device) for spec in specs]
    learned = {g.name: ("=" in spec) for g, spec in zip(gates, specs)}
    recs = [RecorderLane(g, 0.5, 7) for g in gates]
    for part in chunks(recs, int(a5["max_copies"])):
        res, lab_r = run_lanes(batch, info, prop, part, device, seed=7)
        for rl, rr in zip(part, res):
            y = step_labels(batch, info, rr[0], lab_r)["viol"][:, warm:]
            pr = np.clip(np.stack(rl.risks, 1)[:, warm:].astype(np.float64), 1e-6, 1 - 1e-6)
            ll = -(np.where(y, np.log(pr), np.log1p(-pr))).sum(1)          # eval_gates.py, E3 (M5 log 10)
            br = ((pr - y) ** 2).sum(1)
            diffs[f"{rl.name}|rec|ll_sum"] = float(np.max(np.abs(ll - z5[f"{rl.name}|rec|ll_sum"].astype(np.float64))))
            diffs[f"{rl.name}|rec|brier_sum"] = float(np.max(np.abs(br - z5[f"{rl.name}|rec|brier_sum"].astype(np.float64))))
            if learned[rl.name]:
                raw = np.stack(rl.risks, 1)[:, warm:]
                for k, v in calib(raw, y, np.ones_like(y, bool), args.bins).items():
                    store[f"{rl.name}|cal_c|{k}"] = v
                keep_c[rl.name] = (raw, y)
    print(f"[m6] behaviour roll-out done, {time.time() - t0:.0f}s", flush=True)

    # 3) every gate at its frozen operating threshold (closed loop)
    etas = {g.name: operating_eta(z5, ops, g.name) for g in gates}
    # V4 (A1.3): the refined threshold was rolled out by eval_gates.py in its own lane group (one copy per moved gate,
    # chunked by max_copies, after the quantile lanes); the same composition is reproduced here so that Q2 holds bit for bit
    sweep = pd.read_csv(os.path.join(args.m5_eval_dir, f"sweep_{args.tag}.csv"))
    ref_eta = {}
    if "refined" in sweep.columns:
        for g in gates:
            rr_ = sweep[(sweep.gate == g.name) & (sweep.refined.astype(bool))]
            if len(rr_):
                et = np.array(stored_etas(z5, g.name))                 # the stored value (the csv round trip may drop digits)
                ref_eta[g.name] = float(et[int(np.argmin(np.abs(et - float(rr_.eta.iloc[0]))))])
    if args.layout == "single":
        lanes = [RecordingThresholdLane(g, [etas[g.name]]) for g in gates]
        final = []
    else:
        lanes = [RecordingThresholdLane(g, [e for e in stored_etas(z5, g.name) if not (g.name in ref_eta and np.isclose(e, ref_eta[g.name]))])
                 for g in gates]
        final = [RecordingThresholdLane(g, [ref_eta[g.name]]) for g in gates if g.name in ref_eta]
    for part in list(chunks(lanes, int(a5["max_copies"]))) + list(chunks(final, int(a5["max_copies"]))):
        res, _ = run_lanes(batch, info, prop, part, device)
        for ln, rr in zip(part, res):
            hit = [i for i, e in enumerate(ln.etas) if np.isclose(e, etas[ln.name])]
            if not hit:
                continue                                          # the operating threshold is in the other lane group
            c = hit[0]
            r = rr[c]
            m = episode_metrics(batch, info, r, lab, warm)
            check(ln.name, f"{ln.name}|{etas[ln.name]!r}|", m)
            for k in COUNT_KEYS:                                  # float32, as eval_gates.py stores them
                store[f"{ln.name}|op|{k}"] = np.asarray(m[k], np.float32)
            store[f"{ln.name}|op|loss_sum"] = loss_sum(info, batch, r, lab, warm)
            if learned[ln.name]:
                B = batch.bler.shape[0]
                risk = np.stack(ln.risks, 1)[c * B:(c + 1) * B, warm:]
                y = step_labels(batch, info, r, lab)["viol"][:, warm:]
                k_ = np.asarray(r["kappa"][:, warm:], bool)
                for k, v in calib(risk, y, np.ones_like(y, bool), args.bins).items():
                    store[f"{ln.name}|cal_a|{k}"] = v
                for k, v in calib(risk, y, k_, args.bins).items():
                    store[f"{ln.name}|cal_b|{k}"] = v
                keep_ab[ln.name] = (risk, y, k_)
        print(f"[m6] roll-out of {[ln.name for ln in part]} done, {time.time() - t0:.0f}s", flush=True)

    temps = {}
    if args.temperature:                                          # V4 (A1.6): one temperature per gate, fitted on ID val of set (c)
        idval = (fam == "id") & (split == "val")
        for g in keep_c:
            raw, y = keep_c[g]
            T = fit_temperature(raw[idval], y[idval])
            temps[g] = T
            store[f"{g}|T"] = np.array([T])
            for k, v in calib(scale(raw, T), y, np.ones_like(y, bool), args.bins).items():
                store[f"{g}|cal_ts_c|{k}"] = v
            if g in keep_ab:
                risk, y2, k_ = keep_ab[g]
                for k, v in calib(scale(risk, T), y2, np.ones_like(y2, bool), args.bins).items():
                    store[f"{g}|cal_ts_a|{k}"] = v
                for k, v in calib(scale(risk, T), y2, k_, args.bins).items():
                    store[f"{g}|cal_ts_b|{k}"] = v
        print("[m6] temperatures (ID val, set c):", {k: round(v, 3) for k, v in temps.items()}, flush=True)
    bad = {k: v for k, v in diffs.items() if v != 0.0}
    checks["q2_values"] = len(diffs)
    checks["q2_mismatches"] = len(bad)
    checks["q2_largest"] = max(diffs.values()) if diffs else None
    np.savez_compressed(os.path.join(args.out, f"m6_{args.tag}.npz"), family=fam, split=split, **store)
    code = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    json.dump({"tag": args.tag, "m5_eval_dir": args.m5_eval_dir, "m5_meta": meta5, "etas": etas, "learned": learned, "temperatures": temps,
               "bins": args.bins, "layout": args.layout, "checks": checks, "mismatched": bad, "code_version": code,
               "args": vars(args), "elapsed_s": round(time.time() - t0), "peak_gpu_gb": round(peak, 2)},
              open(os.path.join(args.out, f"m6meta_{args.tag}.json"), "w"), indent=1, default=str)
    print(f"[m6] {args.tag}: episode order {'ok' if checks['episode_order'] else 'DIFFERS'}; Q2: {len(diffs)} values, "
          f"{len(bad)} mismatches (largest {checks['q2_largest']}); peak GPU {peak:.1f} GB; {time.time() - t0:.0f}s", flush=True)
    if bad or not checks["episode_order"]:
        print("[m6] Q2 FAILED:", dict(list(bad.items())[:10]), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
