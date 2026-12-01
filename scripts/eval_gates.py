#!/usr/bin/env python
"""M4: closed-loop evaluation of gates on the fixed proposer, one code path for all gates
(plan Table 7, 9.8, 10.1-10.5).

For every gate: (1) record its risk scores on the ID validation episodes under a mixed behaviour
policy and take threshold candidates at fixed quantiles; (2) for every threshold, one closed-loop
roll-out of ALL validation and test episodes of the three families (common random numbers);
(3) operating point = the threshold with the highest ID-validation SE among those whose conditional
violation rate Viol_trust (Eq. 22) on ID validation is <= alpha, where alpha is OLLA's own violation
rate on ID validation; it is frozen for test and for the shift families (plan 10.5).
A second operating point (rule "ret", plan 10.7, M5 log 5a) is written to operating_ret_<tag>.csv: the
lowest selection-validation Viol_trust among thresholds that retain >= 50 % of the AI's SE gain over OLLA.
--select-family moves threshold candidates, alpha and both operating points to another family's validation
split (M5b: hard).

Gates:  confidence | heuristic_excess | heuristic_nack | heuristic_offset | <name>=<runs/m4/x/gate.pt>[:viol|:defer]
References (always run): always_safe, always_ai, oracle_gate (non-causal upper bound).

  python scripts/eval_gates.py data/raw/m2_munich_v2 --proposer runs/m3/tf_l03/best.pt --out runs/m4/eval_tf_l03 \
      --gates confidence heuristic_excess heuristic_nack heuristic_offset safety_mlp=runs/m4/safety_mlp/gate.pt raw_gru=runs/m4/raw_gru128/gate.pt

Outputs: <out>/sweep_<tag>.csv (every gate x threshold x family x split), operating_<tag>.csv, operating_ret_<tag>.csv.
"""
from __future__ import annotations

import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.eval.closed_loop import aggregate, build_module, episode_metrics, load_proposer, load_set, run, step_labels  # noqa: E402
from src.eval.operating import operating_points  # noqa: E402
from src.sim.episode_io import make_safe  # noqa: E402
from src.gate.gates import AlwaysGate, ConfidenceGate, HeuristicGate, LearnedGate, StatefulGate  # noqa: E402
from src.gate.oracle import OracleGate  # noqa: E402

QUANTILES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


class RiskRecorder:
    """Wraps a gate: records its risk scores while a random behaviour policy decides."""

    def __init__(self, gate, p: float, seed: int):
        self.gate, self.p, self.rng, self.risks = gate, p, np.random.default_rng(seed), []

    def reset(self, B):
        self.gate.reset(B)
        self.risks = []

    def __call__(self, ctx, u_ai, u_safe):
        self.risks.append(self.gate.risk(ctx, u_ai, u_safe))
        return self.rng.random(len(u_ai)) < self.p


def make_gate(spec, prop, device):
    if spec == "confidence":
        return ConfidenceGate(prop)
    if spec.startswith("heuristic_"):
        return HeuristicGate(spec.split("_", 1)[1])
    name, path = spec.split("=")
    if path.startswith("ensemble:"):                  # V4 (A1.5): name=ensemble:<gate.pt>+<gate.pt>+...
        from src.gate.gates import EnsembleGate
        return EnsembleGate([make_gate(f"{name}_m{i}={p}", prop, device) for i, p in enumerate(path[len("ensemble:"):].split("+"))], name=name)
    score = "viol"
    if path.endswith(":viol") or path.endswith(":defer"):
        path, score = path.rsplit(":", 1)
    c = torch.load(path, map_location=device, weights_only=False)
    net = build_module(c["builder"], c["builder_kw"])
    net.load_state_dict(c["model"])
    reg = c.get("regime_kmh")                        # mobility-regime input (M5 log 19); absent in older checkpoints = off
    if c.get("arch") in ("trust", "raw_full"):      # M5: recurrent state carried over the episode (V4: also the unbounded raw history)
        return StatefulGate(net, c["mean"], c["std"], prop, score=score, device=device, name=name, regime_kmh=reg)
    return LearnedGate(net, c["mean"], c["std"], c["context_len"], prop, score=score, device=device, name=name, regime_kmh=reg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--proposer", required=True)
    ap.add_argument("--gates", nargs="*", default=[], help="gates to evaluate (none: only always-safe, always-AI, oracle gate)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--alpha", type=float, default=None, help="target Viol_trust (default: OLLA violation rate on ID val)")
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--families", default="id,mild,hard")
    ap.add_argument("--select-family", default="id", help="family whose validation split sets thresholds and operating points")
    ap.add_argument("--quantiles", default=",".join(str(q) for q in QUANTILES), help="threshold candidates: risk quantiles on selection val")
    ap.add_argument("--min-retention", type=float, default=0.5, help="rule 'ret' (plan 10.7): minimum share of the AI's SE gain")
    ap.add_argument("--sequential", action="store_true",
                    help="one roll-out per (gate, threshold) as before; default: batched lanes (src/eval/batched.py)")
    ap.add_argument("--max-copies", type=int, default=16, help="batched mode: episode copies per roll-out (memory bound)")
    ap.add_argument("--policies", default="", help="V4 (A1.5): proposer-free classical rows run like always-AI, comma list of salad,lts")
    ap.add_argument("--refine", type=int, default=0,
                    help="V4 (A1.3): bisection rounds inside (eta_pass, eta_fail) on the selection family's validation episodes; the "
                         "refined threshold gets one more full roll-out and is added to the sweep rows (refined True)")
    from src.utils.cli import parse_with_config
    args = parse_with_config(ap)
    from src.utils.proc import set_title
    set_title(f"m4eval-{args.tag}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    os.makedirs(args.out, exist_ok=True)
    fams = args.families.split(",")
    batch, info, grp = load_set(args.root, fams, ("val", "test"))
    groups = sorted(set(grp), key=lambda g: (fams.index(g[0]), g[1] != "val"))
    gidx = {g: np.array([x == g for x in grp]) for g in groups}
    prop = load_proposer(args.proposer, int(info["labels_cfg"]["mcs_min"]), device)
    t0 = time.time()
    rows = []

    ep_store = {}

    def record(gate_name, eta, r, lab, q=np.nan, refined=False):
        m = episode_metrics(batch, info, r, lab, args.warmup)
        for k, v in m.items():          # per-episode counts, for bootstrap confidence intervals (plan 10.6)
            ep_store[f"{gate_name}|{eta!r}|{k}"] = np.asarray(v, np.float32)
        for g in groups:
            rows.append({"gate": gate_name, "eta": eta, "quantile": q, "refined": refined, "family": g[0], "split": g[1], **aggregate(m, gidx[g])})

    # references
    from src.eval.batched import FixedLane
    if args.sequential:
        r, lab = run(batch, info, prop, AlwaysGate(False), 0.0, device); record("always_safe", np.nan, r, lab)
        r, _ = run(batch, info, prop, AlwaysGate(True), 0.0, device); record("always_ai", np.nan, r, lab)
        r, _ = run(batch, info, prop, OracleGate(info["grids"]["loss"], lab.mcs_min, lab.margin), 0.0, device); record("oracle_gate", np.nan, r, lab)
    else:
        from src.eval.batched import FixedLane, RecorderLane, ThresholdLane, chunks, run_lanes
        _, _, lab0 = make_safe(info["labels_cfg"], info["baseline_cfg"], 1, device)
        lanes = [FixedLane(AlwaysGate(False), "always_safe"), FixedLane(AlwaysGate(True), "always_ai"),
                 FixedLane(OracleGate(info["grids"]["loss"], lab0.mcs_min, lab0.margin), "oracle_gate")]
        res, lab = run_lanes(batch, info, prop, lanes, device)
        for ln, rr in zip(lanes, res):
            record(ln.name, np.nan, rr[0], lab)
    policies = [x for x in args.policies.split(",") if x]
    if policies:                                                       # V4 (A1.5): the policy's MCS executed at every step
        from src.proposer.classical import make_policy
        _, ol0, _ = make_safe(info["labels_cfg"], info["baseline_cfg"], 1, device)
        for name in policies:
            pol = make_policy(name, ol0, int(batch.num_re))
            if args.sequential:
                r, _ = run(batch, info, pol, AlwaysGate(True), 0.0, device)
            else:
                r = run_lanes(batch, info, pol, [FixedLane(AlwaysGate(True), name)], device)[0][0][0]
            record(name, np.nan, r, lab)
            print(f"[v4] policy {name}: {time.time() - t0:.0f}s", flush=True)
    ref = pd.DataFrame(rows)
    sel = args.select_family
    quantiles = [float(q) for q in args.quantiles.split(",")]
    alpha = args.alpha if args.alpha is not None else float(ref[(ref.gate == "always_safe") & (ref.family == sel) & (ref.split == "val")].viol_exec.iloc[0])
    print(f"[m4] {len(grp)} episodes, groups {[(g, int(v.sum())) for g, v in gidx.items()]}, alpha (OLLA violation rate, {sel} val) = {alpha:.4f}", flush=True)
    idval = gidx[(sel, "val")]
    if not args.sequential:
        gates = [make_gate(spec, prop, device) for spec in args.gates]
        recs = [RecorderLane(g, 0.5, 7) for g in gates]                 # 1) risk scores under kappa ~ Bernoulli(0.5)
        rec_out = {}
        for part in chunks(recs, args.max_copies):
            res, lab_r = run_lanes(batch, info, prop, part, device, seed=7)
            for rl, rr in zip(part, res):
                rec_out[id(rl)] = (rr[0], lab_r)
        lanes, qrisk = [], {}
        for g, rl in zip(gates, recs):
            risk = np.stack(rl.risks, 1)[idval][:, args.warmup:]
            etas = np.unique(np.quantile(risk, quantiles)).tolist()     # no rounding: confidence risks are ~1e-4
            qrisk[g.name] = risk
            # M5 log 10, E3: log-loss / Brier of the risk on the violation label of every post-warm-up step of the
            # fixed behaviour roll-out (kappa ~ Bernoulli(0.5), seed 7: the same steps for every gate); per episode
            rr, lab_r = rec_out[id(rl)]
            y = step_labels(batch, info, rr, lab_r)["viol"][:, args.warmup:]
            pr = np.clip(np.stack(rl.risks, 1)[:, args.warmup:].astype(np.float64), 1e-6, 1 - 1e-6)
            ep_store[f"{g.name}|rec|ll_sum"] = -(np.where(y, np.log(pr), np.log1p(-pr))).sum(1)
            ep_store[f"{g.name}|rec|brier_sum"] = ((pr - y) ** 2).sum(1)
            ep_store[f"{g.name}|rec|n_lab"] = np.full(len(y), y.shape[1], np.float64)
            lanes.append(ThresholdLane(g, etas))                         # same gate object: rebound and reset per roll-out
        for part in chunks(lanes, args.max_copies):                     # 2) every gate at every threshold
            res, _ = run_lanes(batch, info, prop, part, device)
            for ln, rr in zip(part, res):
                for eta, r in zip(ln.etas, rr):
                    record(ln.name, eta, r, lab, float((qrisk[ln.name] <= eta).mean()))
            print(f"[m4] batched roll-out of {[ln.name for ln in part]} ({sum(ln.copies for ln in part)} copies), {time.time() - t0:.0f}s", flush=True)
        refined = {}
        if args.refine > 0:                                              # 3) V4 (A1.3): the operating point refined by bisection
            # The batched form of refine_eta.bisect_eta: every gate's midpoint in one roll-out of the selection-val
            # episodes per round; the bracket (eta_pass, eta_fail) comes from the 15 quantile rows above.
            from src.eval.batched import subset_batch
            d0 = pd.DataFrame(rows)
            dv = d0[(d0.family == sel) & (d0.split == "val")]
            sub_b, sub_i = subset_batch(batch, info, idval)
            all_sub = np.ones(sub_b.bler.shape[0], bool)
            br = {}                                                      # gate -> dict(lo, hi, eta_pass, eta_fail, tried)
            for g in gates:
                x = dv[dv.gate == g.name].sort_values("eta")
                ok = x[x.viol_trust <= alpha]
                if ok.empty:
                    continue                                            # infeasible on ID val: nothing to refine
                e_pass = float(ok.sort_values("se").eta.iloc[-1])
                above = x[x.eta > e_pass]
                if above.empty:
                    continue                                            # the top candidate passes: nothing to refine
                br[g.name] = {"lo": e_pass, "hi": float(above.eta.iloc[0]), "eta_pass": e_pass, "eta_fail": float(above.eta.iloc[0]), "tried": []}
            by_name = {g.name: g for g in gates}
            for rnd in range(args.refine):
                mids = {n: 0.5 * (b["lo"] + b["hi"]) for n, b in br.items()}
                part_lanes = [ThresholdLane(by_name[n], [e]) for n, e in mids.items()]
                for part in chunks(part_lanes, args.max_copies):
                    res, lab_s = run_lanes(sub_b, sub_i, prop, part, device)
                    for ln, rr in zip(part, res):
                        v = aggregate(episode_metrics(sub_b, sub_i, rr[0], lab_s, args.warmup), all_sub)["viol_trust"]
                        b, e = br[ln.name], mids[ln.name]
                        b["tried"].append(e)
                        b["lo" if v <= alpha else "hi"] = e
                print(f"[m4] bisection round {rnd + 1}/{args.refine}: {len(part_lanes)} gates, {time.time() - t0:.0f}s", flush=True)
            final = [ThresholdLane(by_name[n], [b["lo"]]) for n, b in br.items() if b["lo"] != b["eta_pass"]]
            for part in chunks(final, args.max_copies):                 # 4) the refined thresholds on every episode
                res, _ = run_lanes(batch, info, prop, part, device)
                for ln, rr in zip(part, res):
                    record(ln.name, ln.etas[0], rr[0], lab, float((qrisk[ln.name] <= ln.etas[0]).mean()), refined=True)
            for n, b in br.items():
                refined[n] = {"eta": b["lo"], "eta_pass": b["eta_pass"], "eta_fail": b["eta_fail"], "tried": b["tried"],
                              "changed": b["lo"] != b["eta_pass"]}
            print(f"[m4] refined operating points ({args.refine} rounds): {len(final)}/{len(br)} gates moved, {time.time() - t0:.0f}s", flush=True)
    for spec in ([] if not args.sequential else args.gates):
        gate = make_gate(spec, prop, device)
        rec = RiskRecorder(gate, 0.5, 7)
        run(batch, info, prop, rec, 0.0, device, seed=7)
        risk = np.stack(rec.risks, 1)[idval][:, args.warmup:]
        etas = np.unique(np.quantile(risk, quantiles)).tolist()     # no rounding: confidence risks are ~1e-4
        for eta in etas:
            gate.eta = eta
            r, _ = run(batch, info, prop, gate, 0.0, device)
            record(gate.name, eta, r, lab, float((risk <= eta).mean()))
        d = pd.DataFrame([x for x in rows if x["gate"] == gate.name and x["family"] == sel and x["split"] == "val"])
        print(f"[m4] {gate.name}: {len(etas)} thresholds, {time.time() - t0:.0f}s; {sel} val (eta, trust, viol_trust, se):",
              [(round(a, 3), round(b, 2), round(c, 3), round(e, 3)) for a, b, c, e in zip(d.eta, d.trust_rate, d.viol_trust, d.se)], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f"sweep_{args.tag}.csv"), index=False)
    np.savez_compressed(os.path.join(args.out, f"episodes_{args.tag}.npz"), family=np.array([g[0] for g in grp]),
                        split=np.array([g[1] for g in grp]), **ep_store)
    # operating points (chosen on the selection family's validation split only; src/eval/operating.py)
    pd.set_option("display.width", 250)
    cols = ["gate", "family", "split", "eta", "se", "se_gain_rel", "gain_retention", "oracle_gate_share", "viol_trust", "trust_rate", "bler", "precision", "recall", "feasible_on_id_val"]
    for rule, fname in (("alpha", f"operating_{args.tag}.csv"), ("ret", f"operating_ret_{args.tag}.csv")):
        op = operating_points(df, rule, sel, alpha, args.min_retention)
        op.to_csv(os.path.join(args.out, fname), index=False)
        print(f"[m4] operating rule {rule} (selected on {sel} val):", flush=True)
        print(op[cols].round(3).to_string(index=False), flush=True)
    # plan 8.5: every evaluation records its proposer and gate checkpoints; since 2026-10-06 also the code commit and the
    # full argument set, so that one file identifies the run without the chain log
    import subprocess
    code = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"alpha": alpha, "select_family": sel, "quantiles": quantiles, "min_retention": args.min_retention, "policies": policies,
               "refine_rounds": args.refine, "refined": refined if not args.sequential else {},
               "proposer": args.proposer, "gates": args.gates, "elapsed_s": round(time.time() - t0),
               "code_version": code, "args": vars(args)},
              open(os.path.join(args.out, f"meta_{args.tag}.json"), "w"), default=str)


if __name__ == "__main__":
    main()
