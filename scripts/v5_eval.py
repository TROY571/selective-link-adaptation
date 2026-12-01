#!/usr/bin/env python
"""Closed-loop evaluation of the confirmatory study (plan amendment A2.5-A2.7, A2.10, A2.12, A2.14 D3; design V5 log
sections 15 and 17). Two modes per proposer level:

  --mode shared          once per level: references (always-safe, always-AI, oracle gate) with the check that OLLA's
                         ID-val violation rate equals runs/v5/alpha.txt exactly (A2.5); the validated classical rows
                         (A2.12); the training-free gates (confidence; MCS excess, NACK rate, OLLA offset) with the full
                         threshold protocol; and THE behaviour roll-out (kappa ~ Bernoulli(0.5), seed 7), stored once so
                         that every gate's risk is computed on identical steps (A2.6; V5 log 17)
  --mode tag --tag s<k>  the learned gates of one seed (--group h1: the level's gates on every family; abl: its
                         ablations on the ablation families id, mild and hard (A2.6), on their rows of the stored
                         behaviour roll-out, matched by episode id)

Protocol per gate (A2.5): risks on the stored behaviour roll-out (the gate's own risk() replayed step by step); the 15
quantile candidates of its ID-val post-warm-up risks (QUANTILES, the development grid); a closed-loop roll-out at every
candidate on every episode (RecordingThresholdLane: counts, stage-one loss and calibration statistics come from the same
roll-out); the operating candidate on ID val (highest SE with Viol_trust <= alpha; none: the lowest Viol_trust,
infeasible); three bisection rounds on ID val between it and the NEXT FAILING candidate above it (A2.5 literally); the
finest passing point is rolled out on every episode and stored apart from the candidates.
Temperature scaling (A2.10): T fitted on the ID-val steps of the behaviour roll-out (set c) before the sweep; the
calibration of sets a, b, c before and after scaling. "Re-selected among the same candidates" = the 15 thresholds
mapped through the monotone scaling, so every decision and closed-loop result is unchanged (A1.6); nothing is re-rolled.

Files (runs/v5/eval/L<level>/<shared | s<k> | abl_s<k>>/): sweep.csv, episodes.npz (episode_id, family, split and per
episode counts: '<g>|qNN|<k>' candidates, '<g>|ref|<k>' the refined threshold, '<g>|op|<k>' the operating point incl.
loss_sum, '<g>|rec|<k>' E3, '<g>|cal_<set>|<k>', '<g>|T'), operating.csv, meta.json; shared/behaviour.npz.
The per-episode files store counts only, and the analysis forms every ratio from them; sweep.csv holds the
aggregate rates per group, NaN where undefined, for the ID-val choices and for reading. The log shows operational and ID-val
information only, never a test-set metric (V5 log 17; A2.1).

  python scripts/v5_eval.py --level L2 --mode shared
  python scripts/v5_eval.py --level L2 --mode tag --tag s7 --group h1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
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

QUANTILES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.825, 0.85, 0.875, 0.9, 0.95)   # A2.5 (development grid)
TRAINING_FREE = ("confidence", "heuristic_excess", "heuristic_nack", "heuristic_offset")
POLICIES = ("salad", "salad_cqi", "lts", "lts_v")
COUNT_KEYS = ("n", "se_sum", "ack_sum", "trust", "viol_trust", "viol_exec", "tp", "fp", "fn", "se_oracle_sum")
WARM, REFINE, BINS, BEHAVIOUR_SEED, BEHAVIOUR_P = 128, 3, 15, 7, 0.5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class _View:
    """The proposer as a gate sees it during a replay: only last_conf (the behaviour roll-out's confidence at step t)."""
    last_conf = None


def replay_risk(gate, beh, B):
    """The gate's risk at every step of the stored behaviour roll-out: its own risk() called step by step with the stored
    context, exactly as a RecorderLane calls it in closed loop (V5 log 17). Returns [B, N] float64."""
    feats, ua, us, conf = beh["features"], beh["u_ai"], beh["u_safe"], beh["conf"]
    N = feats.shape[1]
    view = _View()
    gate.prop = view
    if hasattr(gate, "reset"):
        gate.reset(B)
    out = np.empty((B, N), np.float64)
    for t in range(N):
        view.last_conf = conf[:, t]
        ctx = {"t": t, "features": feats[:, t], "feature_hist": feats[:, :t + 1]}
        out[:, t] = np.asarray(gate.risk(ctx, ua[:, t], us[:, t]), np.float64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--mode", choices=["shared", "tag"], required=True)
    ap.add_argument("--tag", default=None, help="tag mode: s<k>")
    ap.add_argument("--group", choices=["h1", "abl"], default="h1")
    ap.add_argument("--max-copies", type=int, default=8, help="episode copies per roll-out; fixed before the run (V5 log 17)")
    ap.add_argument("--deterministic", action="store_true", help="torch.use_deterministic_algorithms (E36; tested in the smoke run)")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--families", default=None, help="tests only (default: the manifest's families; the ablation group: its ablation families, A2.6)")
    ap.add_argument("--root", default=None, help="tests only")
    ap.add_argument("--out", default=None, help="tests only")
    ap.add_argument("--proposer", default=None, help="tests only")
    ap.add_argument("--gates", nargs="*", default=None, help="tests only: name=<gate.pt> specs instead of the manifest's")
    ap.add_argument("--alpha", type=float, default=None, help="tests only: alpha instead of runs/v5/alpha.txt")
    ap.add_argument("--limit", type=int, default=0, help="tests only: the first N episodes of every (family, split)")
    args = ap.parse_args()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import v5_paths
    import eval_shift as es
    from eval_gates import make_gate
    from src.eval.batched import FixedLane, RecorderLane, RecordingThresholdLane, ThresholdLane, chunks, run_lanes, subset_batch
    from src.eval.closed_loop import aggregate, episode_metrics, load_proposer, load_set, step_labels
    from src.eval.operating import choose
    from src.gate.gates import AlwaysGate
    from src.gate.oracle import OracleGate
    from src.sim.episode_io import make_safe
    from src.utils.proc import set_title
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False

    m = v5_paths.load(args.manifest or v5_paths.MANIFEST)
    lv = m["levels"][args.level]
    root = args.root or m["data"]["root"]
    prop_path = args.proposer or v5_paths.proposer(m, args.level)
    name = "shared" if args.mode == "shared" else (args.tag if args.group == "h1" else f"abl_{args.tag}")
    out = args.out or os.path.join(lv["eval_dir"], name)
    shared_dir = os.path.join(os.path.dirname(out), "shared") if args.out else os.path.join(lv["eval_dir"], "shared")
    os.makedirs(out, exist_ok=True)
    set_title(f"v5eval-{args.level}-{name}"[:60])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    t0 = time.time()
    log = lambda s: print(f"[v5eval {args.level} {name}] {s} ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731

    if args.families:
        fams = [f for f in args.families.split(",") if f]
    else:                                                        # A2.6: the ablations on id, mild and hard only
        fams = list(m["data"]["ablation_families"] if args.group == "abl" else m["data"]["families"])
    if args.mode == "shared" and args.group != "h1":
        raise SystemExit("the shared roll-outs belong to the h1 group")
    batch, info, grp = load_set(root, fams, ("val", "test"))
    if args.limit:                                               # tests only: the first N episodes of every group
        seen, keep = {}, np.zeros(len(grp), bool)
        for i_, g_ in enumerate(grp):
            seen[g_] = seen.get(g_, 0) + 1
            keep[i_] = seen[g_] <= args.limit
        batch, info = subset_batch(batch, info, keep)
        grp = [g_ for g_, k_ in zip(grp, keep) if k_]
    B = len(grp)
    ids = np.array(info["episode_ids"])
    fam = np.array([g[0] for g in grp])
    split = np.array([g[1] for g in grp])
    groups = sorted(set(grp), key=lambda g: (fams.index(g[0]), g[1] != "val"))
    gidx = {g: np.array([x == g for x in grp]) for g in groups}
    idval = gidx[("id", "val")]
    prop = load_proposer(prop_path, int(info["labels_cfg"]["mcs_min"]), device)
    _, ol0, lab0 = make_safe(info["labels_cfg"], info["baseline_cfg"], 1, device)
    alpha = args.alpha if args.alpha is not None else float(open(m["alpha_file"]).read().split()[0])
    log(f"{B} episodes in {len(groups)} groups; proposer {prop_path}; alpha {alpha!r}; max copies {args.max_copies}; device {device}")
    store = {"episode_id": ids, "family": fam, "split": split}
    rows, op_rows = [], []

    def counts(rr, sub=None, sub_info=None, lab=None):
        b, i_ = (batch, info) if sub is None else (sub, sub_info)
        return episode_metrics(b, i_, rr, lab or lab0, WARM)

    def record_rows(gname, kind, q_index, eta, qlevel, mm):
        for g in groups:
            rows.append({"gate": gname, "kind": kind, "q_index": q_index, "eta": eta, "quantile": qlevel,
                         "family": g[0], "split": g[1], **aggregate(mm, gidx[g])})

    def idval_rows(gname):
        d = pd.DataFrame([r for r in rows if r["gate"] == gname and r["kind"] == "quantile" and r["family"] == "id" and r["split"] == "val"])
        return d.sort_values("eta")

    def protocol(gates, risks, calibrate, temps):
        """A2.5 for a list of gate objects whose behaviour-roll-out risks are given ({name: [B, N]})."""
        etas, qlev = {}, {}
        for g in gates:
            r_val = risks[g.name][idval][:, WARM:]
            etas[g.name] = np.unique(np.quantile(r_val, QUANTILES)).tolist()
            qlev[g.name] = [float((r_val <= e).mean()) for e in etas[g.name]]
        keep_op = {}                                            # (gate, q_index or 'ref') -> calibration and loss arrays

        def sweep(lane_list, where):
            for part in chunks(lane_list, args.max_copies):
                res, lab_r = run_lanes(batch, info, prop, part, device)
                for ln, rr in zip(part, res):
                    risk_all = np.stack(ln.risks, 1) if calibrate else None
                    for c, (eta, r) in enumerate(zip(ln.etas, rr)):
                        mm = counts(r, lab=lab_r)
                        key = where(ln.name, eta)
                        for k in COUNT_KEYS:
                            store[f"{ln.name}|{key}|{k}"] = np.asarray(mm[k], np.float64)
                        extra = {"loss_sum": es.loss_sum(info, batch, r, lab_r, WARM)}
                        if calibrate:
                            p = risk_all[c * B:(c + 1) * B, WARM:]
                            y = np.asarray(step_labels(batch, info, r, lab_r)["viol"][:, WARM:], bool)
                            kap = np.asarray(r["kappa"][:, WARM:], bool)
                            T = temps[ln.name]
                            for sname, pp in (("a", p), ("ts_a", es.scale(p, T))):
                                extra.update({f"cal_{sname}|{k}": v for k, v in es.calib(pp, y, np.ones_like(y), BINS).items()})
                            for sname, pp in (("b", p), ("ts_b", es.scale(p, T))):
                                extra.update({f"cal_{sname}|{k}": v for k, v in es.calib(pp, y, kap, BINS).items()})
                        keep_op[(ln.name, key)] = extra
                        if key == "ref":
                            record_rows(ln.name, "ref", -1, float(eta), np.nan, mm)
                        else:
                            qi = int(key[1:])
                            record_rows(ln.name, "quantile", qi, float(eta), qlev[ln.name][qi], mm)
                    ln.risks = []
                log(f"roll-out {[ln.name for ln in part]} ({sum(ln.copies for ln in part)} copies)")

        lane_cls = RecordingThresholdLane                        # decisions exactly as ThresholdLane; risks kept as well
        sweep([lane_cls(g, etas[g.name]) for g in gates], lambda n_, e_: f"q{etas[n_].index(e_):02d}")
        # operating candidate and bisection on ID val (A2.5)
        sub_b, sub_i = subset_batch(batch, info, idval)
        all_sub = np.ones(sub_b.bler.shape[0], bool)
        br, chosen = {}, {}
        for g in gates:
            dv = idval_rows(g.name)
            e_op, feasible = choose(dv, "alpha", alpha, None, None)
            chosen[g.name] = (float(e_op), bool(feasible))
            if not feasible:
                continue
            fail_above = dv[(dv.eta > e_op) & (dv.viol_trust > alpha)]
            if fail_above.empty:                                 # no failing candidate above: nothing to refine (A2.5)
                continue
            above = dv[dv.eta > e_op]
            br[g.name] = {"lo": float(e_op), "hi": float(fail_above.eta.iloc[0]), "eta_pass": float(e_op),
                          "eta_fail": float(fail_above.eta.iloc[0]), "next_above": float(above.eta.iloc[0]), "tried": []}
        by_name = {g.name: g for g in gates}
        for rnd in range(REFINE):
            mids = {n_: 0.5 * (b["lo"] + b["hi"]) for n_, b in br.items()}
            for part in chunks([ThresholdLane(by_name[n_], [e_]) for n_, e_ in mids.items()], args.max_copies):
                res, lab_s = run_lanes(sub_b, sub_i, prop, part, device)
                for ln, rr in zip(part, res):
                    v = aggregate(episode_metrics(sub_b, sub_i, rr[0], lab_s, WARM), all_sub)["viol_trust"]
                    b_, e_ = br[ln.name], mids[ln.name]
                    b_["tried"].append(e_)
                    b_["lo" if (np.isfinite(v) and v <= alpha) else "hi"] = e_
            log(f"bisection round {rnd + 1}/{REFINE}: {len(mids)} gates")
        moved = [n_ for n_, b in br.items() if b["lo"] != b["eta_pass"]]
        if moved:
            sweep([lane_cls(by_name[n_], [br[n_]["lo"]]) for n_ in moved], lambda n_, e_: "ref")
        for g in gates:
            e_op, feasible = chosen[g.name]
            if g.name in moved:
                key, eta_final = "ref", br[g.name]["lo"]
            else:
                key, eta_final = f"q{etas[g.name].index(e_op):02d}", e_op
            for k in COUNT_KEYS:
                store[f"{g.name}|op|{k}"] = store[f"{g.name}|{key}|{k}"]
            for k, v in keep_op[(g.name, key)].items():
                store[f"{g.name}|op|{k}" if k == "loss_sum" else f"{g.name}|{k}"] = np.asarray(v, np.float64)
            op_rows.append({"gate": g.name, "eta": float(eta_final), "kind": "ref" if key == "ref" else "quantile",
                            "q_index": -1 if key == "ref" else int(key[1:]), "feasible_on_id_val": feasible,
                            "candidates": len(etas[g.name]), "eta_candidate": float(e_op),
                            "next_above_passes": (g.name in br and br[g.name]["next_above"] != br[g.name]["eta_fail"])})
            log(f"{g.name}: {len(etas[g.name])} candidates; operating {key} eta {eta_final:.6g} "
                f"({'feasible' if feasible else 'INFEASIBLE'} on ID val{'; refined' if key == 'ref' else ''})")
        return etas, br

    # ------------------------------------------------------------------ shared mode
    if args.mode == "shared":
        lanes = [FixedLane(AlwaysGate(False), "always_safe"), FixedLane(AlwaysGate(True), "always_ai"),
                 FixedLane(OracleGate(info["grids"]["loss"], lab0.mcs_min, lab0.margin), "oracle_gate")]
        res, lab_r = run_lanes(batch, info, prop, lanes, device)
        for ln, rr in zip(lanes, res):
            mm = counts(rr[0], lab=lab_r)
            for k in COUNT_KEYS:
                store[f"{ln.name}|op|{k}"] = np.asarray(mm[k], np.float64)
            store[f"{ln.name}|op|loss_sum"] = es.loss_sum(info, batch, rr[0], lab_r, WARM)
            record_rows(ln.name, "reference", -1, np.nan, np.nan, mm)
        a_val = aggregate({k: store[f"always_safe|op|{k}"] for k in COUNT_KEYS}, idval)["viol_exec"]
        if args.alpha is None and a_val != alpha:
            raise SystemExit(f"OLLA's ID-val violation rate {a_val!r} differs from {m['alpha_file']} ({alpha!r}) -> stop (A2.5)")
        log(f"references done; OLLA's ID-val violation rate {a_val!r} equals alpha")
        pc = os.path.join(m["out"], "eval", "policy_check", "validated.txt")
        if args.root is not None:                                # tests only: every policy
            validated = list(POLICIES)
        elif os.path.exists(pc):
            validated = [ln.strip() for ln in open(pc) if ln.strip()]
        else:
            raise SystemExit(f"{pc} missing: the classical rows must be validated before use (A2.12) -> stop")
        from src.proposer.classical import make_policy
        for pname in POLICIES:
            if pname not in validated:
                log(f"classical row {pname}: not validated (A2.12) -> left out")
                continue
            pol = make_policy(pname, ol0, int(batch.num_re))
            r = run_lanes(batch, info, pol, [FixedLane(AlwaysGate(True), pname)], device)[0][0][0]
            mm = counts(r)
            for k in COUNT_KEYS:
                store[f"{pname}|op|{k}"] = np.asarray(mm[k], np.float64)
            store[f"{pname}|op|loss_sum"] = es.loss_sum(info, batch, r, lab0, WARM)
            record_rows(pname, "reference", -1, np.nan, np.nan, mm)
            log(f"classical row {pname} done")
        # the behaviour roll-out, once (A2.6: identical steps for every gate)
        rec = RecorderLane(AlwaysGate(False), BEHAVIOUR_P, BEHAVIOUR_SEED)
        r = run_lanes(batch, info, prop, [rec], device, seed=BEHAVIOUR_SEED)[0][0][0]
        beh = {"episode_id": ids, "features": np.asarray(r["features"], np.float32), "u_ai": np.asarray(r["u_ai"], np.int16),
               "u_safe": np.asarray(r["u_safe"], np.int16), "conf": np.asarray(r["ai_est_db"], np.float32),
               "kappa": np.asarray(r["kappa"], bool), "viol": np.asarray(step_labels(batch, info, r, lab0)["viol"], bool)}
        np.savez_compressed(os.path.join(out, "behaviour.npz"), **beh)
        log("behaviour roll-out stored")
        tf = [make_gate(s, prop, device) for s in TRAINING_FREE]
        risks = {g.name: replay_risk(g, beh, B) for g in tf}
        for g in tf:
            g.prop = prop                                        # back to the live proposer for the closed loop
        etas, br = protocol(tf, risks, calibrate=False, temps=None)
        gate_specs = list(TRAINING_FREE)
    # ------------------------------------------------------------------ tag mode
    else:
        bz = np.load(os.path.join(shared_dir, "behaviour.npz"))
        pos = {e: i for i, e in enumerate(bz["episode_id"])}
        sel = np.array([pos.get(e, -1) for e in ids])
        if (sel < 0).any() or not (np.diff(sel) > 0).all():
            raise SystemExit("the stored behaviour roll-out lacks episodes of this tag or lists them in another order -> stop (V5 log 17)")
        if args.group == "h1" and len(sel) != len(bz["episode_id"]):
            raise SystemExit("an h1 tag must cover every episode of the shared roll-outs -> stop (V5 log 17)")
        beh = {k: bz[k][sel] for k in ("features", "u_ai", "u_safe", "conf", "viol")}   # the ablation group: its families' rows (A2.6)
        k = int(args.tag[1:])
        if args.gates is not None:
            gate_specs = list(args.gates)
        else:
            counts_of = dict(lv["gates"]) if args.group == "h1" else dict(lv.get("ablations") or {})
            gate_specs = [f"{t}={os.path.join(lv['gates_dir'], f'{t}_s{k}', 'gate.pt')}" for t, n in counts_of.items() if k < int(n)]
        gates = []
        for spec in gate_specs:
            path = spec.split("=", 1)[1]
            c = torch.load(path, map_location="cpu", weights_only=False)
            if os.path.normpath(c["proposer"]) != os.path.normpath(prop_path):
                raise SystemExit(f"{path} was trained with proposer {c['proposer']}, not {prop_path} -> stop (E11)")
            gates.append(make_gate(spec, prop, device))
        risks = {g.name: replay_risk(g, beh, B) for g in gates}
        y = beh["viol"][:, WARM:]
        temps = {}
        for g in gates:
            g.prop = prop
            p = risks[g.name][:, WARM:]
            pr = np.clip(p, 1e-6, 1 - 1e-6)
            store[f"{g.name}|rec|ll_sum"] = -(np.where(y, np.log(pr), np.log1p(-pr))).sum(1)
            store[f"{g.name}|rec|brier_sum"] = ((pr - y) ** 2).sum(1)
            store[f"{g.name}|rec|n_lab"] = np.full(B, y.shape[1], np.float64)
            T = es.fit_temperature(p[idval], y[idval])
            temps[g.name] = T
            store[f"{g.name}|T"] = np.array([T])
            for sname, pp in (("c", p), ("ts_c", es.scale(p, T))):
                for kk, v in es.calib(pp, y, np.ones_like(y), BINS).items():
                    store[f"{g.name}|cal_{sname}|{kk}"] = np.asarray(v, np.float64)
        log(f"{len(gates)} gates: behaviour risks replayed, E3 and set c done; T = "
            + ", ".join(f"{n_} {t_:.3f}" for n_, t_ in temps.items()))
        etas, br = protocol(gates, risks, calibrate=True, temps=temps)

    # ------------------------------------------------------------------ files
    pd.DataFrame(rows).to_csv(os.path.join(out, "sweep.csv"), index=False)
    pd.DataFrame(op_rows).to_csv(os.path.join(out, "operating.csv"), index=False)
    np.savez_compressed(os.path.join(out, "episodes.npz"), **store)
    code = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    gate_files = {s.split("=", 1)[0]: {"path": s.split("=", 1)[1], "sha256": sha256(s.split("=", 1)[1])} for s in gate_specs if "=" in s}
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    json.dump({"level": args.level, "mode": args.mode, "tag": args.tag, "group": args.group, "alpha": alpha,
               "alpha_file": m["alpha_file"], "proposer": prop_path, "proposer_sha256": sha256(prop_path), "gates": gate_files,
               "quantiles": list(QUANTILES), "candidates": {k_: v_ for k_, v_ in etas.items()}, "brackets": br,
               "refine_rounds": REFINE, "warmup": WARM, "bins": BINS, "behaviour": {"p": BEHAVIOUR_P, "seed": BEHAVIOUR_SEED},
               "max_copies": args.max_copies, "deterministic": bool(args.deterministic), "root": root,
               "families": fams, "episodes": int(B), "code_version": code, "elapsed_s": round(time.time() - t0),
               "peak_gpu_gb": round(peak, 2)}, open(os.path.join(out, "meta.json"), "w"), indent=1, default=str)
    log(f"done: {len(rows)} sweep rows, {len(store)} arrays; peak GPU {peak:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
