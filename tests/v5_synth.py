"""A synthetic evaluation tree in the exact file format of scripts/v5_eval.py, for the tests of scripts/v5_analysis.py
(A2.15 item 4; V5 log 16.5). Constructed effects, so the verdicts are known before the analysis runs:

  ID (and mild):  SE  current_only 1.180 < trust_d2 1.190 < trust_d4 1.1975 < trust_d16 1.1995 < trust_d256 1.200
                  E2 risk level 0.100 / 0.090 / 0.0815 / 0.0805 / 0.080; E3 0.300 / 0.270 / 0.2525 / 0.2505 / 0.250
                  -> shares (E1, E2, E3) about 0.975 at d = 16, 0.875-0.95 at d = 4, 0.5 at d = 2; S(4) = 0.003, S(2) = 0.0125;
                  V = 0 -> with the sequence 16, 4, 2: d* = 4, H1 supported
  hard:           the E1 memory benefit is negative (unpowered, left out under the secondary rule); E2 share at d = 16 is 0.33
                  -> d* none, not supported, testable E2 and E3
  f_cqi:          the no-memory gate slightly better than the reference on every endpoint: no memory benefit -> untestable
  H2: always-AI Viol_trust 0.25, trust_d16 0.131 -> relative reduction 0.476 (>= 0.25), R4 ratio 1.908
  H3: retention (1.1995 - 0.80) / (1.25 - 0.80) = 0.888 (>= 0.5)
  H4: loss advantage of trust_d16 above both competitors in mild, below the MCS-excess rule in hard -> not supported;
      the MCS-excess rule is the feasible heuristic with the highest ID-val SE
Counts are floats (the files store float64); episode effects are shared by every gate (paired), seed effects are small.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

COUNT_KEYS = ("n", "se_sum", "ack_sum", "trust", "viol_trust", "viol_exec", "tp", "fp", "fn", "se_oracle_sum")
FAMS = {"id": ("val", "test"), "mild": ("val", "test"), "hard": ("val", "test"), "f_cqi": ("test",)}
N_EP = {"val": 30, "test": 40}
PER_TILE = 4
N_OPP, N_LAB, BINS = 1000.0, 900.0, 15
COV = 0.40 + 0.04 * np.arange(15)                           # coverage of the 15 candidates
ETAS = np.linspace(0.05, 0.6, 15)
ALPHA = 0.131

# (SE at the operating point, E2 risk level, E3 log-loss) per learned type and family
PROFILE = {
    "id": {"current_only": (1.180, 0.100, 0.300), "trust_d2": (1.190, 0.090, 0.270), "trust_d4": (1.1975, 0.0815, 0.2525),
           "trust_d16": (1.1995, 0.0805, 0.2505), "trust_d256": (1.200, 0.080, 0.250), "safety_mlp": (1.170, 0.110, 0.320),
           "no_harq_d16": (1.150, 0.120, 0.350)},
    "hard": {"current_only": (1.000, 0.150, 0.400), "trust_d2": (0.995, 0.148, 0.395), "trust_d4": (0.992, 0.145, 0.390),
             "trust_d16": (0.991, 0.140, 0.385), "trust_d256": (0.990, 0.120, 0.300), "safety_mlp": (0.980, 0.16, 0.42),
             "no_harq_d16": (0.97, 0.17, 0.45)},
    "f_cqi": {**{g: (1.10, 0.10, 0.30) for g in ("trust_d2", "trust_d4", "trust_d16", "trust_d256", "safety_mlp", "no_harq_d16")},
              "current_only": (1.105, 0.095, 0.29)},          # the no-memory gate is better: no memory benefit
}
PROFILE["mild"] = dict(PROFILE["id"])
# stage-one loss per opportunity (H4) per gate and family
LOSS = {"id": {"always_safe": 1.0, "always_ai": 0.9, "oracle_gate": 0.5, "confidence": 0.80, "heuristic_excess": 0.75,
               "heuristic_nack": 0.85, "heuristic_offset": 0.9},
        "mild": {"always_safe": 1.0, "always_ai": 0.9, "oracle_gate": 0.5, "confidence": 0.80, "heuristic_excess": 0.75,
                 "heuristic_nack": 0.85, "heuristic_offset": 0.9},
        "hard": {"always_safe": 1.0, "always_ai": 1.1, "oracle_gate": 0.6, "confidence": 0.95, "heuristic_excess": 0.80,
                 "heuristic_nack": 0.90, "heuristic_offset": 0.95},
        "f_cqi": {"always_safe": 1.0, "always_ai": 1.0, "oracle_gate": 0.5, "confidence": 0.9, "heuristic_excess": 0.9,
                  "heuristic_nack": 0.9, "heuristic_offset": 0.9}}
LEARNED_LOSS = {"id": 0.70, "mild": 0.70, "hard": 0.85, "f_cqi": 0.9}
# seed-free rows: (SE, trust rate, Viol_trust, feasible on ID val)
SEEDFREE = {"always_safe": (0.80, 0.0, np.nan, None), "always_ai": (1.25, 1.0, 0.25, None), "oracle_gate": (1.30, 0.8, 0.0, None),
            "confidence": (1.00, 0.6, 0.249, False), "heuristic_excess": (1.05, 0.5, 0.125, True),
            "heuristic_nack": (0.95, 0.4, 0.120, True), "heuristic_offset": (0.90, 0.5, 0.200, False)}


def episodes():
    rows = []
    for fi, (f, splits) in enumerate(FAMS.items()):
        for si, sp in enumerate(splits):
            for i in range(N_EP[sp]):
                rows.append({"episode_id": f"synth_{f}_{sp}_{i:04d}", "family": f, "split": sp,
                             "tile_x": i // PER_TILE, "tile_y": 100 * fi + si})
    return pd.DataFrame(rows)


def _counts(se, tr, vt, loss, ep):
    """Per-episode counts at one operating point: SE se (+ episode effect), trust rate tr, Viol_trust vt."""
    B = len(ep)
    n = np.full(B, N_OPP)
    trust = n * tr
    out = {"n": n, "se_sum": n * (se + ep), "ack_sum": n * 0.9, "trust": trust,
           "viol_trust": trust * (0.0 if not np.isfinite(vt) else vt), "viol_exec": n * 0.1,
           "tp": trust * 0.8, "fp": trust * 0.2, "fn": n * 0.05, "se_oracle_sum": n * 1.4}
    return out, n * loss


def make_tree(root, seeds=4, safety_seeds=2, abl_seeds=3, zero_trust_seed=None, bad=None):
    """Write <root>/eval/L2/{shared, s<k>, abl_s<k>}, <root>/episodes.csv (record D1) and <root>/manifest.yaml.
    zero_trust_seed: (type, seed) whose operating point never trusts (an undefined Viol_trust).
    bad: 'order' (a tag lists its episodes in another order), 'q16' (16 candidate arrays), 'd1' (an episode missing from D1)."""
    rng = np.random.default_rng(11)
    ep = episodes()
    B = len(ep)
    fam, split = ep.family.to_numpy().astype(str), ep.split.to_numpy().astype(str)   # numpy string arrays, as v5_eval writes
    ep_se = rng.normal(0, 0.02, B)                             # shared by every gate (paired)
    ep_risk = rng.normal(0, 0.05, B)
    ev = os.path.join(root, "eval", "L2")
    ids = ep.episode_id.to_numpy().astype(str)

    def famvec(fn):
        return np.array([fn(f) for f in fam])

    # ---------------- shared
    store = {"episode_id": ids, "family": fam, "split": split}
    op_rows, sweep, cands = [], [], {}
    for g, (se, tr, vt, feas) in SEEDFREE.items():
        loss = famvec(lambda f: LOSS[f][g])
        c, ls = _counts(se, tr, vt, 0.0, ep_se)
        c = {k: v for k, v in c.items()}
        for k in COUNT_KEYS:
            store[f"{g}|op|{k}"] = c[k]
        store[f"{g}|op|loss_sum"] = N_OPP * loss
        if feas is not None:                                   # training-free gate: candidates and the operating row
            cands[g] = ETAS.tolist()
            for j in range(15):
                cj, _ = _counts(se - 0.2 * (1 - COV[j]), COV[j], vt * (0.5 + COV[j]), 0.0, ep_se)
                for k in COUNT_KEYS:
                    store[f"{g}|q{j:02d}|{k}"] = cj[k]
                for f, sps in FAMS.items():
                    for sp in sps:
                        sweep.append({"gate": g, "kind": "quantile", "q_index": j, "eta": ETAS[j], "quantile": np.nan,
                                      "family": f, "split": sp, "se": se - 0.2 * (1 - COV[j]), "viol_trust": vt * (0.5 + COV[j])})
            op_rows.append({"gate": g, "eta": ETAS[7], "kind": "quantile", "q_index": 7, "feasible_on_id_val": feas,
                            "candidates": 15, "eta_candidate": ETAS[7], "next_above_passes": False})
            for r in sweep:                                    # the operating candidate's rows carry the profile values
                if r["gate"] == g and r["q_index"] == 7:
                    r["se"], r["viol_trust"] = se, vt
    os.makedirs(os.path.join(ev, "shared"), exist_ok=True)
    np.savez_compressed(os.path.join(ev, "shared", "episodes.npz"), **store)
    pd.DataFrame(op_rows).to_csv(os.path.join(ev, "shared", "operating.csv"), index=False)
    pd.DataFrame(sweep).to_csv(os.path.join(ev, "shared", "sweep.csv"), index=False)
    json.dump({"candidates": cands}, open(os.path.join(ev, "shared", "meta.json"), "w"))

    # ---------------- learned gates
    def gate_arrays(g, s, sel):
        e_se, e_r, e_3, e_v = (rng.normal(0, sd) for sd in (0.0002, 0.0001, 0.0002, 0.0003))
        se = famvec(lambda f: PROFILE[f][g][0])[sel] + e_se
        r2 = famvec(lambda f: PROFILE[f][g][1])[sel] + e_r
        e3 = famvec(lambda f: PROFILE[f][g][2])[sel] + e_3
        loss = famvec(lambda f: LEARNED_LOSS[f])[sel] + (0.0 if g == "trust_d16" else 0.01)
        tr = 0.0 if zero_trust_seed == (g, s) else 0.7
        c, _ = _counts(0.0, tr, ALPHA + e_v, 0.0, se + ep_se[sel])
        z = {f"{g}|op|{k}": c[k] for k in COUNT_KEYS}
        z[f"{g}|op|loss_sum"] = N_OPP * loss
        nq = 16 if bad == "q16" and g == "trust_d4" else 15
        cov = np.r_[COV, 0.98][:nq]
        for j in range(nq):
            risk = r2 * (0.5 + cov[j]) * (1 + ep_risk[sel])
            cj, _ = _counts(0.0, cov[j], 0.0, 0.0, se - 0.2 * (1 - cov[j]) + ep_se[sel])
            cj["viol_trust"] = cj["trust"] * risk
            for k in COUNT_KEYS:
                z[f"{g}|q{j:02d}|{k}"] = cj[k]
        kind = "ref" if g == "trust_d16" else "quantile"
        if kind == "ref":                                      # a refined operating threshold: arrays apart from the candidates
            for k in COUNT_KEYS:
                z[f"{g}|ref|{k}"] = z[f"{g}|op|{k}"]
        Bs = len(se)
        z[f"{g}|rec|ll_sum"] = N_LAB * (e3 + 0.01 * ep_risk[sel])
        z[f"{g}|rec|brier_sum"] = N_LAB * 0.1 * np.ones(Bs)
        z[f"{g}|rec|n_lab"] = np.full(Bs, N_LAB)
        centers = (np.arange(BINS) + 0.5) / BINS
        for cs in ("a", "b", "c", "ts_a", "ts_b", "ts_c"):
            nb = np.full((Bs, BINS), 60.0)
            z[f"{g}|cal_{cs}|n"] = nb
            z[f"{g}|cal_{cs}|p"] = nb * centers
            z[f"{g}|cal_{cs}|y"] = nb * centers * (1.0 if cs.startswith("ts_") else 0.9)
            z[f"{g}|cal_{cs}|brier"] = np.full(Bs, 90.0)
            z[f"{g}|cal_{cs}|ll"] = np.full(Bs, 270.0)
            z[f"{g}|cal_{cs}|steps"] = np.full(Bs, 900.0)
        z[f"{g}|T"] = np.array([1.2])
        row = {"gate": g, "eta": float(0.5 * (ETAS[9] + ETAS[10])) if kind == "ref" else float(ETAS[9]), "kind": kind,
               "q_index": -1 if kind == "ref" else 9, "feasible_on_id_val": True, "candidates": nq, "eta_candidate": float(ETAS[9]),
               "next_above_passes": False}
        return z, row, np.r_[ETAS, 0.65][:nq].tolist()

    main_types = {"current_only": seeds, "trust_d2": seeds, "trust_d4": seeds, "trust_d16": seeds, "trust_d256": seeds,
                  "safety_mlp": safety_seeds}
    all_sel = np.arange(B)
    abl_sel = np.flatnonzero(np.isin(fam, ["id", "mild", "hard"]))
    for sub, types, sel, n_tags in (("s", main_types, all_sel, seeds), ("abl_s", {"no_harq_d16": abl_seeds}, abl_sel, abl_seeds)):
        for k in range(n_tags):
            st_ = {"episode_id": ids[sel], "family": fam[sel], "split": split[sel]}
            rows, cmeta = [], {}
            for g, n in types.items():
                if k < n:
                    z, row, etas = gate_arrays(g, k, sel)
                    st_.update(z)
                    rows.append(row)
                    cmeta[g] = etas
            if bad == "order" and sub == "s" and k == 1:
                perm = np.r_[1, 0, np.arange(2, len(sel))]
                st_ = {key: (v[perm] if v.shape[:1] == (len(sel),) else v) for key, v in st_.items()}
            d = os.path.join(ev, f"{sub}{k}")
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(os.path.join(d, "episodes.npz"), **st_)
            pd.DataFrame(rows).to_csv(os.path.join(d, "operating.csv"), index=False)
            json.dump({"candidates": cmeta}, open(os.path.join(d, "meta.json"), "w"))

    # ---------------- record D1 and the manifest
    d1 = ep.copy()
    d1["selected"] = True
    extra = pd.DataFrame([{"episode_id": "synth_id_test_0000", "family": "id", "split": "test", "tile_x": 99, "tile_y": 99, "selected": False},
                          {"episode_id": "synth_unused", "family": "id", "split": "test", "tile_x": 98, "tile_y": 98, "selected": False}])
    d1 = pd.concat([d1, extra], ignore_index=True)
    if bad == "d1":
        d1 = d1[d1.episode_id != "synth_hard_test_0003"]
    d1.to_csv(os.path.join(root, "episodes.csv"), index=False)
    man = os.path.join(root, "manifest.yaml")
    with open(man, "w", newline="\n") as fh:
        fh.write(f"""out: {root}/out
alpha_file: {root}/alpha.txt
data:
  families: [id, mild, hard, f_cqi]
  ablation_families: [id, mild, hard]
levels:
  L2:
    eval_dir: {ev}
    gates: {{current_only: {seeds}, trust_d2: {seeds}, trust_d4: {seeds}, trust_d16: {seeds}, trust_d256: {seeds}, safety_mlp: {safety_seeds}}}
    ablations: {{no_harq_d16: {abl_seeds}}}
h1:
  reference: trust_d256
  anchor: current_only
  sequence: [16, 4, 2]
  share_min: 0.8
  s_max: 0.01
  v_max: 0.01
  primary_level: L2
gate_h2_h3_h4: trust_d16
rule1_min_relative_reduction: 0.25
rule2_min_retention: 0.5
bootstrap: {{resamples: 200, unit: start_tile, seed_level: true}}
""")
    return man
