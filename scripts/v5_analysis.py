#!/usr/bin/env python
"""The confirmatory study's analysis (plan amendment A2.7-A2.11, A2.14, A2.17 R4; design V5 log sections 16-17).

Reads only the evaluation files of one proposer level (runs/v5/eval/L<level>/{shared, s<k>, abl_s<k>}/episodes.npz,
operating.csv, sweep.csv, meta.json) and record D1 (runs/v5/data/episodes.csv: the start tile of every episode, joined by
episode id). Writes the tables to runs/v5/analysis/L<level>/ and the bootstrap records (D3) to
runs/v5/eval/L<level>/records/. Every statistic comes from src.eval.v5_stats (unit-tested).

Statistics (A2.9). One weight matrix per family's split: row 0 counts every episode once (the point estimate), rows
1..R are the bootstrap draws: the start tiles of the split drawn with replacement, all episodes of a drawn tile, the same
draw for every gate (paired). Training seeds: one count matrix per gate type (row 0: every seed once; rows 1..R: S seeds
drawn with replacement), drawn independently per type and shared by every metric and family of a resample (so changes
from ID are paired over seeds). A metric of a resample is the count-weighted mean over the drawn seeds of the per-seed
value on the drawn episodes; an undefined per-seed value (no denominator) is NaN, left out and counted. The
ratios R, retention and relative reduction are formed inside each resample. Decisions on one-sided 95 % bounds (5th /
95th percentile of rows 1..R), tables with two-sided 95 % intervals. The episode bootstrap (episodes as units, the same
seed draws) is the sensitivity of every decision; where it disagrees, the tile result decides.

Sensitivity --paired-seeds (V5 log 68; not the registered analysis): seed k of every H1 type is the
same training seed, trained on the same behaviour roll-outs, so every H1 type takes the anchor's registered seed draw;
all other draws stay the registered ones. It writes only to an explicit --out and --records.

Random numbers (written to records/bootstrap.json): numpy default_rng(--seed); first the seed counts of every learned
type (sorted names), then for each test family in the manifest's order the tile counts and the episode counts, then the
tile counts of ID val (the upper-bound rule).

Outputs (analysis/L<level>/):
  main.csv      every gate and reference on every family at the operating point: SE, Viol_trust, trust rate, fallback
                rate, gain retention, BLER, violation rate of executed actions, precision, recall, stage-one loss and
                loss advantage over OLLA, with 95 % intervals (plan 10.2-10.4, A2.7); seeds and seeds feasible on ID val
  shift.csv     the change from ID of every metric on every other family (paired over seeds)
  per_seed.csv  per learned gate, seed and family: the point values (seeds as distributions)
  h2h3.csv      rule 1 / H2 and rule 2 / H3 on ID test (A2.8), tile and episode bootstrap, with R4 (A2.17)
  h1.csv        H1 per family and size (A2.8): R_E1..R_E3 with q05, S with q95 (fixed full-split OLLA scale),
                V with q95, the pass of each condition (V5 log 17), pass at the shares 0.8 / 0.7 / 0.9; tile and
                episode bootstrap; h1_memory.csv the memory benefit and power per family
  h4.csv        H4 (A2.8): level A_f(g) - A_f(c) and degradation (change from ID) for the trust state d = 16 and every
                learned gate, both competitors, every family; h4_factor.csv the factor reading
  ub.csv        the upper-bound rule (A2.11): per gate and family its results next to the primary rule's; ub_seed.csv the
                chosen candidate per gate and seed
  cal.csv       calibration (A2.10): ECE (15 bins), MCE, Brier score, log-loss per learned gate, family and step set (a: all
                steps of the gate's own closed loop at its operating point; b: its trusted steps; c: the behaviour roll-out;
                ts_*: after temperature scaling); reliability.csv the pooled bins; temperature.csv T per gate
  abl.csv       the ablation table (V5 log 17): per ablation and family the main metrics, E2 and E3, and the
                difference from the full trust state of the same d (independent seeds)
  nan.csv       undefined values per family, gate and metric (V5 log 17)
  summary.json  verdicts (tile; episode bootstrap and agreement), settings, checks, code version

  python scripts/v5_analysis.py --level L2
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.eval import v5_stats as st  # noqa: E402

COUNT_KEYS = ("n", "se_sum", "ack_sum", "trust", "viol_trust", "viol_exec", "tp", "fp", "fn", "se_oracle_sum")
OP_KEYS = COUNT_KEYS + ("loss_sum",)
CAND_KEYS = ("n", "se_sum", "trust", "viol_trust")          # what E2 and the upper-bound rule read from a candidate
CAL_KEYS = ("n", "p", "y", "brier", "ll", "steps")
REFS = ("always_safe", "always_ai", "oracle_gate")
POLICIES = ("salad", "salad_cqi", "lts", "lts_v")
TRAINING_FREE = ("confidence", "heuristic_excess", "heuristic_nack", "heuristic_offset")
HEURISTICS = ("heuristic_excess", "heuristic_nack", "heuristic_offset")
CAL_SETS = ("a", "b", "c", "ts_a", "ts_b", "ts_c")
ABLATION_PREFIXES = ("no_harq_", "no_olla_", "no_safe_state_", "no_meta_")
SINGLE_FACTOR = ("f_delay", "f_cqi", "f_mobility", "f_load")
A2_SEQUENCE = [128, 64, 48, 32, 24, 20, 16, 12, 8, 4, 2]
METRICS = ("se", "viol_trust", "trust_rate", "fallback", "retention", "bler", "viol_exec", "precision", "recall", "loss", "loss_adv")
KINDS = ("tile", "episode")
T_RANGE = (float(np.exp(-3.0)), float(np.exp(3.0)))         # eval_shift.fit_temperature searches log T in [-3, 3]
P_CLIP = 1e-6                                               # eval_shift.scale clips p to [1e-6, 1 - 1e-6]


# ====================================================================== core (pure functions; tests feed them directly)
class Ctx:
    """One family's split under one bootstrap kind: its episodes (base, indices into the shared order) and the weights
    W [R + 1, len(base)]: row 0 every episode once (the point), rows 1..R the drawn unit counts of each episode's unit."""

    def __init__(self, base, uidx, counts, unit_keys):
        self.base = np.asarray(base, np.int64)
        self.uidx = np.asarray(uidx, np.int64)
        self.counts = np.asarray(counts)
        self.unit_keys = list(unit_keys)
        self.W = np.vstack([np.ones((1, len(self.base))), self.counts[:, self.uidx]]).astype(np.float64)


def seed_counts(S, draws):
    """Seed count matrix [R + 1, S]: row 0 every seed once (the point), then the draws [R, S]."""
    return np.vstack([np.ones((1, S)), np.asarray(draws, np.float64)])


def fam_sums(a, ctx):
    """Per-seed sums over the family's episodes for the point and every resample: a [S, B] -> [S, R+1]; [S, B, K] -> [S, R+1, K]."""
    x = np.asarray(a, np.float64)[:, ctx.base]
    return x @ ctx.W.T if x.ndim == 2 else np.einsum("snk,rn->srk", x, ctx.W)


def per_seed(S_, ratio=st.ratio):
    """Per-seed metric values [S, R+1] from summed counts; only the metrics whose counts are present."""
    has = lambda *ks: all(k in S_ for k in ks)  # noqa: E731
    out = {}
    if has("se_sum", "n"):
        out["se"] = ratio(S_["se_sum"], S_["n"])
    if has("viol_trust", "trust"):
        out["viol_trust"] = ratio(S_["viol_trust"], S_["trust"])
    if has("trust", "n"):
        out["trust_rate"] = ratio(S_["trust"], S_["n"])
        out["fallback"] = 1.0 - out["trust_rate"]
    if has("ack_sum", "n"):
        out["bler"] = 1.0 - ratio(S_["ack_sum"], S_["n"])
    if has("viol_exec", "n"):
        out["viol_exec"] = ratio(S_["viol_exec"], S_["n"])
    if has("tp", "fp"):
        out["precision"] = ratio(S_["tp"], S_["tp"] + S_["fp"])
    if has("tp", "fn"):
        out["recall"] = ratio(S_["tp"], S_["tp"] + S_["fn"])
    if has("loss_sum", "n"):
        out["loss"] = ratio(S_["loss_sum"], S_["n"])
    return out


def bundle(arrs, ctx, C, ratio=st.ratio):
    """Seed-averaged metrics of one gate on one family: ({metric: [R+1]}, {metric: undefined drawn seeds [R+1]},
    {metric: per-seed point values [S]})."""
    ps = per_seed({k: fam_sums(v, ctx) for k, v in arrs.items()}, ratio)
    vals, und = {}, {}
    for k, v in ps.items():
        vals[k], und[k] = st.seed_avg(v, C)
    return vals, und, {k: v[:, 0] for k, v in ps.items()}


def add_reference_ratios(vals, safe, ai):
    """Gain retention (plan Eq. 24) and the loss advantage over OLLA (A2.8 H4), from the seed means inside each resample."""
    if "se" in vals:
        vals["retention"] = st.retention(vals["se"], safe["se"], ai["se"])
    if "loss" in vals:
        vals["loss_adv"] = safe["loss"] - vals["loss"]
    return vals


def e2_values(cands, ctx, C, ai_risk, ratio=st.ratio, max_points=15):
    """E2 (A2.8): per seed and resample the normalised AURC over coverage [0.5, 1] of the seed's candidates, closed by
    always-AI (ai_risk [R+1]); then the seed average. cands: per seed {n, trust, viol_trust: [Q, B]}, the 15 quantile
    candidates only (max_points = 15). A point without trust has no risk and is left out."""
    R1 = ctx.W.shape[0]
    e2 = np.full((len(cands), R1), np.nan)
    for s, c in enumerate(cands):
        if max_points is not None:
            assert c["n"].shape[0] <= max_points, f"E2 takes at most {max_points} points"
        Sq = {k: np.asarray(c[k], np.float64)[:, ctx.base] @ ctx.W.T for k in ("n", "trust", "viol_trust")}
        cov, risk = ratio(Sq["trust"], Sq["n"]), ratio(Sq["viol_trust"], Sq["trust"])
        e2[s] = [st.aurc(cov[:, r], risk[:, r], ai_risk[r]) for r in range(R1)]
    return st.seed_avg(e2, C)


def e3_values(e3, ctx, C):
    """E3 (A2.8): behaviour-roll-out log-loss per labelled step, per seed, then the seed average."""
    S_ = {k: fam_sums(v, ctx) for k, v in e3.items()}
    return st.seed_avg(st.ratio(S_["ll_sum"], S_["n_lab"]), C)


def calib_stats(S_):
    """Per-seed calibration from summed bins (n, p, y: [S, R+1, K]; brier, ll, steps: [S, R+1]): ECE (bin-count weighted
    |mean p - mean y|, the development definition), MCE (the largest gap over non-empty bins), Brier and log-loss per step."""
    n, p, y = S_["n"], S_["p"], S_["y"]
    gap = np.abs(p - y)
    ece = st.ratio(gap.sum(-1), n.sum(-1))
    per_bin = np.where(n > 0, gap / np.where(n > 0, n, 1.0), -np.inf)
    mce = per_bin.max(-1)
    mce = np.where(np.isfinite(mce), mce, np.nan)
    return {"ece": ece, "mce": mce, "brier": st.ratio(S_["brier"], S_["steps"]), "logloss": st.ratio(S_["ll"], S_["steps"])}


def q05(x):
    return st._pct(np.asarray(x)[1:], 5)


def q95(x):
    return st._pct(np.asarray(x)[1:], 95)


def ci(x):
    return st.interval(np.asarray(x)[1:])


def h1_rule(X, seq, ref, anchor, se_scale, share_min, s_max, v_max, deciding=("E1", "E2", "E3"), drop_unpowered=True,
            sens=(0.7, 0.9), extra=()):
    """A2.8 on one family. X[type] = {E1, E2, E3, SE, VT: [R+1]} (row 0 the point) for anchor, ref and trust_d<d>.
    deciding: the endpoints of the rule; drop_unpowered: an endpoint whose memory benefit fails the power condition is left
    out (A2.8 secondary families) instead of making the family untestable (A2.8 primary: drop_unpowered False). s_max /
    v_max None drop that condition (development regression only). extra: sizes reported but outside the sequence.
    Returns (rows, d*, {share: d*}, testable, powered, memory)."""
    M = {e: X[anchor][e] - X[ref][e] for e in ("E1", "E2", "E3")}
    powered = {e: st.powered(M[e][1:]) for e in M}
    if drop_unpowered:
        testable = [e for e in deciding if powered[e]]
    else:
        testable = list(deciding) if all(powered[e] for e in deciding) else []
    shares = (share_min,) + tuple(sens)
    passes = {thr: {} for thr in shares}
    rows = []
    for d in list(seq) + list(extra):
        t = f"trust_d{d}"
        R = {e: st.share(X[anchor][e], X[t][e], X[ref][e]) for e in ("E1", "E2", "E3")}
        S_ = (X[ref]["SE"] - X[t]["SE"]) / se_scale
        V_ = X[t]["VT"] - X[ref]["VT"]
        res = {thr: st.h1_pass({e: R[e][1:] for e in R}, S_[1:], V_[1:], testable, thr, s_max, v_max) for thr in shares}
        det = res[share_min][1]
        for thr in shares:
            passes[thr][d] = bool(res[thr][0])
        rows.append({"d": d, **{f"R_{e}": float(R[e][0]) for e in R}, **{f"R_{e}_q05": det["q05"][e] for e in R},
                     **{f"pass_{e}": bool(det["q05"][e] >= share_min) for e in R},
                     "S": float(S_[0]), "S_q95": det["S_q95"], "pass_S": bool(det["S_q95"] <= s_max) if s_max is not None else None,
                     "V": float(V_[0]), "V_q95": det["V_q95"], "pass_V": bool(det["V_q95"] <= v_max) if v_max is not None else None,
                     "pass": res[share_min][0], **{f"pass_share_{thr}": res[thr][0] for thr in sens},
                     "testable": ",".join(testable), **{f"nan_{k}": v for k, v in det["nan_draws"].items()}})
    dstar, walked = st.walk(seq, passes[share_min])
    ins = {d: i for d, _, i in walked}
    for r in rows:
        r["in_sequence"] = ins.get(r["d"], False)
    dsens = {thr: st.walk(seq, passes[thr])[0] for thr in sens}
    memory = {e: {"point": float(M[e][0]), "q05": q05(M[e]), "powered": powered[e]} for e in M}
    return rows, dstar, dsens, testable, powered, memory


def h1_verdict(dstar, testable):
    if not testable:
        return "untestable"
    return "supported" if (dstar is not None and dstar <= 16) else "not supported"


def rules_12(V, g16, alpha, rr_min, ret_min):
    """Rule 1 / H2 and rule 2 / H3 on one family (A2.8), with R4 (A2.17). V[gate][metric] = [R+1]."""
    ai, g, safe = V["always_ai"], V[g16], V["always_safe"]
    rr = st.relative_reduction(ai["viol_trust"], g["viol_trust"])
    ret = st.retention(g["se"], safe["se"], ai["se"])
    r1 = {"rule": "1 / H2", "gate": g16, "statistic": "relative reduction of Viol_trust against always-AI", "point": float(rr[0]),
          "q05": q05(rr), "lo": ci(rr)[0], "hi": ci(rr)[1], "threshold": rr_min,
          "R4_viol_ai_over_alpha": float(ai["viol_trust"][0] / alpha), "R4_reduction_implied_by_alpha": float(1.0 - alpha / ai["viol_trust"][0]),
          "undefined_resamples": int(np.isnan(rr[1:]).sum())}
    r1["supported"] = bool(np.isfinite(r1["q05"]) and r1["q05"] >= rr_min)
    r2 = {"rule": "2 / H3", "gate": g16, "statistic": "gain retention (SE - SE_OLLA) / (SE_AI - SE_OLLA)", "point": float(ret[0]),
          "q05": q05(ret), "lo": ci(ret)[0], "hi": ci(ret)[1], "threshold": ret_min, "undefined_resamples": int(np.isnan(ret[1:]).sum())}
    r2["supported"] = bool(np.isfinite(r2["q05"]) and r2["q05"] >= ret_min)
    return r1, r2


def h4_family(Vf, Vid, g, comp):
    """A_f(g) - A_f(c) (level) and its change from ID (degradation), from the loss advantages [R+1] (A2.8; M6 log 3.5)."""
    lvl = Vf[g]["loss_adv"] - Vf[comp]["loss_adv"]
    row = {"gate": g, "competitor": comp, "level": float(lvl[0]), "level_q05": q05(lvl), "level_lo": ci(lvl)[0], "level_hi": ci(lvl)[1]}
    if Vid is not None:
        dg = (Vf[g]["loss_adv"] - Vid[g]["loss_adv"]) - (Vf[comp]["loss_adv"] - Vid[comp]["loss_adv"])
        row.update({"degr": float(dg[0]), "degr_q05": q05(dg), "degr_lo": ci(dg)[0], "degr_hi": ci(dg)[1]})
    return row


# ====================================================================== loading
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class Source:
    """One gate's evaluation files: per seed (npz, row positions in the shared episode order or None, operating row, meta)."""

    def __init__(self, name, files, B):
        self.name, self.files, self.B = name, files, B
        self.S = len(files)
        sels = [f[1] for f in files]
        self.present = np.ones(B, bool)
        if sels[0] is not None:
            self.present = np.zeros(B, bool)
            self.present[sels[0]] = True
        for s in sels[1:]:
            if (s is None) != (sels[0] is None) or (s is not None and not np.array_equal(s, sels[0])):
                raise SystemExit(f"{name}: the seeds' files cover different episodes -> stop")

    def covers(self, base):
        return bool(self.present[base].all())

    def _get(self, z, sel, key):
        a = np.asarray(z[f"{self.name}|{key}"], np.float64)
        if sel is None:
            return a
        full = np.zeros((self.B,) + a.shape[1:])
        full[sel] = a
        return full

    def arr(self, key):
        return np.stack([self._get(z, sel, key) for z, sel, _, _ in self.files])

    def op(self):
        return {k: self.arr(f"op|{k}") for k in OP_KEYS}

    def candidates(self, keys=CAND_KEYS):
        """Per seed: (quantile candidates {k: [Q, B]}, refined {k: [B]} or None, candidate thresholds [Q], refined threshold or None)."""
        out = []
        for z, sel, oprow, meta in self.files:
            qs = sorted({k.split("|")[1] for k in z.files if k.startswith(self.name + "|q") and k.endswith("|n")})
            if qs != [f"q{i:02d}" for i in range(len(qs))] or not 1 <= len(qs) <= 15:
                raise SystemExit(f"{self.name}: candidate arrays {qs} are not q00 .. q<Q-1> with Q <= 15 -> stop")
            etas = [float(e) for e in meta["candidates"][self.name]]
            if len(etas) != len(qs) or etas != sorted(etas):
                raise SystemExit(f"{self.name}: {len(qs)} candidate arrays but thresholds {etas} in meta.json -> stop")
            q = {k: np.stack([self._get(z, sel, f"{qq}|{k}") for qq in qs]) for k in keys}
            ref, eta_ref = None, None
            if oprow["kind"] == "ref":
                ref = {k: self._get(z, sel, f"ref|{k}") for k in keys}
                eta_ref = float(oprow["eta"])
            elif f"{self.name}|ref|n" in z.files:
                raise SystemExit(f"{self.name}: refined arrays stored but the operating point is a candidate -> stop")
            out.append((q, ref, etas, eta_ref))
        return out


def load_eval(eval_dir, lv):
    """The shared file defines the episode order; every tag file must list the same episodes (h1 group) or a subset in
    the same order (ablation group, A2.6), matched by episode id (V5 log 17). The learned seeds present must
    equal the manifest's."""
    shp = os.path.join(eval_dir, "shared", "episodes.npz")
    sh = np.load(shp)
    ids, fam, split = sh["episode_id"], sh["family"], sh["split"]
    if len(set(ids.tolist())) != len(ids):
        raise SystemExit("duplicate episode ids in the shared file -> stop")
    B = len(ids)
    pos = {e: i for i, e in enumerate(ids)}
    op_sh = pd.read_csv(os.path.join(eval_dir, "shared", "operating.csv"))
    meta_sh = json.load(open(os.path.join(eval_dir, "shared", "meta.json")))
    used = {shp: sha256(shp)}
    src = {}
    for g in REFS + POLICIES:
        if f"{g}|op|n" in sh.files:
            src[g] = Source(g, [(sh, None, None, meta_sh)], B)
    for g in TRAINING_FREE:
        if f"{g}|op|n" in sh.files:
            src[g] = Source(g, [(sh, None, op_sh[op_sh.gate == g].iloc[0].to_dict(), meta_sh)], B)
    for r in REFS:
        if r not in src:
            raise SystemExit(f"reference {r} missing from the shared file -> stop")
    cache = {}

    def tag_file(sub, k, abl):
        p = os.path.join(eval_dir, f"{sub}{k}", "episodes.npz")
        if p not in cache:
            z = np.load(p)
            e = z["episode_id"]
            sel = np.array([pos.get(x, -1) for x in e])
            if (sel < 0).any() or not (np.diff(sel) > 0).all():
                raise SystemExit(f"{p}: episodes not in the shared file or in another order (V5 log 17) -> stop")
            if not abl and len(sel) != B:
                raise SystemExit(f"{p}: an h1 tag must cover every shared episode -> stop")
            if not (z["family"] == fam[sel]).all() or not (z["split"] == split[sel]).all():
                raise SystemExit(f"{p}: family / split labels differ from the shared file -> stop")
            op = pd.read_csv(os.path.join(os.path.dirname(p), "operating.csv"))
            meta = json.load(open(os.path.join(os.path.dirname(p), "meta.json")))
            cache[p] = (z, None if len(sel) == B else sel, op, meta)
            used[p] = sha256(p)
        return cache[p]

    want = {**{t: (int(n), False) for t, n in lv["gates"].items()}, **{t: (int(n), True) for t, n in (lv.get("ablations") or {}).items()}}
    for t, (n, abl) in want.items():
        files = []
        for k in range(n):
            z, sel, op, meta = tag_file("abl_s" if abl else "s", k, abl)
            row = op[op.gate == t]
            if len(row) != 1:
                raise SystemExit(f"{t}: seed {k} has {len(row)} operating rows -> stop")
            files.append((z, sel, row.iloc[0].to_dict(), meta))
        src[t] = Source(t, files, B)
    return ids, fam, split, src, used


def tile_units(ids, fam, episodes_csv):
    """Bootstrap unit of every evaluated episode: (family, tile x, tile y) from record D1 (selected episodes), by episode id."""
    d = pd.read_csv(episodes_csv)
    if "selected" in d.columns:
        d = d[d.selected.astype(str).str.lower() == "true"]
    if d.episode_id.duplicated().any():
        raise SystemExit(f"{episodes_csv}: duplicate selected episode ids -> stop")
    d = d.set_index("episode_id")
    missing = [e for e in ids if e not in d.index]
    if missing:
        raise SystemExit(f"{len(missing)} evaluated episodes are not selected episodes of {episodes_csv}, e.g. {missing[:3]} -> stop")
    tx, ty = d.loc[list(ids), "tile_x"].to_numpy(int), d.loc[list(ids), "tile_y"].to_numpy(int)
    units = np.empty(len(ids), dtype=object)                 # one (family, x, y) tuple per episode (np.array would make it 2-D)
    for i, (f, a, b) in enumerate(zip(fam, tx, ty)):
        units[i] = (str(f), int(a), int(b))
    return units, tx, ty


def select_heuristic(eval_dir):
    """The heuristic of H4 (A2.8) by the development rule (table_twolevel.select_heuristic, V5 log 16.3): at each heuristic's
    operating point on ID val, among the feasible ones the highest SE, ties to the lower Viol_trust; none feasible: all."""
    sw = pd.read_csv(os.path.join(eval_dir, "shared", "sweep.csv"))
    op = pd.read_csv(os.path.join(eval_dir, "shared", "operating.csv"))
    rows = []
    for g in HEURISTICS:
        o = op[op.gate == g].iloc[0]
        x = sw[(sw.gate == g) & (sw.family == "id") & (sw.split == "val")]
        x = x[x.kind == "ref"] if o["kind"] == "ref" else x[(x.kind == "quantile") & (x.q_index == int(o["q_index"]))]
        if len(x) != 1:
            raise SystemExit(f"{g}: {len(x)} ID-val sweep rows at the operating point -> stop")
        rows.append({"gate": g, "se": float(x.se.iloc[0]), "viol": float(x.viol_trust.iloc[0]), "feasible": bool(o["feasible_on_id_val"])})
    v = pd.DataFrame(rows)
    f = v[v.feasible]
    f = f if len(f) else v
    return f.sort_values(["se", "viol"], ascending=[False, True]).gate.iloc[0], rows


def nan_row(f, g, k, u, x):
    return {"family": f, "gate": g, "metric": k, "point_undefined_seeds": int(u[0]),
            "resamples_with_undefined_seeds": int((u[1:] > 0).sum()), "resamples_undefined": int(np.isnan(x[1:]).sum())}


# ====================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--boot", type=int, default=None, help="default: the manifest's resamples (2,000)")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap random seed (written to records/bootstrap.json)")
    ap.add_argument("--manifest", default=None, help="tests only")
    ap.add_argument("--episodes", default=None, help="tests only: record D1")
    ap.add_argument("--out", default=None, help="tests only")
    ap.add_argument("--records", default=None, help="tests only")
    ap.add_argument("--alpha", type=float, default=None, help="tests only")
    ap.add_argument("--paired-seeds", action="store_true",
                    help="sensitivity, not the registered analysis (V5 log 68): every H1 type takes the anchor's registered "
                         "seed draw; needs an explicit --out and --records away from the registered outputs")
    args = ap.parse_args(argv)
    import v5_paths
    production = args.manifest is None
    m = v5_paths.load(args.manifest or v5_paths.MANIFEST)
    if production and v5_paths.check_manifest(m):
        raise SystemExit(f"manifest check failed: {v5_paths.check_manifest(m)}")
    lv = m["levels"][args.level]
    eval_dir = lv["eval_dir"]
    out = args.out or os.path.join(m["out"], "analysis", args.level)
    rec_dir = args.records or os.path.join(eval_dir, "records")
    if args.paired_seeds:                    # never into any level's registered analysis or evaluation folder
        def inside(p, q):
            p, q = os.path.realpath(p), os.path.realpath(q)
            return p == q or p.startswith(q + os.sep)
        protected = [os.path.join(m["out"], "analysis")] + [lv_["eval_dir"] for lv_ in m["levels"].values()]
        if args.out is None or args.records is None or any(inside(x, q) for x in (out, rec_dir) for q in protected):
            raise SystemExit("--paired-seeds writes only to an explicit --out and --records outside the registered analysis "
                             "and evaluation folders -> stop")
    os.makedirs(out, exist_ok=True)
    os.makedirs(rec_dir, exist_ok=True)
    boot = args.boot or int(m["bootstrap"]["resamples"])
    alpha = args.alpha if args.alpha is not None else float(open(m["alpha_file"]).read().split()[0])
    h1c = m["h1"]
    seq, REF, ANCHOR, G16 = [int(d) for d in h1c["sequence"]], h1c["reference"], h1c["anchor"], m["gate_h2_h3_h4"]
    ref_d = int(REF.split("_d")[1])
    if seq != sorted(seq, reverse=True) or any(d >= ref_d for d in seq) or (production and seq != A2_SEQUENCE):
        raise SystemExit(f"H1 sequence {seq} is not A2.8's (128 -> 2 below the reference) -> stop")
    primary_level = str(h1c.get("primary_level", "L2"))
    share_min, s_max, v_max = float(h1c["share_min"]), float(h1c["s_max"]), float(h1c["v_max"])
    t0 = time.time()
    log = lambda s: print(f"[v5analysis {args.level}] {s} ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731

    ids, fam, split, src, used = load_eval(eval_dir, lv)
    B = len(ids)
    units, tx, ty = tile_units(ids, fam, args.episodes or os.path.join(m["out"], "data", "episodes.csv"))
    fams = [f for f in m["data"]["families"] if ((fam == f) & (split == "test")).any()]
    if "id" not in fams or not ((fam == "id") & (split == "val")).any():
        raise SystemExit("ID test and ID val are required -> stop")
    learned = list(lv["gates"]) + list(lv.get("ablations") or {})
    ablations = [t for t in learned if t.startswith(ABLATION_PREFIXES)]
    h1_types = [ANCHOR, REF] + [f"trust_d{d}" for d in seq]
    seedfree = [g for g in REFS + POLICIES + TRAINING_FREE if g in src]

    # ---------------- bootstrap draws (A2.9); the order is the record's
    rng = np.random.default_rng(args.seed)
    C = {t: seed_counts(src[t].S, st.draw_seed_counts(src[t].S, rng, boot)) for t in sorted(learned)}
    for g in seedfree:
        C[g] = np.ones((boot + 1, 1))
    if args.paired_seeds:                    # the sensitivity (V5 log 68): seed k of every H1 type is the same
        for t in h1_types:                   # training seed (evaluation tag s<k>, one roll-out collection per seed), so the
            if src[t].S != src[ANCHOR].S:    # H1 types are resampled by one seed draw, the anchor's registered one; the
                raise SystemExit(f"--paired-seeds: {t} has {src[t].S} seeds, {ANCHOR} {src[ANCHOR].S} -> stop")
            C[t] = C[ANCHOR].copy()          # tile and episode draws below stay the registered ones
    ctx = {}
    for f in fams:
        base = np.flatnonzero((fam == f) & (split == "test"))
        uidx, keys = st.unit_index(base, units)
        ctx[("tile", f)] = Ctx(base, uidx, st.draw_unit_counts(len(keys), rng, boot), [f"{k[1]}_{k[2]}" for k in keys])
        ctx[("episode", f)] = Ctx(base, np.arange(len(base)), st.draw_unit_counts(len(base), rng, boot), list(ids[base]))
    base_val = np.flatnonzero((fam == "id") & (split == "val"))
    uidx, keys = st.unit_index(base_val, units)
    ctx_val = Ctx(base_val, uidx, st.draw_unit_counts(len(keys), rng, boot), [f"{k[1]}_{k[2]}" for k in keys])
    log(f"{B} episodes; test families {fams}; {len(learned)} learned types, {len(seedfree)} seed-free rows; {boot} resamples; "
        f"alpha {alpha!r}; tiles per family " + ", ".join(f"{f} {len(ctx[('tile', f)].unit_keys)}" for f in fams))

    # ---------------- one pass per gate: metrics, E2 / E3, the upper-bound rule, calibration
    V = {k: {f: {} for f in fams} for k in KINDS}             # V[kind][family][gate][metric] = [R+1]
    T = {k: [] for k in ("main", "shift", "per_seed", "ub", "ub_seed", "cal", "reliability", "temperature", "abl", "nan")}
    covered = {}
    for g in seedfree + learned:                              # always_safe and always_ai come first (REFS)
        s = src[g]
        arrs = s.op()
        is_l = g in learned
        covered[g] = [f for f in fams if s.covers(ctx[("tile", f)].base)]
        for kind in KINDS:
            for f in covered[g]:
                vals, und, ps = bundle(arrs, ctx[(kind, f)], C[g])
                V[kind][f][g] = vals
                if g == "always_ai":                          # always-safe's own ratios wait for always-AI (0 and 0)
                    add_reference_ratios(V[kind][f]["always_safe"], V[kind][f]["always_safe"], vals)
                if g != "always_safe":
                    add_reference_ratios(vals, V[kind][f]["always_safe"], V[kind][f]["always_ai"])
                if kind == "tile":
                    for k_, u in und.items():
                        if u.sum() > 0:
                            T["nan"].append(nan_row(f, g, k_, u, vals[k_]))
                    if is_l:
                        sa, sai = V["tile"][f]["always_safe"]["se"][0], V["tile"][f]["always_ai"]["se"][0]
                        la = V["tile"][f]["always_safe"]["loss"][0]
                        for k_ in range(s.S):
                            T["per_seed"].append({"family": f, "gate": g, "seed": k_, "se": float(ps["se"][k_]),
                                                  "viol_trust": float(ps["viol_trust"][k_]), "trust_rate": float(ps["trust_rate"][k_]),
                                                  "retention": float(st.retention(ps["se"][k_], sa, sai)), "loss_adv": float(la - ps["loss"][k_])})
        cands = s.candidates(CAND_KEYS) if (g in TRAINING_FREE or is_l) else None
        if g in h1_types or g in ablations:
            qc = [c[0] for c in cands]                       # the quantile candidates only
            e3 = {k: s.arr(f"rec|{k}") for k in ("ll_sum", "n_lab")}
            for kind in (KINDS if g in h1_types else ("tile",)):
                for f in covered[g]:
                    c_ = ctx[(kind, f)]
                    V[kind][f][g]["E2"], u2 = e2_values(qc, c_, C[g], V[kind][f]["always_ai"]["viol_trust"])
                    V[kind][f][g]["E3"], u3 = e3_values(e3, c_, C[g])
                    if kind == "tile":
                        for k_, u in (("E2", u2), ("E3", u3)):
                            if u.sum() > 0:
                                T["nan"].append(nan_row(f, g, k_, u, V[kind][f][g][k_]))
        if g in TRAINING_FREE or is_l:                       # the upper-bound rule (A2.11), per gate and seed on ID val
            chosen = []
            for k_, (q, ref, etas, eta_ref) in enumerate(cands):
                allc = {k: np.concatenate([q[k]] + ([ref[k][None, :]] if ref is not None else [])) for k in CAND_KEYS}
                all_eta = etas + ([eta_ref] if ref is not None else [])
                Sv = {k: allc[k][:, ctx_val.base] @ ctx_val.W.T for k in ("n", "trust", "viol_trust")}
                vt = st.ratio(Sv["viol_trust"], Sv["trust"])          # [candidates, R+1]
                ub = np.array([q95(v) for v in vt])
                tr = st.ratio(Sv["trust"][:, 0], Sv["n"][:, 0])
                i, passed = st.ub_select(all_eta, tr, ub, alpha)
                if i < 0:
                    raise SystemExit(f"{g} seed {k_}: no candidate has a defined upper bound -> stop")
                op_ = s.files[k_][2]
                T["ub_seed"].append({"gate": g, "seed": k_, "chosen": "ref" if (ref is not None and i == len(etas)) else f"q{i:02d}",
                                     "eta": all_eta[i], "passed": passed, "upper_bound": float(ub[i]), "trust_rate_id_val": float(tr[i]),
                                     "undefined_resamples": int(np.isnan(vt[i, 1:]).sum()),
                                     "primary": "ref" if op_["kind"] == "ref" else f"q{int(op_['q_index']):02d}", "primary_eta": float(op_["eta"])})
                chosen.append({k: allc[k][i] for k in CAND_KEYS})
            ch = {k: np.stack([c_[k] for c_ in chosen]) for k in CAND_KEYS}
            for f in covered[g]:
                vu, _, _ = bundle(ch, ctx[("tile", f)], C[g])
                add_reference_ratios(vu, V["tile"][f]["always_safe"], V["tile"][f]["always_ai"])
                row = {"family": f, "gate": g}
                for k in ("se", "viol_trust", "trust_rate", "retention"):
                    row[f"ub_{k}"], row[f"primary_{k}"] = float(vu[k][0]), float(V["tile"][f][g][k][0])
                    row[f"ub_{k}_lo"], row[f"ub_{k}_hi"] = ci(vu[k])
                T["ub"].append(row)
        if is_l:                                             # calibration (A2.10)
            for cs in CAL_SETS:
                cal = {k: s.arr(f"cal_{cs}|{k}") for k in CAL_KEYS}
                for f in covered[g]:
                    c_ = ctx[("tile", f)]
                    cst = calib_stats({k: fam_sums(v, c_) for k, v in cal.items()})
                    row = {"family": f, "gate": g, "set": cs}
                    for k, v in cst.items():
                        mv, _ = st.seed_avg(v, C[g])
                        row[k] = float(mv[0])
                        row[k + "_lo"], row[k + "_hi"] = ci(mv)
                    T["cal"].append(row)
                    pooled = {k: cal[k][:, c_.base].sum((0, 1)) for k in ("n", "p", "y")}
                    for b_ in range(len(pooled["n"])):
                        T["reliability"].append({"family": f, "gate": g, "set": cs, "bin": b_, "n": float(pooled["n"][b_]),
                                                 "p_sum": float(pooled["p"][b_]), "y_sum": float(pooled["y"][b_])})
            Ts = s.arr("T")[:, 0]
            T["temperature"].append({"gate": g, "seeds": int(len(Ts)), "T_mean": float(Ts.mean()), "T_min": float(Ts.min()),
                                     "T_max": float(Ts.max()),
                                     "seeds_at_search_bound": int(((Ts <= T_RANGE[0] * 1.001) | (Ts >= T_RANGE[1] / 1.001)).sum())})
        log(f"{g}: {s.S} seed(s), families {covered[g]}")

    # ---------------- main and shift tables
    feas = {g: (int(sum(bool(f_[2]["feasible_on_id_val"]) for f_ in src[g].files)) if src[g].files[0][2] is not None else None)
            for g in seedfree + learned}
    for f in fams:
        for g in seedfree + learned:
            if g not in V["tile"][f]:
                continue
            row = {"family": f, "gate": g, "seeds": src[g].S, "seeds_feasible_on_id_val": feas[g]}
            for k in METRICS:
                if k in V["tile"][f][g]:
                    row[k] = float(V["tile"][f][g][k][0])
                    row[k + "_lo"], row[k + "_hi"] = ci(V["tile"][f][g][k])
            T["main"].append(row)
            if f != "id" and g in V["tile"]["id"]:
                for k in METRICS:
                    if k in V["tile"][f][g]:
                        dlt = V["tile"][f][g][k] - V["tile"]["id"][g][k]
                        T["shift"].append({"family": f, "gate": g, "metric": k, "change_from_id": float(dlt[0]),
                                           "lo": ci(dlt)[0], "hi": ci(dlt)[1]})
    log("main and shift tables")

    # ---------------- decisions under both bootstrap kinds
    summary = {"level": args.level, "primary_level": primary_level, "boot": boot, "bootstrap_seed": args.seed, "alpha": alpha,
               "sequence": seq, "reference": REF, "anchor": ANCHOR, "gate_h2_h3_h4": G16, "families": fams,
               "share_min": share_min, "s_max": s_max, "v_max": v_max}
    if args.paired_seeds:                    # only then, so that the registered run's summary keeps its bytes
        summary["paired_seeds"] = f"sensitivity, not the registered analysis: every H1 type takes {ANCHOR}'s registered seed draw (V5 log 68)"
    dec = {}
    heur, heur_rows = select_heuristic(eval_dir)
    comps = ["confidence", heur]
    T["h1"], T["h1_memory"], T["h2h3"], T["h4"], T["h4_factor"] = [], [], [], [], []
    for kind in KINDS:
        d = dec[kind] = {}
        d["H2"], d["H3"] = rules_12(V[kind]["id"], G16, alpha, float(m["rule1_min_relative_reduction"]), float(m["rule2_min_retention"]))
        T["h2h3"] += [{"bootstrap": kind, **r} for r in (d["H2"], d["H3"])]
        d["H1"] = {}
        for f in fams:
            X = {t: {"E1": -V[kind][f][t]["se"], "E2": V[kind][f][t]["E2"], "E3": V[kind][f][t]["E3"], "SE": V[kind][f][t]["se"],
                     "VT": V[kind][f][t]["viol_trust"]} for t in h1_types}
            prim = (args.level == primary_level and f == "id")
            rows, dstar, dsens, testable, powered, memory = h1_rule(
                X, seq, REF, ANCHOR, float(V[kind][f]["always_safe"]["se"][0]), share_min, s_max, v_max, drop_unpowered=not prim)
            T["h1"] += [{"bootstrap": kind, "family": f, **r} for r in rows]
            T["h1_memory"] += [{"bootstrap": kind, "family": f, "endpoint": e, **v} for e, v in memory.items()]
            d["H1"][f] = {"d_star": dstar, "d_star_share_0.7": dsens[0.7], "d_star_share_0.9": dsens[0.9], "testable": testable,
                          "rule": "primary (all three endpoints must be powered)" if prim else "secondary (unpowered endpoints left out)",
                          "verdict": h1_verdict(dstar, testable)}
        d["H4"] = {}
        for f in fams:
            rr = [h4_family(V[kind][f], None, G16, c_) for c_ in comps]
            d["H4"][f] = bool(all(np.isfinite(r["level_q05"]) and r["level_q05"] > 0 for r in rr))
        d["H4"]["supported"] = bool(d["H4"].get("mild", False) and d["H4"].get("hard", False))
    for f in fams:                                           # H4 table (tile): the trust state d = 16 and every learned gate
        for g in [G16] + [t for t in learned if t != G16]:
            if "loss_adv" in V["tile"][f].get(g, {}):
                T["h4"] += [{"family": f, **h4_family(V["tile"][f], V["tile"]["id"] if f != "id" else None, g, c_)} for c_ in comps]
        if f in SINGLE_FACTOR:                               # the factor reading (A2.8)
            vt = V["tile"][f][G16]["viol_trust"]
            dl = vt - V["tile"]["id"][G16]["viol_trust"]
            T["h4_factor"].append({"family": f, "gate": G16, "viol_trust": float(vt[0]), "viol_trust_q05": q05(vt),
                                   "above_alpha": bool(q05(vt) > alpha), "change_from_id": float(dl[0]),
                                   "change_lo": ci(dl)[0], "change_hi": ci(dl)[1]})
    # ---------------- the ablation table (descriptive): each ablation against the full trust state of the same d
    for t in ablations:
        full = "trust_d" + t.rsplit("_d", 1)[1]
        for f in covered[t]:
            row = {"family": f, "ablation": t, "full": full}
            for k in METRICS + ("E2", "E3"):
                a, b = V["tile"][f][t].get(k), V["tile"][f].get(full, {}).get(k)
                if a is not None and b is not None:
                    row[k], (row[k + "_lo"], row[k + "_hi"]) = float(a[0]), ci(a)
                    row[k + "_minus_full"], (row[k + "_minus_full_lo"], row[k + "_minus_full_hi"]) = float(a[0] - b[0]), ci(a - b)
            T["abl"].append(row)

    # ---------------- verdicts, agreement, checks
    tile, epi = dec["tile"], dec["episode"]
    for h in ("H2", "H3"):
        summary[h] = {**tile[h], "episode_bootstrap_supported": epi[h]["supported"], "agree": tile[h]["supported"] == epi[h]["supported"]}
    summary["H1"] = {f: {**tile["H1"][f], "episode_bootstrap": epi["H1"][f], "agree": tile["H1"][f]["verdict"] == epi["H1"][f]["verdict"]}
                     for f in fams}
    summary["H1"]["decision"] = tile["H1"]["id"]["verdict"] if args.level == primary_level else "secondary level"
    summary["H4"] = {"competitors": comps, "heuristic_choice_on_id_val": heur_rows, "families": {f: tile["H4"][f] for f in fams},
                     "supported": tile["H4"]["supported"], "episode_bootstrap_supported": epi["H4"]["supported"],
                     "agree": tile["H4"]["supported"] == epi["H4"]["supported"]}
    summary["decide"] = "tile bootstrap (A2.9); the episode bootstrap is the sensitivity"
    etas_all = [float(e) for s_ in src.values() if s_.files[0][2] is not None for _, _, _, meta in s_.files
                for e in meta.get("candidates", {}).get(s_.name, [])]
    summary["checks"] = {
        "temperature_scaling_monotone_on_candidates": bool(all(P_CLIP < e < 1 - P_CLIP for e in etas_all)),
        "temperature_scaling_note": "A2.10 / A1.6: the scaled thresholds give the same decisions when every candidate lies inside the clipping range",
        "seeds": {t: src[t].S for t in learned}, "ablation_families": {t: covered[t] for t in ablations}}
    summary["code_version"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    summary["numpy"] = np.__version__
    summary["elapsed_s"] = round(time.time() - t0)
    for k, rows in T.items():
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(out, f"{k}.csv"), index=False)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)

    # ---------------- record D3 (A2.14): the tile map, the draws and the inputs
    pd.DataFrame({"episode_id": ids, "family": fam, "split": split, "tile_x": tx, "tile_y": ty}).to_csv(os.path.join(rec_dir, "tiles.csv"), index=False)
    draws = {f"seeds|{t}": C[t][1:].astype(np.uint16) for t in learned}
    for (kind, f), c_ in list(ctx.items()) + [(("tile", "id_val"), ctx_val)]:
        draws[f"{kind}|{f}|episodes"] = np.asarray(ids[c_.base]).astype(str)
        draws[f"{kind}|{f}|unit_of_episode"] = c_.uidx
        draws[f"{kind}|{f}|units"] = np.array(c_.unit_keys, dtype=str)
        draws[f"{kind}|{f}|counts"] = c_.counts.astype(np.uint16)
    np.savez_compressed(os.path.join(rec_dir, "draws.npz"), **draws)
    bj = {"generator": "numpy.random.default_rng", "seed": args.seed, "resamples": boot, "numpy": np.__version__,
          "order": ["seed counts of every learned type, sorted names", "per test family in the manifest's order: tile counts, episode counts",
                    "ID val: tile counts"],
          "learned_types_sorted": sorted(learned), "families": fams, "inputs_sha256": used,
          "analysis_out": out, "code_version": summary["code_version"]}
    if args.paired_seeds:                    # the record says what it is (only then, so the registered record keeps its bytes)
        bj["paired_seeds"] = {"anchor": ANCHOR, "types": h1_types,
                              "note": "sensitivity, not the registered analysis: after the draws in the order above, every listed "
                                      "type takes the anchor's seed counts (V5 log 68)"}
    json.dump(bj, open(os.path.join(rec_dir, "bootstrap.json"), "w"), indent=1)
    log(f"H2 {'supported' if tile['H2']['supported'] else 'not supported'}, H3 {'supported' if tile['H3']['supported'] else 'not supported'}, "
        f"H1 (ID) d* {tile['H1']['id']['d_star']} -> {tile['H1']['id']['verdict']}, H4 {'supported' if tile['H4']['supported'] else 'not supported'}; "
        f"episode bootstrap agrees: H2 {summary['H2']['agree']}, H3 {summary['H3']['agree']}, H1 {summary['H1']['id']['agree']}, H4 {summary['H4']['agree']}")
    log(f"written to {out} and {rec_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
