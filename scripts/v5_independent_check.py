#!/usr/bin/env python
"""Independent re-implementation of the confirmatory study's deciding statistics (plan amendment A2.8-A2.9; thesis
chapter 6, "Evaluation protocol"), written without reading the analysis code (scripts/v5_analysis.py, src/eval/v5_stats.py
and their helpers). It reads only the per-episode evaluation files of scripts/v5_eval.py and the registered bootstrap
draws (record D3, A2.14) and recomputes, from them alone:

  rule 1 / H2   1 - Viol_trust(trust_d16) / Viol_trust(always_ai) on id test, point and 5th percentile      (A2.8 rule 1)
  rule 2 / H3   (SE(trust_d16) - SE(always_safe)) / (SE(always_ai) - SE(always_safe)) on id, point and q05  (A2.8 rule 2)
  H1            memory benefit M_X = X(anchor) - X(reference) for X = E1, E2, E3 (point, q05);
                share R_X(d) = (X(anchor) - X(d)) / M_X (point, q05);
                S(d) = (SE(ref) - SE(d)) / SE_OLLA (point, q95), SE_OLLA = always_safe's SE on the whole id test split;
                V(d) = Viol_trust(d) - Viol_trust(ref) (point, q95)                                         (A2.8 rule 3)
  H4            A_f(trust_d16) - A_f(c), A_f(g) = mean stage-one loss per post-warm-up opportunity of always_safe
                minus that of g, on mild and hard, c = confidence and the heuristic chosen on ID val (point, q05)
  main table    SE, Viol_trust and the loss advantage of the rows the rules use, with two-sided 95 % ends (points only
                are deciding; the ends are a cross-check of main.csv)

Definitions (A2.9; chapter 6 "Statistical protocol"):
  * resample r: every episode carries the count of its start tile in r ("tile|<family>|counts"), so all episodes of a
    drawn tile come together, and the same draw serves every gate (paired);
  * the per-seed value on the weighted episodes is the ratio of weighted sums of the stored post-warm-up counts
    (SE = se_sum / n; Viol_trust = viol_trust / trust; coverage = trust / n; loss = loss_sum / n; E3 = ll_sum / n_lab),
    the estimator of the step-level definitions of chapter 6 (eq. violtrust: a probability over trusted steps);
  * the metric of a resample is the count-weighted mean over the drawn seeds ("seeds|<type>") of the per-seed value;
    a per-seed value without a denominator (no trusted step) is left out of the mean and counted, never set to zero (A2.7);
  * ratios (R, retention, relative reduction) are formed inside each resample from the resample's metrics;
  * the point estimate uses every episode once and every seed once;
  * a one-sided bound is the 5th or 95th percentile of the R resample values (the point excluded), with
    numpy.percentile's default method ("linear"); undefined resample values are left out and counted;
  * E2 per seed and resample (chapter 6, E2): the candidates qNN give (coverage, Viol_trust) on the weighted episodes,
    a candidate without a trusted step is left out, always-AI's Viol_trust on the same weighted episodes closes the
    curve at coverage 1; sorted by coverage, linear between points, flat below the lowest coverage, trapezoid rule on
    101 equally spaced coverages over [0.5, 1], divided by 0.5;
  * the Monte Carlo error of a bound: the R replicate values are resampled with replacement 1,000 times
    (numpy.random.default_rng(20261022), one generator per bound) and the standard deviation (ddof = 1) of the
    recomputed percentile is reported.

Interface
  python scripts/v5_independent_check.py --level L2 [--manifest M] [--eval-dir D] [--records D3dir]
                                         [--registered-out A] [--sizes 16,24,32] --out OUTDIR
Paths default to the manifest (scripts/v5_paths.py): levels.<L>.eval_dir, <eval_dir>/records, <out>/analysis/<L>.
Writes OUTDIR/independent_<L>.csv (one row per quantity and bound, with the registered values read from the analysis
OUTPUT tables h2h3.csv, h1.csv, h1_memory.csv, h4.csv and main.csv and their differences) and prints a summary ending
in "INDEPENDENT CHECK DONE". Read-only on the evaluation tree; one episodes.npz is open at a time.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MC_SEED, MC_DRAWS = 20261022, 1000
E2_GRID = np.linspace(0.5, 1.0, 101)
SIZES = {"L2": (16, 24, 32), "L1": (32, 48)}                      # H1 sizes checked per level (task statement)
ANCHOR, REFERENCE, GATE = "current_only", "trust_d256", "trust_d16"   # A2.8: anchor, REF, "the trust-state gate"
OP_KEYS = ("n", "se_sum", "trust", "viol_trust", "loss_sum")
REC_KEYS = ("ll_sum", "n_lab")
Q_KEYS = ("n", "trust", "viol_trust")
Q_RE = re.compile(r"^(.*)\|q(\d\d)\|(n|trust|viol_trust)$")
COLUMNS = ["quantity", "family", "d_or_gate", "point", "bound", "bound_kind", "mc_se", "undefined_count",
           "registered_point", "registered_bound", "diff_point", "diff_bound"]


# ----------------------------------------------------------------------------------------------------------- statistics
def ratio(num, den):
    """Element-wise num / den with NaN where the denominator is zero (A2.7: undefined, never zero)."""
    den = np.asarray(den, np.float64)
    ok = den != 0
    out = np.full(np.broadcast(np.asarray(num, np.float64), den).shape, np.nan)
    np.divide(num, den, out=out, where=ok)
    return out


def seed_mean(v, c):
    """Count-weighted mean over seeds (A2.9 second level). v: per-seed values [S, R+1]; c: seed counts [R+1, S], row 0
    all ones (the point). Undefined per-seed values are left out; returns ([R+1], number of (resample, drawn seed) pairs
    whose per-seed value was undefined)."""
    ok = np.isfinite(v)
    w = c.T * ok
    num = (w * np.where(ok, v, 0.0)).sum(0)
    den = w.sum(0)
    return ratio(num, den), int(((c.T > 0) & ~ok).sum())


def aurc(cov, risk, grid=E2_GRID):
    """Normalised area under the risk-coverage curve for every row (chapter 6, E2). cov, risk: [N, m]; a point with
    NaN risk is left out; the caller appends the always-AI closing point (coverage 1). Linear between the sorted
    points, flat below the lowest coverage (and above the highest), trapezoid rule on `grid`, divided by its length.
    Knot search as numpy.interp: j = number of points with coverage <= g, minus one."""
    cov, risk = np.asarray(cov, np.float64), np.asarray(risk, np.float64)
    N = cov.shape[0]
    defined = np.isfinite(risk)
    x = np.where(defined, cov, np.inf)                                # undefined candidates sort to the end
    order = np.argsort(x, axis=1, kind="stable")
    x = np.take_along_axis(x, order, 1)
    y = np.take_along_axis(np.where(defined, risk, 0.0), order, 1)
    last = np.isfinite(x).sum(1) - 1                                   # index of the highest defined point
    if (last < 0).any():
        raise ValueError("a risk-coverage curve without any defined point")
    j = (x[:, :, None] <= grid[None, None, :]).sum(1) - 1              # [N, G]
    rows = np.arange(N)[:, None]
    j0 = np.clip(j, 0, np.maximum(last - 1, 0)[:, None])
    j1 = np.minimum(j0 + 1, last[:, None])
    x0, x1, y0, y1 = x[rows, j0], x[rows, j1], y[rows, j0], y[rows, j1]
    dx = x1 - x0
    t = np.where(dx > 0, (grid[None, :] - x0) / np.where(dx > 0, dx, 1.0), 0.0)
    val = y0 + t * (y1 - y0)
    val = np.where(j < 0, y[:, [0]], val)                              # below the lowest coverage: its risk
    val = np.where(j >= last[:, None], y[rows, last[:, None]], val)    # at or above the highest: its risk
    area = (0.5 * (val[:, 1:] + val[:, :-1]) * np.diff(grid)[None, :]).sum(1)
    return area / (grid[-1] - grid[0])


def _aurc_reference(cov, risk, grid=E2_GRID):
    """The same curve with numpy.interp and a Python loop (self-test of aurc)."""
    out = np.empty(cov.shape[0])
    for i in range(cov.shape[0]):
        ok = np.isfinite(risk[i])
        o = np.argsort(cov[i][ok], kind="stable")
        xs, ys = cov[i][ok][o], risk[i][ok][o]
        v = np.interp(grid, xs, ys)
        out[i] = (0.5 * (v[1:] + v[:-1]) * np.diff(grid)).sum() / (grid[-1] - grid[0])
    return out


def self_test_aurc():
    rng = np.random.default_rng(1)
    cov = rng.uniform(0.05, 0.99, (300, 15))
    risk = rng.uniform(0.0, 0.5, (300, 15))
    risk[rng.random((300, 15)) < 0.15] = np.nan                       # left-out candidates
    cov[:5, :] = rng.uniform(0.6, 0.99, (5, 15))                       # curves starting above 0.5: flat part
    cov = np.c_[cov, np.ones(300)]
    risk = np.c_[risk, rng.uniform(0.0, 0.5, 300)]
    a, b = aurc(cov, risk), _aurc_reference(cov, risk)
    if not np.allclose(a, b, rtol=0, atol=1e-13):
        raise SystemExit(f"aurc self-test failed: max |diff| {np.abs(a - b).max():.3e}")


def one_sided(vals, q):
    """(bound, Monte Carlo standard error, undefined resamples) of the q-th percentile of the resamples 1..R."""
    res = np.asarray(vals[1:], np.float64)
    ok = np.isfinite(res)
    n_undef = int((~ok).sum())
    res = res[ok]
    if res.size == 0:
        return np.nan, np.nan, n_undef
    b = float(np.percentile(res, q))                                   # numpy default method "linear"
    rng = np.random.default_rng(MC_SEED)
    idx = rng.integers(0, res.size, size=(MC_DRAWS, res.size))
    mc = float(np.std(np.percentile(res[idx], q, axis=1), ddof=1))
    return b, mc, n_undef


# ------------------------------------------------------------------------------------------------------------ the draws
class Draws:
    """Record D3 (A2.14): the registered resamples. Row 0 of every weight matrix is the point (all weights 1)."""

    def __init__(self, path):
        self.z = np.load(path)
        self.R = None
        self._fam = {}

    def family(self, fam):
        if fam not in self._fam:
            eps = self.z[f"tile|{fam}|episodes"].astype(str)
            unit = self.z[f"tile|{fam}|unit_of_episode"].astype(np.int64)
            counts = self.z[f"tile|{fam}|counts"].astype(np.float64)       # [R, units]
            R = counts.shape[0]
            if self.R is None:
                self.R = R
            elif self.R != R:
                raise SystemExit(f"draws.npz: {fam} has {R} resamples, other families {self.R}")
            W = np.vstack([np.ones((1, len(eps))), counts[:, unit]])    # [R+1, E]
            self._fam[fam] = (eps, {e: i for i, e in enumerate(eps)}, W)
        return self._fam[fam]

    def seeds(self, gtype):
        c = self.z[f"seeds|{gtype}"].astype(np.float64)                 # [R, S]
        if self.R is not None and c.shape[0] != self.R:
            raise SystemExit(f"draws.npz: seeds|{gtype} has {c.shape[0]} resamples, the tiles {self.R}")
        return np.vstack([np.ones((1, c.shape[1])), c])                 # [R+1, S]


def pooled(z, prefix, keys, fam_mask, Wf):
    """Weighted sums of the counts '<prefix>|<k>' over the episodes of fam_mask: {k: [R+1]}; keys absent -> None."""
    out = {}
    for k in keys:
        name = f"{prefix}|{k}"
        if name not in z.files:
            out[k] = None
            continue
        out[k] = Wf @ np.asarray(z[name], np.float64)[fam_mask]
    return out


def candidates(z, gtype):
    """The candidate indices NN of '<gtype>|qNN|<k>' present in the file (15 by A2.5; fewer if quantiles tied)."""
    q = set()
    for name in z.files:
        m = Q_RE.match(name)
        if m and m.group(1) == gtype:
            q.add(int(m.group(2)))
    return sorted(q)


def episode_weights(z, fam, draws):
    """(mask of the family's test episodes in the file, their weight matrix [R+1, E_f] in the file's order)."""
    ids = z["episode_id"].astype(str)
    mask = (z["family"].astype(str) == fam) & (z["split"].astype(str) == "test")
    eps, pos, W = draws.family(fam)
    sel = ids[mask]
    missing = [e for e in sel if e not in pos]
    if missing or len(sel) != len(eps) or len(set(sel)) != len(sel):
        raise SystemExit(f"{fam} test: the file lists {len(sel)} episodes ({len(missing)} unknown to the draws), "
                         f"the draws {len(eps)}")
    idx = np.array([pos[e] for e in sel])
    return mask, W[:, idx]


def per_seed_metrics(z, gtype, fam, draws, need_e2, vt_ai):
    """Per-seed values [R+1] of one gate type in one file: se, vt (Viol_trust), loss, and on request e2 and e3."""
    mask, Wf = episode_weights(z, fam, draws)
    op = pooled(z, f"{gtype}|op", OP_KEYS, mask, Wf)
    if op["n"] is None:
        raise SystemExit(f"{gtype}|op counts missing")
    m = {"se": ratio(op["se_sum"], op["n"]), "vt": ratio(op["viol_trust"], op["trust"]), "loss": ratio(op["loss_sum"], op["n"])}
    if need_e2:
        rec = pooled(z, f"{gtype}|rec", REC_KEYS, mask, Wf)
        m["e3"] = ratio(rec["ll_sum"], rec["n_lab"]) if rec["ll_sum"] is not None else None
        cov, risk = [], []
        for q in candidates(z, gtype):
            c = pooled(z, f"{gtype}|q{q:02d}", Q_KEYS, mask, Wf)
            cov.append(ratio(c["trust"], c["n"]))
            risk.append(ratio(c["viol_trust"], c["trust"]))
        if not cov:
            raise SystemExit(f"{gtype}: no quantile candidates in the file")
        cov.append(np.ones_like(vt_ai))
        risk.append(vt_ai)
        m["e2"] = aurc(np.stack(cov, 1), np.stack(risk, 1))
        m["n_cand"] = len(cov) - 1
    return m


# --------------------------------------------------------------------------------------------------- registered tables
def read_csv(path):
    return pd.read_csv(path) if os.path.isfile(path) else None


class Registered:
    """The committed analysis OUTPUT tables (never its code)."""

    def __init__(self, d):
        self.dir = d
        self.h2h3, self.h1, self.h1m = read_csv(os.path.join(d, "h2h3.csv")), read_csv(os.path.join(d, "h1.csv")), read_csv(os.path.join(d, "h1_memory.csv"))
        self.h4, self.main = read_csv(os.path.join(d, "h4.csv")), read_csv(os.path.join(d, "main.csv"))
        s = os.path.join(d, "summary.json")
        self.summary = json.load(open(s)) if os.path.isfile(s) else {}
        self.missing = [n for n, t in (("h2h3.csv", self.h2h3), ("h1.csv", self.h1), ("h1_memory.csv", self.h1m),
                                       ("h4.csv", self.h4), ("main.csv", self.main)) if t is None]

    @staticmethod
    def _one(df, cond, cols):
        if df is None:
            return tuple(np.nan for _ in cols)
        r = df[cond]
        if len(r) != 1:
            return tuple(np.nan for _ in cols)
        return tuple(float(r.iloc[0][c]) if c in r.columns else np.nan for c in cols)

    def rule(self, prefix):
        d = self.h2h3
        if d is None:
            return np.nan, np.nan
        return self._one(d, (d.bootstrap == "tile") & d.rule.astype(str).str.startswith(prefix) & (d.gate == GATE), ("point", "q05"))

    def memory(self, fam, ep):
        d = self.h1m
        if d is None:
            return np.nan, np.nan
        return self._one(d, (d.bootstrap == "tile") & (d.family == fam) & (d.endpoint == ep), ("point", "q05"))

    def h1row(self, fam, dsize, col, bcol):
        d = self.h1
        if d is None:
            return np.nan, np.nan
        return self._one(d, (d.bootstrap == "tile") & (d.family == fam) & (d.d.astype(int) == int(dsize)), (col, bcol))

    def h4row(self, fam, comp):
        d = self.h4
        if d is None:
            return np.nan, np.nan
        return self._one(d, (d.family == fam) & (d.gate == GATE) & (d.competitor == comp), ("level", "level_q05"))

    def mainrow(self, fam, gate, metric):
        d = self.main
        if d is None:
            return np.nan, np.nan, np.nan
        return self._one(d, (d.family == fam) & (d.gate == gate), (metric, f"{metric}_lo", f"{metric}_hi"))

    def heuristic(self, override=None):
        """The heuristic chosen on ID val, as recorded in summary.json; an incomplete record stops the check
        unless --heuristic names it explicitly, which the output then reports as an override."""
        comps = (self.summary.get("H4") or {}).get("competitors") or []
        h = [c for c in comps if c != "confidence"]
        if override:
            return override, f"override (--heuristic; summary.json lists {h or 'none'})"
        if len(h) != 1:
            raise SystemExit(f"{os.path.join(self.dir, 'summary.json')} does not record exactly one chosen heuristic "
                             f"({h or 'none'}) -> stop; name it with --heuristic to check anyway")
        return h[0], "summary.json"


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--level", required=True, choices=sorted(SIZES))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--eval-dir", default=None)
    ap.add_argument("--records", default=None, help="record D3 folder (default <eval_dir>/records)")
    ap.add_argument("--registered-out", default=None, help="the analysis output tables (default <out>/analysis/<L>)")
    ap.add_argument("--sizes", default=None, help="H1 sizes to check (default L2: 16,24,32; L1: 32,48)")
    ap.add_argument("--heuristic", default=None, help="the H4 heuristic, only if summary.json does not record one (reported)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from src.utils.proc import set_title
    set_title("v5indep")
    import v5_paths

    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists -> refusing to overwrite")
    t0 = time.time()
    log = lambda s: print(f"[v5indep {args.level}] {s} ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731

    def rooted(p):
        return p if os.path.isabs(p) else os.path.join(str(ROOT), p)

    man_path = args.manifest or rooted(v5_paths.MANIFEST)
    m = v5_paths.load(man_path)
    lv = m["levels"][args.level]
    eval_dir = args.eval_dir or rooted(lv["eval_dir"])
    rec_dir = args.records or os.path.join(eval_dir, "records")
    reg_dir = args.registered_out or os.path.join(rooted(m["out"]), "analysis", args.level)
    sizes = [int(x) for x in args.sizes.split(",")] if args.sizes else list(SIZES[args.level])
    h1 = m.get("h1") or {}
    if h1.get("anchor", ANCHOR) != ANCHOR or h1.get("reference", REFERENCE) != REFERENCE:
        log(f"WARNING: manifest h1 anchor/reference {h1.get('anchor')}/{h1.get('reference')} differ from {ANCHOR}/{REFERENCE} (A2.8); using A2.8's")
    self_test_aurc()
    draws = Draws(os.path.join(rec_dir, "draws.npz"))
    reg = Registered(reg_dir)
    heuristic, heuristic_source = reg.heuristic(args.heuristic)
    if reg.missing:
        log(f"WARNING: registered tables missing in {reg_dir}: {reg.missing} (registered columns stay NaN)")
    log(f"manifest {man_path}; eval {eval_dir}; records {rec_dir}; registered {reg_dir}; sizes {sizes}; "
        f"heuristic {heuristic} (from {heuristic_source})")

    h1_types = [ANCHOR, REFERENCE] + [f"trust_d{d}" for d in sizes]
    learned = {t: int(lv["gates"][t]) for t in dict.fromkeys(h1_types + [GATE])}
    fam_of = {t: ["id"] for t in learned}
    fam_of[GATE] = ["id", "mild", "hard"]
    seedfree = {"always_safe": ["id", "mild", "hard"], "always_ai": ["id", "mild", "hard"],
                "confidence": ["mild", "hard"], heuristic: ["mild", "hard"]}

    # ---- shared file: the seed-free rows (one roll-out each; no seed level)
    V = {}                                                              # (gate, family, metric) -> [R+1]
    undef_seed = {}                                                     # (gate, family, metric) -> undefined per-seed values
    n_seeds = max(int(lv["gates"][t]) for t in dict.fromkeys(h1_types + [GATE]))
    needed_files = [os.path.join(eval_dir, "shared", "episodes.npz")] + [os.path.join(eval_dir, f"s{k}", "episodes.npz") for k in range(n_seeds)]
    absent = [p for p in needed_files if not os.path.isfile(p)]
    if absent:
        raise SystemExit(f"{len(absent)} of {len(needed_files)} per-episode files missing under {eval_dir} (first: {absent[0]}); "
                         "they stay on the computing server (chapter 6, pre-registration) -> run there")
    with np.load(needed_files[0]) as z:
        for g, fams in seedfree.items():
            for f in fams:
                mm = per_seed_metrics(z, g, f, draws, False, None)
                for k, v in mm.items():
                    V[(g, f, k)] = v
    R = draws.R
    log(f"shared rows done: {R} resamples; id test tiles {draws.family('id')[2].shape[1] - 0} episodes {len(draws.family('id')[0])}")

    # ---- learned types: one file per seed, the per-seed values, then the seed-weighted mean (A2.9)
    per_seed = {}                                                       # (type, family, metric) -> list over seeds
    n_cand = {}
    for k in range(n_seeds):
        path = os.path.join(eval_dir, f"s{k}", "episodes.npz")
        with np.load(path) as z:
            for t, S in learned.items():
                if k >= S:
                    continue
                for f in fam_of[t]:
                    need_e2 = (f == "id") and (t in h1_types)
                    mm = per_seed_metrics(z, t, f, draws, need_e2, V[("always_ai", f, "vt")] if need_e2 else None)
                    for name, v in mm.items():
                        if name == "n_cand":
                            n_cand.setdefault(t, set()).add(v)
                        else:
                            per_seed.setdefault((t, f, name), []).append(v)
        if k % 16 == 15 or k == n_seeds - 1:
            log(f"seed files 0..{k} read")
    for (t, f, name), lst in per_seed.items():
        if any(v is None for v in lst):
            raise SystemExit(f"{t} {f} {name}: missing in some seed files")
        v = np.stack(lst, 0)                                            # [S, R+1]
        c = draws.seeds(t)
        if c.shape[1] != v.shape[0]:
            raise SystemExit(f"{t}: {v.shape[0]} seed files, draws hold {c.shape[1]} seeds")
        V[(t, f, name)], undef_seed[(t, f, name)] = seed_mean(v, c)
    log("seed-weighted means done; candidates per type " + ", ".join(f"{t}:{sorted(s)}" for t, s in n_cand.items()))

    # ---- the quantities (ratios inside each resample)
    rows = []

    def add(quantity, fam, dg, vals, kind, regp, regb):
        q = 5 if kind == "q05" else 95
        b, mc, nu = one_sided(vals, q)
        p = float(vals[0])
        rows.append({"quantity": quantity, "family": fam, "d_or_gate": dg, "point": p, "bound": b, "bound_kind": kind,
                     "mc_se": mc, "undefined_count": nu, "registered_point": regp, "registered_bound": regb,
                     "diff_point": p - regp, "diff_bound": b - regb})

    # rule 1 / H2 and rule 2 / H3 on id (A2.8)
    vt_ai, vt_g = V[("always_ai", "id", "vt")], V[(GATE, "id", "vt")]
    rel = 1.0 - ratio(vt_g, vt_ai)
    add("rule1_relative_reduction_viol_trust", "id", GATE, rel, "q05", *reg.rule("1"))
    se_safe, se_ai, se_g = V[("always_safe", "id", "se")], V[("always_ai", "id", "se")], V[(GATE, "id", "se")]
    ret = ratio(se_g - se_safe, se_ai - se_safe)
    add("rule2_gain_retention", "id", GATE, ret, "q05", *reg.rule("2"))

    # H1 on id (A2.8 rule 3): endpoints as losses, lower is better
    def endpoint(t, ep):
        return {"E1": -V[(t, "id", "se")], "E2": V[(t, "id", "e2")], "E3": V[(t, "id", "e3")]}[ep]

    M = {ep: endpoint(ANCHOR, ep) - endpoint(REFERENCE, ep) for ep in ("E1", "E2", "E3")}
    for ep in ("E1", "E2", "E3"):
        add(f"H1_memory_benefit_{ep}", "id", f"{ANCHOR}-{REFERENCE}", M[ep], "q05", *reg.memory("id", ep))
    se_olla = float(V[("always_safe", "id", "se")][0])                  # fixed scale: the whole id test split, not resampled
    for d in sizes:
        t = f"trust_d{d}"
        for ep in ("E1", "E2", "E3"):
            share = ratio(endpoint(ANCHOR, ep) - endpoint(t, ep), M[ep])
            add(f"H1_R_{ep}", "id", d, share, "q05", *reg.h1row("id", d, f"R_{ep}", f"R_{ep}_q05"))
        S_d = (V[(REFERENCE, "id", "se")] - V[(t, "id", "se")]) / se_olla
        add("H1_S", "id", d, S_d, "q95", *reg.h1row("id", d, "S", "S_q95"))
        V_d = V[(t, "id", "vt")] - V[(REFERENCE, "id", "vt")]
        add("H1_V", "id", d, V_d, "q95", *reg.h1row("id", d, "V", "V_q95"))

    # H4 on mild and hard (A2.8): loss advantage over OLLA, contrast against the competitors
    def adv(g, f):
        return V[("always_safe", f, "loss")] - V[(g, f, "loss")]

    for f in ("mild", "hard"):
        for c in ("confidence", heuristic):
            add("H4_contrast_loss_advantage", f, f"{GATE}-{c}", adv(GATE, f) - adv(c, f), "q05", *reg.h4row(f, c))

    # main-table ingredients (cross-check of main.csv; two-sided ends)
    def add_main(metric, g, f, vals):
        regp, lo, hi = reg.mainrow(f, g, metric)
        for kind, q, rb in (("q025", 2.5, lo), ("q975", 97.5, hi)):
            b, mc, nu = one_sided(vals, q)
            p = float(vals[0])
            rows.append({"quantity": f"main_{metric}", "family": f, "d_or_gate": g, "point": p, "bound": b, "bound_kind": kind,
                         "mc_se": mc, "undefined_count": nu, "registered_point": regp, "registered_bound": rb,
                         "diff_point": p - regp, "diff_bound": b - rb})

    for g in ("always_safe", "always_ai", GATE, ANCHOR, REFERENCE):
        add_main("se", g, "id", V[(g, "id", "se")])
    for g in ("always_ai", GATE, ANCHOR, REFERENCE):
        add_main("viol_trust", g, "id", V[(g, "id", "vt")])
    for f in ("mild", "hard"):
        for g in (GATE, "confidence", heuristic):
            add_main("loss_adv", g, f, adv(g, f))

    # ---- write and print
    os.makedirs(args.out)
    df = pd.DataFrame(rows, columns=COLUMNS)
    out_csv = os.path.join(args.out, f"independent_{args.level}.csv")
    df.to_csv(out_csv, index=False, lineterminator="\n")
    meta = {"level": args.level, "manifest": man_path, "eval_dir": eval_dir, "records": rec_dir, "registered_out": reg_dir,
            "resamples": int(R), "sizes": sizes, "heuristic": heuristic, "heuristic_source": heuristic_source, "anchor": ANCHOR, "reference": REFERENCE, "gate": GATE,
            "se_olla_fixed_scale": se_olla, "percentile_method": "numpy.percentile default (linear)",
            "mc": {"seed": MC_SEED, "draws": MC_DRAWS, "ddof": 1}, "numpy": np.__version__,
            "undefined_per_seed_values": {f"{t}|{f}|{n}": u for (t, f, n), u in undef_seed.items() if u},
            "elapsed_s": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(args.out, f"independent_{args.level}.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    show = df.copy()
    for c in ("point", "bound", "registered_point", "registered_bound"):
        show[c] = show[c].map(lambda x: f"{x:.6g}")
    for c in ("mc_se", "diff_point", "diff_bound"):
        show[c] = show[c].map(lambda x: f"{x:.2e}")
    print(show.to_string(index=False))
    deciding = df[~df.quantity.str.startswith("main_")]
    worst = lambda d, c: (d[c].abs().max(), d.loc[d[c].abs().idxmax(), ["quantity", "family", "d_or_gate"]].tolist()) if d[c].notna().any() else (np.nan, [])  # noqa: E731
    wp, wb = worst(deciding, "diff_point"), worst(deciding, "diff_bound")
    mp, mb = worst(df[df.quantity.str.startswith("main_")], "diff_point"), worst(df[df.quantity.str.startswith("main_")], "diff_bound")
    print(f"\nper quantity, largest |diff point| / |diff bound|:")
    for q_, d_ in df.groupby("quantity", sort=False):
        print(f"  {q_:40s} {d_.diff_point.abs().max():.3e}  {d_.diff_bound.abs().max():.3e}  (n = {len(d_)})")
    if undef_seed and any(undef_seed.values()):
        print("undefined per-seed values (left out of the seed mean): " + ", ".join(f"{t}|{f}|{n}: {u}" for (t, f, n), u in undef_seed.items() if u))
    unmatched = int((deciding.registered_point.isna() | deciding.registered_bound.isna()).sum())   # a missing table or row
    print(f"wrote {out_csv}")
    print(f"INDEPENDENT CHECK DONE: {len(deciding)} deciding rows, unmatched registered values {unmatched}, largest |diff point| "
          f"{wp[0]:.3e} at {wp[1]}, largest |diff bound| {wb[0]:.3e} at {wb[1]}; main-table rows: |diff point| {mp[0]:.3e}, "
          f"|diff end| {mb[0]:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
