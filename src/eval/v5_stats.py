"""Statistics of the confirmatory study's analysis (plan amendment A2.7-A2.9, A2.11; V5 log sections 16-17).

Pure functions on per-episode counts; no file access, no printing. Conventions:
  * counts of a gate type: dict name -> array [S, B] (training seeds x episodes); a seed-free row (reference, training-free
    gate, classical policy) is [1, B];
  * a bootstrap draw over episodes is a weight vector w [B]: how often each episode is drawn (a drawn start tile counts
    all its episodes once per draw, A2.9 level 1). The same w is used for every gate (paired). Sums over a draw are
    counts @ w, exactly the sums over the drawn index list;
  * seeds are drawn per gate type (A2.9 level 2) as an index vector; the metric of a draw is the mean over the drawn
    seeds of the per-seed value on the drawn episodes; ratios (R, retention, relative reduction) are formed from these
    means inside the draw;
  * every ratio goes through ratio(): NaN where the denominator is 0, never 0; means over seeds ignore NaN
    and the number of NaN seeds is available.
"""
from __future__ import annotations

import numpy as np

COV_LO = 0.5                                   # E2: coverage range [0.5, 1] (A2.8)
GRID = np.linspace(COV_LO, 1.0, 101)           # the development code's integration grid (h1_confirm.aurc)


def ratio(num, den):
    """num / den elementwise; NaN where den == 0 (an undefined conditional rate is not 0)."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    out = np.full(np.broadcast_shapes(num.shape, den.shape), np.nan)
    np.divide(num, den, out=out, where=(den != 0) & np.isfinite(den))
    return out


# ------------------------------------------------------------------ bootstrap draws (A2.9)
def groups_of(base, units):
    """Episode indices of `base` grouped by their unit (start tile, or the episode itself), in first-seen order."""
    g = {}
    for i in base:
        g.setdefault(units[i], []).append(int(i))
    return [np.array(v, np.int64) for v in g.values()]


def draw_weights(base, units, B, rng, n):
    """n weight vectors [n, B]: the units of the episodes in `base` drawn with replacement (as many draws as units), every
    episode of a drawn unit counted once per draw. units = start tiles (A2.9) or the episode indices (sensitivity)."""
    grp = groups_of(base, units)
    W = np.zeros((n, B), np.int32)
    for b in range(n):
        cnt = np.bincount(rng.integers(0, len(grp), len(grp)), minlength=len(grp))
        for k in np.flatnonzero(cnt):
            W[b, grp[k]] += cnt[k]
    return W


def point_weights(base, B):
    """The observed sample as a weight vector (every episode of base once)."""
    w = np.zeros(B, np.int32)
    w[np.asarray(base, np.int64)] = 1
    return w


def unit_index(base, units):
    """(unit index of every episode of `base` [len(base)], the units in first-seen order): the grouping of groups_of."""
    lab = {}
    idx = np.array([lab.setdefault(units[i], len(lab)) for i in base], np.int64)
    return idx, list(lab)


def draw_unit_counts(n_units, rng, n):
    """n draws of n_units units with replacement, as counts [n, n_units] (A2.9 level 1). The random numbers are the
    ones draw_weights uses (one rng.integers call per resample), so counts[:, unit_index(base, units)[0]] equals
    draw_weights(base, units, B, rng, n)[:, base] for the same generator state."""
    return np.stack([np.bincount(rng.integers(0, n_units, n_units), minlength=n_units) for _ in range(n)]).astype(np.int32)


def draw_seed_counts(S, rng, n):
    """n draws of S training seeds with replacement, as counts [n, S] (A2.9 level 2)."""
    return draw_unit_counts(S, rng, n)


def seed_avg(vals, C):
    """Mean over the drawn seeds of per-seed values. vals [S, R] (per seed, per resample); C [R, S] seed counts of each
    resample. Undefined values (NaN) are left out and counted; NaN where every drawn seed is undefined.
    Returns (mean [R], number of undefined drawn seeds [R]). The mean over drawn index lists with repetition is the
    count-weighted mean."""
    v = np.asarray(vals, np.float64).T
    C = np.asarray(C, np.float64)
    ok = np.isfinite(v)
    num = (np.where(ok, v, 0.0) * C).sum(1)
    den = (C * ok).sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan), (C * ~ok).sum(1).astype(np.int64)


def sums(counts, w):
    """Per-seed sums of every count array over a draw: dict name -> [S]."""
    return {k: np.asarray(v, np.float64) @ w for k, v in counts.items()}


# ------------------------------------------------------------------ per-seed values
def se(c):
    return ratio(c["se_sum"], c["n"])


def viol_trust(c):
    return ratio(c["viol_trust"], c["trust"])


def trust_rate(c):
    return ratio(c["trust"], c["n"])


def seed_mean(x, seeds=None):
    """(mean over the drawn seeds ignoring NaN, number of NaN among them); NaN if every drawn seed is undefined."""
    x = np.asarray(x, np.float64)
    x = x if seeds is None else x[np.asarray(seeds, np.int64)]
    ok = np.isfinite(x)
    return (float(x[ok].mean()) if ok.any() else float("nan")), int((~ok).sum())


# ------------------------------------------------------------------ E2: closed-loop risk-coverage area (A2.8)
def aurc(cov, risk, ai_risk, lo=COV_LO):
    """Normalised area under the risk-coverage curve over coverage [lo, 1]: the points (cov, risk) of the 15 quantile
    candidates whose risk is defined (a point without trust has no risk and is left out), closed by always-AI
    at coverage 1; sorted by coverage; linear between points, flat below the lowest point (np.interp, as the development
    code); integrated on the development grid by the trapezoid rule and divided by (1 - lo). NaN if always-AI's risk is
    undefined."""
    cov, risk = np.asarray(cov, np.float64), np.asarray(risk, np.float64)
    if not np.isfinite(ai_risk):
        return float("nan")
    ok = np.isfinite(cov) & np.isfinite(risk)
    c = np.concatenate([cov[ok], [1.0]])
    r = np.concatenate([risk[ok], [float(ai_risk)]])
    o = np.argsort(c, kind="stable")
    grid = np.linspace(lo, 1.0, 101)
    return float(np.trapezoid(np.interp(grid, c[o], r[o]), grid) / (1.0 - lo))


def e2_per_seed(qc, ai_c):
    """E2 of every seed of one gate type on one draw. qc: dict name -> [S, Q] per-seed sums at the Q quantile candidates
    (Q <= 15 after duplicates; never the refined threshold); ai_c: always-AI sums (dict name -> [1])."""
    assert qc["n"].shape[1] <= 15, "E2 takes the 15 quantile candidates only"
    ai_risk = float(ratio(ai_c["viol_trust"], ai_c["trust"])[0])
    cov, risk = ratio(qc["trust"], qc["n"]), ratio(qc["viol_trust"], qc["trust"])
    return np.array([aurc(cov[s], risk[s], ai_risk) for s in range(cov.shape[0])])


# ------------------------------------------------------------------ H1 (A2.8)
def share(x_anchor, x_d, x_ref):
    """R_X(d) = (X(anchor) - X(d)) / (X(anchor) - X(ref)) for X oriented so that lower is better."""
    return ratio(np.asarray(x_anchor, np.float64) - np.asarray(x_d, np.float64),
                 np.asarray(x_anchor, np.float64) - np.asarray(x_ref, np.float64))


def _pct(x, p):
    """np.nanpercentile without the all-NaN warning: NaN if no sample is defined."""
    x = np.asarray(x, np.float64)
    return float(np.nanpercentile(x, p)) if np.isfinite(x).any() else float("nan")


def h1_pass(R, S, V, testable, share_min, s_max, v_max):
    """Pass(d) of A2.8 from bootstrap samples: R dict endpoint -> [n] samples of R_X(d); S, V [n] samples of S(d), V(d);
    testable: the endpoints whose memory benefit is powered. Returns (pass, details). An endpoint left out as untestable
    does not enter; with no testable endpoint the result is None (untestable). s_max / v_max None: that condition is not
    part of the rule (only the regression against the development code uses this: it had no V, and no S under shift).
    An undefined bound (every sample NaN) fails its condition."""
    q05 = {e: _pct(R[e], 5) for e in R}
    s95, v95 = _pct(S, 95), _pct(V, 95)
    det = {"q05": q05, "S_q95": s95, "V_q95": v95, "testable": list(testable),
           "nan_draws": {**{f"R_{e}": int(np.isnan(R[e]).sum()) for e in R}, "S": int(np.isnan(S).sum()), "V": int(np.isnan(V).sum())}}
    if not testable:
        return None, det
    ok = (all(q05[e] >= share_min for e in testable) and (s_max is None or s95 <= s_max) and (v_max is None or v95 <= v_max))
    return bool(ok), det


def powered(M):
    """Power condition of A2.8: the 5th percentile of the memory benefit M_X (bootstrap samples) is above 0."""
    return float(np.nanpercentile(M, 5)) > 0.0


def walk(sequence, passes):
    """The fixed sequence of A2.8, stopping at the first failure: d* = the last size passed (None if the first fails).
    passes: dict d -> bool. Returns (d*, list of (d, passed, in_sequence))."""
    dstar, out, stopped = None, [], False
    for d in sequence:
        p = bool(passes[d])
        out.append((d, p, not stopped))
        if stopped:
            continue
        if p:
            dstar = d
        else:
            stopped = True
    return dstar, out


# ------------------------------------------------------------------ rules 1, 2 and H4
def relative_reduction(v_ai, v_g):
    """Rule 1 / H2: (Viol_trust(always-AI) - Viol_trust(g)) / Viol_trust(always-AI)."""
    return ratio(np.asarray(v_ai, np.float64) - np.asarray(v_g, np.float64), v_ai)


def retention(se_g, se_safe, se_ai):
    """Rule 2 / H3 (plan Eq. 24): (SE(g) - SE_OLLA) / (SE_AI - SE_OLLA)."""
    return ratio(np.asarray(se_g, np.float64) - np.asarray(se_safe, np.float64),
                 np.asarray(se_ai, np.float64) - np.asarray(se_safe, np.float64))


def loss_per_opportunity(c):
    """Stage-one loss of Eq. 13 per post-warm-up opportunity (H4): loss_sum / n."""
    return ratio(c["loss_sum"], c["n"])


# ------------------------------------------------------------------ the upper-bound rule (A2.11)
def ub_select(etas, trust_rates, upper_bounds, alpha):
    """Among the candidates whose one-sided 95 % upper bound of ID-val Viol_trust is <= alpha, the most aggressive one:
    the highest ID-val trust rate (a tie goes to the larger threshold). If none passes, the candidate with the lowest
    bound (a tie goes to the higher trust rate). Returns (index, passed)."""
    etas, tr, ub = (np.asarray(a, np.float64) for a in (etas, trust_rates, upper_bounds))
    ok = np.flatnonzero(np.isfinite(ub) & (ub <= alpha))
    if len(ok):
        best = max(ok, key=lambda i: (tr[i], etas[i]))
        return int(best), True
    cand = np.flatnonzero(np.isfinite(ub))
    if not len(cand):
        return -1, False
    best = min(cand, key=lambda i: (ub[i], -tr[i]))
    return int(best), False


def interval(samples, lo=2.5, hi=97.5):
    """Two-sided 95 % percentile interval ignoring NaN draws; (nan, nan) if every draw is undefined."""
    x = np.asarray(samples, np.float64)
    if not np.isfinite(x).any():
        return float("nan"), float("nan")
    return float(np.nanpercentile(x, lo)), float(np.nanpercentile(x, hi))
