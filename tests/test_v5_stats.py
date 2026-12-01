"""Unit tests of src/eval/v5_stats.py with constructed inputs (plan amendment A2.8, A2.9, A2.11; V5 log sections 16-17). Run: python -m pytest tests/test_v5_stats.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval import v5_stats as st  # noqa: E402


def test_ratio_nan_at_zero_denominator():
    r = st.ratio([1.0, 2.0, 0.0], [2.0, 0.0, 0.0])
    assert r[0] == 0.5 and np.isnan(r[1]) and np.isnan(r[2])
    assert st.ratio(-1.0, -2.0) == 0.5                            # negative denominators are fine


def test_seed_mean_ignores_and_counts_nan():
    m, k = st.seed_mean([0.1, np.nan, 0.3])
    assert m == pytest.approx(0.2) and k == 1
    m, k = st.seed_mean([np.nan, np.nan])
    assert np.isnan(m) and k == 2
    m, k = st.seed_mean([0.1, 0.2, 0.9], seeds=[0, 0, 2])        # drawn seeds with repetition
    assert m == pytest.approx((0.1 + 0.1 + 0.9) / 3) and k == 0


def test_aurc_known_curve():
    # risk = coverage on [0.5, 1]: the mean of a linear function is its midpoint 0.75; always-AI closes it at (1, 1)
    cov = np.linspace(0.5, 0.95, 10)
    assert st.aurc(cov, cov, 1.0) == pytest.approx(0.75, abs=1e-12)
    # constant risk -> that constant
    assert st.aurc([0.6, 0.8], [0.2, 0.2], 0.2) == pytest.approx(0.2)
    # flat extrapolation below the lowest point (np.interp), stated in V5 log section 17
    assert st.aurc([0.9], [0.3], 0.3) == pytest.approx(0.3)


def test_aurc_leaves_out_points_without_risk():
    with_nan = st.aurc([0.0, 0.6, 0.8], [np.nan, 0.2, 0.4], 0.5)
    without = st.aurc([0.6, 0.8], [0.2, 0.4], 0.5)
    assert with_nan == without
    # the development code used risk 0 for a point without trust: even at coverage 0, outside [0.5, 1], that point anchors
    # the interpolation up to the next point (risk 0.1667 instead of 0.2 at coverage 0.5) and pulls E2 down
    dev_like = st.aurc([0.0, 0.6, 0.8], [0.0, 0.2, 0.4], 0.5)
    assert dev_like < without
    assert dev_like == pytest.approx(0.33666666666666656) and without == pytest.approx(0.34)
    low = st.aurc([0.3, 0.9], [np.nan, 0.4], 0.5)                 # the undefined point would have anchored [0.5, 0.9]
    assert low == pytest.approx(st.aurc([0.9], [0.4], 0.5))
    assert np.isnan(st.aurc([0.6], [0.2], np.nan))                # always-AI undefined -> E2 undefined


def test_e2_takes_at_most_15_candidates():
    qc = {"n": np.ones((2, 16)), "trust": np.ones((2, 16)), "viol_trust": np.zeros((2, 16))}
    ai = {"n": np.ones(1), "trust": np.ones(1), "viol_trust": np.zeros(1)}
    with pytest.raises(AssertionError):
        st.e2_per_seed(qc, ai)
    qc15 = {k: v[:, :15] for k, v in qc.items()}
    assert st.e2_per_seed(qc15, ai).shape == (2,)


def test_share_orientation():
    # lower is better: anchor 1.0, reference 0.0, size d at 0.2 keeps 80 % of the memory benefit
    assert st.share(1.0, 0.2, 0.0) == pytest.approx(0.8)
    assert st.share(1.0, -0.1, 0.0) == pytest.approx(1.1)          # better than the reference: > 1, reported as is (R1)
    assert np.isnan(st.share(1.0, 0.5, 1.0))                        # no memory benefit -> undefined


def test_h1_pass_conditions():
    n = 2000
    R = {"E1": np.full(n, 0.85), "E2": np.full(n, 0.9), "E3": np.full(n, 0.95)}
    S, V = np.full(n, 0.005), np.full(n, 0.002)
    ok, det = st.h1_pass(R, S, V, ["E1", "E2", "E3"], 0.8, 0.01, 0.01)
    assert ok is True and det["q05"]["E1"] == pytest.approx(0.85)
    assert st.h1_pass({**R, "E1": np.full(n, 0.79)}, S, V, ["E1", "E2", "E3"], 0.8, 0.01, 0.01)[0] is False
    assert st.h1_pass(R, np.full(n, 0.011), V, ["E1", "E2", "E3"], 0.8, 0.01, 0.01)[0] is False    # S binds
    assert st.h1_pass(R, S, np.full(n, 0.011), ["E1", "E2", "E3"], 0.8, 0.01, 0.01)[0] is False    # V binds (A2.8)
    # an untestable endpoint is left out of the rule
    assert st.h1_pass({**R, "E1": np.full(n, 0.0)}, S, V, ["E2", "E3"], 0.8, 0.01, 0.01)[0] is True
    assert st.h1_pass(R, S, V, [], 0.8, 0.01, 0.01)[0] is None
    nan_r = {**R, "E2": np.r_[np.full(10, np.nan), np.full(n - 10, 0.9)]}
    assert st.h1_pass(nan_r, S, V, ["E1", "E2", "E3"], 0.8, 0.01, 0.01)[1]["nan_draws"]["R_E2"] == 10
    # an undefined V bound (every resample without trust) fails; None drops a condition (development regression only)
    assert st.h1_pass(R, S, np.full(n, np.nan), ["E1", "E2", "E3"], 0.8, 0.01, 0.01)[0] is False
    assert st.h1_pass(R, S, np.full(n, np.nan), ["E1", "E2", "E3"], 0.8, 0.01, None)[0] is True
    assert st.h1_pass(R, np.full(n, 0.5), V, ["E1", "E2", "E3"], 0.8, None, 0.01)[0] is True


def test_powered():
    assert st.powered(np.r_[np.full(95, 0.01), np.full(5, -0.01)]) is True
    assert st.powered(np.r_[np.full(90, 0.01), np.full(10, -0.01)]) is False


def test_walk_sequence_stops_at_first_failure():                 # 128 first, stop at the first failure
    seq = [128, 64, 48, 32, 24, 20, 16, 12, 8, 4, 2]
    passes = {d: d >= 32 for d in seq}
    dstar, rows = st.walk(seq, passes)
    assert dstar == 32
    assert [d for d, p, ins in rows if ins] == [128, 64, 48, 32, 24]          # 24 is the first failure; later sizes not in sequence
    assert st.walk(seq, {d: d != 128 for d in seq})[0] is None                  # 128 fails -> no d*, whatever smaller sizes do
    assert st.walk(seq, {d: True for d in seq})[0] == 2
    # a failure followed by a pass does not resume the sequence
    p = {d: True for d in seq}
    p[48] = False
    assert st.walk(seq, p)[0] == 64


def test_relative_reduction_and_retention():
    assert st.relative_reduction(0.2, 0.13) == pytest.approx(0.35)
    assert np.isnan(st.relative_reduction(0.0, 0.0))
    assert st.retention(2.2, 2.0, 2.4) == pytest.approx(0.5)
    assert np.isnan(st.retention(2.2, 2.0, 2.0))


def test_ub_select_most_aggressive_not_highest_se():
    etas = [0.1, 0.2, 0.3, 0.4]
    trust = [0.30, 0.50, 0.70, 0.85]
    ub = [0.08, 0.10, 0.12, 0.20]
    # the development rule would pick the highest SE among the passing ones; the registered rule picks the highest trust
    i, ok = st.ub_select(etas, trust, ub, alpha=0.12)
    assert (i, ok) == (2, True)
    i, ok = st.ub_select(etas, trust, ub, alpha=0.05)              # none passes -> the lowest bound
    assert (i, ok) == (0, False)
    i, ok = st.ub_select([0.1, 0.2], [0.5, 0.5], [0.1, 0.1], alpha=0.12)        # trust tie -> the larger threshold
    assert (i, ok) == (1, True)


def test_draw_weights_tiles_paired_and_whole():
    units = np.array(["a", "a", "b", "c", "c", "c", "x"], dtype=object)
    base = np.arange(6)                                            # episode 6 is not in the family
    W = st.draw_weights(base, units, 7, np.random.default_rng(0), 500)
    assert W.shape == (500, 7) and (W[:, 6] == 0).all()
    assert (W[:, 0] == W[:, 1]).all() and (W[:, 3] == W[:, 4]).all() and (W[:, 4] == W[:, 5]).all()   # whole tiles
    assert (W[:, [0, 2, 3]].sum(1) == 3).all()                     # 3 tiles drawn per resample (one weight per tile)
    # the same draw is used for every gate: sums of two gates over one W are paired by construction
    c1, c2 = np.arange(7.0)[None, :], 2 * np.arange(7.0)[None, :]
    assert np.allclose(st.sums({"x": c2}, W[0])["x"], 2 * st.sums({"x": c1}, W[0])["x"])


def test_unit_counts_equal_draw_weights():
    units = np.array(["a", "a", "b", "c", "c", "c", "d", "x"], dtype=object)
    base = np.array([0, 1, 2, 3, 4, 5, 6])                       # episode 7 belongs to another split
    W = st.draw_weights(base, units, 8, np.random.default_rng(3), 50)
    idx, keys = st.unit_index(base, units)
    assert keys == ["a", "b", "c", "d"] and idx.tolist() == [0, 0, 1, 2, 2, 2, 3]
    C = st.draw_unit_counts(len(keys), np.random.default_rng(3), 50)
    assert np.array_equal(C[:, idx], W[:, base]) and (W[:, 7] == 0).all()
    assert (C.sum(1) == len(keys)).all()                           # as many draws as units


def test_seed_avg_counts_and_nan():
    vals = np.array([[0.1, 0.4], [np.nan, 0.5], [0.3, np.nan]])  # [S=3, R=2]
    C = np.array([[2, 1, 0], [0, 0, 3]])                          # resample 0: seed 0 twice, seed 1 once; resample 1: seed 2 x3
    m, k = st.seed_avg(vals, C)
    assert m[0] == pytest.approx(0.1) and k[0] == 1               # the undefined seed is left out and counted
    assert np.isnan(m[1]) and k[1] == 3                           # every drawn seed undefined -> NaN, never 0
    # the count-weighted mean equals the mean over the drawn index list
    rng = np.random.default_rng(5)
    v = rng.random((7, 40))
    draws = rng.integers(0, 7, (40, 7))
    Cc = np.stack([np.bincount(d, minlength=7) for d in draws])
    m2, _ = st.seed_avg(v, Cc)
    assert np.allclose(m2, [v[d, r].mean() for r, d in enumerate(draws)], rtol=0, atol=1e-15)


def test_point_weights_and_sums():
    w = st.point_weights([1, 3], 5)
    assert list(w) == [0, 1, 0, 1, 0]
    s = st.sums({"n": np.arange(10.0).reshape(2, 5)}, w)
    assert list(s["n"]) == [1 + 3, 6 + 8]


def test_interval_nan():
    lo, hi = st.interval(np.r_[np.full(5, np.nan), np.arange(100.0)])
    assert lo == pytest.approx(np.percentile(np.arange(100.0), 2.5)) and hi == pytest.approx(np.percentile(np.arange(100.0), 97.5))
    assert all(np.isnan(st.interval([np.nan, np.nan])))


def test_aurc_agrees_with_development_code_without_nan():
    """Where no fix applies (no undefined point), E2 equals the development implementation (scripts/h1_confirm.aurc)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import h1_confirm
    except Exception as e:  # noqa: BLE001  (h1_confirm imports summarize_gates; skip only if that import fails)
        pytest.skip(f"development module not importable here: {e}")
    rng = np.random.default_rng(3)
    for _ in range(50):
        cov = np.sort(rng.uniform(0.0, 1.0, 15))
        risk = rng.uniform(0.0, 0.3, 15)
        ai = float(rng.uniform(0.1, 0.4))
        assert st.aurc(cov, risk, ai) == pytest.approx(h1_confirm.aurc(cov, risk, ai), abs=1e-15)
