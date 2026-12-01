"""Pieces of the M6 analysis (scripts/eval_shift.py, scripts/shift_tables.py; M6 log 3.2-3.7)."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from eval_shift import calib, loss_sum  # noqa: E402
from run_summary import EvalCache  # noqa: E402
from shift_tables import Boot, per_seed_calib, seed_mean  # noqa: E402


def test_calib_bins_and_ece():
    rng = np.random.default_rng(1)
    p = rng.random((3, 50))
    p[0, 0], p[1, 1] = 1.0, 0.0                          # edge values: p = 1 falls in the last bin, p = 0 in the first
    y = rng.random((3, 50)) < p
    mask = rng.random((3, 50)) < 0.7
    c = calib(p, y, mask, 15)
    for e in range(3):
        for b in range(15):
            inb = mask[e] & (np.minimum((p[e] * 15).astype(int), 14) == b)
            assert c["n"][e, b] == inb.sum()
            assert np.isclose(c["p"][e, b], np.clip(p[e], 1e-6, 1 - 1e-6)[inb].sum())
            assert np.isclose(c["y"][e, b], y[e][inb].sum())
    assert c["n"][0, 14] >= 1 and c["n"][1, 0] >= 0
    assert np.allclose(c["steps"], mask.sum(1))
    # ECE from the stored sums = sum_b (n_b / N) |mean p_b - mean y_b| over all three episodes
    ece = per_seed_calib({k: v.sum(0) for k, v in c.items()})["ece"]
    n, sp, sy = c["n"].sum(0), c["p"].sum(0), c["y"].sum(0)
    direct = sum(n[b] / n.sum() * abs(sp[b] / n[b] - sy[b] / n[b]) for b in range(15) if n[b] > 0)
    assert np.isclose(ece, direct)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    assert np.isclose(c["brier"].sum(), ((pc - y) ** 2)[mask].sum())
    assert np.isclose(c["ll"].sum(), -(y * np.log(pc) + (1 - y) * np.log1p(-pc))[mask].sum())


def test_loss_sum_is_plan_eq13_of_the_executed_action():
    rng = np.random.default_rng(2)
    B, N, K, warm, mcs_min = 2, 12, 5, 3, 2
    bler, se = rng.random((B, N, K)), 5 * rng.random((B, N, K))
    loss = -se + 10 * np.maximum(bler - 0.1, 0)          # plan Eq. 13, lambda_BLER = 10, beta = 0.1
    u = rng.integers(mcs_min, mcs_min + K, (B, N))
    got = loss_sum({"grids": {"loss": loss}}, SimpleNamespace(bler=bler), {"u_executed": u}, SimpleNamespace(mcs_min=mcs_min), warm)
    want = [sum(-se[b, t, u[b, t] - mcs_min] + 10 * max(bler[b, t, u[b, t] - mcs_min] - 0.1, 0) for t in range(warm, N)) for b in range(B)]
    assert np.allclose(got, want)


def test_weighted_bootstrap_equals_index_resampling():
    rng = np.random.default_rng(3)
    fam = np.array(["id"] * 6 + ["mild"] * 4 + ["hard"] * 5)
    split = np.array(["test"] * 15)
    tiles = [("id", 0, 0), ("id", 0, 0), ("id", 1, 0), ("id", 2, 0), ("id", 2, 0), ("id", 2, 0),
             ("mild", 0, 0), ("mild", 1, 0), ("mild", 1, 0), ("mild", 2, 0),
             ("hard", 0, 0), ("hard", 0, 0), ("hard", 1, 0), ("hard", 2, 0), ("hard", 3, 0)]
    clusters = np.empty(len(tiles), dtype=object)      # one tuple per episode, as h1_confirm.cluster_ids builds it
    for i, t in enumerate(tiles):
        clusters[i] = t
    a = rng.random((4, 15))
    bt = Boot(fam, split, clusters, {"g": 4}, boot=7, seed=0)
    for f in ("id", "mild", "hard"):
        F = bt.f[f]
        res, pt = bt.sums(a, f)
        tiles = {}
        for i in F["base"]:
            tiles.setdefault(clusters[i], []).append(i)
        groups = list(tiles.values())
        assert np.allclose(pt, a[:, F["base"]].sum(1))
        for r in range(7):                               # the counts W[r] = how often each tile was drawn
            idx = np.concatenate([groups[t] * int(w) for t, w in enumerate(F["W"][r]) if w > 0])
            assert np.allclose(res[r], a[:, idx].sum(1))
        b3 = np.stack([a, 2 * a, 3 * a], -1)              # the bin version gives the same sums per bin
        res3, pt3 = bt.sums(b3, f)
        assert np.allclose(res3[..., 2], 3 * res) and np.allclose(pt3[:, 1], 2 * pt)


def test_seed_mean_skips_nan_and_weights_by_counts():
    v = np.array([[1.0, 3.0, np.nan], [2.0, 2.0, 2.0]])
    C = np.array([[2.0, 1.0, 5.0], [0.0, 3.0, 0.0]])
    assert np.allclose(seed_mean(v, C), [(2 * 1 + 3) / 3, 2.0])


def test_run_summary_never_reads_a_pass_that_failed_q2(tmp_path):
    np.savez(tmp_path / "m6_s0.npz", family=np.array(["id"]), split=np.array(["test"]))
    for mism, ok in ((0, True), (3, False)):
        (tmp_path / "m6meta_s0.json").write_text(json.dumps({"checks": {"q2_mismatches": mism, "episode_order": True}}))
        cache = EvalCache({os.path.normpath("ev"): str(tmp_path)})
        if ok:
            assert cache.load_m6("ev", "s0") is not None and cache.load_m6("ev", "s1") is None
        else:
            with pytest.raises(AssertionError, match="Q2 failed"):
                cache.load_m6("ev", "s0")
