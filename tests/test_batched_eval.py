"""Batched lanes must reproduce sequential roll-outs (src/eval/batched.py)."""
from types import SimpleNamespace

import numpy as np

from src.eval.batched import FixedLane, ThresholdLane, _Composite, _PropView, _sub, chunks, tile_batch
from src.gate.gates import HeuristicGate
from src.sim.replay_env import EpisodeBatch, FeedbackConfig


def test_sub_ctx_and_prop_view_slice_only_batch_arrays():
    n = 6
    ctx = {"t": 3, "features": np.arange(n * 2).reshape(n, 2), "harq_known": np.arange(n), "num_re": np.full(n, 7)}
    s = _sub(ctx, slice(2, 4), n)
    assert s["t"] == 3 and s["features"].tolist() == [[4, 5], [6, 7]] and s["harq_known"].tolist() == [2, 3]
    v = _PropView(SimpleNamespace(last_conf=np.arange(n) / 10), slice(4, 6))
    assert v.last_conf.tolist() == [0.4, 0.5]


def test_threshold_lane_equals_separate_gates():
    B, F = 3, 16
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(B, F)).astype(np.float32)
    ua, us = np.array([10, 5, 8]), np.array([7, 7, 7])
    etas = [-1.0, 1.0, 5.0]
    lane = ThresholdLane(HeuristicGate("excess"), etas)
    lane.bind(0, B, SimpleNamespace(last_conf=np.ones(B * 3)))
    comp = _Composite([lane], B * 3)
    big = {"features": np.concatenate([feats] * 3), "t": 0}
    k = comp(big, np.concatenate([ua] * 3), np.concatenate([us] * 3))
    for c, eta in enumerate(etas):
        assert k[c * B:(c + 1) * B].tolist() == HeuristicGate("excess", eta)({"features": feats}, ua, us).tolist()


def test_tile_and_chunks():
    b = EpisodeBatch(bler=np.zeros((2, 4, 3)), sinr_eff_db=np.zeros((2, 4, 3)), se_nominal=np.ones(3), uniform=np.zeros((2, 4)),
                     cqi_noise_db=np.zeros((2, 4)), num_re=1, mcs_min=2, speed_kmh=np.zeros(2), family_id=np.zeros(2),
                     fb=[FeedbackConfig(), FeedbackConfig()])
    t = tile_batch(b, 3)
    assert t.bler.shape == (6, 4, 3) and len(t.fb) == 6 and t.se_nominal.shape == (3,)
    lanes = [FixedLane(None, "a"), ThresholdLane(HeuristicGate("nack"), [0, 1, 2]), ThresholdLane(HeuristicGate("nack"), [0] * 5)]
    parts = list(chunks(lanes, 4, split=False))                        # the first study's composition: lanes kept whole
    assert [sum(ln.copies for ln in p) for p in parts] == [4, 5]
    parts = list(chunks(lanes, 4))                                     # since 2026-10-09 (V4 log 10): oversized lanes split
    assert [sum(ln.copies for ln in p) for p in parts] == [4, 4, 1]
    assert all(len({id(ln.gate) for ln in p}) == len(p) for p in parts)  # a gate never twice in one roll-out (run_lanes asserts it)
