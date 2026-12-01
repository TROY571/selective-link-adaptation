"""V4 (plan amendment A1) unit tests, V4 log 5.3: the unbounded raw-history reference reproduces its full-sequence forward
step by step; the ensemble gate is the mean of its members; the refined operating point lies in the bracketing interval
and reduces to the 15-candidate point with zero rounds; the subset batch keeps every per-episode array aligned."""
import os
import sys
import types

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.gate.gates import EnsembleGate  # noqa: E402
from src.gate.models import GRUGate  # noqa: E402


def test_raw_full_step_equals_sequence_forward():
    torch.manual_seed(0)
    m = GRUGate(hidden=16, layers=2).eval()
    x = torch.randn(3, 40, 18)
    with torch.no_grad():
        seq = m(x, seq=True)
        h = None
        outs = {k: [] for k in seq}
        for t in range(x.shape[1]):
            o, h = m.step(x[:, t], h)
            for k in o:
                outs[k].append(o[k])
    for k in seq:
        assert torch.allclose(torch.stack(outs[k], 1), seq[k], atol=1e-6), k
    assert h.shape == (2, 3, 16) and m.d == 16 and m.recurrent     # the carried state: layers x B x hidden


def test_raw_full_window_form_unchanged():
    """The window form (plan Table 7 row) is the last step of the sequence form over the same window."""
    torch.manual_seed(1)
    m = GRUGate(hidden=8, layers=2).eval()
    x = torch.randn(2, 12, 18)
    with torch.no_grad():
        a, b = m(x), m(x, seq=True)
    for k in a:
        assert torch.allclose(a[k], b[k][:, -1], atol=1e-6), k


def test_ensemble_gate_is_the_mean_of_its_members():
    class Member:
        def __init__(self, r):
            self.r, self.prop, self.resets = np.asarray(r, np.float32), None, 0

        def reset(self, B):
            self.resets += 1

        def risk(self, ctx, u_ai, u_safe):
            return self.r
    ms = [Member([0.2, 0.4]), Member([0.4, 0.8]), Member([0.6, 0.0])]
    g = EnsembleGate(ms, name="ens")
    g.reset(2)
    assert all(m.resets == 1 for m in ms)
    np.testing.assert_allclose(g.risk({}, None, None), [0.4, 0.4], atol=1e-7)
    g.eta = 0.4
    assert g({}, None, None).tolist() == [True, True]
    view = object()                                     # the batched lane binds its proposer view: every member sees it
    g.prop = view
    assert g.prop is view and all(m.prop is view for m in ms)


def test_refine_threshold_bisection():
    from refine_eta import bisect_eta
    # a monotone synthetic sweep: viol(eta) rises with eta; alpha = 0.13; candidates 0.1 .. 0.9
    def viol(eta):
        return 0.05 + 0.2 * eta
    cands = np.linspace(0.1, 0.9, 15)
    rows = {float(e): viol(e) for e in cands}
    eta0 = max(e for e in cands if rows[float(e)] <= 0.13)          # 0.4 -> viol 0.13 ok? 0.05+0.08 = 0.13 <= 0.13
    eta1 = min(e for e in cands if rows[float(e)] > 0.13)
    got0, _ = bisect_eta(lambda e: viol(e) <= 0.13, eta0, eta1, rounds=0)
    assert got0 == eta0
    got, tried = bisect_eta(lambda e: viol(e) <= 0.13, eta0, eta1, rounds=3)
    assert eta0 <= got < eta1 and len(tried) == 3 and got >= eta0
    hi = min([e for e in tried if viol(e) > 0.13] + [eta1])            # the failing side of the final bracket
    assert viol(got) <= 0.13 and (hi - got) <= (eta1 - eta0) / 8 + 1e-12


def test_subset_batch_alignment():
    from src.eval.batched import subset_batch
    from src.sim.episode_io import EpisodeBatch
    B, N, K = 5, 7, 3
    rng = np.random.default_rng(0)
    batch = EpisodeBatch(bler=rng.random((B, N, K)), sinr_eff_db=rng.random((B, N, K)), se_nominal=np.arange(K, dtype=np.float32),
                         uniform=rng.random((B, N)), cqi_noise_db=rng.random((B, N)), num_re=100, mcs_min=2,
                         speed_kmh=np.arange(B, dtype=np.float32), family_id=np.zeros(B, np.float32), fb=[types.SimpleNamespace(window=8, i=i) for i in range(B)])
    info = {"episode_ids": [f"e{i}" for i in range(B)], "meta": [{"i": i} for i in range(B)], "labels_cfg": {}, "baseline_cfg": {},
            "grids": {"se": rng.random((B, N, K)), "loss": rng.random((B, N, K))}, "files": [f"f{i}" for i in range(B)]}
    mask = np.array([True, False, True, False, True])
    b2, i2 = subset_batch(batch, info, mask)
    idx = np.flatnonzero(mask)
    np.testing.assert_array_equal(b2.bler, batch.bler[idx])
    np.testing.assert_array_equal(b2.speed_kmh, batch.speed_kmh[idx])
    assert [f.i for f in b2.fb] == idx.tolist() and i2["episode_ids"] == ["e0", "e2", "e4"] and i2["files"] == ["f0", "f2", "f4"]
    np.testing.assert_array_equal(i2["grids"]["loss"], info["grids"]["loss"][idx])


class _FakeLabeler:
    """Logistic AWGN TBLER curves (centre 2 dB apart, scale 0.3 dB) for K = 6 MCS, like the exact-CBS tables."""

    def __init__(self):
        self.cfg = types.SimpleNamespace(mcs_values=np.arange(2, 8), bler_target=0.1)
        self.c = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
        self._exact = True

    def exact_tbler(self, sinr_eff_db):
        return 1.0 / (1.0 + np.exp((np.asarray(sinr_eff_db, np.float64) - self.c[None, :]) / 0.3))

    def spectral_efficiency_nominal(self, num_re):
        return np.arange(1, 7, dtype=np.float64)


def _rollout(policy, gamma_true, steps, harq_delay=1, speed=0.0, seed=0):
    """A static AWGN channel at gamma_true with Bernoulli(1 - BLER) ACKs; returns (mcs, est, ack) per step."""
    from src.proposer.classical import BlerTable
    tb = policy.tb
    rng = np.random.default_rng(seed)
    B = len(gamma_true)
    policy.reset(B)
    u_exec, ack = np.zeros((B, steps), np.int64), np.zeros((B, steps), np.int64)
    est = np.zeros((B, steps))
    for t in range(steps):
        ctx = {"t": t, "harq_known": np.full(B, t - harq_delay), "harq_hist": ack[:, :t], "u_exec_hist": u_exec[:, :t],
               "speed_kmh": np.full(B, speed)}
        m, e = policy.act(ctx)
        u_exec[:, t], est[:, t] = m, e
        bl = tb.bler(m - tb.mcs_min, gamma_true)
        ack[:, t] = rng.random(B) >= bl
    return u_exec, est, ack


def test_bler_table_and_illa():
    from src.proposer.classical import BlerTable
    tb = BlerTable(_FakeLabeler(), 100, lo_db=-5, hi_db=15, step_db=0.05)
    assert tb.table.shape == (len(tb.grid), 6) and tb.mcs_min == 2
    col = tb.illa(np.array([5.0, -4.0, 14.0]), np.array([0.1, 0.1, 0.1]))
    # at 5 dB the MCS centred at 4 dB has BLER 1/(1+e^(1/0.3)) = 0.034 <= 0.1, the one at 6 dB has 0.97: column 2
    assert col.tolist() == [2, 0, 5]
    c, s = tb.sigmoid_fit()
    np.testing.assert_allclose(c, [0, 2, 4, 6, 8, 10], atol=0.06)
    assert np.all(s == 0.5)                                       # true scale 0.3 dB, clipped to SALAD's 0.5 floor


def test_salad_tracks_a_static_channel():
    from src.proposer.classical import BlerTable, SALADPolicy
    pol = SALADPolicy(BlerTable(_FakeLabeler(), 100, lo_db=-5, hi_db=15, step_db=0.05), tau=0.1)
    g = np.array([5.3, 9.1])
    u, est, ack = _rollout(pol, g, 600)
    # after the transient the estimate sits at the SINR and the long-term BLER is near the 10 % target
    assert np.all(np.abs(est[:, 300:].mean(1) - g) < 1.0)
    bler = 1 - ack[:, 300:].mean(1)
    assert np.all(np.abs(bler - 0.1) < 0.06), bler
    assert pol.probes >= 0


def test_lts_concentrates_on_a_static_channel():
    from src.proposer.classical import BlerTable, LTSPolicy
    pol = LTSPolicy(BlerTable(_FakeLabeler(), 100, lo_db=-5, hi_db=15, step_db=0.05), carrier_hz=3.5e9, step_s=5e-3)
    g = np.array([5.3, 9.1])
    u, est, ack = _rollout(pol, g, 300, speed=0.0)
    mean = (pol.pmf * pol.theta[None, :]).sum(1)
    assert np.all(np.abs(mean - g) < 1.5), mean
    assert np.all(np.abs(est[:, 150:].mean(1) - g) < 1.5)
    # with the vehicular relaxation the PMF stays spread: its std is well above the static case
    pol2 = LTSPolicy(BlerTable(_FakeLabeler(), 100, lo_db=-5, hi_db=15, step_db=0.05), carrier_hz=3.5e9, step_s=5e-3)
    _rollout(pol2, g, 300, speed=30.0)
    sd = lambda p: np.sqrt(((pol2.theta[None, :] - (p.pmf * pol2.theta).sum(1, keepdims=True)) ** 2 * p.pmf).sum(1))  # noqa: E731
    assert np.all(sd(pol2) > sd(pol))
    assert abs(pol2.sigma_per_kmh * 3 - 0.3 * 1.75 * np.sqrt(5)) < 1e-9


def test_salad_cqi_offset_form():
    from src.proposer.classical import BlerTable, SALADPolicy
    pol = SALADPolicy(BlerTable(_FakeLabeler(), 100, lo_db=-5, hi_db=15, step_db=0.05), tau=0.1, cqi_offset=True)
    assert pol.name == "salad_cqi"
    pol.reset(2)
    B, steps, g = 2, 400, np.array([5.3, 9.1])
    rng = np.random.default_rng(1)
    u_exec, ack = np.zeros((B, steps), np.int64), np.zeros((B, steps), np.int64)
    est = np.zeros((B, steps))
    for t in range(steps):
        ctx = {"t": t, "harq_known": np.full(B, t - 1), "harq_hist": ack[:, :t], "u_exec_hist": u_exec[:, :t],
               "speed_kmh": np.zeros(B), "reports": (g + 2.0)[:, None] + np.zeros((B, 8))}        # reports biased by +2 dB
        m, e = pol.act(ctx)
        u_exec[:, t], est[:, t] = m, e
        ack[:, t] = rng.random(B) >= pol.tb.bler(m - pol.tb.mcs_min, g)
    # the learned offset compensates the report bias (time average: the estimate moves by up to 2 dB per NACK with the
    # clipped scale), and the long-term BLER sits near the target
    assert np.all(np.abs(est[:, 200:].mean(1) - g) < 1.5)
    assert np.all(np.abs(1 - ack[:, 200:].mean(1) - 0.1) < 0.06)


def test_threshold_lane_split_is_deterministic_and_ordered():
    from src.eval.batched import ThresholdLane, RecordingThresholdLane, FixedLane, chunks, split_lane

    class G:
        name = "g"
    etas = [0.1 * i for i in range(15)]
    parts = split_lane(ThresholdLane(G(), etas), 8)
    assert [p.etas for p in parts] == [etas[:8], etas[8:]] and all(isinstance(p, ThresholdLane) for p in parts)
    parts = split_lane(RecordingThresholdLane(G(), etas), 4)
    assert [len(p.etas) for p in parts] == [4, 4, 4, 3] and all(isinstance(p, RecordingThresholdLane) for p in parts)
    assert sum((p.etas for p in parts), []) == etas
    fx = FixedLane(G(), "f")
    assert split_lane(fx, 2) == [fx] and split_lane(ThresholdLane(G(), [0.5]), 1)[0].etas == [0.5]
    groups = list(chunks([fx, ThresholdLane(G(), etas), fx], 8))
    assert [sum(ln.copies for ln in g) for g in groups] == [1 + 1, 8, 7 + 1] or [sum(ln.copies for ln in g) for g in groups] == [1, 8, 7 + 1]
