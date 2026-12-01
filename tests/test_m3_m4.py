"""Interface tests for the M3 proposer and the M4 gates (plan 8.6): shapes, masking, causal
padding, risk range, metric bookkeeping. No ray tracing and no Sionna objects are needed."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.eval.closed_loop import aggregate, episode_metrics, step_labels
from src.gate.gates import AlwaysGate, ConfidenceGate, HeuristicGate, LearnedGate
from src.gate.models import GATE_INPUT_NAMES, build_gru, build_window_mlp
from src.gate.oracle import OracleGate
from src.proposer.learned import TorchProposer
from src.proposer.models import build_gru as build_gru_proposer
from src.proposer.models import build_mlp, build_transformer
from src.sim.replay_env import FEATURE_CENTRE, FEATURE_NAMES, FEATURE_SCALE, EpisodeBatch

F, K = len(FEATURE_NAMES), 26


@pytest.mark.parametrize("build", [build_transformer, build_gru_proposer, build_mlp])
def test_proposer_models_shape_and_masking(build):
    torch.manual_seed(0)
    net = build().eval()
    x = torch.randn(5, 32, F)
    y = net(x)
    assert y.shape == (5, K) and torch.isfinite(y).all()
    x2 = x.clone()
    drop = [i for i, m in enumerate(net.mask.tolist()) if m == 0.0]
    assert 14 in drop and 15 in drop                       # scenario metadata is always masked
    x2[..., drop] += 100.0
    assert torch.allclose(net(x2), y, atol=1e-5)           # masked inputs cannot influence the proposal


def test_fixed_input_scaling_is_data_independent():
    assert len(FEATURE_CENTRE) == len(FEATURE_SCALE) == F
    assert min(FEATURE_SCALE) >= 1.0                       # no tiny scale that could blow up under shift
    assert len(GATE_INPUT_NAMES) == F + 2


def test_torch_proposer_outputs_one_mcs_and_confidence():
    torch.manual_seed(0)
    prop = TorchProposer(build_transformer(), mcs_min=2, context_len=32,
                         mean=np.array(FEATURE_CENTRE, np.float32), std=np.array(FEATURE_SCALE, np.float32))
    for t in (0, 5, 40):                                   # zero-padded start and full window
        ctx = {"feature_hist": np.random.default_rng(t).normal(size=(4, t + 1, F)).astype(np.float32)}
        a, conf = prop.act(ctx)
        assert a.shape == (4,) and a.dtype == np.int32 and a.min() >= 2 and a.max() <= 27
        assert conf.shape == (4,) and (conf > 0).all() and (conf <= 1).all()


@pytest.mark.parametrize("build,L", [(build_window_mlp, 8), (build_gru, 64)])
def test_gate_models_heads(build, L):
    torch.manual_seed(0)
    net = build().eval()
    out = net(torch.randn(3, L, F + 2))
    assert set(out) == {"viol", "gain", "defer"} and all(v.shape == (3,) for v in out.values())


def test_learned_gate_risk_and_history():
    torch.manual_seed(0)
    prop = SimpleNamespace(last_conf=np.full(4, 0.9, np.float32))
    mean = np.array(FEATURE_CENTRE + [14.0, 1.0], np.float32)
    std = np.array(FEATURE_SCALE + [8.0, 0.1], np.float32)
    g = LearnedGate(build_gru(hidden=16, layers=1), mean, std, context_len=8, proposer=prop)
    g.reset(4)
    rng = np.random.default_rng(0)
    hist = rng.normal(size=(4, 20, F)).astype(np.float32)
    for t in range(20):
        ctx = {"t": t, "feature_hist": hist[:, :t + 1], "features": hist[:, t]}
        r = g.risk(ctx, np.full(4, 10), np.full(4, 8))
        assert r.shape == (4,) and (r >= 0).all() and (r <= 1).all()
    g.eta = 2.0
    assert g(ctx, np.full(4, 10), np.full(4, 8)).all()      # risk <= eta -> trust
    g.eta = -1.0
    assert not g(ctx, np.full(4, 10), np.full(4, 8)).any()


def test_simple_gates():
    ctx = {"features": np.zeros((3, F), np.float32)}
    ctx["features"][:, 6] = [0.0, 0.5, 1.0]
    assert AlwaysGate(True)(ctx, np.zeros(3), np.zeros(3)).all() and not AlwaysGate(False)(ctx, np.zeros(3), np.zeros(3)).any()
    h = HeuristicGate("excess", eta=0.0)
    assert h(ctx, np.array([5, 9, 12]), np.array([6, 9, 10])).tolist() == [True, True, False]
    n = HeuristicGate("nack", eta=0.5)
    assert n(ctx, np.zeros(3), np.zeros(3)).tolist() == [True, True, False]
    c = ConfidenceGate(SimpleNamespace(last_conf=np.array([0.99, 0.6, 0.2], np.float32)), eta=0.5)
    assert c(ctx, np.zeros(3), np.zeros(3)).tolist() == [True, True, False]


def _toy():
    """2 episodes, 6 steps, 3 MCS: hand-made grids so that every metric can be checked by hand."""
    B, N, Kk = 2, 6, 3
    bler = np.tile(np.array([0.0, 0.05, 0.5], np.float32), (B, N, 1))        # MCS index 2 violates
    se_nom = np.array([1.0, 2.0, 3.0], np.float32)
    se = (1 - bler) * se_nom
    loss = -se + 10 * np.maximum(bler - 0.1, 0)
    batch = EpisodeBatch(bler=bler, sinr_eff_db=np.zeros_like(bler), se_nominal=se_nom, uniform=np.full((B, N), 0.9, np.float32),
                         cqi_noise_db=np.zeros((B, N), np.float32), num_re=100, mcs_min=2, speed_kmh=np.zeros(B, np.float32),
                         family_id=np.zeros(B, np.float32), fb=[])
    info = {"grids": {"se": se, "loss": loss}}
    lab = SimpleNamespace(mcs_min=2, bler_target=0.1, margin=0.0)
    u_safe = np.full((B, N), 3)                                              # index 1: fine
    u_ai = np.array([[4, 4, 3, 3, 2, 2], [4, 3, 3, 3, 3, 3]])                # index 2 = violation
    kappa = np.array([[1, 0, 1, 0, 1, 0], [1, 1, 0, 0, 0, 0]], bool)
    u_exec = np.where(kappa, u_ai, u_safe)
    harq = (0.9 >= bler[np.arange(B)[:, None], np.arange(N)[None, :], u_exec - 2]).astype(np.int8)
    r = {"u_ai": u_ai, "u_safe": u_safe, "u_executed": u_exec, "kappa": kappa, "harq": harq,
         "se_realized": harq * se_nom[u_exec - 2]}
    return batch, info, lab, r


def test_closed_loop_metrics_match_hand_calculation():
    batch, info, lab, r = _toy()
    lb = step_labels(batch, info, r, lab)
    assert lb["viol"].sum() == 3 and lb["defer"].sum() == 12 - 3 - 2          # 3 violations; 2 proposals below safe lose SE
    m = episode_metrics(batch, info, r, lab, warm=0)
    a = aggregate(m, np.array([True, True]))
    assert a["episodes"] == 2 and a["trust_rate"] == pytest.approx(5 / 12)
    assert a["viol_trust"] == pytest.approx(2 / 5)                             # Eq. 22: trusted steps with BLER(u_ai) > beta
    assert a["deferral"] == pytest.approx(7 / 12)
    assert np.isfinite(a["se"]) and 0 <= a["bler"] <= 1
    o = OracleGate(info["grids"]["loss"], 2)
    k = o({"t": 0}, r["u_ai"][:, 0], r["u_safe"][:, 0])
    assert k.tolist() == [False, False]                                        # both proposals violate at t = 0
