"""Pieces of the M7 profiling (src/profiling/timing.py, scripts/profile_gate.py; M7 log 3.2-3.3, 5)."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from src.gate.gates import StatefulGate
from src.gate.models import TrustStateGate
from src.profiling.timing import CudaPeak, param_count, quantiles, state_dict_bytes, time_calls
from src.sim.replay_env import FEATURE_CENTRE, FEATURE_SCALE
from profile_gate import carried_state_bytes, split_parts  # noqa: E402


def test_quantiles_are_the_plan_statistics():
    t = np.arange(1, 1001, dtype=float)                      # 1..1000 ms
    q = quantiles(t)
    assert q["median"] == pytest.approx(500.5) and q["p95"] == pytest.approx(np.percentile(t, 95))
    assert q["p99"] == pytest.approx(np.percentile(t, 99)) and q["mean"] == pytest.approx(500.5) and q["n"] == 1000


def test_state_dict_bytes_and_params():
    m = torch.nn.Sequential(torch.nn.Linear(16, 8), torch.nn.Linear(8, 1))
    assert param_count(m) == 16 * 8 + 8 + 8 + 1
    assert state_dict_bytes(m) == 4 * param_count(m)         # float32, no buffers
    g = TrustStateGate(d=16)
    assert state_dict_bytes(g) == 4 * param_count(g) + 4 * 16  # + the float32 mask buffer of 16 inputs
    tied = torch.nn.Linear(8, 8, bias=False)
    tied2 = torch.nn.Linear(8, 8, bias=False)
    tied2.weight = tied.weight                                  # one tensor under two keys counts once
    assert state_dict_bytes(torch.nn.Sequential(tied, tied2)) == 4 * 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_state_dict_bytes_same_on_gpu_with_flattened_rnn_weights():
    gru = torch.nn.GRU(18, 64, batch_first=True)
    cpu_bytes = state_dict_bytes(gru)
    gru = gru.cuda()
    gru.flatten_parameters()                                    # cuDNN: every weight a view of one storage
    assert state_dict_bytes(gru) == cpu_bytes == 4 * param_count(gru)


def test_time_calls_counts_and_warmup_on_cpu():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
    out = time_calls(fn, 50, "cpu", warmup=7)
    assert "event" not in out and len(out["wall"]) == 50 and calls["n"] == 57
    assert all(x >= 0 for x in out["wall"])


def _rep(T=120, seed=0):
    rng = np.random.default_rng(seed)
    f = (rng.normal(size=(1, T, 16)) * np.array(FEATURE_SCALE) + np.array(FEATURE_CENTRE)).astype(np.float32)
    f[..., 14] = 25.0
    f[..., 15] = 0.0
    return {"features": f, "u_ai": rng.integers(2, 28, (1, T)), "u_safe": rng.integers(2, 28, (1, T)),
            "conf": rng.random((1, T)).astype(np.float32)}


def test_split_parts_reproduce_the_trust_gate_step():
    torch.manual_seed(0)
    net = TrustStateGate(d=8, drop_inputs=(15,)).eval()
    mean = np.array(FEATURE_CENTRE + [14.0, 1.0], np.float32)
    std = np.array(FEATURE_SCALE + [8.0, 0.1], np.float32)
    mean[[14, 15]], std[[14, 15]] = 0.0, 1.0
    prop = SimpleNamespace(last_conf=None)
    g = StatefulGate(net, mean, std, prop, regime_kmh=7.0)
    rep = _rep()
    phi_fn, head_fn = split_parts(g, rep, "cpu")
    with torch.no_grad():
        xi, _ = phi_fn()
        out = head_fn()
        # the same input through the gate's own step (zero state, as the closures use)
        t = 100
        x = np.concatenate([rep["features"][:, t], rep["u_ai"][:, t][:, None].astype(np.float32), rep["conf"][:, t][:, None]], -1)
        from src.gate.models import apply_regime
        xn = (torch.as_tensor(apply_regime(x, 7.0)) - torch.as_tensor(mean)) / torch.as_tensor(std)
        ref, h = net.step(xn, None)
    assert torch.allclose(out["viol"][:, 0], ref["viol"], atol=1e-6) and torch.allclose(xi[:, 0], h[0], atol=1e-6)
    assert carried_state_bytes(g) == 4 * 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_event_and_wall_times_agree_on_cuda():
    x = torch.randn(64, 64, device="cuda")
    w = torch.randn(64, 64, device="cuda")
    out = time_calls(lambda: x @ w, 200, "cuda", warmup=20)
    e, wl = quantiles(out["event"]), quantiles(out["wall"])
    assert e["median"] > 0 and wl["median"] >= 0.5 * e["median"]      # the wall time includes the launch and the sync
    with CudaPeak("cuda:0") as pk:
        y = torch.zeros(1 << 20, device="cuda")
    assert pk.overhead >= 4 * (1 << 20) and y.numel() == 1 << 20
