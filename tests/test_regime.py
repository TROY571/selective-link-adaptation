"""Mobility-regime input of the plan-compliant rerun (plan Table 4 scenario metadata, M5 log 19; plan 8.6):
the transform itself, that only the regime (not the raw speed) reaches a gate, that the training path of
scripts/train_gate.py and the evaluation path of src.gate.gates build the same gate input, and that checkpoints
without the setting (every gate trained before 2026-10-06) are evaluated exactly as before."""
import importlib.util
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.gate.gates import LearnedGate, StatefulGate
from src.gate.models import REGIME_INPUT, TrustStateGate, apply_regime, build_gru, build_window_mlp
from src.sim.replay_env import FEATURE_CENTRE, FEATURE_NAMES, FEATURE_SCALE

CENTRE = np.array(FEATURE_CENTRE + [14.0, 1.0], np.float32)
SCALE = np.array(FEATURE_SCALE + [8.0, 0.1], np.float32)


def _norm(regime: bool):
    """mean / std exactly as scripts/train_gate.py builds them for --drop-inputs 15 [--regime-kmh 7]."""
    mean, std = CENTRE.copy(), SCALE.copy()
    mean[15], std[15] = 0.0, 1.0
    if regime:
        mean[REGIME_INPUT], std[REGIME_INPUT] = 0.0, 1.0
    return mean, std


def _raw(B=3, T=30, seed=0, speeds=(4.0, 7.0, 25.0)):
    """Raw gate inputs [B, T, 18], one constant speed per episode (pedestrian, boundary, vehicle)."""
    rng = np.random.default_rng(seed)
    x = (rng.normal(size=(B, T, 18)) * SCALE + CENTRE).astype(np.float32)
    x[..., 16] = rng.integers(2, 28, size=(B, T))          # raw MCS proposal
    x[..., REGIME_INPUT] = np.array(speeds, np.float32)[:B, None]
    x[..., 15] = 0.0
    return x


def test_regime_transform():
    assert FEATURE_NAMES[REGIME_INPUT] == "speed_kmh"
    x = np.zeros((5, 18), np.float32)
    x[:, 0] = 1.5
    x[:, REGIME_INPUT] = [3.0, 6.99, 7.0, 7.01, 50.0]
    y = apply_regime(x, 7.0)
    assert y[:, REGIME_INPUT].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]     # >= 7 km/h = vehicle (the generator's split)
    keep = [i for i in range(18) if i != REGIME_INPUT]
    assert np.array_equal(y[:, keep], x[:, keep])
    assert x[2, REGIME_INPUT] == 7.0                                       # the input is not changed in place
    assert torch.equal(apply_regime(torch.as_tensor(x), 7.0), torch.as_tensor(y))
    assert apply_regime(x, None) is x                                      # off: nothing changes


def test_only_the_regime_reaches_the_gate():
    torch.manual_seed(0)
    m = TrustStateGate(d=8, drop_inputs=(15,)).eval()
    mean, std = (torch.as_tensor(v) for v in _norm(True))
    out = lambda x: m((torch.as_tensor(apply_regime(x, 7.0)) - mean) / std)["viol"]  # noqa: E731
    raw = _raw()
    a, b, c = raw.copy(), raw.copy(), raw.copy()
    a[..., REGIME_INPUT], b[..., REGIME_INPUT], c[..., REGIME_INPUT] = 10.0, 45.0, 5.0
    with torch.no_grad():
        assert torch.equal(out(a), out(b))            # two vehicle speeds: identical gate input and output
        assert not torch.allclose(out(a), out(c))     # pedestrian vs vehicle: the regime is an input


def test_trust_gate_training_and_evaluation_paths_agree():
    torch.manual_seed(0)
    m = TrustStateGate(d=8, drop_inputs=(15,)).eval()
    mean, std = _norm(True)
    raw = _raw()
    # training path (scripts/train_gate.py): transform the raw roll-out inputs, normalise once, full sequence
    with torch.no_grad():
        full = torch.sigmoid(m((torch.as_tensor(apply_regime(raw, 7.0)) - torch.as_tensor(mean)) / torch.as_tensor(std))["viol"]).numpy()
    # evaluation path (src.gate.gates.StatefulGate): raw features, proposal and confidence, one step at a time
    prop = SimpleNamespace(last_conf=None)
    g = StatefulGate(m, mean, std, prop, regime_kmh=7.0)
    g.reset(raw.shape[0])
    for t in range(raw.shape[1]):
        prop.last_conf = raw[:, t, 17]
        r = g.risk({"features": raw[:, t, :16]}, raw[:, t, 16], raw[:, t, 12])
        assert np.allclose(r, full[:, t], atol=1e-5)


@pytest.mark.parametrize("arch", ["window_mlp", "gru"])
def test_windowed_gate_training_and_evaluation_paths_agree(arch):
    torch.manual_seed(0)
    L = 8 if arch == "window_mlp" else 12
    net = (build_window_mlp(window=L, hidden=32, drop_inputs=(15,)) if arch == "window_mlp"
           else build_gru(hidden=16, layers=1, drop_inputs=(15,))).eval()
    mean, std = _norm(True)
    raw = _raw(T=20)
    B, T, D = raw.shape
    # training path: transformed inputs, zero padding of L - 1 steps, the window ending at t
    buf = np.concatenate([np.zeros((B, L - 1, D), np.float32), apply_regime(raw, 7.0)], 1)
    prop = SimpleNamespace(last_conf=None)
    g = LearnedGate(net, mean, std, context_len=L, proposer=prop, regime_kmh=7.0)
    g.reset(B)
    for t in range(T):
        prop.last_conf = raw[:, t, 17]
        r = g.risk({"feature_hist": raw[:, :t + 1, :16]}, raw[:, t, 16], raw[:, t, 12])
        with torch.no_grad():
            ref = torch.sigmoid(net((torch.as_tensor(buf[:, t:t + L]) - torch.as_tensor(mean)) / torch.as_tensor(std))["viol"]).numpy()
        assert np.allclose(r, ref, atol=1e-5)


def _eval_gates_module():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "eval_gates.py")
    spec = importlib.util.spec_from_file_location("eval_gates_for_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_checkpoints_carry_the_setting_and_old_ones_are_unchanged(tmp_path):
    ev = _eval_gates_module()
    torch.manual_seed(0)
    m = TrustStateGate(d=4, drop_inputs=(14, 15))
    mean_old, std_old = CENTRE.copy(), SCALE.copy()
    mean_old[[14, 15]], std_old[[14, 15]] = 0.0, 1.0
    base = {"model": m.state_dict(), "builder": "src.gate.models:build_trust_state",
            "builder_kw": {"d": 4, "drop_inputs": (14, 15), "recurrent": True}, "context_len": 0, "arch": "trust"}
    torch.save({**base, "mean": mean_old, "std": std_old}, tmp_path / "old.pt")              # as before 2026-10-06
    mean_new, std_new = _norm(True)
    torch.save({**base, "builder_kw": {"d": 4, "drop_inputs": (15,), "recurrent": True}, "model": TrustStateGate(d=4, drop_inputs=(15,)).state_dict(),
                "mean": mean_new, "std": std_new, "regime_kmh": 7.0}, tmp_path / "new.pt")
    raw = _raw(B=2, T=1)[:, 0]
    prop = SimpleNamespace(last_conf=raw[:, 17])
    old = ev.make_gate(f"g={tmp_path / 'old.pt'}", prop, "cpu")
    new = ev.make_gate(f"g={tmp_path / 'new.pt'}", prop, "cpu")
    assert old.regime_kmh is None and new.regime_kmh == 7.0
    # the old gate's risk equals the computation without any transform
    old.reset(2)
    r = old.risk({"features": raw[:, :16]}, raw[:, 16], raw[:, 12])
    with torch.no_grad():
        x = (torch.as_tensor(raw[:, None]) - torch.as_tensor(mean_old)) / torch.as_tensor(std_old)
        ref = torch.sigmoid(m.eval()(x)["viol"][:, 0]).numpy()
    assert np.allclose(r, ref, atol=1e-6)
