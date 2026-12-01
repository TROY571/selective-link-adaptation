"""M5 trust-state gate: the properties the dimension sweep relies on (plan 8.6)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.gate.gates import StatefulGate
from src.gate.models import TrustStateGate

U_C, U_S = 14.0, 8.0


def _inputs(B=3, T=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, 18, generator=g)
    u = torch.randint(2, 28, (B, T), generator=g).float()
    x[..., 16] = (u - U_C) / U_S                      # normalised proposal, as in the gate input vector
    return x


@pytest.mark.parametrize("d", [2, 8, 64])
def test_state_has_exactly_d_numbers_and_step_equals_sequence(d):
    torch.manual_seed(0)
    m = TrustStateGate(d=d).eval()
    x = _inputs()
    with torch.no_grad():
        full = m(x)
        h, steps = None, []
        for t in range(x.shape[1]):
            o, h = m.step(x[:, t], h)
            steps.append(o["viol"])
            assert h.shape == (1, x.shape[0], d)       # the carried state: d numbers per episode
    assert torch.allclose(torch.stack(steps, 1), full["viol"], atol=1e-5)


def test_proposal_does_not_enter_the_state():
    torch.manual_seed(0)
    m = TrustStateGate(d=4).eval()
    x = _inputs(B=2, T=30)
    x2 = x.clone()
    x2[:, :20, 16] = (torch.full((2, 20), 27.0) - U_C) / U_S     # different past proposals
    x2[:, :, 17] += 5.0                                        # and a different proposer confidence
    with torch.no_grad():
        a, b = m(x), m(x2)
    # from t = 20 on the proposals are identical again -> identical outputs: the past proposals were not
    # carried in the state, and the confidence input is ignored
    assert torch.allclose(a["viol"][:, 20:], b["viol"][:, 20:], atol=1e-6)
    # but the current proposal changes the risk at the same step (action-conditional head)
    assert not torch.allclose(a["viol"][:, :20], b["viol"][:, :20])


def test_masked_inputs_have_no_effect_and_no_recurrence_ablation():
    torch.manual_seed(0)
    m = TrustStateGate(d=8, drop_inputs=(6, 14, 15)).eval()
    x = _inputs()
    x2 = x.clone()
    x2[..., [6, 14, 15]] += 3.0
    with torch.no_grad():
        assert torch.allclose(m(x)["viol"], m(x2)["viol"], atol=1e-6)
    s = TrustStateGate(d=8, recurrent=False).eval()
    with torch.no_grad():
        y = s(x)["viol"]
        x3 = x.clone()
        x3[:, :10, :16] += 1.0                         # change the past only
        assert torch.allclose(s(x3)["viol"][:, 10:], y[:, 10:], atol=1e-6)


def test_stateful_gate_resets_between_episodes():
    torch.manual_seed(0)
    m = TrustStateGate(d=4)
    prop = SimpleNamespace(last_conf=np.full(2, 0.9, np.float32))
    g = StatefulGate(m, np.zeros(18, np.float32), np.ones(18, np.float32), prop)
    feats = np.random.default_rng(0).normal(size=(2, 16)).astype(np.float32)
    u = np.array([10, 20])
    g.reset(2)
    r1 = g.risk({"features": feats}, (u - U_C) / U_S * U_S + U_C, u)     # raw MCS go in; scaling with mean 0 / std 1
    g.risk({"features": feats * 2}, u, u)
    g.reset(2)
    r2 = g.risk({"features": feats}, u, u)
    assert np.allclose(r1, r2, atol=1e-6) and r1.shape == (2,) and (0 <= r1).all() and (r1 <= 1).all()
