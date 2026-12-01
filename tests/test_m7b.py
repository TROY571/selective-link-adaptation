"""M7 additional analyses (M7 log 9.8): ONNX parity of the trust-state step with the state carried in ONNX Runtime, the
analytic MAC count against the FLOP counter on the unfused arithmetic, the batched replay selection, and the end-to-end
timing wrapper."""
import os
import sys
import types

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.gate.models import GRUGate, TrustStateGate, WindowMLPGate  # noqa: E402
from src.proposer.models import MLPProposer, TransformerProposer  # noqa: E402

ort = pytest.importorskip("onnxruntime")
import profile_floor as pf  # noqa: E402
import profile_gate as pg  # noqa: E402
from profile_e2e import Timed  # noqa: E402


def _x(n=1):
    x = torch.randn(n, 18)
    x[:, 16] = torch.randint(0, 24, (n,)).float()                 # a valid normalised action: (u - 14) / 8 in [-1.5, 1.25]
    x[:, 16] = (x[:, 16] - 12.0) / 8.0
    return x


def test_onnx_parity_trust_step_state_carried_in_ort(tmp_path):
    torch.manual_seed(0)
    m = TrustStateGate(d=8).eval()
    w = pf.TrustStep(m).eval()
    path = str(tmp_path / "trust.onnx")
    exporter = pf.export_onnx(w, (torch.zeros(1, 18), torch.zeros(1, 1, 8)), path)
    sess = pf.session(path)
    h_t, h_o = None, np.zeros((1, 1, 8), np.float32)
    worst = 0.0
    with torch.no_grad():
        for _ in range(50):
            x = _x()
            out, h_t = m.step(x, h_t)
            v, h_o = sess.run(None, {"x": x.numpy(), "h": h_o})
            worst = max(worst, abs(float(out["viol"][0]) - float(v[0])), float(np.abs(h_t[0].numpy() - h_o[0]).max()))
    assert worst <= pf.PARITY_TOL, (worst, exporter)


@pytest.mark.parametrize("d", [8, 64])
def test_mac_count_matches_flop_counter_trust(d):
    torch.manual_seed(1)
    m = TrustStateGate(d=d).eval()
    obj = types.SimpleNamespace(model=m)
    r = pf.flop_check(obj, pf.TrustStep(m).eval(), (_x(), torch.randn(1, 1, d)))
    assert r["mac"] == 1088 + 160 * d + 3 * d * d                 # phi 512 + GRU step 3d(32+d) + head MLP 64(d+8) + violation head 64
    assert r["check"] == "exact", r
    assert r["unfused_max_diff"] <= 1e-5


def test_mac_count_matches_flop_counter_window_gates_and_proposers():
    torch.manual_seed(2)
    g = GRUGate(hidden=16, layers=2).eval()
    r = pf.flop_check(types.SimpleNamespace(model=g, L=8), pf.WindowNet(g).eval(), (torch.randn(1, 8, 18),))
    assert r["check"] == "exact" and r["unfused_max_diff"] <= 1e-5, r
    assert r["mac"] == 8 * 18 * 16 + 8 * 2 * 3 * 16 * 32 + 16 * 16 + 16
    w = WindowMLPGate(window=8, hidden=32).eval()
    r = pf.flop_check(types.SimpleNamespace(model=w, L=8), pf.WindowNet(w).eval(), (torch.randn(1, 8, 18),))
    assert r["check"] == "exact", r
    t = TransformerProposer(num_features=16, d_model=16, layers=2, heads=2, context_len=8).eval()
    r = pf.flop_check(types.SimpleNamespace(model=t, L=8), pf.ProposerNet(t).eval(), (torch.randn(1, 8, 16),))
    assert r["check"] == "exact" and r["unfused_max_diff"] <= 1e-4, r
    assert r["mac"] == 8 * 16 * 16 + 2 * (4 * 8 * 16 * 16 + 2 * 8 * 8 * 16 + 2 * 8 * 16 * 32) + 16 * 26
    p = MLPProposer(num_features=16, hidden=32).eval()
    r = pf.flop_check(types.SimpleNamespace(model=p, L=8), pf.ProposerNet(p).eval(), (torch.randn(1, p.window, 16),))
    assert r["check"] == "exact", r


def test_select_files_and_gate_call_batch():
    files = [f"ep{i}.h5" for i in range(10)]
    assert pg.select_files(files, 1, 3) == ["ep3.h5"]
    assert pg.select_files(files, 4, 3) == files[:4]
    assert pg.select_files(files, 1, 0, throughput=True) == files

    class Dummy:
        def __init__(self):
            self.resets, self.calls = [], 0

        def reset(self, B):
            self.resets.append(B)

        def risk(self, ctx, u_ai, u_safe):
            self.calls += 1
            assert ctx["features"].shape[0] == 6
            return np.zeros(6, np.float32)
    B, N = 6, 5
    rep = {"features": np.zeros((B, N, 16), np.float32), "u_ai": np.zeros((B, N), np.int32), "u_safe": np.zeros((B, N), np.int32),
           "conf": np.zeros((B, N), np.float32)}
    g, prop = Dummy(), types.SimpleNamespace(last_conf=None)
    call = pg.gate_call(g, prop, rep, N)
    for _ in range(2 * N + 1):
        call()
    assert g.resets == [6, 6, 6] and g.calls == 2 * N + 1


def test_timed_wrapper_transparent():
    class Safe:
        offset_db = np.array([1.5])

        def __call__(self, a, b):
            return a + b
    s = Timed(Safe())
    assert s(2, 3) == 5 and s(1, 1) == 2
    assert len(s.times) == 2 and all(t >= 0 for t in s.times)
    assert float(s.offset_db[0]) == 1.5                              # attribute access forwarded to the wrapped object
