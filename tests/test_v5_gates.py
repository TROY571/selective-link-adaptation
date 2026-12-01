"""Unit tests of the confirmatory study's gates (plan amendment A2.3, A2.4, A2.15 item 3; V5 log section 11).

  * every v5 gate type reads only its inputs: never the proposer confidence (input 17), the family identifier (15) or a
    past proposal (16 before the current step); each ablation also ignores its masked channels; every type reads the
    current proposal;
  * the 256-dimensional reference reproduces its full-sequence forward step by step;
  * the development study's window MLP (proposal_current_only off) does read past proposals, so the test can fail.
Run: python -m pytest tests/test_v5_gates.py -q   (or python tests/test_v5_gates.py)
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_gate as tg  # noqa: E402
from src.gate.models import TrustStateGate, WindowMLPGate  # noqa: E402
from src.utils.cli import parse_with_config  # noqa: E402
from v5_train_gates import type_args  # noqa: E402

NOT_READ = {                                   # inputs each type must ignore (besides past proposals)
    "trust_d2": {15, 17}, "trust_d16": {15, 17}, "trust_d256": {15, 17},
    "current_only": {2, 3, 4, 6, 8, 10, 15, 17},
    "safety_mlp": {15, 17},
    "no_harq_d16": {5, 6, 9, 10, 15, 17}, "no_olla_d16": {11, 15, 17}, "no_safe_state_d16": {11, 12, 15, 17},
    "no_meta_d16": {14, 15, 17},
}


def build(t):
    a = parse_with_config(tg.build_parser(), shlex.split(f"/nonexistent {type_args(t)} --proposer x.pt --name {t}"))
    Lc, drop, kw, clip = tg.derive(a)
    torch.manual_seed(0)
    return tg.make_model(a, kw, "cpu").eval(), Lc


def heads(model, x):
    with torch.no_grad():
        o = model(x)
    return torch.stack([o["viol"], o["gain"], o["defer"]], -1)


def last(y):
    return y[:, -1] if y.dim() == 3 else y            # sequence models: the current (last) step


def test_inputs_read():
    g = torch.Generator().manual_seed(1)
    for t, ignore in NOT_READ.items():
        model, Lc = build(t)
        T = 12 if Lc == 1 else Lc
        x = torch.randn(4, T, 18, generator=g)
        x[..., 16] = torch.randint(-8, 9, (4, T), generator=g) / 8.0      # a normalised MCS (u - 14) / 8
        y = last(heads(model, x))
        for i in sorted(ignore):
            x2 = x.clone()
            x2[..., i] += 3.0 + torch.randn(4, T, generator=g)
            assert torch.equal(last(heads(model, x2)), y), f"{t} reads input {i}"
        x2 = x.clone()
        x2[:, :-1, 16] += 0.5                                              # past proposals only
        assert torch.equal(last(heads(model, x2)), y), f"{t} reads a past proposal"
        x2 = x.clone()
        x2[:, -1, 16] += 0.5                                               # the proposal being scored
        assert not torch.equal(last(heads(model, x2)), y), f"{t} ignores the current proposal"


def test_reference_step_equals_sequence():
    torch.manual_seed(2)
    m = TrustStateGate(d=256, drop_inputs=(15,)).eval()
    x = torch.randn(3, 40, 18)
    x[..., 16] = torch.randint(-8, 9, (3, 40)) / 8.0
    with torch.no_grad():
        full = m(x)
        h, steps = None, []
        for t in range(x.shape[1]):
            o, h = m.step(x[:, t], h)
            steps.append(torch.stack([o["viol"], o["gain"], o["defer"]], -1))
    seq = torch.stack([full["viol"], full["gain"], full["defer"]], -1)
    assert (seq - torch.stack(steps, 1)).abs().max().item() < 1e-5


def test_development_mlp_reads_past_proposals():
    torch.manual_seed(3)
    m = WindowMLPGate(window=8, drop_inputs=(15,)).eval()
    x = torch.randn(2, 8, 18)
    x2 = x.clone()
    x2[:, :-1, 16] += 0.5
    assert not torch.equal(heads(m, x), heads(m, x2))


if __name__ == "__main__":
    for f in (test_inputs_read, test_reference_step_equals_sequence, test_development_mlp_reads_past_proposals):
        f()
        print("passed", f.__name__)
