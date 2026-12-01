"""Level-1 proposer of plan 9.3 (M3 log 5): the MLP over a short observation window (plan 8.6)."""
import numpy as np
import torch

from src.proposer.learned import TorchProposer
from src.proposer.models import MLPProposer, build_mlp
from src.sim.replay_env import FEATURE_CENTRE, FEATURE_NAMES, FEATURE_SCALE

F, K = len(FEATURE_NAMES), 26


def test_window_mlp_reads_exactly_the_last_window_steps():
    torch.manual_seed(0)
    net = build_mlp(hidden=128, drop_features=(11, 12, 14, 15), window=8).eval()
    x = torch.randn(5, 32, F)
    with torch.no_grad():
        y = net(x)
        assert y.shape == (5, K) and torch.isfinite(y).all()
        x2 = x.clone()
        x2[:, :24] += 5.0                                  # steps before the last 8: no effect
        assert torch.allclose(net(x2), y, atol=1e-6)
        x3 = x.clone()
        x3[:, -8] += 1.0                                   # the oldest step inside the window: an effect
        assert not torch.allclose(net(x3), y)
        x4 = x.clone()
        x4[..., [11, 12, 14, 15]] += 100.0                 # masked inputs: no effect
        assert torch.allclose(net(x4), y, atol=1e-5)
        short = torch.randn(5, 3, F)                       # shorter input = explicit zero steps before it
        padded = torch.cat([torch.zeros(5, 5, F), short], 1)
        assert torch.allclose(net(short), net(padded), atol=1e-6)


def test_window_one_is_the_pilot_mlp():
    torch.manual_seed(0)
    net = MLPProposer(hidden=64, drop_features=(14, 15)).eval()           # default window = 1
    assert net.net[0].weight.shape == (64, F)                             # same parameters as the pilot reference
    x = torch.randn(4, 32, F)
    with torch.no_grad():
        assert torch.equal(net(x), net.net(x[:, -1] * net.mask))            # current features only, bit-identical


def test_level1_proposer_acts_through_the_common_interface():
    torch.manual_seed(0)
    prop = TorchProposer(build_mlp(hidden=128, drop_features=(11, 12, 14, 15), window=8), mcs_min=2, context_len=8,
                         mean=np.array(FEATURE_CENTRE, np.float32), std=np.array(FEATURE_SCALE, np.float32))
    for t in (0, 3, 40):                                   # zero-padded start and full window
        ctx = {"feature_hist": np.random.default_rng(t).normal(size=(4, t + 1, F)).astype(np.float32)}
        a, conf = prop.act(ctx)
        assert a.shape == (4,) and a.min() >= 2 and a.max() <= 27
        assert conf.shape == (4,) and (conf > 0).all() and (conf <= 1).all()
