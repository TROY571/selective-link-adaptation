"""M2 test checklist (plan §8.6). Run: pytest -q tests"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.labels.oracle import LabelConfig, OracleLabeler, action_labels  # noqa: E402
from src.proposer.safe_wrappers import ILLAOnReport, OLLABaseline, TrendILLAProposer  # noqa: E402
from src.sim.replay_env import FEATURE_NAMES, EpisodeBatch, FeedbackConfig, ReplayRollout  # noqa: E402

DEV = "cpu"


@pytest.fixture(scope="module")
def labeler():
    return OracleLabeler(LabelConfig(), device=DEV)


def _fake_sinr(n=64, T=13, F=48, seed=0):
    torch.manual_seed(seed)
    base = 10 ** (torch.linspace(0, 28, n) / 10)                       # 0..28 dB ramp
    fad = torch.distributions.Exponential(1.0).sample((n, T, F))       # Rayleigh power
    return base[:, None, None] * fad


def test_sinr_closed_form_matches_sionna_chain():
    """SISO: P|h|^2/N0 equals RZFPrecodedChannel + LMMSEPostEqualizationSINR (tutorial chain)."""
    from sionna.phy.mimo import StreamManagement
    from sionna.phy.ofdm import LMMSEPostEqualizationSINR, RZFPrecodedChannel, ResourceGrid
    from src.sim.channel import post_eq_sinr

    T, F = 13, 32
    rg = ResourceGrid(num_ofdm_symbols=T, fft_size=F, subcarrier_spacing=30e3, num_tx=1, num_streams_per_tx=1)
    sm = StreamManagement(np.ones([1, 1]), 1)
    h = (torch.randn(1, 1, 1, 1, T, F) + 1j * torch.randn(1, 1, 1, 1, T, F)).to(torch.complex64) * 1e-5
    p_re, no = 1e-3, 1e-14
    tx_power = torch.full([1, 1, 1, T, F], p_re)
    h_eff = RZFPrecodedChannel(resource_grid=rg, stream_management=sm)(h[None], tx_power=tx_power, alpha=no)
    ref = LMMSEPostEqualizationSINR(resource_grid=rg, stream_management=sm)(h_eff, no=no)[0, :, :, 0, 0]
    mine = post_eq_sinr(h, p_re, no)[0, 0]
    np.testing.assert_allclose(10 * np.log10(mine.cpu().numpy()), 10 * np.log10(ref.cpu().numpy()), atol=0.05)


def test_oracle_grid_consistent_with_sionna_illa(labeler):
    sinr = _fake_sinr()
    g = labeler.grids(sinr)
    K = labeler.mcs.numel()
    assert g["bler"].shape == (64, K) and np.all((g["bler"] >= 0) & (g["bler"] <= 1))
    # ILLA on the full SINR must pick max{m: TBLER <= beta} of the grid
    from sionna.sys import InnerLoopLinkAdaptation
    illa = InnerLoopLinkAdaptation(labeler.phy_abs, bler_target=0.1, device=DEV)
    m = illa(sinr=sinr[:, :, :, None, None], mcs_table_index=2, mcs_category=1)[:, 0].numpy()
    ok = g["bler"] <= 0.1
    exp = np.where(ok.any(1), labeler.cfg.mcs_min + (K - 1 - np.argmax(ok[:, ::-1], 1)), labeler.cfg.mcs_min)
    assert np.array_equal(m, exp)
    # monotone: higher SINR ramp -> non-decreasing expected oracle SE on average
    assert g["se"].max(1)[-8:].mean() > g["se"].max(1)[:8].mean()


def test_action_labels_equations(labeler):
    g = labeler.grids(_fake_sinr(n=32))
    rng = np.random.default_rng(0)
    ua = rng.integers(2, 28, 32)
    us = rng.integers(2, 28, 32)
    lab = action_labels(g, ua, us, labeler.cfg)
    t = np.arange(32)
    L = -g["se"] + 10.0 * np.maximum(g["bler"] - 0.1, 0)
    np.testing.assert_allclose(lab["loss_ai"], L[t, ua - 2], atol=1e-5)
    assert np.array_equal(lab["defer_label"], lab["loss_ai"] <= lab["loss_safe"])
    assert np.array_equal(lab["oracle_action"], np.argmin(L, 1) + 2)


def _batch(labeler, B=2, N=96, seed=0):
    rng = np.random.default_rng(seed)
    grids = [labeler.grids(_fake_sinr(n=N, seed=seed + i)) for i in range(B)]
    return EpisodeBatch(bler=np.stack([g["bler"] for g in grids]), sinr_eff_db=np.stack([g["sinr_eff_db"] for g in grids]),
                        se_nominal=grids[0]["se_nominal"], uniform=rng.random((B, N)).astype(np.float32),
                        cqi_noise_db=rng.normal(0, 1, (B, N)).astype(np.float32), num_re=13 * 48, mcs_min=2,
                        speed_kmh=np.full(B, 10.0, np.float32), family_id=np.zeros(B, np.float32),
                        fb=[FeedbackConfig(cqi_delay=4, harq_delay=1) for _ in range(B)])


def _roll(labeler, b):
    safe = OLLABaseline(labeler.phy_abs, b.bler.shape[0], 0.1, 2, 1, device=DEV)
    prop = TrendILLAProposer(ILLAOnReport(labeler.phy_abs, 0.1, 2, 1, device=DEV))
    return ReplayRollout(b, safe, prop, device=DEV).run()


def test_rollout_deterministic_and_causal(labeler):
    b = _batch(labeler)
    r1 = _roll(labeler, b)
    r2 = _roll(labeler, b)
    for k in ("u_safe", "u_ai", "harq", "features"):
        assert np.array_equal(r1[k], r2[k]), k
    assert r1["features"].shape[-1] == len(FEATURE_NAMES)
    assert np.isfinite(r1["features"]).all()
    # causality: corrupting the future (slots >= t0) must not change anything decided before t0
    t0 = 50
    b2 = _batch(labeler)
    b2.bler[:, t0:] = 1.0 - b2.bler[:, t0:]
    b2.sinr_eff_db[:, t0:] += 20.0
    r3 = _roll(labeler, b2)
    for k in ("u_safe", "u_ai", "features", "olla_offset_db"):
        assert np.array_equal(r1[k][:, :t0 + 1], r3[k][:, :t0 + 1]), k


def test_context_proposer_and_gate_interface(labeler):
    """M3/M4 plug-in path: a context proposer wrapping the placeholder and a learned-style
    gate must reproduce the legacy proposer / kappa_prob roll-outs exactly."""
    b = _batch(labeler)
    ref = _roll(labeler, b)
    illa = ILLAOnReport(labeler.phy_abs, labeler.cfg.bler_target, labeler.cfg.mcs_table_index,
                        labeler.cfg.mcs_category, device=DEV)
    inner = TrendILLAProposer(illa)

    class Ctx:
        def act(self, ctx):
            assert ctx["feature_hist"].shape[1] == ctx["t"] + 1
            return inner(ctx["num_re"], ctx["reports"], ctx["report_slots"], ctx["t"], ctx["n_avail"])

    def run(prop, **kw):
        B = b.bler.shape[0]
        safe = OLLABaseline(labeler.phy_abs, B, labeler.cfg.bler_target, labeler.cfg.mcs_table_index,
                            labeler.cfg.mcs_category, device=DEV)
        return ReplayRollout(b, safe, prop, device=DEV, **kw).run()

    r = run(Ctx(), gate=lambda ctx, ua, us: np.zeros(len(us), bool))
    for k in ("u_safe", "u_ai", "harq", "features", "u_executed"):
        assert np.array_equal(r[k], ref[k]), k
    r1 = run(Ctx(), gate=lambda ctx, ua, us: np.ones(len(us), bool))
    r2 = run(TrendILLAProposer(illa), kappa_prob=1.0)
    for k in ("u_executed", "harq", "features"):
        assert np.array_equal(r1[k], r2[k]), k
    assert not np.array_equal(r1["u_executed"], ref["u_executed"])


def test_torch_proposer_template(labeler):
    """M3 template: an (untrained) torch model plugged in through the context interface."""
    from src.proposer.learned import TorchProposer

    b = _batch(labeler)
    K = b.bler.shape[-1]
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(16 * len(FEATURE_NAMES), K))
    prop = TorchProposer(net, labeler.cfg.mcs_min, context_len=16)
    safe = OLLABaseline(labeler.phy_abs, b.bler.shape[0], 0.1, 2, 1, device=DEV)
    r = ReplayRollout(b, safe, prop, device=DEV, gate=lambda ctx, ua, us: np.ones(len(us), bool)).run()
    assert r["u_ai"].min() >= labeler.cfg.mcs_min and r["u_ai"].max() <= labeler.cfg.mcs_min + K - 1
    assert np.array_equal(r["u_executed"], r["u_ai"])


def test_hdf5_roundtrip_and_validator(tmp_path, labeler):
    from src.io.hdf5_schema import validate_episode, write_episode

    b = _batch(labeler, B=1)
    r = _roll(labeler, b)
    g = {k: v for k, v in labeler.grids(_fake_sinr(n=96, seed=0)).items()}
    lab = action_labels(g, r["u_ai"][0], r["u_safe"][0], labeler.cfg)
    N = 96
    ep = {"episode_id": "x", "meta": {"scenario_family": "id", "seed": 0, "split": "train", "speed_kmh": 10.0,
                                      "feedback": str(dict(cqi_delay=4, harq_delay=1, cqi_noise_std_db=1.0,
                                                           cqi_bias_db=0.0, cqi_quant_db=0.0, window=8))},
          "features": r["features"][0], "feature_names": FEATURE_NAMES, "u_safe": r["u_safe"][0],
          "olla_offset_db": r["olla_offset_db"][0], "safe_type": "olla", "u_ai": r["u_ai"][0],
          "ai_est_db": r["ai_est_db"][0], "proposer_type": "p", "labels": lab, "grids": g,
          "mcs": labeler.cfg.mcs_values,
          "rollout": {k: r[k][0] for k in ("u_executed", "kappa", "harq", "se_realized", "cqi_report_db")},
          "env": {"uniform": b.uniform[0], "cqi_noise_db": b.cqi_noise_db[0], "inr_db": np.full(N, -np.inf, np.float32),
                  "ue_pos": np.zeros((N, 3), np.float32), "ue_vel": np.zeros((N, 3), np.float32),
                  "path_gain_db": np.zeros(N, np.float32), "snr_wideband_db": np.zeros(N, np.float32),
                  "num_paths": np.ones(N, np.int32), "los": np.zeros(N, bool),
                  "int_active": np.zeros((N, 2), bool), "int_pg_db": np.full((N, 2), -120.0, np.float32)},
          "attrs": {"lambda_bler": 10.0, "bler_target": 0.1, "margin": 0.0, "num_re": 13 * 48,
                    "mcs_table_index": 2, "mcs_category": 1}}
    p = str(tmp_path / "ep.h5")
    write_episode(p, ep)
    assert validate_episode(p) == []


@pytest.mark.skipif(os.environ.get("SLA_SKIP_RT") == "1", reason="RT disabled")
def test_builtin_scene_mask_and_site():
    from src.sim.scenes import ground_mask, load_builtin_scene, rooftop_site

    sc = load_builtin_scene("simple_street_canyon")
    g = ground_mask(sc, cell=2.0)
    assert 0.3 < g.outdoor.mean() < 0.95
    pos = rooftop_site(sc, (0.0, 0.0), 3.0)
    assert pos[2] >= 2.9  # ground at z=-0.03 in this scene


@pytest.mark.skipif(os.environ.get("SLA_SKIP_RT") == "1", reason="RT disabled")
def test_chunked_cfr_matches_sionna_paths_cfr():
    """Our chunked CFR (avoids Dr.Jit 2^32 limit) == Paths.cfr, incl. Doppler and 2 Tx."""
    from src.sim.channel import RadioConfig, RTChannelSimulator, RTConfig

    sim = RTChannelSimulator("simple_street_canyon", RadioConfig(num_subcarriers=48),
                             RTConfig(max_depth=3, samples_per_src=200000, diffraction=True), device="cpu")
    sim.set_sites({"xy": [0, 0], "height_m": 25.0}, [{"xy": [60, 20], "height_m": 20.0}])
    pos = np.array([[20, 5, 1.5], [-40, -3, 1.5], [70, 10, 1.5]], np.float32)
    vel = np.array([[10, 0, 0], [0, 5, 0], [3, 3, 0]], np.float32)
    sim._set_receivers(pos, vel)
    paths = sim._trace()
    ref = paths.cfr(frequencies=sim.frequencies, sampling_frequency=1 / sim.radio.ofdm_symbol_duration_s,
                    num_time_steps=13, normalize_delays=True, out_type="torch").cpu()
    mine = sim._cfr_chunked(paths, sim.frequencies, 13).cpu()
    assert mine.shape == ref.shape
    assert torch.max(torch.abs(ref - mine)) <= 1e-4 * torch.max(ref.abs())
