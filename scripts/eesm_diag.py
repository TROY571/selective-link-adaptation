#!/usr/bin/env python
"""EESM diagnostic: link-level TB *and per-code-block* outcomes on ray-traced channels.

Why: the TBLER-domain beta fit (calibrate_eesm.py --fit-tbler) still fails verification at
mid/high MCS (bin errors 0.2-0.4, EESM optimistic).  Sionna's PHYAbstraction computes ONE
effective SINR per transport block and applies TBLER = 1 - (1 - BLER_cb)^C, i.e. it assumes all
C code blocks see the same effective SINR.  In NR the code blocks are mapped contiguously,
frequency-first (TBEncoder -> Mapper -> ResourceGridMapper), so with C up to 12 each code block
covers only ~1 OFDM symbol and the TB fails as soon as the *worst* code block fails.  This script
records what is needed to test that (and other mappings) offline:

  per (RT channel, SNR) point:  empirical TBLER, empirical BLER of every code block, the per-RE
  post-equalisation SINR (dB, float16) in resource-grid order, and the RE range of every code block;
  plus the decoder's own AWGN reference curves (TB and CB level) on a fine grid.

The SNR points are centred per channel on the EESM-predicted 50 % point (configured beta) with
0.25 dB steps near the waterfall, so that every channel yields informative points (the 1 dB sweep
of calibrate_eesm.py left only ~1 informative point per channel).

  CUDA_VISIBLE_DEVICES=0 python scripts/eesm_diag.py --seed 11 --mcs 2-9 --out runs/eesm_diag_s11
  python scripts/eesm_analyze.py runs/eesm_diag_s11          # offline fits / statistics

Outputs: <out>/diag_mcs<M>.npz (+ .json summary) per MCS.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_eesm as ce  # noqa: E402  (rt_channels, eesm_db, AwgnTable, parse_mcs)
from src.utils.config import load_config  # noqa: E402


class _CrcHook(torch.nn.Module):
    """Wraps the TBDecoder's CB-CRC decoder and keeps the per-CB CRC status of the last call."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.last = None

    def forward(self, x):
        u, st = self.inner(x)
        self.last = st
        return u, st


def run_link_cb(mcs, h, snr_db, reps, n_prb, dev):
    """Like calibrate_eesm._run_link, but also returns per-code-block errors and CB RE ranges.
    h: [C, 14, F] complex; snr_db: [C, S].
    Returns err_tb [C,S], err_cb [C,S,ncb], sinr_re [C,S,n_data_re] (linear), cb_bounds [ncb+1], cfg."""
    from sionna.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter

    cfg = PUSCHConfig()
    cfg.carrier.subcarrier_spacing = 30
    cfg.carrier.n_size_grid = n_prb
    cfg.tb.mcs_table = 2
    cfg.tb.mcs_index = int(mcs)
    tx = PUSCHTransmitter(cfg, output_domain="freq", device=dev)
    rx = PUSCHReceiver(tx, channel_estimator="perfect", return_tb_crc_status=True, device=dev)
    enc = tx._tb_encoder
    dec = rx._tb_decoder
    hook = None
    if dec._cb_crc_decoder is not None:
        hook = _CrcHook(dec._cb_crc_decoder)
        dec._cb_crc_decoder = hook
    ncb = int(enc.num_cbs)
    qm = int(cfg.tb.num_bits_per_symbol)
    cw = np.asarray(enc.cw_lengths, np.int64).flatten()
    cw = cw[cw > 0]
    assert len(cw) == ncb, (len(cw), ncb)
    assert np.all(cw % qm == 0), "codeword lengths must be a multiple of Qm"
    cb_bounds = np.concatenate([[0], np.cumsum(cw // qm)])  # RE index boundaries, RG order
    # data REs in resource-grid order (symbol-major, subcarrier fastest) = order of the RG mapper
    data_mask = ~np.asarray(cfg.dmrs_mask, bool).T  # [14, F]
    n_data = int(data_mask.sum())
    assert cb_bounds[-1] == n_data, f"sum(cw)/Qm = {cb_bounds[-1]} != data REs {n_data}"
    C, S = snr_db.shape
    F = 12 * n_prb
    gain = np.abs(h) ** 2  # [C,14,F]
    mean_g = gain.mean((1, 2))
    err_tb = np.zeros((C, S))
    err_cb = np.zeros((C, S, ncb))
    sinr_re = np.zeros((C, S, n_data), np.float32)
    ht = torch.as_tensor(h, dtype=torch.complex64, device=dev)
    bmax = max(1, min(256, int(1.5e8 // (14 * F * 2 ** qm))))
    for s in range(S):
        no = mean_g / 10 ** (snr_db[:, s] / 10)
        sinr_re[:, s] = (gain / no[:, None, None])[:, data_mask]
        idx = np.repeat(np.arange(C), reps)
        fails = np.zeros(C)
        fails_cb = np.zeros((C, ncb))
        for b0 in range(0, len(idx), bmax):
            ii = idx[b0:b0 + bmax]
            hb = ht[torch.as_tensor(ii, device=dev)][:, None, None, None, None]
            nob = torch.as_tensor(no[ii], dtype=torch.float32, device=dev)
            x, _ = tx(len(ii))
            noise = torch.sqrt(nob / 2)[:, None, None, None, None] * torch.complex(
                torch.randn(x.shape, device=dev), torch.randn(x.shape, device=dev))
            y = hb[:, :, :, 0, 0] * x + noise
            _, crc = rx(y, nob, hb)
            tb_fail = (~crc[:, 0]).float().cpu().numpy()
            np.add.at(fails, ii, tb_fail)
            if hook is not None:
                st = hook.last.reshape(len(ii), ncb).bool().cpu().numpy()  # True = CRC ok
                cbf = (~st).astype(np.float64)
                # consistency: TB fails iff some CB fails (24-bit CRCs -> false passes negligible)
                mism = np.abs(cbf.max(1) - tb_fail).sum()
                if mism:
                    print(f"[diag] WARN mcs {mcs}: {int(mism)} TB/CB CRC mismatches in a batch", flush=True)
                np.add.at(fails_cb, ii, cbf)
            else:
                np.add.at(fails_cb, ii, tb_fail[:, None])
        err_tb[:, s] = fails / reps
        err_cb[:, s] = fails_cb / reps
    return err_tb, err_cb, sinr_re, cb_bounds, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/m2_munich.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--mcs", default="2-27")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--num-channels", type=int, default=48)
    ap.add_argument("--reps", type=int, default=128)
    ap.add_argument("--n-prb", type=int, default=85)
    ap.add_argument("--offsets", default="-4,-3,-2,-1.5,-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1,1.5,2,3,4",
                    help="SNR offsets [dB] around each channel's EESM-predicted 50%% point")
    ap.add_argument("--awgn-reps", type=int, default=1024)
    ap.add_argument("--out", default="runs/eesm_diag")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from src.utils.proc import set_title
    set_title(f"m2eesmdiag-{args.mcs}")
    cfg = load_config(args.config, args.set)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    from src.labels.oracle import LabelConfig, OracleLabeler
    from src.sim.env import _dc
    from sionna.phy.nr import PUSCHConfig

    phy_abs = OracleLabeler(_dc(LabelConfig, cfg.get("labels")), device=dev).phy_abs
    beta_tab = json.load(open(cfg["labels"]["eesm_beta_table"]))["index"]["2"]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()
    h_rt = ce.rt_channels(cfg, args.num_channels, args.n_prb, seed=args.seed)
    print(f"[diag] {len(h_rt)} RT channels, seed {args.seed} ({time.time() - t0:.0f}s)", flush=True)
    offs = np.array([float(x) for x in args.offsets.split(",")])
    for mcs in ce.parse_mcs(args.mcs):
        t1 = time.time()
        n_prb = args.n_prb
        c = PUSCHConfig(); c.carrier.subcarrier_spacing = 30; c.carrier.n_size_grid = n_prb
        c.tb.mcs_table = 2; c.tb.mcs_index = mcs
        if float(c.tb.target_coderate) < 1 / 3 and int(c.tb_size) > 3824:
            n_prb = 40  # BG1 rate < 1/3 unsupported by the LDPC encoder -> BG2 allocation (as in calibrate_eesm)
        h_mcs = h_rt[..., :12 * n_prb]
        qm = torch.tensor([c.tb.num_bits_per_symbol], device=dev)
        rate = torch.tensor([c.tb.target_coderate], device=dev)
        c2 = PUSCHConfig(); c2.carrier.subcarrier_spacing = 30; c2.carrier.n_size_grid = n_prb
        c2.tb.mcs_table = 2; c2.tb.mcs_index = mcs
        _, cbs, ncb_t = phy_abs._transport_block_info(qm, rate, torch.tensor([c2.num_coded_bits], device=dev))
        s50 = float(ce.AwgnTable(phy_abs, mcs, int(cbs.item()), int(ncb_t.item()), dev=dev).invert(0.5))
        # 1) decoder AWGN reference, TB and CB level, fine grid
        g = np.round(np.arange(s50 - 2.0, s50 + 2.01, 0.1), 2)
        e_tb, e_cb, _, cb_bounds, _ = run_link_cb(mcs, np.ones((1, 14, 12 * n_prb), np.complex64), g[None],
                                                  args.awgn_reps, n_prb, dev)
        a_tb = np.minimum.accumulate(e_tb[0])
        a_cb = np.minimum.accumulate(e_cb[0].mean(1))
        ncb = len(cb_bounds) - 1
        # 2) per-channel SNR points around the EESM-predicted 50 % TBLER point
        beta = float(beta_tab[mcs])
        data_mask = ~np.asarray(c2.dmrs_mask, bool).T
        gain = np.abs(h_mcs) ** 2
        g0 = (gain / gain.mean((1, 2))[:, None, None])[:, data_mask]  # per-RE SINR at 0 dB mean SNR
        sgrid = np.arange(s50 - 10, s50 + 25, 0.1)
        pred50 = np.zeros(len(h_mcs))
        for i in range(len(h_mcs)):
            eff = np.array([ce.eesm_db(g0[i] * 10 ** (s / 10), beta) for s in sgrid])
            p = np.interp(eff, g, a_tb, left=1.0, right=0.0)
            pred50[i] = sgrid[int(np.argmax(p <= 0.5))] if np.any(p <= 0.5) else sgrid[-1]
        snr = pred50[:, None] + offs[None, :]
        err_tb, err_cb, sinr_re, cb_b, _ = run_link_cb(mcs, h_mcs, snr, args.reps, n_prb, dev)
        assert np.array_equal(cb_b, cb_bounds)
        # quick TB-level statistic with the configured beta (same as --verify), for the log
        eff = ce.eesm_db(sinr_re, beta)
        pred = np.interp(eff, g, a_tb, left=1.0, right=0.0)
        m = ((pred > 0.01) & (pred < 0.99)) | ((err_tb > 0.01) & (err_tb < 0.99))
        bins = np.linspace(0, 1, 11)
        bi = np.clip(np.digitize(pred[m], bins) - 1, 0, 9)
        berr = [float(err_tb[m][bi == k].mean() - pred[m][bi == k].mean()) for k in range(10) if (bi == k).sum() >= 5]
        summ = {"mcs": mcs, "n_prb": n_prb, "ncb": ncb, "cbs": int(cbs.item()), "beta_cfg": beta, "seed": args.seed,
                "channels": int(len(h_mcs)), "reps": args.reps, "points_informative": int(m.sum()),
                "tb_eesm_max_bin_err": float(np.max(np.abs(berr))) if berr else float("nan"),
                "tb_eesm_bias": float((err_tb - pred)[m].mean()), "awgn_snr50_db": s50, "sim_s": round(time.time() - t1)}
        print("[diag]", json.dumps(summ), flush=True)
        np.savez_compressed(os.path.join(args.out, f"diag_mcs{mcs}.npz"),
                            sinr_re_db=(10 * np.log10(np.maximum(sinr_re, 1e-12))).astype(np.float16),
                            err_tb=err_tb, err_cb=err_cb, snr_db=snr, pred50_db=pred50, cb_bounds=cb_bounds,
                            awgn_snr_db=g, awgn_tb=a_tb, awgn_cb=a_cb, awgn_cb_raw=e_cb[0],
                            data_mask=data_mask, **{k: v for k, v in summ.items() if not isinstance(v, str)})
        json.dump(summ, open(os.path.join(args.out, f"diag_mcs{mcs}.json"), "w"))


if __name__ == "__main__":
    main()
