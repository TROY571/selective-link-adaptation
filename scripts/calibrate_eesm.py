#!/usr/bin/env python
"""EESM calibration / verification against link-level LDPC simulation.

Why: the labels use sionna.sys.PHYAbstraction = EESM(beta per MCS) + AWGN BLER
tables.  Sionna 2.2 ships the Table-2 beta values with the note "no recoverable
calibration provenance", so they must be checked on *our* channels before
generating 2,100 episodes.

What it does (per MCS 2..27 of NR Table 5.1.3.1-2):
  1. AWGN check  - PUSCH Tx/Rx (LDPC, perfect CSI; PUSCH w/o transform precoding
     uses the same MCS table as PDSCH) over h=1: empirical TBLER vs the table
     the labels use (PDSCH cat.1) -> SNR offset of the tables vs the decoder.
  2. RT channels - the same link over per-slot ray-traced CFRs (munich, ID
     family ring/PG window, intra-slot Doppler).  For every (channel, SNR)
     point with 2%..98% empirical TBLER, the AWGN-equivalent SNR is found by
     inverting the AWGN curve; the EESM mapping error is
         e = SINR_eff(beta) - SNR_awgn_equiv   [dB].
     beta is fitted per MCS by minimising RMSE(e).
Outputs (runs/eesm_calibration/): report.csv (default vs fitted RMSE/bias per
MCS), eesm_beta_table_fitted.json (Sionna format), plots.

  python scripts/calibrate_eesm.py --config configs/data/m2_munich.yaml --mcs 2-27
  # split across GPUs:  --mcs 2-8 / 9-15 / 16-21 / 22-27 with CUDA_VISIBLE_DEVICES
  python scripts/calibrate_eesm.py --merge runs/eesm_calibration
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.utils.config import load_config  # noqa: E402


def parse_mcs(s):
    out = []
    for part in s.split(","):
        a, *b = part.split("-")
        out += list(range(int(a), int(b[0]) + 1)) if b else [int(a)]
    return out


class AwgnTable:
    """TBLER(SNR) of the label tables for a given MCS/CBS, invertible."""

    def __init__(self, phy_abs, mcs, cb_size, num_cb, table=2, cat=1, dev="cpu"):
        self.snr_db = np.arange(-10, 40, 0.02)  # matches labels.snr_db_min/max
        s = torch.tensor(10 ** (self.snr_db / 10), dtype=torch.float32, device=dev)
        bler = phy_abs.get_bler(mcs, table, cat, cb_size, s).cpu().numpy()
        self.tbler = 1 - (1 - np.clip(bler, 0, 1)) ** num_cb
        # enforce monotone decreasing for inversion
        self.tbler = np.minimum.accumulate(self.tbler)

    def tbler_at(self, snr_db):
        return np.interp(snr_db, self.snr_db, self.tbler)

    def invert(self, p):
        # snr where tbler == p (tbler decreasing)
        return np.interp(-np.asarray(p), -self.tbler, self.snr_db)


def eesm_db(sinr_lin, beta):
    """sinr_lin [..., n_re] -> EESM in dB (stable log-sum-exp)."""
    x = -sinr_lin / beta
    m = x.max(-1, keepdims=True)
    return 10 * np.log10(np.maximum(-beta * (m[..., 0] + np.log(np.exp(x - m).mean(-1))), 1e-12))


def run_link(mcs, h, snr_db, reps, n_prb, dev):
    try:
        return _run_link(mcs, h, snr_db, reps, n_prb, dev)
    except ValueError as e:
        if "BG1" not in str(e):
            raise
        # Sionna LDPC: BG1 with rate < 1/3 unsupported (NR MCS 2 with large TB). Use a
        # 40-PRB allocation (TB < 3824 bits -> BG2) on the first 40 PRBs of each channel.
        print(f"[eesm] MCS {mcs}: {e} -> using 40-PRB allocation (BG2)", flush=True)
        return _run_link(mcs, h[..., :480], snr_db, reps, 40, dev)


def _run_link(mcs, h, snr_db, reps, n_prb, dev):
    """Link-level TB errors. h: [C, 14, F] complex (unit mean power not required).
    snr_db: [C, S] per-channel mean SNR points. Returns err [C, S] (fraction), sinr_re [C,S,n_data_re]."""
    from sionna.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter

    cfg = PUSCHConfig()
    cfg.carrier.subcarrier_spacing = 30
    cfg.carrier.n_size_grid = n_prb
    cfg.tb.mcs_table = 2
    cfg.tb.mcs_index = int(mcs)
    tx = PUSCHTransmitter(cfg, output_domain="freq", device=dev)
    rx = PUSCHReceiver(tx, channel_estimator="perfect", return_tb_crc_status=True, device=dev)
    data_mask = ~np.asarray(cfg.dmrs_mask, bool).T  # [14, F]
    C, S = snr_db.shape
    F = 12 * n_prb
    gain = (np.abs(h) ** 2)  # [C,14,F]
    mean_g = gain.mean((1, 2))
    err = np.zeros((C, S))
    sinr_re = np.zeros((C, S, int(data_mask.sum())), np.float32)
    ht = torch.as_tensor(h, dtype=torch.complex64, device=dev)
    # the APP demapper materialises [batch, 14, F, 2^Qm] -> chunk the batch to bound memory
    qm = int(cfg.tb.num_bits_per_symbol)
    bmax = max(1, min(256, int(1.5e8 // (14 * F * 2 ** qm))))  # also bounds LDPC decoder memory
    for s in range(S):
        no = mean_g / 10 ** (snr_db[:, s] / 10)  # per-channel noise variance (Es = 1)
        sinr_re[:, s] = (gain / no[:, None, None])[:, data_mask]
        idx = np.repeat(np.arange(C), reps)      # batch = C * reps, TB k uses channel idx[k]
        fails = np.zeros(C)
        for b0 in range(0, len(idx), bmax):
            ii = idx[b0:b0 + bmax]
            hb = ht[torch.as_tensor(ii, device=dev)][:, None, None, None, None]  # [b,1,1,1,1,14,F]
            nob = torch.as_tensor(no[ii], dtype=torch.float32, device=dev)
            x, _ = tx(len(ii))
            noise = torch.sqrt(nob / 2)[:, None, None, None, None] * torch.complex(
                torch.randn(x.shape, device=dev), torch.randn(x.shape, device=dev))
            y = hb[:, :, :, 0, 0] * x + noise
            _, crc = rx(y, nob, hb)
            np.add.at(fails, ii, (~crc[:, 0]).float().cpu().numpy())
        err[:, s] = fails / reps
    return err, sinr_re, cfg


def rt_channels(cfg, num, n_prb, seed=0):
    """Per-slot CFRs [num, 14, 12*n_prb] at ID-family start positions (all sites)."""
    from src.sim.env import TraceGenerator
    from src.sim.scenario_factory import build_episode_specs
    from src.sim.trajectory import straight_walk
    from src.sim.channel import RadioConfig

    gen = TraceGenerator(cfg)
    cfg = gen.cfg  # layout expanded
    specs = [s for s in build_episode_specs(cfg) if s.family == "id"]
    rng = np.random.default_rng(seed)
    from sionna.rt import subcarrier_frequencies
    F = 12 * n_prb
    freqs = subcarrier_frequencies(F, gen.radio.subcarrier_spacing_hz)
    hs = []
    per_site = int(np.ceil(num / len(cfg["scene"]["serving_sites"])))
    for site in range(len(cfg["scene"]["serving_sites"])):
        sp = [s for s in specs if s.site_index == site][:per_site]
        if not sp:
            continue
        gen._site = None
        gen._use_site(site)
        # start positions depend on `seed` (M2 log 18: before, every seed reused the same starts, so the "independent"
        # seed-7 verification ran on the seed-11 channels with new decoder noise only)
        starts, _, _ = gen._starts(sp, [np.random.default_rng([s.seed, int(seed)]) for s in sp])
        pos, vel = [], []
        for i, s in enumerate(sp):
            p, v = straight_walk(gen.sim.grid, starts[i], s.speed_kmh / 3.6, 2, gen.radio.slot_duration_s, rng)
            # NOTE: interference is not part of the EESM fit (single-link SINR); it only
            # rescales the per-RE SINR, which is covered by the SNR sweep below.
            pos.append(p[:1]); vel.append(v[:1])
        h, _ = gen.sim.cfr(np.concatenate(pos), np.concatenate(vel), num_time_steps=14, frequencies=freqs)
        hs.append(h[:, 0, 0].cpu().numpy())  # [n,14,F] serving link only
    return np.concatenate(hs)[:num]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/m2_munich.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--mcs", default="2-27")
    ap.add_argument("--num-channels", type=int, default=96)
    ap.add_argument("--reps", type=int, default=64, help="TBs per (channel, SNR) point")
    ap.add_argument("--n-prb", type=int, default=85, help="85 PRB = 1020 SC (closest to 1024)")
    ap.add_argument("--snr-span", default="-3,12,1.0", help="offsets (dB) around the AWGN 50%% point")
    ap.add_argument("--out", default="runs/eesm_calibration")
    ap.add_argument("--merge", default=None)
    ap.add_argument("--verify", action="store_true",
                    help="verification with the CONFIGURED beta: decoder AWGN reference (same chain) vs RT channels, "
                         "TBLER-domain calibration error per predicted-TBLER bin")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-tbler", action="store_true",
                    help="fit beta per MCS in the TBLER domain against the decoder's own AWGN curve "
                         "(same reference as --verify; independent channels via --seed)")
    ap.add_argument("--merge-tbler", default=None, help="dir with fit_tbler_*.json -> beta table json")
    ap.add_argument("--awgn-only", action="store_true",
                    help="fine AWGN check only: decoder vs BLER table, 0.1 dB grid, 50%% crossing")
    args = ap.parse_args()
    if args.merge:
        return merge(args.merge)
    if args.merge_tbler:
        return merge_tbler(args.merge_tbler)
    os.makedirs(args.out, exist_ok=True)
    from src.utils.proc import set_title
    set_title(f"m2eesm-{args.mcs}")
    cfg = load_config(args.config, args.set)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    import sionna.sys as ssys
    from src.labels.oracle import LabelConfig, OracleLabeler
    from src.sim.env import _dc

    # same PHY abstraction (BLER tables, SNR grid) as the label pipeline
    phy_abs = OracleLabeler(_dc(LabelConfig, cfg.get("labels")), device=dev).phy_abs
    default_beta = json.load(open(os.path.join(os.path.dirname(ssys.__file__), "esm_params", "eesm_beta_table.json")))["index"]["2"]
    if args.awgn_only:
        return awgn_check(args, phy_abs, dev)
    if args.verify:
        return verify(args, cfg, phy_abs, dev)
    if args.fit_tbler:
        return verify(args, cfg, phy_abs, dev, fit=True)
    t0 = time.time()
    h_rt = rt_channels(cfg, args.num_channels, args.n_prb)
    print(f"[eesm] {len(h_rt)} RT channels ({time.time() - t0:.0f}s)", flush=True)
    lo, hi, st = map(float, args.snr_span.split(","))
    offs = np.arange(lo, hi + 1e-9, st)
    rows = []
    for mcs in parse_mcs(args.mcs):
        t1 = time.time()
        # CBS / #CB for this allocation (as the label pipeline computes them)
        from sionna.phy.nr import PUSCHConfig
        n_prb = args.n_prb
        c = PUSCHConfig(); c.carrier.subcarrier_spacing = 30; c.carrier.n_size_grid = n_prb
        c.tb.mcs_table = 2; c.tb.mcs_index = mcs
        if float(c.tb.target_coderate) < 1 / 3 and int(c.tb_size) > 3824:
            # Sionna LDPC cannot do BG1 below rate 1/3 (NR would rate-match/repeat):
            # use a 40-PRB allocation so the TB is a single BG2 code block.
            n_prb = 40
            c = PUSCHConfig(); c.carrier.subcarrier_spacing = 30; c.carrier.n_size_grid = n_prb
            c.tb.mcs_table = 2; c.tb.mcs_index = mcs
            print(f"[eesm] MCS {mcs}: rate {float(c.tb.target_coderate):.2f} < 1/3 -> 40-PRB allocation (BG2)", flush=True)
        h_mcs = h_rt[..., :12 * n_prb]
        qm = torch.tensor([c.tb.num_bits_per_symbol], device=dev)
        rate = torch.tensor([c.tb.target_coderate], device=dev)
        tb, cbs, ncb = phy_abs._transport_block_info(qm, rate, torch.tensor([c.num_coded_bits], device=dev))
        cbs, ncb = int(cbs.item()), int(ncb.item())
        awgn = AwgnTable(phy_abs, mcs, cbs, ncb, dev=dev)
        snr50 = float(awgn.invert(0.5))
        # ---- 1) AWGN check (flat channel)
        h1 = np.ones((1, 14, 12 * n_prb), np.complex64)
        s_awgn = snr50 + np.arange(-1.5, 1.51, 0.5)[None]
        e_awgn, _, _ = run_link(mcs, h1, s_awgn, max(args.reps * 4, 256), n_prb, dev)
        ok = (e_awgn[0] > 0.02) & (e_awgn[0] < 0.98)
        awgn_off = float(np.mean(s_awgn[0][ok] - awgn.invert(e_awgn[0][ok]))) if ok.any() else np.nan
        # ---- 2) RT channels
        snr = snr50 + offs[None, :].repeat(len(h_mcs), 0)
        err, sinr_re, _ = run_link(mcs, h_mcs, snr, args.reps, n_prb, dev)
        m = (err > 0.02) & (err < 0.98)
        target = awgn.invert(err[m])                 # AWGN-equivalent SNR per point
        sr = sinr_re[m]                              # [P, n_re]
        def stats(beta):
            e = eesm_db(sr, beta) - target
            return float(np.sqrt(np.mean(e ** 2))), float(np.mean(e))
        b0 = float(default_beta[mcs])
        grid = b0 * np.exp(np.linspace(np.log(0.2), np.log(5), 81))
        rm = [stats(b)[0] for b in grid]
        bfit = float(grid[int(np.argmin(rm))])
        r0, bias0 = stats(b0)
        r1, bias1 = stats(bfit)
        rows.append({"mcs": mcs, "n_prb": n_prb, "cbs": cbs, "num_cb": ncb, "awgn_snr50_db": snr50,
                     "awgn_table_offset_db": awgn_off, "num_points": int(m.sum()),
                     "beta_default": b0, "rmse_default_db": r0, "bias_default_db": bias0,
                     "beta_fit": bfit, "rmse_fit_db": r1, "bias_fit_db": bias1})
        print(f"[eesm] MCS {mcs:2d}: points {m.sum():4d}  AWGN table offset {awgn_off:+.2f} dB | "
              f"default beta {b0:7.2f}: RMSE {r0:.2f} bias {bias0:+.2f} | fit beta {bfit:7.2f}: RMSE {r1:.2f} "
              f"bias {bias1:+.2f}  ({time.time() - t1:.0f}s)", flush=True)
        np.savez_compressed(os.path.join(args.out, f"points_mcs{mcs}.npz"), err=err, snr=snr, mask=m)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, f"report_{args.mcs}.csv"), index=False)
    print("[eesm] done", flush=True)


def verify(args, cfg, phy_abs, dev, fit=False):
    """EESM verification in the TBLER domain with the configured beta table.
    Reference = the decoder's own AWGN curve (same PUSCH chain/allocation, 0.1 dB grid,
    fine), so table errors do not enter. For every (RT channel, SNR) point:
        TBLER_pred = AWGN_dec(EESM_beta(SINR_re)),  TBLER_emp = link-level.
    Reported: per-point |err| (noisy, reps TBs) and the calibration error per
    predicted-TBLER bin (bin mean emp - bin mean pred), gate |bin err| <= 0.05."""
    from sionna.phy.nr import PUSCHConfig
    beta_tab = json.load(open(cfg["labels"]["eesm_beta_table"]))["index"]["2"] if cfg["labels"].get("eesm_beta_table") \
        else json.load(open(os.path.join(os.path.dirname(__import__("sionna.sys").sys.__file__), "esm_params", "eesm_beta_table.json")))["index"]["2"]
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    h_rt = rt_channels(cfg, args.num_channels, args.n_prb, seed=args.seed)
    rows, allp = [], []
    for mcs in parse_mcs(args.mcs):
        t1 = time.time()
        n_prb = args.n_prb
        c = PUSCHConfig(); c.carrier.subcarrier_spacing = 30; c.carrier.n_size_grid = n_prb
        c.tb.mcs_table = 2; c.tb.mcs_index = mcs
        if float(c.tb.target_coderate) < 1 / 3 and int(c.tb_size) > 3824:
            n_prb = 40
        h_mcs = h_rt[..., :12 * n_prb]
        # decoder AWGN curve on a fine grid around the waterfall (start from the label table's 50 % point)
        qm = torch.tensor([c.tb.num_bits_per_symbol], device=dev); rate = torch.tensor([c.tb.target_coderate], device=dev)
        c2 = PUSCHConfig(); c2.carrier.subcarrier_spacing = 30; c2.carrier.n_size_grid = n_prb; c2.tb.mcs_table = 2; c2.tb.mcs_index = mcs
        _, cbs, ncb = phy_abs._transport_block_info(qm, rate, torch.tensor([c2.num_coded_bits], device=dev))
        s50 = float(AwgnTable(phy_abs, mcs, int(cbs.item()), int(ncb.item()), dev=dev).invert(0.5))
        g = np.round(np.arange(s50 - 1.5, s50 + 1.51, 0.1), 2)
        e_awgn, _, _ = run_link(mcs, np.ones((1, 14, 12 * n_prb), np.complex64), g[None], 1024, n_prb, dev)
        a_snr, a_tb = g, np.minimum.accumulate(e_awgn[0])
        snr = s50 + np.arange(-3, 12.01, 1.0)[None].repeat(len(h_mcs), 0)
        err, sinr_re, _ = run_link(mcs, h_mcs, snr, args.reps, n_prb, dev)
        beta = float(beta_tab[mcs])
        if fit:   # TBLER-domain least squares over informative points, then the same bin statistics
            def mse(b):
                pr = np.interp(eesm_db(sinr_re, b), a_snr, a_tb, left=1.0, right=0.0)
                mm = (pr > 0.01) & (pr < 0.99) | (err > 0.01) & (err < 0.99)
                return float(np.mean((err - pr)[mm] ** 2))
            grid = beta * np.exp(np.linspace(np.log(0.25), np.log(4.0), 121))
            beta_old, beta = beta, float(grid[int(np.argmin([mse(b) for b in grid]))])
        eff = eesm_db(sinr_re, beta)           # [C, S]
        pred = np.interp(eff, a_snr, a_tb, left=1.0, right=0.0)
        m = (pred > 0.01) & (pred < 0.99) | (err > 0.01) & (err < 0.99)
        d = (err - pred)[m]
        bins = np.linspace(0, 1, 11)
        bi = np.clip(np.digitize(pred[m], bins) - 1, 0, 9)
        berr = [float(err[m][bi == k].mean() - pred[m][bi == k].mean()) for k in range(10) if (bi == k).sum() >= 5]
        rows.append({"mcs": mcs, "n_prb": n_prb, "beta": beta, "points": int(m.sum()),
                     **({"beta_previous": beta_old} if fit else {}),
                     "reps": args.reps, "mean_abs_err": float(np.abs(d).mean()), "p95_abs_err": float(np.percentile(np.abs(d), 95)),
                     "max_bin_err": float(np.max(np.abs(berr))) if berr else np.nan,
                     "bias_tbler": float(d.mean()), "sim_s": round(time.time() - t1)})
        print("[eesm-fit]" if fit else "[eesm-verify]", json.dumps(rows[-1]), flush=True)
        if fit:
            json.dump(rows[-1], open(os.path.join(args.out, f"fit_tbler_mcs{mcs}.json"), "w"))
    pd.DataFrame(rows).to_csv(os.path.join(args.out, f"{'fit' if fit else 'verify'}_{args.mcs}.csv"), index=False)
    if fit:
        return
    ok = all(r["max_bin_err"] <= 0.05 for r in rows if r["max_bin_err"] == r["max_bin_err"])
    print("[eesm-verify]", "PASS" if ok else "FAIL", "(|calibration error per predicted-TBLER bin| <= 0.05)", flush=True)


def awgn_check(args, phy_abs, dev):
    """Decoder (PUSCH/LDPC, AWGN) vs label BLER table: SNR offset at TBLER = 50% and 10%."""
    from sionna.phy.nr import PUSCHConfig

    rows = []
    for mcs in parse_mcs(args.mcs):
        n_prb = args.n_prb
        c = PUSCHConfig(); c.carrier.subcarrier_spacing = 30; c.carrier.n_size_grid = n_prb
        c.tb.mcs_table = 2; c.tb.mcs_index = mcs
        if float(c.tb.target_coderate) < 1 / 3 and int(c.tb_size) > 3824:
            n_prb = 40
            c = PUSCHConfig(); c.carrier.subcarrier_spacing = 30; c.carrier.n_size_grid = n_prb
            c.tb.mcs_table = 2; c.tb.mcs_index = mcs
        qm = torch.tensor([c.tb.num_bits_per_symbol], device=dev)
        rate = torch.tensor([float(c.tb.target_coderate)], device=dev)
        _, cbs, ncb = phy_abs._transport_block_info(qm, rate, torch.tensor([c.num_coded_bits], device=dev))
        awgn = AwgnTable(phy_abs, mcs, int(cbs.item()), int(ncb.item()), dev=dev)
        s50 = float(awgn.invert(0.5))
        grid = s50 + np.arange(-1.5, 1.51, 0.1)
        h1 = np.ones((1, 14, 12 * n_prb), np.complex64)
        e, _, _ = run_link(mcs, h1, grid[None], 1024, n_prb, dev)
        e = np.minimum.accumulate(e[0])
        out = {"mcs": mcs, "n_prb": n_prb, "cbs": int(cbs.item()), "num_cb": int(ncb.item()), "table_snr50_db": s50}
        for p in (0.5, 0.1):
            emp = float(np.interp(-p, -e, grid)) if (e.max() > p > e.min()) else np.nan
            out[f"offset_at_{int(p * 100)}pct_db"] = emp - float(awgn.invert(p))
        rows.append(out)
        print(f"[awgn] MCS {mcs:2d}: decoder - table = {out['offset_at_50pct_db']:+.2f} dB @50%, "
              f"{out['offset_at_10pct_db']:+.2f} dB @10%", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, f"awgn_{args.mcs}.csv"), index=False)


def merge(d):
    import sionna.sys as ssys

    files = sorted(glob.glob(os.path.join(d, "report_*.csv")), key=os.path.getmtime)  # newest wins
    df = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("mcs", keep="last").sort_values("mcs")
    aw = glob.glob(os.path.join(d, "awgn_*.csv"))
    if aw:
        a = pd.concat([pd.read_csv(f) for f in sorted(aw, key=os.path.getmtime)]).drop_duplicates("mcs", keep="last")
        df = df.drop(columns=["awgn_table_offset_db"]).merge(
            a[["mcs", "offset_at_50pct_db", "offset_at_10pct_db"]], on="mcs", how="left")
        df["awgn_table_offset_db"] = df["offset_at_10pct_db"]
    df.to_csv(os.path.join(d, "report.csv"), index=False)
    default = json.load(open(os.path.join(os.path.dirname(ssys.__file__), "esm_params", "eesm_beta_table.json")))
    fitted = {"_comment": "EESM beta for MCS table 2 fitted on munich RT channels by scripts/calibrate_eesm.py; "
                          "table 1 copied from Sionna default.",
              "index": {"1": default["index"]["1"], "2": list(default["index"]["2"])}}
    for _, r in df.iterrows():
        fitted["index"]["2"][int(r.mcs)] = round(float(r.beta_fit), 4)
    with open(os.path.join(d, "eesm_beta_table_fitted.json"), "w") as f:
        json.dump(fitted, f, indent=1)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print(f"\nmax |AWGN table offset| = {df.awgn_table_offset_db.abs().max():.2f} dB")
    print(f"default beta: mean RMSE {df.rmse_default_db.mean():.2f} dB, worst {df.rmse_default_db.max():.2f} dB")
    print(f"fitted  beta: mean RMSE {df.rmse_fit_db.mean():.2f} dB, worst {df.rmse_fit_db.max():.2f} dB")
    print(f"-> {os.path.join(d, 'eesm_beta_table_fitted.json')}  (use: labels.eesm_beta_table=<path>)")


def merge_tbler(d, out="data/processed/eesm_beta_table_v2.json"):
    """fit_tbler_mcs*.json -> Sionna-format beta table (table 1 = Sionna default; table-2 MCS
    without a fit keep the previous fitted value)."""
    import sionna.sys as ssys
    default = json.load(open(os.path.join(os.path.dirname(ssys.__file__), "esm_params", "eesm_beta_table.json")))
    prev = "runs/eesm_calibration/eesm_beta_table_fitted.json"
    base = json.load(open(prev)) if os.path.exists(prev) else default
    tab = {"_comment": "EESM beta, MCS table 2: TBLER-domain fit vs the decoder AWGN curve on munich RT channels "
                       "(scripts/calibrate_eesm.py --fit-tbler); table 1 = Sionna default",
           "index": {"1": default["index"]["1"], "2": list(base["index"]["2"])}}
    n = 0
    for f in glob.glob(os.path.join(d, "fit_tbler_mcs*.json")):
        r = json.load(open(f))
        tab["index"]["2"][int(r["mcs"])] = round(float(r["beta"]), 4)
        n += 1
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(tab, open(out, "w"), indent=1)
    print(f"[eesm-fit] merged {n} MCS -> {out}", flush=True)


if __name__ == "__main__":
    main()
