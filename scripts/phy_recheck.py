#!/usr/bin/env python
"""Held-out AWGN re-check of the BLER tables AS USED AT RUNTIME.

For representative MCS at the EXACT transport-block configuration of our allocation
(1024 SC x 13 symbols = 13312 RE -> Sionna TBS/CBS/#CB), this script
  1. simulates fresh link-level CB-BLER over AWGN on a fine SNR grid with independent
     seeds (5G LDPC, QAM, APP demapper, 20 BP iterations; MCS 2 with BG1 circular-
     buffer repetition, see below), converts to TBLER = 1-(1-BLER_cb)^C,
  2. evaluates the runtime lookup (PHYAbstraction with the configured tables and
     interpolation grids, flat SINR -> EESM = SINR) at the same SNRs,
  3. reports mean / p95 / max |TBLER error| and the error of the 10 % TBLER threshold.
Acceptance (as in the earlier project's frozen PHY protocol): max |err| <= 0.03,
|threshold error| <= 0.25 dB.

MCS 2 (R = 0.30 < 1/3) needs BG1 repetition: the mother codeword (rate 1/3 after the
2Z puncturing) is extended by repeating its first E-N bits (RV0 circular buffer wraps
to its start); the receiver adds the LLRs of repeated bits before decoding.

  python scripts/phy_recheck.py --mcs 2,6,10,14,18,22,27 --snr-interp 0.1 --cbs-interp 100 --out runs/phy_recheck/current
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

NUM_RE = 13 * 1024


_CACHE: dict = {}


def _components(qm, k, n_target, dev):
    key = (qm, k, n_target, dev)
    if key in _CACHE:
        return _CACHE[key]
    from sionna.phy.channel import AWGN
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    from sionna.phy.mapping import BinarySource, Constellation, Demapper, Mapper

    const = Constellation("qam", qm, device=dev)
    mapper, demapper = Mapper(constellation=const, device=dev), Demapper("app", constellation=const, device=dev)
    src, awgn = BinarySource(device=dev), AWGN(device=dev)
    # mother code length (rate >= 1/3 for BG1); repetition for the remainder
    n_enc = min(n_target, 3 * k + 3 * qm)
    n_enc -= n_enc % qm
    enc = None
    while enc is None:
        try:
            enc = LDPC5GEncoder(k, n_enc, num_bits_per_symbol=qm, device=dev)
        except Exception:
            n_enc -= qm
            if n_enc < k:
                raise
    n_enc = enc.n
    rep = n_target - n_enc
    n_tx = n_enc + rep
    n_tx -= n_tx % qm
    rep = n_tx - n_enc
    dec = LDPC5GDecoder(enc, hard_out=True, num_iter=20, device=dev)
    _CACHE[key] = (mapper, demapper, src, awgn, enc, dec, n_enc, rep)
    return _CACHE[key]


def sim_cb_bler(qm, k, n_target, snr_db, blocks, batch, dev, seed):
    from sionna.phy import config

    config.seed = seed
    mapper, demapper, src, awgn, enc, dec, n_enc, rep = _components(qm, k, n_target, dev)
    no = 10 ** (-snr_db / 10)
    err = tot = 0
    while tot < blocks:
        b = src([batch, k])
        c = enc(b)
        if rep > 0:
            c = torch.cat([c, c[:, :rep]], 1)
        y = awgn(mapper(c), torch.tensor(no, device=dev))
        llr = demapper(y, torch.tensor(no, device=dev))
        if rep > 0:
            llr = torch.cat([llr[:, :rep] + llr[:, n_enc:n_enc + rep], llr[:, rep:n_enc]], 1)
        bh = dec(llr)
        err += int((bh != b).any(1).sum())
        tot += batch
    return err / tot, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/m2_munich.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--mcs", default="2,6,10,14,18,22,27")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--blocks", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--snr-interp", type=float, default=None, help="override runtime SNR interpolation step [dB]")
    ap.add_argument("--cbs-interp", type=int, default=None, help="override runtime CBS interpolation step")
    ap.add_argument("--seed", type=int, default=91_000_000)
    ap.add_argument("--out", default="runs/phy_recheck/current")
    args = ap.parse_args()
    from src.utils.config import load_config
    from src.utils.proc import set_title
    set_title("m2phycheck")
    cfg = load_config(args.config, args.set)
    if args.snr_interp is not None:
        cfg["labels"]["snr_interp_delta_db"] = args.snr_interp
    if args.cbs_interp is not None:
        cfg["labels"]["cbs_interp_delta"] = args.cbs_interp
    from src.labels.oracle import LabelConfig, OracleLabeler
    from src.sim.env import _dc
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    lab = OracleLabeler(_dc(LabelConfig, cfg["labels"]), device=dev)
    pa = lab.phy_abs
    from sionna.phy.nr.utils import decode_mcs_index
    os.makedirs(args.out, exist_ok=True)
    rows, summ = [], []
    for mcs in map(int, args.mcs.split(",")):
        qm, r = decode_mcs_index(mcs, table_index=2, is_pusch=False)
        qm, r = int(qm), float(r)
        tbs, cbs, ncb = pa._transport_block_info(torch.tensor([qm], device=dev), torch.tensor([r], device=dev),
                                                 torch.tensor([qm * NUM_RE], device=dev))
        tbs, cbs, ncb = int(tbs.item()), int(cbs.item()), int(ncb.item())
        e_cb = qm * NUM_RE // ncb          # coded bits per CB in our allocation
        # runtime lookup on a wide grid to locate the waterfall
        grid = np.arange(-10, 40, args.step)
        k = mcs - lab.cfg.mcs_min
        def lookup(snrs):
            out = []
            for s0 in range(0, len(snrs), 64):
                s = torch.tensor(10 ** (np.asarray(snrs[s0:s0 + 64]) / 10), dtype=torch.float32, device=dev)
                x = s[:, None, None].expand(len(s), 13, 1024)
                out.append(lab.grids(x)["bler"][:, k])
            return np.concatenate(out)
        tb_rt = lookup(grid)
        lo = grid[np.argmax(tb_rt < 0.98)] - 0.4
        hi = grid[np.argmax(tb_rt < 0.005)] + 0.4 if (tb_rt < 0.005).any() else lo + 4
        snrs = np.round(np.arange(lo, hi + 1e-9, args.step), 3)
        rt = lookup(snrs)
        sim = []
        t0 = time.time()
        for i, s in enumerate(snrs):
            b, rep = sim_cb_bler(qm, cbs, e_cb, float(s), args.blocks, args.batch, dev, args.seed + 1000 * mcs + i)
            sim.append(1 - (1 - b) ** ncb)
        sim = np.array(sim)
        err = rt - sim
        def thr(x):
            j = np.argmax(x <= 0.1)
            if j == 0 or not (x <= 0.1).any():
                return np.nan
            return float(np.interp(0.1, [x[j], x[j - 1]], [snrs[j], snrs[j - 1]]))
        s_sim, s_rt = thr(sim), thr(rt)
        summ.append({"mcs": mcs, "qm": qm, "rate": r, "tbs": tbs, "cbs": cbs, "ncb": ncb, "rep_bits": rep,
                     "points": len(snrs), "mean_abs_err": float(np.abs(err).mean()),
                     "p95_abs_err": float(np.percentile(np.abs(err), 95)), "max_abs_err": float(np.abs(err).max()),
                     "snr10_sim_db": s_sim, "snr10_runtime_db": s_rt, "snr10_err_db": s_rt - s_sim,
                     "sim_s": round(time.time() - t0)})
        for s, a, b in zip(snrs, sim, rt):
            rows.append({"mcs": mcs, "snr_db": float(s), "tbler_sim": float(a), "tbler_runtime": float(b)})
        print(json.dumps(summ[-1]), flush=True)
    json.dump({"config": {"snr_interp": cfg["labels"].get("snr_interp_delta_db", 0.1),
                          "cbs_interp": cfg["labels"].get("cbs_interp_delta", 100),
                          "bler_table": cfg["labels"].get("bler_table"), "blocks": args.blocks, "seed": args.seed},
               "summary": summ, "points": rows}, open(os.path.join(args.out, "phy_recheck.json"), "w"), indent=1)
    ok = all(s["max_abs_err"] <= 0.03 and abs(s["snr10_err_db"]) <= 0.25 for s in summ)
    print("[phy-recheck]", "PASS" if ok else "FAIL", "(max|err|<=0.03, |dSNR10|<=0.25 dB)", flush=True)


if __name__ == "__main__":
    main()
