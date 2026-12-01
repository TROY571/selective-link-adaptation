#!/usr/bin/env python
"""Exact-operating-point TBLER curves for our fixed allocation (13312 RE), v2.

For every MCS 2..27 the Sionna transport-block configuration (TBS, CBS, #CB) of our
allocation is simulated directly (5G LDPC + QAM + APP demapper over AWGN, 20 BP
iterations; MCS 2 with BG1 circular-buffer repetition, see phy_recheck.py) on a
0.0625 dB SNR grid covering CB-BLER 0.995 .. 1e-3, with
  >= 2000 blocks per point, up to 20000, stopping early once the standard error of
  the CB-BLER is <= 0.0035 (protocol of the earlier project, m2_phy_confirmation_v3).
TBLER = 1 - (1 - BLER_cb)^C.

Outputs (data/processed/bler_tables/):
  exact_tbler_13312re.json   {mcs: {cbs, ncb, snr_db[], cb_bler[], tbler[], blocks[]}}
                             -> used by OracleLabeler (labels.exact_tbler_table) for the
                                oracle grids via 1-D monotone interpolation
  PDSCH_table2_cat1_exact.json  Sionna-format table whose exact-CBS curve per MCS is the
                             new fine curve (CB-BLER; for MCS 2 the repetition-coded
                             curve) -> used by PHYAbstraction / OLLA / ILLA thresholds

  CUDA_VISIBLE_DEVICES=0 python scripts/build_exact_tables.py --mcs 2-10 --seed 34000000
  ... then --merge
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
import torch  # noqa: E402

OUT = ROOT / "data" / "processed" / "bler_tables"
NUM_RE = 13 * 1024


def parse(s):
    out = []
    for part in s.split(","):
        a, *b = part.split("-")
        out += list(range(int(a), int(b[0]) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcs", default="2-27")
    ap.add_argument("--step", type=float, default=0.0625)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--min-blocks", type=int, default=2000)
    ap.add_argument("--max-blocks", type=int, default=20000)
    ap.add_argument("--target-se", type=float, default=0.0035)
    ap.add_argument("--seed", type=int, default=34_000_000)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--refine", action="store_true",
                    help="add blocks to existing points until the TBLER-domain standard error "
                         "C (1-p)^(C-1) sqrt(p(1-p)/n) <= --tb-se (multi-CB MCS; independent seed namespace)")
    ap.add_argument("--tb-se", type=float, default=0.0035)
    ap.add_argument("--refine-max-blocks", type=int, default=200_000)
    args = ap.parse_args()
    from src.utils.proc import set_title
    set_title(f"m2exacttab-{args.mcs}")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.merge:
        return merge()
    import importlib.util
    spec = importlib.util.spec_from_file_location("phy_recheck", ROOT / "scripts" / "phy_recheck.py")
    pr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pr)
    from sionna.phy.nr.utils import decode_mcs_index
    from sionna.sys import PHYAbstraction
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    pa = PHYAbstraction(device=dev)
    if args.refine:
        return refine(args, pr, dev)
    for mcs in parse(args.mcs):
        f = OUT / f"exact_part_mcs{mcs}.json"
        if f.exists():
            print(f"[exact] MCS {mcs}: exists, skip", flush=True)
            continue
        qm, r = decode_mcs_index(mcs, table_index=2, is_pusch=False)
        qm, r = int(qm), float(r)
        tbs, cbs, ncb = pa._transport_block_info(torch.tensor([qm], device=dev), torch.tensor([r], device=dev),
                                                 torch.tensor([qm * NUM_RE], device=dev))
        tbs, cbs, ncb = int(tbs.item()), int(cbs.item()), int(ncb.item())
        e_cb = qm * NUM_RE // ncb
        se = qm * r
        s = np.floor((10 * np.log10(2 ** se - 1) - 2.0) / args.step) * args.step   # start below the waterfall
        snr, bl, nb = [], [], []
        t0 = time.time()
        i = 0
        while True:
            # adaptive block count: min-blocks, then until SE <= target or max-blocks
            err = tot = 0
            seed = args.seed + 10_000 * mcs + i
            while True:
                b, rep = pr.sim_cb_bler(qm, cbs, e_cb, float(s), args.batch, args.batch, dev, seed + 7919 * (tot // args.batch))
                err += round(b * args.batch)
                tot += args.batch
                p = err / tot
                if tot >= args.min_blocks and (np.sqrt(max(p * (1 - p), 1e-12) / tot) <= args.target_se or tot >= args.max_blocks):
                    break
            snr.append(round(float(s), 4)); bl.append(p); nb.append(tot)
            if p >= 0.995 and len(snr) > 1:            # still above the waterfall: drop earlier points
                snr, bl, nb = snr[-1:], bl[-1:], nb[-1:]
            if p <= 1e-3 and len(snr) > 3:
                break
            if p == 0.0 and len(snr) > 3:
                break
            s += args.step
            i += 1
        tb = (1 - (1 - np.array(bl)) ** ncb).tolist()
        rec = {"mcs": mcs, "qm": qm, "rate": r, "tbs": tbs, "cbs": cbs, "ncb": ncb, "e_cb": e_cb, "rep_bits": rep,
               "snr_db": snr, "cb_bler": bl, "tbler": tb, "blocks": nb, "seed": args.seed, "step_db": args.step}
        tmp = str(f) + ".tmp"
        json.dump(rec, open(tmp, "w"))
        os.replace(tmp, f)
        j = np.argmax(np.array(tb) <= 0.1)
        print(f"[exact] MCS {mcs} CBS {cbs} x{ncb} (rep {rep}): {len(snr)} pts {snr[0]}..{snr[-1]} dB, "
              f"TBLER10% ~ {snr[j]} dB, {time.time() - t0:.0f}s", flush=True)


def refine(args, pr, dev):
    """TBLER = 1-(1-p)^C amplifies the CB-level Monte-Carlo noise by ~C(1-p)^(C-1); the first pass
    stopped on the CB-level SE, which leaves TBLER noise up to ~0.03 for C = 12. Here every point gets
    extra independent blocks until the TBLER-domain SE <= tb_se (seed namespace args.seed)."""
    import shutil
    for mcs in parse(args.mcs):
        f = OUT / f"exact_part_mcs{mcs}.json"
        r = json.load(open(f))
        if r.get("refined_tb_se") == args.tb_se:
            print(f"[refine] MCS {mcs}: already refined", flush=True)
            continue
        bk = OUT / "pass1" / f"exact_part_mcs{mcs}.json"
        bk.parent.mkdir(exist_ok=True)
        if not bk.exists():
            shutil.copy(f, bk)
        C, t0, added = int(r["ncb"]), time.time(), 0
        for i, s in enumerate(r["snr_db"]):
            n = int(r["blocks"][i])
            err = round(r["cb_bler"][i] * n)
            k = 0
            while True:
                p = err / n
                se_tb = C * (1 - p) ** (C - 1) * np.sqrt(max(p * (1 - p), 1e-12) / n)
                if se_tb <= args.tb_se or n >= args.refine_max_blocks:
                    break
                b, _ = pr.sim_cb_bler(int(r["qm"]), int(r["cbs"]), int(r["e_cb"]), float(s), args.batch, args.batch,
                                      dev, args.seed + 100_000 * mcs + 1000 * i + k)
                err += round(b * args.batch)
                n += args.batch
                added += args.batch
                k += 1
            r["cb_bler"][i], r["blocks"][i] = err / n, n
        r["tbler"] = (1 - (1 - np.array(r["cb_bler"])) ** C).tolist()
        r["refined_tb_se"], r["refine_seed"] = args.tb_se, args.seed
        tmp = str(f) + ".tmp"
        json.dump(r, open(tmp, "w"))
        os.replace(tmp, f)
        print(f"[refine] MCS {mcs} (C={C}): +{added} blocks, {time.time() - t0:.0f}s", flush=True)


def merge():
    parts = sorted(glob.glob(str(OUT / "exact_part_mcs*.json")), key=lambda p: int(p.split("mcs")[-1][:-5]))
    ex = {}
    for p in parts:
        r = json.load(open(p))
        ex[str(r["mcs"])] = r
    json.dump({"_comment": "exact-CBS TBLER curves for 1024 SC x 13 sym (13312 RE), MCS table 2 cat 1 (scripts/build_exact_tables.py)",
               "num_re": NUM_RE, "MCS": ex}, open(OUT / "exact_tbler_13312re.json", "w"))
    # Sionna-format table: start from the existing extended table, replace the exact-CBS curve
    base = json.load(open(OUT / "PDSCH_table2_cat1_extended.json"))
    M = base["category"]["1"]["index"]["2"]["MCS"]
    for k, r in ex.items():
        e = M.setdefault(k, {"CBS": {}, "SNR_db": r["snr_db"]})
        grid = np.array(e["SNR_db"], float)
        # resample every existing CBS curve onto the union grid (keeps a common SNR vector)
        new_grid = np.unique(np.round(np.concatenate([grid, r["snr_db"]]), 4))
        for c, v in list(e["CBS"].items()):
            y = np.interp(new_grid, grid, np.array(v["BLER"], float), left=1.0, right=0.0)
            e["CBS"][c] = {**v, "BLER": y.tolist()}
        y = np.interp(new_grid, r["snr_db"], r["cb_bler"], left=1.0, right=0.0)
        e["CBS"][str(r["cbs"])] = {"BLER": y.tolist()}
        e["SNR_db"] = new_grid.tolist()
    base["_comment"] = "extended table with exact-CBS curves replaced by the fine v2 simulations (build_exact_tables.py)"
    json.dump(base, open(OUT / "PDSCH_table2_cat1_exact.json", "w"))
    print(f"[exact] merged {len(ex)} MCS -> exact_tbler_13312re.json, PDSCH_table2_cat1_exact.json", flush=True)


if __name__ == "__main__":
    main()
