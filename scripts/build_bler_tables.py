#!/usr/bin/env python
"""Re-simulate the AWGN BLER tables used for the oracle labels.

Why: the BLER tables shipped with Sionna 2.2 for PDSCH MCS Table 2 stop at
25 dB SNR (20 points, ~1.6 dB spacing) and at code-block size 2000.  With
1024 subcarriers x 13 symbols our high-MCS transport blocks are segmented into
CBs of ~8400 bits, and MCS 26/27 need > 25 dB, so labels for the top MCS were
clamped/extrapolated (MCS 27 never reached BLER < 0.15).

This script runs Sionna's own link-level generator
``PHYAbstraction.new_bler_table`` (CodedAWGNChannelNR: 5G LDPC + QAM, AWGN)
per MCS on an MCS-specific SNR window (0.2 dB step), for CBS up to 8448,
then merges everything into one JSON in the Sionna table format.

  # one GPU per MCS range
  CUDA_VISIBLE_DEVICES=0 python scripts/build_bler_tables.py --mcs 2-13
  CUDA_VISIBLE_DEVICES=1 python scripts/build_bler_tables.py --mcs 14-22
  CUDA_VISIBLE_DEVICES=2 python scripts/build_bler_tables.py --mcs 23-27
  python scripts/build_bler_tables.py --merge
Result: data/processed/bler_tables/PDSCH_table2_cat1_extended.json
(set labels.bler_tables to it; labels.snr_db_max: 40).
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
CBS = [24, 100, 500, 1000, 2000, 3000, 4000, 6000, 8448]


def parse(s):
    a, *b = s.split("-")
    return list(range(int(a), int(b[0]) + 1)) if b else [int(a)]


def snr_window(se, step):
    """[Shannon SNR(se) - 3 dB, + 9 dB]: covers the waterfall for all CBS."""
    s0 = 10 * np.log10(2 ** se - 1)
    return np.round(np.arange(np.floor(s0 - 3), s0 + 9 + 1e-9, step), 2).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcs", default="2-27")
    ap.add_argument("--table", type=int, default=2)
    ap.add_argument("--category", type=int, default=1)
    ap.add_argument("--step", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--cbs", default="24,100,500,1000,2000",
                    help="base CBS grid (must cover the keys of Sionna's default tables)")
    ap.add_argument("--num-re", default="13312,13260",
                    help="allocations (REs) whose exact CBS per MCS are added: 1024SCx13 (labels), 85PRBx13x12 (EESM cal.)")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from src.utils.proc import set_title
    set_title(f"m2bler-{args.mcs}")
    if args.merge:
        return merge(args)
    from sionna.phy.nr.utils import decode_mcs_index
    from sionna.sys import PHYAbstraction

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    pa = PHYAbstraction(device=dev)
    base_cbs = [int(c) for c in args.cbs.split(",")]
    for mcs in parse(args.mcs):
        # exact code-block sizes of our allocations for this MCS (TS 38.212 segmentation)
        qm_t, r_t = decode_mcs_index(mcs, table_index=args.table, is_pusch=(args.category == 0))
        extra = []
        for nre in map(int, args.num_re.split(",")):
            _, cb, _ = pa._transport_block_info(torch.tensor([int(qm_t)], device=dev), torch.tensor([float(r_t)], device=dev),
                                                torch.tensor([int(qm_t) * nre], device=dev))
            extra.append(int(cb.item()))
        cbs = sorted(set(base_cbs + extra))
        f = OUT / f"part_cat{args.category}_t{args.table}_mcs{mcs}.json"
        if f.exists():
            print(f"[bler] MCS {mcs}: exists, skip", flush=True)
            continue
        qm, r = decode_mcs_index(mcs, table_index=args.table, is_pusch=(args.category == 0))
        se = float(qm) * float(r)
        snrs = snr_window(se, args.step)
        t0 = time.time()
        sim_set = {"category": {args.category: {"index": {args.table: {"MCS": [mcs]}}}}}
        entry = {"CBS": {}, "SNR_db": snrs}
        for c in cbs:  # one CBS at a time -> progress in the log
            t1 = time.time()
            mc = None
            for bs, it in ((args.batch, args.max_iter), (args.batch // 4, args.max_iter * 4)):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                nt = pa.new_bler_table(snrs, [c], sim_set, filename=None, batch_size=bs,
                                       max_mc_iter=it, early_stop=True, verbose=False)
                try:
                    mc = nt["category"][args.category]["index"][args.table]["MCS"][mcs]
                    break
                except KeyError:
                    print(f"[bler]   MCS {mcs} CBS {c}: failed with batch {bs} (Sionna caught an error: "
                          f"OOM or unsupported LDPC config); retrying smaller" if bs == args.batch else
                          f"[bler]   MCS {mcs} CBS {c}: failed again -> skipped", flush=True)
            if mc is None:
                continue
            entry["CBS"][str(c)] = mc["CBS"][c]
            b = np.array(mc["CBS"][c]["BLER"])
            i = np.nonzero(b <= 0.1)[0]
            print(f"[bler]   MCS {mcs} CBS {c}: {time.time() - t1:.0f}s, SNR@10% = "
                  f"{snrs[i[0]] if i.size else float('nan')} dB", flush=True)
        tmp = str(f) + ".tmp"
        json.dump({"category": {str(args.category): {"index": {str(args.table): {"MCS": {str(mcs): entry}}}}}},
                  open(tmp, "w"))
        os.replace(tmp, f)
        print(f"[bler] MCS {mcs} (SE {se:.2f}) SNR {snrs[0]}..{snrs[-1]} dB, CBS {cbs}: {time.time() - t0:.0f}s",
              flush=True)


def merge(args):
    parts = sorted(glob.glob(str(OUT / f"part_cat{args.category}_t{args.table}_mcs*.json")))
    table = {"_comment": "PDSCH/PUSCH BLER table re-simulated with sionna PHYAbstraction.new_bler_table "
                         "(CodedAWGNChannelNR, LDPC) by scripts/build_bler_tables.py", "category": {}}
    for p in parts:
        d = json.load(open(p))
        for cat, cd in d["category"].items():
            for ti, td in cd["index"].items():
                node = table["category"].setdefault(str(cat), {"index": {}})["index"].setdefault(str(ti), {"MCS": {}})
                for m, md in td["MCS"].items():
                    node["MCS"][str(m)] = md
    out = OUT / f"PDSCH_table{args.table}_cat{args.category}_extended.json"
    json.dump(table, open(out, "w"))
    n = sum(len(t["MCS"]) for c in table["category"].values() for t in c["index"].values())
    print(f"[bler] merged {len(parts)} parts ({n} MCS) -> {out}")
    # quick report: SNR at 10% BLER for the largest CBS
    for c in table["category"].values():
        for t in c["index"].values():
            for m in sorted(t["MCS"], key=int):
                e = t["MCS"][m]
                s = np.array(e["SNR_db"])
                b = np.array(e["CBS"][str(max(map(int, e["CBS"])))]["BLER"])
                i = np.nonzero(b <= 0.1)[0]
                cmax = max(map(int, e["CBS"]))
                flag = "" if cmax >= 5000 else "   <-- allocation CBS missing (clamped to this CBS)"
                print(f"  MCS {m:>2}: SNR@BLER10% (CBS {cmax}) = "
                      f"{s[i[0]] if i.size else float('nan'):.1f} dB, range {s[0]}..{s[-1]}{flag}")


if __name__ == "__main__":
    main()
