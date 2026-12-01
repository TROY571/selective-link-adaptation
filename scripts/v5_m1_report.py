#!/usr/bin/env python
"""M1 references with the registered intervals (V5 log 38, part 2 item 3; revision 2 of 38.4).

scripts/m1_baselines.py (unchanged) wrote the per-episode sums of OLLA, ILLA and the oracle MCS on the seven v5 test
families (runs/v5/m1/episodes.npz). Its own intervals come from its own tile resamples; for the report every interval is
recomputed here with the registered draws of the level-2 analysis (runs/v5/eval/L2/records/draws.npz: the start tiles of
each family's test split, drawn with replacement, all episodes of a drawn tile), the resamples of every other table, so
that M1 rows and gate rows are paired (A2.9). Metrics per policy (ratios of sums over the drawn episodes): SE, BLER of the
executed actions, their violation rate, the mean MCS, the gain over OLLA (SE / SE_OLLA - 1, inside each resample) and
OLLA's mean offset.
Checks (exit 1 on a failure):
  1 every M1 episode is a selected test episode of record D1, and every selected test episode is an M1 episode
  2 per family, the number of start tiles in record D1 equals the tiles of M1's own table (the same tile map)
  3 the points equal M1's own table (same sums, same formulas)
  4 OLLA's SE, BLER and violation rate, points and intervals, equal the level-2 analysis's always-safe row
Output: runs/v5/report/m1.csv.
  python scripts/v5_m1_report.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

M1 = "runs/v5/m1"
D1 = "runs/v5/data/episodes.csv"
DRAWS = "runs/v5/eval/L2/records/draws.npz"
MAIN = "runs/v5/analysis/L2/main.csv"
OUT = "runs/v5/report/m1.csv"
POLICIES = ("olla", "illa", "oracle_mcs", "oracle_mcs_expected")


def ratio(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=b != 0)
    return out


def main():
    z = np.load(os.path.join(M1, "episodes.npz"))
    d1 = pd.read_csv(D1)
    d1 = d1[d1.selected.astype(str).str.lower() == "true"]
    d1 = d1.assign(base=d1.file.map(os.path.basename))
    test = d1[d1.split == "test"].set_index("base")
    names = [str(x) for x in z["file_name"]]
    bad = 0

    def ck(name, ok):
        nonlocal bad
        print(("PASS " if ok else "FAIL ") + name, flush=True)
        bad += 0 if ok else 1

    ck(f"1 every one of the {len(names)} M1 episodes is a selected test episode of record D1, and none is missing",
       set(names) == set(test.index) and len(names) == len(set(names)))
    eid = np.array([test.loc[n, "episode_id"] for n in names])
    fam = np.array([str(x) for x in z["family"]])
    own = pd.read_csv(os.path.join(M1, "baselines_tile.csv")).set_index(["family", "policy"])
    dr = np.load(DRAWS)
    mt = pd.read_csv(MAIN).set_index(["family", "gate"])
    rows = []
    for f in pd.unique(fam):
        sel = np.where(fam == f)[0]
        pos = {e: i for i, e in zip(sel, eid[sel])}
        eps, uoe, cnt = dr[f"tile|{f}|episodes"], dr[f"tile|{f}|unit_of_episode"], dr[f"tile|{f}|counts"]
        if set(eps) != set(eid[sel]):
            ck(f"draws of {f} cover exactly the M1 episodes of {f}", False)
            continue
        rws = np.array([pos[e] for e in eps])
        unit_rows = [rws[uoe == u] for u in range(cnt.shape[1])]
        idx = [np.concatenate([np.repeat(unit_rows[u], c) for u, c in enumerate(cnt[r]) if c > 0]) for r in range(cnt.shape[0])]
        ntiles = len(test[test.family == f][["tile_x", "tile_y"]].drop_duplicates())
        ck(f"2 {f}: {ntiles} start tiles in record D1 = {int(own.loc[(f, 'olla'), 'tiles'])} tiles of M1's own table",
           ntiles == int(own.loc[(f, "olla"), "tiles"]))

        def metric(p, sl):
            s = {k: z[f"{p}|{k}"][sl].sum() for k in ("n", "se_sum", "ack_sum", "viol_sum", "mcs_sum")}
            out = {"se": ratio(s["se_sum"], s["n"]), "bler": 1.0 - ratio(s["ack_sum"], s["n"]), "viol_exec": ratio(s["viol_sum"], s["n"]),
                   "mcs_mean": ratio(s["mcs_sum"], s["n"])}
            if p == "olla":
                out["olla_offset_db"] = ratio(z["olla|offset_sum"][sl].sum(), s["n"])
            return out

        point = {p: metric(p, sel) for p in POLICIES}
        boot = {p: [metric(p, i) for i in idx] for p in POLICIES}
        for p in POLICIES:
            row = {"family": f, "policy": p, "episodes": len(sel), "tiles": ntiles, "resamples": len(idx)}
            for k, v in point[p].items():
                b = np.array([x[k] for x in boot[p]], np.float64)
                row[k], row[k + "_lo"], row[k + "_hi"] = float(v), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))
            g = np.array([x["se"] / y["se"] - 1.0 for x, y in zip(boot[p], boot["olla"])], np.float64)
            row["gain"] = float(point[p]["se"] / point["olla"]["se"] - 1.0)
            row["gain_lo"], row["gain_hi"] = float(np.nanpercentile(g, 2.5)), float(np.nanpercentile(g, 97.5))
            rows.append(row)
            same = all(np.isclose(row[k], own.loc[(f, p), k], rtol=1e-12, atol=1e-12) for k in ("se", "bler", "viol_exec", "mcs_mean"))
            ck(f"3 {f} {p}: points equal M1's own table", same)
        o, a = rows[-len(POLICIES)], mt.loc[(f, "always_safe")]
        same4 = all(np.isclose(o[k + s], a[k + s], rtol=1e-12, atol=1e-12) for k in ("se", "bler", "viol_exec") for s in ("", "_lo", "_hi"))
        ck(f"4 {f}: OLLA's SE, BLER and violation rate (points and 95 % intervals) equal the level-2 always-safe row", same4)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False, lineterminator="\n")
    print(f"M1 REPORT {'PASSED' if bad == 0 else 'FAILED'} ({bad} failed); {len(rows)} rows -> {OUT}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
