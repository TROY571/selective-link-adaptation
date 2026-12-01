#!/usr/bin/env python
"""M2 preflight: small pilot at FULL settings + automatic go/no-go gates.

Run this before the formal 2,100-episode generation. It generates
``--per-family`` episodes per scenario family into data/raw/<name>_preflight,
then checks layout, SNR/SINR range, MCS saturation, interference, routes,
label balance, replay determinism, runtime, and (if available) the EESM
calibration report. Writes runs/preflight/<name>/report.md + figures and
exits non-zero if any hard gate fails.

  python scripts/preflight_m2.py --config configs/data/m2_munich.yaml --per-family 12
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.ndimage import median_filter  # noqa: E402
import pandas as pd  # noqa: E402

from src.io.hdf5_schema import read_episode, validate_episode  # noqa: E402
from src.utils.config import load_config  # noqa: E402

GATES = []


def gate(name, ok, value, rule, hard=True):
    GATES.append({"gate": name, "pass": bool(ok), "value": value, "rule": rule, "hard": hard})
    print(f"[{'PASS' if ok else ('FAIL' if hard else 'WARN')}] {name}: {value}  ({rule})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/m2_munich.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--per-family", type=int, default=12)
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--full-episodes", type=int, default=2100)
    ap.add_argument("--gpus", type=int, default=3)
    ap.add_argument("--shards", type=int, default=1, help="parallel generation processes (one per GPU)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    from src.utils.proc import set_title
    set_title("m2preflight")
    name = cfg["experiment"]["name"] + "_preflight"
    fams = list(cfg["families"])
    frozen = bool(cfg["episode"].get("routes_file"))
    if frozen:   # use the frozen routes of the real episodes (subset per family)
        sets = [f"experiment.name={name}"]
    else:
        sets = [f"experiment.name={name}"] + [f"families.{f}.splits={{preflight: {args.per_family}}}" for f in fams]
    out = ROOT / "runs" / "preflight" / name
    out.mkdir(parents=True, exist_ok=True)
    raw = ROOT / cfg["experiment"].get("out_dir", "data/raw") / name

    t0 = time.time()
    if not args.skip_generate:
        cmd = [sys.executable, str(ROOT / "scripts/generate_traces.py"), "--config", args.config, "--overwrite",
               *(["--sample-per-family", str(args.per_family)] if frozen else []),
               "--set", *args.set, *sets]
        print("[preflight] generating:", " ".join(cmd), flush=True)
        if args.shards <= 1:
            subprocess.run(cmd, check=True, cwd=ROOT)
        else:
            procs = []
            for k in range(args.shards):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k))
                lf = open(out / f"gen_shard{k}.log", "w")
                procs.append(subprocess.Popen(cmd + ["--shard", str(k), "--num-shards", str(args.shards)], cwd=ROOT, env=env,
                                              stdout=lf, stderr=subprocess.STDOUT))
            rcs = [p.wait() for p in procs]
            if any(rcs):
                raise SystemExit(f"generation failed, return codes {rcs} (see {out}/gen_shard*.log)")
    gen_s = time.time() - t0

    files = sorted(glob.glob(str(raw / "*" / "*" / "*.h5")))
    print(f"[preflight] {len(files)} episodes", flush=True)
    # ------------------------------------------------ schema / label consistency
    bad = [f for f in files if validate_episode(f)]
    gate("schema+label consistency", not bad, f"{len(files) - len(bad)}/{len(files)} valid", "all valid")
    rv = subprocess.run([sys.executable, str(ROOT / "scripts/validate_traces.py"), str(raw), "--replay", "3"],
                        capture_output=True, text=True, cwd=ROOT)
    gate("closed-loop replay bit-exact", rv.returncode == 0, "ok" if rv.returncode == 0 else rv.stdout[-400:],
         "OLLA/HARQ/features reproduce")

    rows, sinr_all = [], {}
    for f in files:
        d = read_episode(f)
        fam = d["/meta/scenario_family"]
        w = slice(int(cfg["episode"].get("warmup_slots", 128)), None)
        g_se, g_b = d["/oracle/grid/se"], d["/oracle/grid/bler"]
        mcs0 = int(d["/oracle/grid/mcs"].min())
        orc = d["/oracle/oracle_action"]
        t = np.arange(len(orc))
        beta = float(d["attrs"]["bler_target"])
        # SINR proxy: EESM SINR at the lowest MCS (closest to mean SINR)
        sinr = d["/oracle/grid/sinr_eff_db"][:, 0]
        sinr_all.setdefault(fam, []).append(sinr)
        act = d["/env/int_active"]
        pw = np.asarray(d["/meta/tx_power_dbm"], float)
        rs_serv = d["/env/path_gain_db"] + pw[0]
        rs_int = (d["/env/int_pg_db"] + pw[1:][None, :]).max(1) if d["/env/int_pg_db"].shape[1] else np.full_like(rs_serv, -np.inf)
        rows.append({
            "family": fam, "route": d.get("/meta/route_type", "?"),
            "x": d["/env/ue_pos"][0, 0], "y": d["/env/ue_pos"][0, 1],
            "path_m": float(np.linalg.norm(np.diff(d["/env/ue_pos"][:, :2], axis=0), axis=1).sum()),
            "pg_range_db": float(np.ptp(d["/env/path_gain_db"])),
            "snr_db": float(np.median(d["/env/snr_wideband_db"])), "sinr_db": float(np.median(sinr)),
            "sinr_std_db": float(np.std(sinr)), "inr_db_active": float(np.median(d["/env/inr_db"][act.any(1)])) if act.any() else np.nan,
            "duty": float(act.mean()) if act.size else 0.0,
            # fixed serving link: share of slots where another site would be the best server (no handover modelled)
            "not_best_frac": float((rs_int > rs_serv).mean()),
            # inside the A3 hysteresis: no neighbour stronger than serving + |margin|
            "a3_ok": bool(d.get("/meta/a3_ok", True)),
            "a3_violation_frac": float((rs_int > rs_serv - float(cfg["scene"].get("route_association_margin_db", 0.0))).mean()),
            "los": float(d["/env/los"].mean()), "no_path_frac": float((d["/env/num_paths"] == 0).mean()),
            "episode_id": str(d["/episode_id"]),
            # continuity of the LARGE-SCALE gain (running median over 9 opportunities): with
            # opportunities 3-15 cm apart fast fading decorrelates between steps by design;
            # ray-sampling dropouts / truncation show up as jumps of the smoothed gain
            "dpg_p95": float(np.percentile(np.abs(np.diff(median_filter(d["/env/path_gain_db"], 9, mode="nearest"))), 95)),
            "dpg_raw_p95": float(np.percentile(np.abs(np.diff(d["/env/path_gain_db"])), 95)),
            "route_len_m": float(d.get("/meta/route_len_m", np.nan)), "step_ms": float(d.get("/meta/step_duration_s", np.nan)) * 1e3,
            "dpg_int_p95": float(np.percentile(np.abs(np.diff(median_filter(d["/env/int_pg_db"][:, np.argmax(d["/env/int_pg_db"].mean(0))], 9, mode="nearest"))), 95))
            if d["/env/int_pg_db"].shape[1] else 0.0,
            "orc_at_max": float((orc[w] == g_se.shape[1] + mcs0 - 1).mean()), "orc_at_min": float((orc[w] == mcs0).mean()),
            "se_safe": float(d["/oracle/se_safe"][w].mean()), "se_ai": float(d["/oracle/se_ai"][w].mean()),
            "se_oracle": float(g_se[t, orc - mcs0][w].mean()),
            "bler_real_safe": float(1 - d["/rollout/harq"][w].mean()),
            # OLLA BLER on slots where the target is achievable at all (oracle BLER at the
            # lowest MCS <= target); outage slots cannot meet any BLER target
            "bler_real_safe_feasible": float(1 - d["/rollout/harq"][w][(g_b[:, 0] <= beta)[w]].mean())
            if ((g_b[:, 0] <= beta)[w]).any() else np.nan,
            "outage_frac": float((g_b[:, 0] > beta)[w].mean()),
            "viol_ai": float(d["/oracle/viol_ai"][w].mean()), "viol_safe": float((d["/oracle/bler_safe"][w] > beta).mean()),
            "trust": float(d["/oracle/defer_label"][w].mean()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "episodes.csv", index=False)
    fam_tab = df.groupby("family").mean(numeric_only=True)
    print(fam_tab.round(3).to_string(), flush=True)

    # ------------------------------------------------ gates
    gate("no dead channels (RT sanity)", df.no_path_frac.median() < 0.01,
         f"median no-path frac {df.no_path_frac.median():.3f}, max {df.no_path_frac.max():.3f}", "median < 1%")
    gate("no-path outage per episode", df.no_path_frac.max() < 0.05, f"max {df.no_path_frac.max():.3f}", "< 5%", hard=False)
    # Path-buffer truncation shows up as PG jumps even at pedestrian speed; at 80-120 km/h
    # (14-17 mm/slot) geometric-optics path (dis)appearance gives a few dB per slot even with
    # converged ray settings (diag_rt_sampling.py) -> hard gate on the ID family (<= 30 km/h),
    # warning for mild/hard.
    for fam in fams:
        sub = df[df.family == fam]
        gate(f"{fam}: RT continuity (serving PG)", sub.dpg_p95.max() < 3.0,
             f"worst p95 |dPG| {sub.dpg_p95.max():.2f} dB, median {sub.dpg_p95.median():.2f} dB",
             "< 3 dB per slot", hard=True)  # all families <= 50 km/h now
        # interferer links (100s of m, deep NLoS, sparse multi-bounce paths) show GO path
        # (dis)appearance; interferer on/off activity produces 10-40 dB steps by design -> warning
        gate(f"{fam}: RT continuity (strongest interferer)", sub.dpg_int_p95.max() < 3.0,
             f"worst p95 |dPG| {sub.dpg_int_p95.max():.2f} dB, median {sub.dpg_int_p95.median():.2f} dB",
             "< 3 dB per slot", hard=False)
    for fam in fams:
        s = np.concatenate(sinr_all.get(fam, [np.zeros(1)]))
        p5, p50, p95 = np.percentile(s, [5, 50, 95])
        gate(f"{fam}: SINR spread", (p95 - p5) >= 10 and p50 > 0, f"p5/p50/p95 = {p5:.1f}/{p50:.1f}/{p95:.1f} dB",
             "p95-p5 >= 10 dB, median > 0 dB")
        r = fam_tab.loc[fam]
        gate(f"{fam}: MCS ceiling saturation", r.orc_at_max < 0.5, f"oracle at MCS27 {r.orc_at_max:.1%}", "< 50% of slots")
        gate(f"{fam}: MCS floor", r.orc_at_min < 0.25, f"oracle at MCS2 {r.orc_at_min:.1%}", "< 25% of slots",
             hard=(fam == "id"))   # mild/hard may contain physical outage (route association not enforced)
        # these two depend on the M2 placeholder proposer (replaced in M3) -> warnings only
        gate(f"{fam}: trust-label balance", 0.2 <= r.trust <= 0.85, f"{r.trust:.1%}", "20%..85%", hard=False)
        gate(f"{fam}: AI violation rate", 0.03 <= r.viol_ai <= 0.7, f"{r.viol_ai:.1%}", "3%..70%", hard=False)
        gate(f"{fam}: oracle headroom", r.se_oracle > r.se_safe, f"oracle {r.se_oracle:.2f} vs safe {r.se_safe:.2f}", "oracle > safe")
        fam_i = cfg["families"][fam].get("interference", {})
        if fam_i.get("enabled", True) and float(fam_i.get("p_on", 0)) > 0:
            exp = float(fam_i["p_on"]) / (float(fam_i["p_on"]) + float(fam_i["p_off"]))
            gate(f"{fam}: interferer duty", abs(r.duty - exp) < 0.1, f"{r.duty:.1%} (cfg {exp:.1%}), median INR when active {r.inr_db_active:.1f} dB",
                 "|duty-cfg| < 10 pts", hard=False)
    for fam in fams:
        nb, a3 = fam_tab.loc[fam].not_best_frac, fam_tab.loc[fam].a3_violation_frac
        a3ok = fam_tab.loc[fam].a3_ok
        gate(f"{fam}: handover-free episodes (descriptive; association not enforced on routes)", a3ok >= 0.5,
             f"{a3ok:.0%} of episodes pass", ">= 50% (others contain a neighbour-dominated stretch = outage)", hard=False)
        gate(f"{fam}: serving link inside A3 hysteresis", a3 < 0.02,
             f"{a3:.1%} of slots a neighbour exceeds serving by > hysteresis ({nb:.1%} not strictly best)",
             "< 2% (fixed association, no handover triggered)", hard=False)
    idr = fam_tab.loc["id"] if "id" in fam_tab.index else None
    if idr is not None:
        gate("id: OLLA realised BLER near target (feasible slots)", 0.04 <= idr.bler_real_safe_feasible <= 0.2,
             f"{idr.bler_real_safe_feasible:.3f} (all slots {idr.bler_real_safe:.3f}, outage slots {idr.outage_frac:.1%})", "0.04..0.20")
        gate("id: AI proposer useful (M3 placeholder)", idr.se_ai >= 0.9 * idr.se_safe,
             f"AI {idr.se_ai:.2f} vs safe {idr.se_safe:.2f}", ">= 90% of safe", hard=False)
    tiles = df.groupby((df.x // 50).astype(int).astype(str) + "_" + (df.y // 50).astype(int).astype(str)).size()
    gate("route: spatial spread of starts", len(tiles) >= 0.5 * min(len(df), 16), f"{len(tiles)} distinct 50 m tiles / {len(df)} eps",
         ">= 0.5*min(#eps, 16)")
    tr = df[df.route == "transition"]
    if len(tr):
        gate("route: transition episodes see PG change", tr.pg_range_db.median() >= 3,
             f"median PG range {tr.pg_range_db.median():.1f} dB (free: {df[df.route == 'free'].pg_range_db.median():.1f} dB)",
             ">= 3 dB", hard=False)
    # ------------------------------------------------ runtime projection
    per_ep = gen_s * max(args.shards, 1) / max(len(files), 1)  # GPU-seconds per episode
    proj_h = per_ep * args.full_episodes / args.gpus / 3600
    gate("runtime projection", proj_h < 48, f"{per_ep:.1f} s/episode -> {proj_h:.1f} h for {args.full_episodes} eps on {args.gpus} GPUs",
         "< 48 h", hard=False)
    # ------------------------------------------------ EESM calibration
    rep = ROOT / "runs" / "eesm_calibration" / "report.csv"
    if rep.exists():
        e = pd.read_csv(rep)
        use_fit = cfg["labels"].get("eesm_beta_table")
        # With fitted beta the table-vs-decoder offset is absorbed by the fit (the fit maps
        # RT-channel link-level BLER onto the same table) -> informational only.
        gate("EESM: AWGN tables vs LDPC decoder", e.awgn_table_offset_db.abs().max() < 0.3,
             f"max |offset @10% TBLER| {e.awgn_table_offset_db.abs().max():.2f} dB", "< 0.3 dB", hard=not use_fit)
        col = "rmse_fit_db" if use_fit else "rmse_default_db"
        gate(f"EESM mapping error ({'fitted' if use_fit else 'default'} beta)", e[col].max() < 0.5,
             f"mean {e[col].mean():.2f} dB, worst {e[col].max():.2f} dB (MCS {int(e.loc[e[col].idxmax(), 'mcs'])})", "worst RMSE < 0.5 dB")
        bcol = "bias_fit_db" if use_fit else "bias_default_db"
        gate("EESM mapping bias", e[bcol].abs().max() < 0.25, f"max |bias| {e[bcol].abs().max():.2f} dB", "< 0.25 dB")
    else:
        gate("EESM calibration report present", False, "missing", "run scripts/calibrate_eesm.py first")

    # ------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for fam in fams:
            s = np.concatenate(sinr_all.get(fam, [np.zeros(1)]))
            ax[0].hist(s, bins=60, histtype="step", density=True, label=fam)
        ax[0].set_xlabel("per-slot EESM SINR (MCS2 beta) [dB]"); ax[0].legend(); ax[0].set_title("SINR distribution")
        m = df.melt(id_vars="family", value_vars=["se_safe", "se_ai", "se_oracle"])
        m.groupby(["family", "variable"]).value.mean().unstack().plot.bar(ax=ax[1])
        ax[1].set_ylabel("expected SE [bit/RE]"); ax[1].set_title("safe / AI / oracle")
        fig.tight_layout(); fig.savefig(out / "summary.png", dpi=120)
    except Exception as ex:  # noqa: BLE001
        print("plot failed", ex)

    gdf = pd.DataFrame(GATES)
    hard_fail = gdf[(~gdf["pass"]) & gdf.hard]
    with open(out / "report.md", "w") as f:
        f.write(f"# M2 preflight — {name}\n\n{len(files)} episodes, generation {gen_s / 60:.1f} min\n\n")
        f.write(gdf.to_markdown(index=False) if hasattr(gdf, "to_markdown") else gdf.to_string())
        f.write("\n\n## Per-family means\n\n" + fam_tab.round(3).to_string() + "\n")
    gdf.to_csv(out / "gates.csv", index=False)
    print(f"\n[preflight] {len(gdf) - len(hard_fail)} / {len(gdf)} gates OK; hard failures: {len(hard_fail)} -> {out}/report.md")
    sys.exit(1 if len(hard_fail) else 0)


if __name__ == "__main__":
    main()
