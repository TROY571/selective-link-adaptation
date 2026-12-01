#!/usr/bin/env python
"""M1: Sionna link-adaptation baselines on the stored episodes (plan 2.1, 9.2, Table 8 M1).

Reproduces the two classical baselines of the Sionna SYS link-adaptation tutorial in closed loop on
the replayable M2 episodes (same channel grids, feedback delays and common random numbers):
  ILLA  inner loop only: highest MCS whose table TBLER at the latest CQI report is <= target
        (sionna.sys.InnerLoopLinkAdaptation, no HARQ correction);
  OLLA  outer loop: ILLA on CQI - offset, offset driven by HARQ (sionna.sys.OuterLoopLinkAdaptation,
        BLER target 0.1, delta_up 1 dB) = the safe baseline of the project;
  oracle  non-causal per-step loss-argmin MCS (upper reference).
Outputs (runs/m1/): baselines.csv (per family and split: SE, BLER, violation rate, mean MCS),
curves.csv (per family: realised BLER, mean MCS and OLLA offset per opportunity, averaged over
episodes - the convergence curves), baselines.png.

With --boot B (V4 log 21; plan 10.6) the script also writes, for the test split of every family:
  baselines_<cluster>.csv  SE, gain over OLLA, realised BLER, violation rate, mean MCS and OLLA offset with 95 %
                           percentile intervals of the tile bootstrap of every V4 table (h1_confirm.resampler);
                           policies olla, illa, oracle_mcs (the oracle MCS executed with the stored common random
                           numbers: realised ACK and goodput, as every replayed action) and oracle_mcs_expected (its
                           expected efficiency and BLER from the label grids: the "oracle" row of baselines.csv);
  episodes.npz             per-episode post-warm-up sums of every policy ("<policy>|<sum>"), with family, split and
                           file_name;
  meta.json                commit, arguments, seeds, data root and file counts (plan 8.5);
  run_summary.csv          one row per policy run in the schema of run_summary.py --v4 (plan 7.7).

  python scripts/m1_baselines.py data/raw/m2_munich_v2
  python scripts/m1_baselines.py data/raw/m2_v4_eval --families id,mild,hard,f_delay,f_cqi,f_mobility,f_load \
      --splits test --out runs/v4/m1 --boot 2000 --cluster tile --no-figure
"""
from __future__ import annotations

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # h1_confirm: the resampling unit of every table (plan 10.6)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:                                   # the simulation needs torch and the simulator; --replot needs pandas only
    import torch  # noqa: E402
    from src.eval.closed_loop import aggregate, episode_metrics, list_files, load_set  # noqa: E402
    from src.gate.gates import AlwaysGate  # noqa: E402
    from src.proposer.safe_wrappers import ILLAOnReport  # noqa: E402
    from src.sim.episode_io import make_safe  # noqa: E402
    from src.sim.replay_env import ReplayRollout  # noqa: E402
except ImportError:                    # figure regeneration on a machine without torch
    torch = ILLAOnReport = None


class ILLAProposer:
    """ILLA on the latest available CQI report (lowest MCS until the first report arrives)."""
    name = "illa"

    def __init__(self, illa, mcs_min: int):
        self.illa, self.mcs_min = illa, mcs_min

    def act(self, ctx):
        last = ctx["reports"][:, -1]
        has = ~np.isnan(last)
        mcs = self.illa(ctx["num_re"], np.where(has, last, 0.0).astype(np.float32))
        return np.where(has, mcs, self.mcs_min), None


def figure(cv, out, warmup):
    """baselines.{pdf,png,svg}: realised BLER (16-step mean), executed MCS and the OLLA offset per family, ILLA against
    OLLA, on the test episodes (publication style of src/plotting/pubstyle.py, presentation only)."""
    from src.plotting import pubstyle
    pubstyle.apply()
    plt = pubstyle.plt
    fams = [f for f in FAMS if f in set(cv.family)]
    fig, ax = pubstyle.figure("double", 125, 3, len(fams), sharex=True)
    k = 16
    sm = lambda y: np.convolve(y, np.ones(k) / k, mode="same")  # noqa: E731
    style = {"illa": ("ILLA (inner loop only)", pubstyle.PALETTE["neutral_mid"]), "olla": ("OLLA (safe baseline)", pubstyle.PALETTE["green"])}
    for j, fam in enumerate(fams):
        for name, (lab, c) in style.items():
            d = cv[(cv.family == fam) & (cv.policy == name)]
            ax[0, j].plot(d.t, sm(d.bler.values), color=c, lw=1.0, label=lab)
            ax[1, j].plot(d.t, sm(d.mcs.values), color=c, lw=1.0, label=lab)
        d = cv[(cv.family == fam) & (cv.policy == "olla")]
        ax[2, j].plot(d.t, d.olla_offset_db, color=style["olla"][1], lw=1.0)
        ax[0, j].axhline(0.1, color=pubstyle.PALETTE["ink2"], lw=0.8, ls="--", label="BLER target 0.1")
        for i in range(3):
            ax[i, j].axvline(warmup, color=pubstyle.PALETTE["ink2"], lw=0.6, ls=":", label="end of warm-up" if i == 0 else None)
            pubstyle.grid(ax[i, j])
        ax[0, j].set_title(pubstyle.FAMILY[fam])
        ax[2, j].set_xlabel("transmission opportunity")
    ax[0, 0].set_ylabel("realised BLER (16-step mean)")
    ax[1, 0].set_ylabel("mean executed MCS")
    ax[2, 0].set_ylabel("OLLA offset [dB]")
    pubstyle.label_panels(ax)
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    pubstyle.save(fig, os.path.join(out, "baselines"))
    plt.close(fig)


PLAN_FAMS = ("id", "mild", "hard")
SINGLE_FAMS = ("f_delay", "f_cqi", "f_mobility", "f_load")      # plan amendment A1.4


def figure_v4(cv, out, warmup):
    """baselines_v4.{pdf,png,svg} for the seven test families (V4 log 21): OLLA's offset (top) and the realised BLER of
    OLLA (solid) and ILLA (dashed), centred 16-opportunity mean (bottom), averaged over the test episodes; the plan's
    three families (left) and the four single-factor families against ID (right). Presentation only. Families are encoded by
    colour and marker (sparse markers, staggered per family), OLLA and ILLA by line style (V5 log 63)."""
    from src.plotting import pubstyle
    pubstyle.apply(pubstyle.THESIS_PT)
    plt = pubstyle.plt
    P = pubstyle.PALETTE
    colour = {"id": P["neutral_black"], "mild": P["blue_secondary"], "hard": P["red_strong"], "f_delay": P["orange"],
              "f_cqi": P["violet"], "f_mobility": P["teal"], "f_load": P["green"]}
    mark = {"id": "o", "mild": "s", "hard": "^", "f_delay": "D", "f_cqi": "v", "f_mobility": "P", "f_load": "X"}
    sm = lambda y: pd.Series(y).rolling(16, center=True, min_periods=1).mean().to_numpy()  # noqa: E731
    fig, ax = pubstyle.figure(pubstyle.THESIS_MM, 115, 2, 2, sharex=True, sharey="row")   # thesis width: fonts at 100 %
    have = set(cv.family)
    # family names as the thesis text writes them ("mild shift", "CQI shift"; ID stays ID)
    fname = lambda f: pubstyle.FAMILY[f].replace(" test", "").replace("-shift", " shift")  # noqa: E731
    for j, fams in enumerate((PLAN_FAMS, ("id",) + SINGLE_FAMS)):
        present = [f for f in fams if f in have]
        for k, fam in enumerate(present):                # markers spread over the 128-opportunity period within the panel
            o = cv[(cv.family == fam) & (cv.policy == "olla")]
            i = cv[(cv.family == fam) & (cv.policy == "illa")]
            mk = dict(marker=mark[fam], ms=3.0, mew=0.6, markevery=(16 + k * (128 // len(present)), 128))
            ax[0, j].plot(o.t, o.olla_offset_db, color=colour[fam], lw=1.0, label=fname(fam), **mk)
            ax[1, j].plot(o.t, sm(o.bler.values), color=colour[fam], lw=1.0, **mk)
            ax[1, j].plot(i.t, sm(i.bler.values), color=colour[fam], lw=1.0, ls="--", **mk)
        ax[1, j].axhline(0.1, color=P["ink2"], lw=0.7, ls="-.")
        for r in range(2):
            ax[r, j].axvline(warmup, color=P["ink2"], lw=0.6, ls=(0, (1, 2)))
            pubstyle.grid(ax[r, j])
        ax[1, j].set_xlabel("transmission opportunity")
    ax[0, 0].set_title("plan families")
    ax[0, 1].set_title("single-factor families")
    ax[0, 0].set_ylabel("OLLA offset [dB]")
    ax[1, 0].set_ylabel("realised BLER (16-opportunity mean)")
    from matplotlib.lines import Line2D             # keys below the panels: no label crosses a curve or a grid line
    fams = [Line2D([], [], color=colour[f], lw=1.2, marker=mark[f], ms=3.5, mew=0.6, label=fname(f)) for f in pubstyle.FAMILY_ORDER if f in have]
    keys = [Line2D([], [], color=P["ink"], lw=1.0, label="OLLA"), Line2D([], [], color=P["ink"], lw=1.0, ls="--", label="ILLA"),
            Line2D([], [], color=P["ink2"], lw=0.7, ls="-.", label="BLER target 0.1"),
            Line2D([], [], color=P["ink2"], lw=0.6, ls=(0, (1, 2)), label=f"end of warm-up ({warmup} opportunities)")]
    fig.legend(handles=fams, loc="lower center", ncol=len(fams), bbox_to_anchor=(0.5, 0.045), handlelength=1.4, columnspacing=0.9,
               handletextpad=0.5)
    fig.legend(handles=keys, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.6)
    pubstyle.label_panels(ax)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    pubstyle.save(fig, os.path.join(out, "baselines_v4"))
    plt.close(fig)


FAMS = ("id", "mild", "hard")
POLICIES = ("olla", "illa", "oracle_mcs", "oracle_mcs_expected")
SUMMARY_FIELDS = ("se", "gain", "retention", "viol_trust", "deferral", "bler", "precision", "recall", "logloss", "brier",
                  "ece", "brier_a", "logloss_a")          # per-family fields of run_summary.py --v4


def episode_sums(batch, info, lab, res, warm):
    """Per-episode post-warm-up sums (float64) of every policy: the closed-loop OLLA and ILLA roll-outs, and the oracle MCS
    executed with the stored common random numbers like every replayed action (replay_env: ACK = uniform >= TBLER of the
    executed MCS, goodput = ACK x nominal rate), next to its expected efficiency and BLER from the label grids."""
    B, N, _ = batch.bler.shape
    ar, tt = np.arange(B)[:, None], np.arange(N)[None, :]
    w = slice(warm, None)
    n = np.full(B, float(N - warm))
    out = {}
    for name in ("olla", "illa"):
        r, m = res[name]
        out[name] = {"n": n, "se_sum": np.asarray(m["se_sum"], np.float64), "ack_sum": np.asarray(m["ack_sum"], np.float64),
                     "viol_sum": np.asarray(m["viol_exec"], np.float64), "mcs_sum": r["u_executed"][:, w].sum(1, dtype=np.float64)}
    out["olla"]["offset_sum"] = np.asarray(res["olla"][0]["olla_offset_db"], np.float64)[:, w].sum(1)
    col = info["grids"]["loss"].argmin(-1)                  # oracle MCS index (MCS - mcs_min) per opportunity
    tb = batch.bler[ar, tt, col]
    ack = batch.uniform >= tb
    viol = (tb > lab.bler_target)[:, w].sum(1, dtype=np.float64)
    mcs = (col + lab.mcs_min)[:, w].sum(1, dtype=np.float64)
    out["oracle_mcs"] = {"n": n, "se_sum": np.where(ack, batch.se_nominal[col], 0.0)[:, w].sum(1, dtype=np.float64),
                         "ack_sum": ack[:, w].sum(1, dtype=np.float64), "viol_sum": viol, "mcs_sum": mcs}
    out["oracle_mcs_expected"] = {"n": n, "se_sum": np.asarray(info["grids"]["se"][ar, tt, col], np.float64)[:, w].sum(1),
                                  "ack_sum": (1.0 - np.asarray(tb, np.float64))[:, w].sum(1), "viol_sum": viol, "mcs_sum": mcs}
    return out


def summary(s, idx):
    """Ratio estimates on the episodes idx: sums over the episodes, then ratios (every episode has the same length)."""
    t = {k: v[idx].sum() for k, v in s.items()}
    m = {"se": t["se_sum"] / t["n"], "bler": 1.0 - t["ack_sum"] / t["n"], "viol_exec": t["viol_sum"] / t["n"],
         "mcs_mean": t["mcs_sum"] / t["n"]}
    if "offset_sum" in t:
        m["olla_offset_db"] = t["offset_sum"] / t["n"]
    return m


def with_gain(eps, idx):
    """summary() of every policy on idx, with the gain over OLLA on the same episodes (paired)."""
    res = {p: summary(s, idx) for p, s in eps.items()}
    for p in res:
        res[p]["gain"] = res[p]["se"] / res["olla"]["se"] - 1.0
    return res


def intervals(eps, fam, split, clusters, families, boot, seed):
    """Points and 95 % percentile intervals on the test split of every family; the resampling unit of every table."""
    from h1_confirm import resampler
    rng = np.random.default_rng(seed)
    rows = []
    for f in families:
        base = np.flatnonzero((fam == f) & (split == "test"))
        if len(base) == 0:
            continue
        draw = resampler(base, clusters, rng)
        boots = [with_gain(eps, draw()) for _ in range(boot)]
        point = with_gain(eps, base)
        for p in eps:
            b = pd.DataFrame([x[p] for x in boots])
            row = {"family": f, "policy": p, "episodes": len(base), "boot": boot,
                   "tiles": len({clusters[i] for i in base}) if clusters is not None else np.nan}
            for k, v in point[p].items():
                row[k] = float(v)
                row[k + "_lo"], row[k + "_hi"] = float(np.nanpercentile(b[k], 2.5)), float(np.nanpercentile(b[k], 97.5))
            rows.append(row)
    return pd.DataFrame(rows)


def run_rows(table, families, run_dir, commit, created):
    """Plan 7.7: one row per policy run in the schema of run_summary.py --v4 (NaN where a field does not exist for a
    policy without gate or model), plus the violation rate of the executed actions per family."""
    rows = []
    for p in POLICIES:
        r = {"run_id": f"{run_dir}/{p}", "kind": "reference", "study": "extension", "type": p, "proposer": np.nan,
             "d": np.nan, "seed": np.nan, "lr": np.nan, "regime_kmh": np.nan, "params": np.nan, "commit": commit,
             "config": f"{run_dir}/meta.json", "run_dir": run_dir, "created": created, "steps": np.nan,
             "early_stopped": np.nan, "best_val_bce": np.nan, "eval_dir": run_dir, "eval_tag": np.nan, "eval_commit": commit}
        for f in families:
            t = table[(table.family == f) & (table.policy == p)]
            for k in SUMMARY_FIELDS + ("viol_exec",):
                r[f"{k}_{f}"] = float(t[k].iloc[0]) if len(t) and k in t else np.nan
        r.update({"latency_p50_ms": np.nan, "latency_p95_ms": np.nan, "latency_p99_ms": np.nan})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    global FAMS
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", help="dataset root (not needed with --replot)")
    ap.add_argument("--out", default=str(ROOT / "runs" / "m1"))
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from <out>/curves.csv (no simulation)")
    ap.add_argument("--families", default="id,mild,hard", help="families (comma list; V4: id,mild,hard,f_delay,f_cqi,f_mobility,f_load)")
    ap.add_argument("--boot", type=int, default=0, help="bootstrap resamples for 95 %% intervals on the test split (0: none)")
    ap.add_argument("--cluster", choices=("episode", "tile"), default="tile", help="bootstrap unit (start tiles: every V4 table)")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    ap.add_argument("--no-figure", action="store_true", help="skip the figure (draw it later with --replot)")
    args = ap.parse_args()
    FAMS = tuple(args.families.split(","))
    draw = figure if len(FAMS) <= 3 else figure_v4
    ap_replot = getattr(args, "replot", False)
    if ap_replot:                                   # figure from the committed baselines.csv / curves.csv
        cv = pd.read_csv(os.path.join(args.out, "curves.csv"))
        draw(cv, args.out, args.warmup)
        return
    from src.utils.proc import set_title
    set_title("m1baselines")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    splits = tuple(args.splits.split(","))
    rows, curves = [], []
    per_ep, fam_all, split_all, file_all = [], [], [], []
    for fam in FAMS:
        batch, info, grp = load_set(args.root, (fam,), splits)
        B, N, K = batch.bler.shape
        split = np.array([g[1] for g in grp])
        res = {}
        for name in ("illa", "olla"):
            safe, ol, lab = make_safe(info["labels_cfg"], info["baseline_cfg"], B, device)
            illa = ILLAProposer(ILLAOnReport(ol.phy_abs, lab.bler_target, lab.mcs_table_index, lab.mcs_category, device=device), lab.mcs_min)
            r = ReplayRollout(batch, safe, illa, gate=AlwaysGate(name == "illa"), rng=np.random.default_rng(0), device=device).run()
            res[name] = (r, episode_metrics(batch, info, r, lab, args.warmup))
            curves.append(pd.DataFrame({"family": fam, "policy": name, "t": np.arange(N), "bler": 1 - r["harq"].mean(0),
                                        "mcs": r["u_executed"].mean(0), "se": r["se_realized"].mean(0),
                                        "olla_offset_db": r["olla_offset_db"].mean(0)}))
        ar, tt = np.arange(B)[:, None], np.arange(N)[None, :]
        orc = info["grids"]["loss"].argmin(-1)
        w = slice(args.warmup, None)
        for sp in sorted(set(split)):
            i = split == sp
            for name in ("illa", "olla"):
                r, m = res[name]
                a = aggregate(m, i)
                rows.append({"family": fam, "split": sp, "policy": name, "episodes": int(i.sum()), "se": a["se"], "bler": a["bler"],
                             "viol_rate": a["viol_exec"], "mcs_mean": float(r["u_executed"][i][:, w].mean()),
                             "olla_offset_db": float(r["olla_offset_db"][i][:, w].mean())})
            rows.append({"family": fam, "split": sp, "policy": "oracle", "episodes": int(i.sum()),
                         "se": float(info["grids"]["se"][ar, tt, orc][i][:, w].mean()), "bler": float(batch.bler[ar, tt, orc][i][:, w].mean()),
                         "viol_rate": float((batch.bler[ar, tt, orc][i][:, w] > lab.bler_target).mean()),
                         "mcs_mean": float(orc[i][:, w].mean() + lab.mcs_min), "olla_offset_db": np.nan})
        if args.boot > 0:                           # V4 log 21: per-episode sums for the intervals
            per_ep.append(episode_sums(batch, info, lab, res, args.warmup))
            fam_all.append(np.array([g[0] for g in grp]))
            split_all.append(split)
            names = [os.path.basename(p) for sp in splits for p in list_files(args.root, fam, sp)]
            assert len(names) == B, f"{fam}: {len(names)} files vs {B} episodes"
            file_all.append(np.array(names))
        print(f"[m1] {fam}: {B} episodes done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "baselines.csv"), index=False)
    cv = pd.concat(curves)
    cv.to_csv(os.path.join(args.out, "curves.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    if args.boot > 0:
        write_intervals(args, splits, per_ep, fam_all, split_all, file_all, device)
    if not args.no_figure:
        draw(cv, args.out, args.warmup)


def write_intervals(args, splits, per_ep, fam_all, split_all, file_all, device):
    """baselines_<cluster>.csv, episodes.npz, meta.json and run_summary.csv of the --boot run (V4 log 21)."""
    import json
    import socket
    from datetime import datetime

    from h1_confirm import cluster_ids
    from src.utils.config import git_commit
    fam, split, files = np.concatenate(fam_all), np.concatenate(split_all), np.concatenate(file_all)
    eps = {p: {k: np.concatenate([e[p][k] for e in per_ep]) for k in per_ep[0][p]} for p in POLICIES}
    clusters = cluster_ids(args.root, fam, split) if args.cluster == "tile" else None
    table = intervals(eps, fam, split, clusters, FAMS, args.boot, args.seed)
    table.to_csv(os.path.join(args.out, f"baselines_{args.cluster}.csv"), index=False)
    np.savez_compressed(os.path.join(args.out, "episodes.npz"), family=fam, split=split, file_name=files,
                        **{f"{p}|{k}": v for p, s in eps.items() for k, v in s.items()})
    commit, created = git_commit(ROOT), datetime.now().isoformat(timespec="seconds")
    run_dir = os.path.relpath(os.path.abspath(args.out), ROOT)
    meta = {"script": "scripts/m1_baselines.py", "commit": commit, "created": created, "host": socket.gethostname(),
            "device": device, "torch": torch.__version__, "args": vars(args), "root": args.root, "splits": list(splits),
            "families": list(FAMS), "rollout_seed": 0, "boot": args.boot, "boot_seed": args.seed, "cluster": args.cluster,
            "warmup": args.warmup, "files": {f"{f}/{sp}": int(((fam == f) & (split == sp)).sum()) for f in FAMS for sp in splits},
            "policies": list(POLICIES)}
    with open(os.path.join(args.out, "meta.json"), "w", newline="\n") as fh:
        json.dump(meta, fh, indent=1)
    run_rows(table, FAMS, run_dir, commit, created).to_csv(os.path.join(args.out, "run_summary.csv"), index=False)
    show = table.copy()
    for k, sc, nd in (("se", 1, 3), ("gain", 100, 1), ("bler", 1, 3), ("viol_exec", 1, 3)):
        show[k] = [f"{sc * a:.{nd}f} [{sc * lo:.{nd}f}, {sc * hi:.{nd}f}]" for a, lo, hi in zip(table[k], table[k + "_lo"], table[k + "_hi"])]
    print(f"[m1] {args.boot} resamples ({args.cluster}), commit {commit}")
    print(show[["family", "policy", "episodes", "tiles", "se", "gain", "bler", "viol_exec"]].to_string(index=False))


if __name__ == "__main__":
    main()
