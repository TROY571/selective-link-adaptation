#!/usr/bin/env python
"""M6 tables, calibration, H4 test and figures (M6 log 3.3-3.8) from the M6 evaluation pass (scripts/eval_shift.py).

Per family (ID / mild / hard test) and gate: SE gain over OLLA, gain retention (Eq. 24), Viol_trust (Eq. 22) and its excess
over alpha, deferral (Eq. 23), BLER of executed actions, precision / recall against the oracle defer label (Eq. 14), and the
stage-one loss advantage over OLLA, A = (loss of OLLA's executed actions - loss of the gate's executed actions) per
post-warm-up step (Eq. 13); the change from ID for each; calibration (ECE, Brier, log-loss) of the violation head on the
step sets a / b / c; the H4 test (M6 log 3.5); figure 4, reliability diagrams and the per-seed hard-shift results.

Statistics (M5 log 13.7, reused): two-level percentile bootstrap, start tiles (or episodes) resampled with replacement and
paired across gates and families' seeds; training seeds resampled per gate (the same seed draw in every family, so changes
from ID are paired). Each metric is the mean over the resampled seeds of the per-seed value on the resampled episodes. The
resampling is done with tile and seed counts (multinomial weights), which is the same draw as resampling index lists.
Every table carries the 2.5 / 97.5 % ends (lo, hi) and, appended since V4 log 24, the 5 / 95 % ends (q05, q95: the one-sided
95 % bounds); the reliability bins are written for step set a and, where present, the temperature-scaled set ts_a.

  python scripts/shift_tables.py runs/v3s_meta/m6/eval --data data/raw/m2_munich_v3s_final --out runs/v3s_meta/m6
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_confirm import cluster_ids  # noqa: E402  (one resampling unit for every table, plan 10.6)
from table_twolevel import select_heuristic  # noqa: E402  (the M4 rule for the heuristic of the main table)

FAMILIES = ("id", "mild", "hard")
REFS = ("always_safe", "always_ai", "oracle_gate", "salad", "salad_cqi", "lts", "lts_v")   # salad / lts: V4 proposer-free policy rows (A1.5), no threshold
COUNT_KEYS = ("n", "se_sum", "ack_sum", "trust", "viol_trust", "viol_exec", "tp", "fp", "fn", "loss_sum")
METRICS = ("gain", "retention", "viol_trust", "excess", "deferral", "bler", "precision", "recall", "loss_adv")
CAL_SETS = ("a", "b", "c", "ts_a", "ts_b", "ts_c")   # ts_*: after temperature scaling (eval_shift --temperature, A1.6); skipped where absent
CAL_METRICS = ("ece", "brier", "logloss")


def load_m6(d):
    """Per gate: per-episode arrays stacked over the tags in which the gate was evaluated ([S, E], bins [S, E, B])."""
    tags = sorted((os.path.basename(f)[3:-4] for f in glob.glob(os.path.join(d, "m6_s*.npz"))), key=lambda t: int(t[1:]))
    assert tags, f"no m6_<tag>.npz in {d}"
    data, fam, split, metas = {}, None, None, {}
    for t in tags:
        z = np.load(os.path.join(d, f"m6_{t}.npz"))
        metas[t] = json.load(open(os.path.join(d, f"m6meta_{t}.json")))
        assert metas[t]["checks"]["q2_mismatches"] == 0 and metas[t]["checks"]["episode_order"], f"{t}: Q2 failed"
        if fam is None:
            fam, split = z["family"], z["split"]
        assert (z["family"] == fam).all() and (z["split"] == split).all(), "episode order differs between tags"
        gates = sorted({k.split("|")[0] for k in z.files if "|" in k})
        for g in gates:
            e = data.setdefault(g, {"tags": []})
            e["tags"].append(t)
            for k in z.files:
                if k.startswith(g + "|"):
                    e.setdefault(k[len(g) + 1:], []).append(z[k].astype(np.float64))
    for g, e in data.items():
        for k in list(e):
            if k != "tags":
                e[k] = np.stack(e[k])
    for g in [g for g in REFS if g in data]:            # deterministic references: identical in every tag (policy rows only where run)
        for k in COUNT_KEYS:
            v = data[g][f"op|{k}"]
            assert np.array_equal(v, np.broadcast_to(v[0], v.shape)), f"{g} {k} differs between tags"
            data[g][f"op|{k}"] = v[:1]
        data[g]["tags"] = data[g]["tags"][:1]
    return data, fam, split, tags, metas


class Boot:
    """Tile (or episode) weights per family and seed counts per gate; the same draws for every metric."""

    def __init__(self, fam, split, clusters, gate_seeds, boot, seed):
        rng = np.random.default_rng(seed)
        self.f = {}
        for f in FAMILIES:
            base = np.flatnonzero((fam == f) & (split == "test"))
            if clusters is None:
                tid = np.arange(len(base))
            else:
                lab = {}
                tid = np.array([lab.setdefault(clusters[i], len(lab)) for i in base])
            T = int(tid.max()) + 1
            onehot = np.zeros((len(base), T))
            onehot[np.arange(len(base)), tid] = 1.0
            W = np.stack([np.bincount(rng.integers(0, T, T), minlength=T) for _ in range(boot)]).astype(np.float64)
            self.f[f] = {"base": base, "onehot": onehot, "T": T, "W": W}
        self.C = {g: np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(boot)]).astype(np.float64)
                  for g, S in sorted(gate_seeds.items())}

    def sums(self, a, f):
        """a [S, E] or [S, E, B] -> resampled sums [R, S(, B)] and point sums [S(, B)] on family f's test split."""
        F = self.f[f]
        x = a[:, F["base"]]
        if x.ndim == 2:
            ts = x @ F["onehot"]                                   # [S, T]
            return F["W"] @ ts.T, ts.sum(1)
        ts = np.einsum("seb,et->stb", x, F["onehot"])
        return np.einsum("rt,stb->rsb", F["W"], ts), ts.sum(1)


def seed_mean(v, C):
    """Mean over the resampled seeds (counts C [R, S]) of per-seed values v [R, S]; NaN entries are left out."""
    ok = np.isfinite(v)
    return (np.where(ok, v, 0.0) * C).sum(1) / np.maximum((C * ok).sum(1), 1e-12)


def per_seed_metrics(s, ref, alpha):
    """Per-seed metrics from summed counts s[k] ([..., S]) and reference sums ref[g][k] ([..., 1])."""
    with np.errstate(divide="ignore", invalid="ignore"):
        n = s["n"]
        se = s["se_sum"] / n
        se_safe = ref["always_safe"]["se_sum"] / ref["always_safe"]["n"]
        se_ai = ref["always_ai"]["se_sum"] / ref["always_ai"]["n"]
        viol = np.where(s["trust"] > 0, s["viol_trust"] / s["trust"], np.nan)
        return {"gain": se / se_safe - 1, "retention": (se - se_safe) / (se_ai - se_safe), "viol_trust": viol, "excess": viol - alpha,
                "deferral": 1 - s["trust"] / n, "bler": 1 - s["ack_sum"] / n,
                "precision": np.where(s["tp"] + s["fp"] > 0, s["tp"] / (s["tp"] + s["fp"]), np.nan),
                "recall": np.where(s["tp"] + s["fn"] > 0, s["tp"] / (s["tp"] + s["fn"]), np.nan),
                "loss_adv": (ref["always_safe"]["loss_sum"] / ref["always_safe"]["n"]) - s["loss_sum"] / n}


def per_seed_calib(c):
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = c["steps"]
        return {"ece": np.abs(c["p"] - c["y"]).sum(-1) / np.where(steps > 0, steps, np.nan),
                "brier": c["brier"] / np.where(steps > 0, steps, np.nan), "logloss": c["ll"] / np.where(steps > 0, steps, np.nan)}


def main():
    global FAMILIES
    ap = argparse.ArgumentParser()
    ap.add_argument("m6_eval_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="dataset root of the evaluated episodes (start tiles)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cluster", choices=("episode", "tile"), default="tile")
    ap.add_argument("--h4-gate", default="trust_d16", help="trust-state gate of the H4 test (M6 log 3.5, decision D2)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw the three figures from the CSVs of <out> (no computation)")
    ap.add_argument("--families", default=",".join(FAMILIES), help="families to report (comma list; V4 adds f_delay,f_cqi,f_mobility,f_load)")
    args = ap.parse_args()
    FAMILIES = tuple(args.families.split(","))
    if args.replot:
        return replot(args.out, "_tile" if args.cluster == "tile" else "_episode")
    data, fam, split, tags, metas = load_m6(args.m6_eval_dir)
    props = {os.path.normpath(metas[t]["m5_meta"].get("proposer") or metas[t]["m5_meta"]["args"]["proposer"]) for t in tags}
    assert len(props) == 1, f"the tags were evaluated with different proposers: {props}"     # V4 log 15-16
    assert all(metas[t]["m5_meta"].get("reference_mismatch", {"nonzero": 0})["nonzero"] == 0 for t in tags), "a merged tag does not reproduce the old references"
    m5dir = metas[tags[0]]["m5_eval_dir"]
    alpha = float(metas[tags[0]]["m5_meta"]["alpha"])
    ops = pd.concat([pd.read_csv(os.path.join(m5dir, f"operating_{t}.csv")) for t in tags])
    heur = select_heuristic(ops)
    clusters = cluster_ids(args.data, fam, split) if args.cluster == "tile" else None
    gates = [g for g in data if g not in REFS]
    bt = Boot(fam, split, clusters, {g: len(data[g]["tags"]) for g in data}, args.boot, args.seed)
    R = args.boot

    def gate_values(g, f):
        """Seed-averaged metrics of gate g on family f: resampled [R] and point (scalar), plus per-seed point values."""
        s_r, s_p = {}, {}
        for k in COUNT_KEYS:
            s_r[k], s_p[k] = bt.sums(data[g][f"op|{k}"], f)
        ref_r, ref_p = {}, {}
        for rg in ("always_safe", "always_ai"):
            ref_r[rg], ref_p[rg] = {}, {}
            for k in ("n", "se_sum", "loss_sum"):
                a, b = bt.sums(data[rg][f"op|{k}"], f)
                ref_r[rg][k], ref_p[rg][k] = a, b
        m_r, m_p = per_seed_metrics(s_r, ref_r, alpha), per_seed_metrics(s_p, ref_p, alpha)
        C = bt.C[g]
        out_r = {k: seed_mean(v, C) for k, v in m_r.items()}
        out_p = {k: float(np.nanmean(v)) for k, v in m_p.items()}
        cal_r, cal_p = {}, {}
        for cs in CAL_SETS:
            if f"cal_{cs}|n" not in data[g]:
                continue
            c_r, c_p = {}, {}
            for k in ("n", "p", "y", "brier", "ll", "steps"):
                c_r[k], c_p[k] = bt.sums(data[g][f"cal_{cs}|{k}"], f)
            for k, v in per_seed_calib(c_r).items():
                cal_r[(cs, k)] = seed_mean(v, C)
            for k, v in per_seed_calib(c_p).items():
                cal_p[(cs, k)] = float(np.nanmean(v))
        return out_r, out_p, m_p, cal_r, cal_p

    vals = {}
    for g in data:
        for f in FAMILIES:
            vals[(g, f)] = gate_values(g, f)
    q = lambda x, p: float(np.nanpercentile(x, p))  # noqa: E731
    rows, crow, seeds_rows = [], [], []
    for g in data:
        for f in FAMILIES:
            out_r, out_p, m_p, cal_r, cal_p = vals[(g, f)]
            for k in METRICS:
                rows.append({"family": f, "gate": g, "metric": k, "point": out_p[k], "lo": q(out_r[k], 2.5), "hi": q(out_r[k], 97.5),
                             "seeds": len(data[g]["tags"]), "q05": q(out_r[k], 5), "q95": q(out_r[k], 95)})
                if f != "id":
                    d_r = out_r[k] - vals[(g, "id")][0][k]
                    rows.append({"family": f, "gate": g, "metric": "delta_" + k, "point": out_p[k] - vals[(g, "id")][1][k],
                                 "lo": q(d_r, 2.5), "hi": q(d_r, 97.5), "seeds": len(data[g]["tags"]), "q05": q(d_r, 5), "q95": q(d_r, 95)})
            for (cs, k), v in cal_r.items():
                crow.append({"set": cs, "family": f, "gate": g, "metric": k, "point": cal_p[(cs, k)], "lo": q(v, 2.5), "hi": q(v, 97.5),
                             "q05": q(v, 5), "q95": q(v, 95)})
            if g not in REFS:
                for i, t in enumerate(data[g]["tags"]):
                    seeds_rows.append({"family": f, "gate": g, "tag": t, **{k: float(m_p[k][i]) for k in METRICS}})
    table, cal, per_seed = pd.DataFrame(rows), pd.DataFrame(crow), pd.DataFrame(seeds_rows)

    # H4 (M6 log 3.5): A_f(trust-state gate) - A_f(competitor), f = mild, hard; competitors: confidence and the ID-val heuristic
    comps = [c for c in ("confidence", heur) if c in data]
    h4rows = []
    for g in [args.h4_gate] + [x for x in gates if x not in (args.h4_gate,) and not x.startswith("heuristic_") and x != "confidence"]:
        for c in comps:
            for f in FAMILIES:
                lvl = vals[(g, f)][0]["loss_adv"] - vals[(c, f)][0]["loss_adv"]
                lvl_p = vals[(g, f)][1]["loss_adv"] - vals[(c, f)][1]["loss_adv"]
                row = {"gate": g, "competitor": c, "family": f, "level_point": lvl_p, "level_q05": q(lvl, 5),
                       "level_lo": q(lvl, 2.5), "level_hi": q(lvl, 97.5)}
                if f != "id":
                    dg = (vals[(g, f)][0]["loss_adv"] - vals[(g, "id")][0]["loss_adv"]) - (vals[(c, f)][0]["loss_adv"] - vals[(c, "id")][0]["loss_adv"])
                    dg_p = (vals[(g, f)][1]["loss_adv"] - vals[(g, "id")][1]["loss_adv"]) - (vals[(c, f)][1]["loss_adv"] - vals[(c, "id")][1]["loss_adv"])
                    row.update({"degr_point": dg_p, "degr_q05": q(dg, 5), "degr_lo": q(dg, 2.5), "degr_hi": q(dg, 97.5)})
                h4rows.append(row)
    h4 = pd.DataFrame(h4rows)
    os.makedirs(args.out, exist_ok=True)
    sfx = "_tile" if args.cluster == "tile" else "_episode"
    table.to_csv(os.path.join(args.out, f"shift_table{sfx}.csv"), index=False)
    cal.to_csv(os.path.join(args.out, f"calibration{sfx}.csv"), index=False)
    h4.to_csv(os.path.join(args.out, f"h4{sfx}.csv"), index=False)
    per_seed.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)

    # verdict (primary rule: the level under shift, decision D1)
    prim = h4[(h4.gate == args.h4_gate) & h4.family.isin(["mild", "hard"])]
    lines = [f"tags {len(tags)}, bootstrap {R} (two-level, {args.cluster} resampling), alpha {alpha:.4f}, heuristic chosen on ID val: {heur}",
             f"H4 (M6 log 3.5): A_f({args.h4_gate}) - A_f(competitor) > 0 (5th percentile) for both competitors {comps}, in mild and hard"]
    verdict = {}
    if len(comps) < 2:
        lines.append(f"  competitors present: {comps}; H4 needs both (M6 log 3.5), so it cannot hold on these tags")
    for f in ("mild", "hard"):
        sub = prim[prim.family == f]
        holds = bool(len(comps) == 2 and len(sub) == len(comps) and (sub.level_q05 > 0).all())
        verdict[f] = holds
        for _, r in sub.iterrows():
            lines.append(f"  {f:5s} vs {r.competitor:17s}: level {r.level_point:+.4f} [q05 {r.level_q05:+.4f}; 95 % {r.level_lo:+.4f}, {r.level_hi:+.4f}]"
                         f"  | degradation (reported) {r.degr_point:+.4f} [q05 {r.degr_q05:+.4f}]")
        lines.append(f"  H4-{f}: {'holds' if holds else 'does NOT hold'}")
    lines.append(f"H4: {'SUPPORTED' if all(verdict.values()) else 'NOT supported'} (mild {verdict['mild']}, hard {verdict['hard']})")
    open(os.path.join(args.out, f"h4{sfx}.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    show = table[table.metric.isin(["retention", "viol_trust", "deferral", "loss_adv"])].copy()
    show["value"] = [f"{p:.3f} [{lo:.3f}, {hi:.3f}]" for p, lo, hi in zip(show.point, show.lo, show.hi)]
    print(show.pivot_table(index=["family", "gate"], columns="metric", values="value", aggfunc="first").to_string())
    bins = reliability_bins(data, fam, split)                 # step set a (the figures); ts_a after temperature scaling (A1.6)
    bins.to_csv(os.path.join(args.out, f"reliability_bins{sfx}.csv"), index=False)
    bins_ts = reliability_bins(data, fam, split, "ts_a")
    if len(bins_ts):
        bins_ts.to_csv(os.path.join(args.out, f"reliability_bins_ts_a{sfx}.csv"), index=False)
    if not args.no_figures:
        figures(table, per_seed, bins, heur, alpha, args.out, sfx)


def reliability_bins(data, fam, split, cs="a"):
    """The pooled reliability bins of step set cs per gate and family (every seed and test episode of the family): per
    bin the step count, the sum of predicted probabilities and the sum of outcomes. Written to reliability_bins<sfx>.csv
    (set a) so that the reliability figure can be redrawn from CSV (--replot)."""
    rows = []
    for g in data:
        if f"cal_{cs}|n" not in data[g]:
            continue
        for f in FAMILIES:
            sel = (fam == f) & (split == "test")
            cnt = data[g][f"cal_{cs}|n"][:, sel].sum((0, 1))
            pm = data[g][f"cal_{cs}|p"][:, sel].sum((0, 1))
            ym = data[g][f"cal_{cs}|y"][:, sel].sum((0, 1))
            for b in range(len(cnt)):
                rows.append({"gate": g, "family": f, "bin": b, "n": float(cnt[b]), "p_sum": float(pm[b]), "y_sum": float(ym[b])})
    return pd.DataFrame(rows)


def figures(table, per_seed, bins, heur, alpha, out, sfx):
    """fig_m6_shift (plan figure 4), fig_m6_reliability, fig_m6_seeds_hard from the tables (M6 log 8.6; the
    publication style of src/plotting/pubstyle.py since 2026-10-08, presentation only)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.plotting import pubstyle
    pubstyle.apply()
    plt = pubstyle.plt
    gates = [g for g in ("always_ai", "confidence", heur, "safety_mlp", "raw_gru", "trust_d16", "trust_d64") if g in set(table.gate)]
    fig, axes = pubstyle.figure("double", 64, 1, 3)
    xs = np.arange(len(FAMILIES))
    for ax, (k, lab) in zip(axes, (("retention", "gain retention"), ("viol_trust", "Viol_trust"), ("loss_adv", "loss advantage A over OLLA"))):
        for j, g in enumerate(gates):
            name, col, mk = pubstyle.role(g)
            if g == heur:
                name = f"{name} (chosen on ID val)"
            t = table[(table.gate == g) & (table.metric == k)].set_index("family").loc[list(FAMILIES)]
            x = xs + (j - (len(gates) - 1) / 2) * 0.09
            hero = g.startswith("trust_")
            ax.vlines(x, t.lo, t.hi, color=col, lw=1.0, zorder=3 if hero else 2)          # the 95 % interval
            ax.plot(x, t.point, color=col, marker=mk, ms=3.5, lw=1.0 if hero else 0.7, label=name, zorder=3 if hero else 2,
                    mec="white" if hero else col, mew=0.4)
        if k == "viol_trust":
            ax.axhline(alpha, color=pubstyle.PALETTE["ink2"], lw=0.8, ls="--", label="Target α (OLLA's rate)")
        else:
            ax.axhline(0, color=pubstyle.PALETTE["ink2"], lw=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([pubstyle.FAMILY[f] for f in FAMILIES])
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylabel(lab)
        pubstyle.grid(ax)
    pubstyle.label_panels(axes)
    h, lab = axes[0].get_legend_handles_labels()
    h2, lab2 = axes[1].get_legend_handles_labels()
    h, lab = h + h2[len(h):], lab + lab2[len(lab):]
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.04), handlelength=1.8, columnspacing=1.2)
    pubstyle.caption_line(fig, "points: mean over training seeds and test episodes; bars: 95 % two-level bootstrap interval (start tiles, seeds)")
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    pubstyle.save(fig, os.path.join(out, f"fig_m6_shift{sfx}"))
    plt.close(fig)

    rel = [g for g in ("trust_d16", "trust_d64", "raw_gru", "safety_mlp", "current_only") if g in set(bins.gate)]
    fig, axes = pubstyle.figure("double", 60, 1, 3, sharey=True)
    for ax, f in zip(axes, FAMILIES):
        ax.plot([0, 1], [0, 1], color=pubstyle.PALETTE["ink2"], lw=0.6)
        for g in rel:
            b = bins[(bins.gate == g) & (bins.family == f)].sort_values("bin")
            ok = b.n >= 100                                    # bins with too few steps are not drawn
            name, col, mk = pubstyle.role(g)
            hero = g.startswith("trust_")
            ax.plot(b.p_sum[ok] / b.n[ok], b.y_sum[ok] / b.n[ok], marker=mk, ms=2.5, lw=1.0 if hero else 0.7, color=col, label=name,
                    zorder=3 if hero else 2)
        ax.set_title(pubstyle.FAMILY[f])
        ax.set_xlabel("predicted violation probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        pubstyle.grid(ax, "both")
    axes[0].set_ylabel("observed violation rate")
    pubstyle.label_panels(axes)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.03), handlelength=1.8, columnspacing=1.2)
    pubstyle.caption_line(fig, "pooled over every training seed and test episode of the family; bins with fewer than 100 steps not drawn")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    pubstyle.save(fig, os.path.join(out, f"fig_m6_reliability{sfx}"))
    plt.close(fig)

    fig, ax = pubstyle.figure("single", 70)
    for g in ("trust_d16", "raw_gru", "safety_mlp"):
        s = per_seed[(per_seed.gate == g) & (per_seed.family == "hard")]
        name, col, mk = pubstyle.role(g)
        ax.scatter(s.retention, s.viol_trust, s=8, color=col, marker=mk, alpha=0.75, linewidths=0, label=f"{name} ({len(s)} seeds)")
    ax.axhline(alpha, color=pubstyle.PALETTE["ink2"], lw=0.8, ls="--", label="Target α (OLLA's rate)")
    ax.set_xlabel("gain retention (hard-shift test)")
    ax.set_ylabel("Viol_trust")
    pubstyle.grid(ax, "both")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    pubstyle.save(fig, os.path.join(out, f"fig_m6_seeds_hard{sfx}"))
    plt.close(fig)


def replot(out, sfx):
    """Redraw the three figures from the CSVs of a finished run (no computation)."""
    table = pd.read_csv(os.path.join(out, f"shift_table{sfx}.csv"))
    per_seed = pd.read_csv(os.path.join(out, "per_seed.csv"))
    bp = os.path.join(out, f"reliability_bins{sfx}.csv")
    bins = pd.read_csv(bp) if os.path.isfile(bp) else pd.DataFrame(columns=["gate", "family", "bin", "n", "p_sum", "y_sum"])
    if bins.empty:
        print(f"[m6] {bp} missing: the reliability figure is not redrawn (run shift_tables.py once to write the bins)")
    first = open(os.path.join(out, f"h4{sfx}.txt")).readline()
    alpha = float(first.split("alpha ")[1].split(",")[0])
    heur = first.split("heuristic chosen on ID val: ")[1].strip()
    figures(table, per_seed, bins, heur, alpha, out, sfx)


if __name__ == "__main__":
    main()
