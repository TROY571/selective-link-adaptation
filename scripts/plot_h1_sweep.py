#!/usr/bin/env python
"""Bottleneck sweep figures of the confirmatory H1 test (plan 9.6 / 11.2 "bottleneck sweep plots"; M5 log 15.1).

Replays the deciding two-level bootstrap of h1_confirm.py draw for draw (same functions, same seed, same order of
random draws) and keeps the full bootstrap distributions, which h1_confirm.py reduces to the deciding q05. Before
plotting it checks that every q05 and S_q95 equals the deciding output (--check), so the figures show exactly the
numbers that decided H1. Nothing here changes the decision.

  python scripts/plot_h1_sweep.py runs/v3s/l_main/eval --cluster tile --data data/raw/m2_munich_v3s_final
      --check runs/v3s/l_main/h1/h1c_tests_tile.csv --out runs/v3s/l_main/sweep

Outputs: sweep_quantiles.csv (R(d) and paired differences vs the raw-history gate: point, q05, q50, q95; since
2026-10-06 the rows also carry q025 / q975, the two-sided 95 % interval of plan 10.6, from the same draws),
fig_h1_sweep.{png,pdf} (R(d) per family), fig_h1_paired_diff.{png,pdf} (endpoint differences vs the raw GRU).
Drawn from a table with the q025 / q975 columns, the figures show a thin 95 % whisker (plan 10.6) over a thick 90 %
segment whose lower end is the deciding one-sided 95 % bound (2026-10-06):

  python scripts/plot_h1_sweep.py runs/v3s/l_main/eval --out runs/v3s/l_main/sweep --replot \
      --table-name sweep_quantiles_ci95.csv --check runs/v3s/l_main/h1/h1c_tests_tile.csv --fig-suffix _ci95

2026-10-08 (M5 log 22): the panel title follows the verdict of h1_confirm.py also when a deciding endpoint is not
powered ("untestable (E1)"; level 1, ID: the title showed the d* of the other endpoints), and "none" replaces
"None". Clipped values are labelled only for deciding endpoints, stacked when several sit at one edge; open markers
are clipped without labels (the rerun's mild panel had 14 overlapping E1 labels). Numbers and replay check unchanged.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_confirm import ANCHOR, DIMS, FAMILIES, REF, RET, SEQUENCE, cluster_ids, gate_metrics, load, resampler  # noqa: E402

ENDPOINTS = ("E1", "E2", "E3")
LABEL = {"E1": "E1  Viol_trust at the α point", "E2": "E2  risk-coverage area (coverage 0.5-1)",
         "E3": "E3  log-loss of the violation head"}
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.plotting import pubstyle  # noqa: E402  (one publication style for every thesis figure, 2026-10-08)

COLOR = {"E1": pubstyle.PALETTE["blue_main"], "E2": pubstyle.PALETTE["orange"], "E3": pubstyle.PALETTE["teal"]}   # three endpoints
MARKER = {"E1": "o", "E2": "s", "E3": "^"}                        # secondary encoding for print / colour vision
INK, INK2, GRID, SURFACE = pubstyle.PALETTE["ink"], pubstyle.PALETTE["ink2"], pubstyle.PALETTE["grid"], "#ffffff"
FAMNAME = {"id": "ID test (primary)", "mild": "mild-shift test", "hard": "hard-shift test",
           "f_delay": "delay-shift test", "f_cqi": "CQI-shift test", "f_mobility": "mobility-shift test", "f_load": "load-shift test"}
FAMSHORT = {"id": "ID", "mild": "mild", "hard": "hard", "f_delay": "delay", "f_cqi": "CQI", "f_mobility": "mobility", "f_load": "load"}


def replay(args):
    """Same computation and random-draw order as h1_confirm.main(); returns per family the bootstrap DataFrames."""
    gates = [f"trust_d{d}" for d in DIMS] + [REF, ANCHOR]
    data, ref, fam, split, tags = load(args.eval_dir, gates)
    S = len(tags)
    rng = np.random.default_rng(args.seed)
    clusters = cluster_ids(args.data, fam, split) if args.cluster == "tile" else None
    out = {}
    for f in FAMILIES:
        base = np.flatnonzero((fam == f) & (split == "test"))
        draw = resampler(base, clusters, rng)
        se_safe = ref["always_safe"]["se_sum"][base].sum() / ref["always_safe"]["n"][base].sum()
        point = {g: gate_metrics(data[g], ref, base, np.arange(S)) for g in gates}
        boot = {g: [] for g in gates}
        for _ in range(args.boot):
            idx = draw()
            for g in gates:
                boot[g].append(gate_metrics(data[g], ref, idx, rng.integers(0, S, S)))
        n_units = len(set(clusters[base])) if clusters is not None else len(base)
        out[f] = dict(B={g: pd.DataFrame(v) for g, v in boot.items()}, point=point, se_safe=se_safe,
                      n_ep=len(base), n_units=n_units)
        print(f"[sweep] {f}: replayed {args.boot} resamples ({n_units} units, {S} seeds)", flush=True)
    return out, S


def summarise(rep):
    rows = []

    def q(x, p):
        return float(np.nanpercentile(x, p))

    for f, r in rep.items():
        B, P, se_safe = r["B"], r["point"], r["se_safe"]
        M = {e: B[ANCHOR][e] - B[REF][e] for e in ENDPOINTS}
        for d in DIMS:
            g = f"trust_d{d}"
            for e in ENDPOINTS:
                Rb = (B[ANCHOR][e] - B[g][e]) / M[e]
                Rp = (P[ANCHOR][e] - P[g][e]) / (P[ANCHOR][e] - P[REF][e])
                Db = B[g][e] - B[REF][e]
                rows.append(dict(family=f, d=d, quantity=f"R_{e}", point=Rp, q05=q(Rb, 5), q50=q(Rb, 50), q95=q(Rb, 95),
                                 powered=q(M[e], 5) > 0, q025=q(Rb, 2.5), q975=q(Rb, 97.5)))
                rows.append(dict(family=f, d=d, quantity=f"D_{e}", point=P[g][e] - P[REF][e], q05=q(Db, 5), q50=q(Db, 50),
                                 q95=q(Db, 95), powered=q(M[e], 5) > 0, q025=q(Db, 2.5), q975=q(Db, 97.5)))
            Sb = (B[REF]["SE"] - B[g]["SE"]) / se_safe
            rows.append(dict(family=f, d=d, quantity="S", point=(P[REF]["SE"] - P[g]["SE"]) / se_safe,
                             q05=q(Sb, 5), q50=q(Sb, 50), q95=q(Sb, 95), powered=True, q025=q(Sb, 2.5), q975=q(Sb, 97.5)))
        for e in ENDPOINTS:                  # the no-memory reference on the difference scale (d = 0 rows)
            Db = B[ANCHOR][e] - B[REF][e]
            rows.append(dict(family=f, d=0, quantity=f"D_{e}", point=P[ANCHOR][e] - P[REF][e], q05=q(Db, 5),
                             q50=q(Db, 50), q95=q(Db, 95), powered=q(Db, 5) > 0, q025=q(Db, 2.5), q975=q(Db, 97.5)))
        Sb = (B[REF]["SE"] - B[ANCHOR]["SE"]) / se_safe
        rows.append(dict(family=f, d=0, quantity="S", point=(P[REF]["SE"] - P[ANCHOR]["SE"]) / se_safe,
                         q05=q(Sb, 5), q50=q(Sb, 50), q95=q(Sb, 95), powered=True, q025=q(Sb, 2.5), q975=q(Sb, 97.5)))
    return pd.DataFrame(rows)


def check(t, path):
    """Every q05 of R and every S_q95 must equal the deciding h1_confirm output (rounded as it is stored)."""
    dec = pd.read_csv(path)
    bad = []
    for _, row in dec.iterrows():
        f, d = row.family, int(row.d)
        for e in ENDPOINTS:
            v = t[(t.family == f) & (t.d == d) & (t.quantity == f"R_{e}")].q05.iloc[0]
            if round(v, 3) != round(float(row[f"R_{e}_q05"]), 3):
                bad.append((f, d, e, v, row[f"R_{e}_q05"]))
        v = t[(t.family == f) & (t.d == d) & (t.quantity == "S")].q95.iloc[0]
        if round(v, 4) != round(float(row["S_q95"]), 4):
            bad.append((f, d, "S_q95", v, row["S_q95"]))
    if bad:
        raise SystemExit(f"[sweep] REPLAY DIFFERS from the deciding output in {len(bad)} values, e.g. {bad[:5]}")
    print(f"[sweep] replay check passed: all {len(dec) * 4} deciding values reproduced exactly ({path})", flush=True)


def untested(t, f, deciding):
    """Deciding endpoints whose memory benefit is not significant (M5 log 10: H1 is untestable there)."""
    return [e for e in deciding if not t[(t.family == f) & (t.quantity == f"R_{e}")].powered.iloc[0]]


def dstar(t, f, deciding):
    """Deciding d* (fixed sequence 64 -> 2, stop at the first failure); ID also needs S_q95 <= 0.01. As in
    h1_confirm.py, a deciding endpoint without a significant memory benefit makes the family untestable."""
    if untested(t, f, deciding):
        return "untestable"
    best = None
    for d in SEQUENCE:
        ok = all(t[(t.family == f) & (t.d == d) & (t.quantity == f"R_{e}")].q05.iloc[0] >= RET for e in deciding)
        if f == "id":
            ok = ok and t[(t.family == f) & (t.d == d) & (t.quantity == "S")].q95.iloc[0] <= 0.01
        if not ok:
            break
        best = d
    return best


def style(plt):
    pubstyle.apply()


def xaxis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(DIMS)
    ax.set_xticklabels([str(d) for d in DIMS])
    ax.minorticks_off()
    ax.set_xlim(1.6, 160)
    ax.grid(axis="y", color=GRID, linewidth=0.5, linestyle="-")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def bars(ax, x, t_lo, t_hi, lo95, hi95, color, horizontal=False, alpha=1.0):
    """Thick segment: the 90 % interval (its ends are the one-sided 95 % bounds of the pre-registered rules); thin
    whisker: the two-sided 95 % interval of plan 10.6, when the table has it (q025 / q975)."""
    draw = ax.hlines if horizontal else ax.vlines
    if lo95 is not None:
        draw(x, lo95, hi95, color=color, linewidth=0.7, zorder=3, alpha=alpha)
        draw(x, t_lo, t_hi, color=color, linewidth=2.2, zorder=3, alpha=alpha)
    else:
        draw(x, t_lo, t_hi, color=color, linewidth=1.0, zorder=3, alpha=alpha)


def fig_sweep(t, out, plt, suffix=""):
    # no text in data coordinates outside the axes (it made tight_layout shrink the panels); reference lines are
    # explained in the legend, clipped values are printed at the axis edge
    ci95 = "q025" in t.columns
    fig, axes = pubstyle.figure("double", 72, 1, len(FAMILIES), sharey=True)
    lo, hi = -0.45, 1.75
    off = {"E1": -0.16, "E2": 0.0, "E3": 0.16}   # log2 units: keeps near-equal endpoints apart
    open_clipped = False
    clipped = []                                   # values beyond the axis, printed in the caption line
    for ax, f in zip(axes, FAMILIES):
        deciding = ENDPOINTS if f == "id" else ("E2", "E3")
        for y in (0.0, 1.0):
            ax.axhline(y, color=INK2, linewidth=0.8, zorder=1)
        ax.axhline(RET, color="#9b9a95", linewidth=0.8, zorder=1)
        notes = []
        for e in ENDPOINTS:
            s = t[(t.family == f) & (t.quantity == f"R_{e}") & (t.d > 0)].sort_values("d")
            if not s.powered.iloc[0]:
                why = f"{e} decides: H1 untestable" if e in deciding else "not deciding"
                clipped.append(f"{FAMSHORT[f]}: {e} not shown, its memory benefit is not significant ({why})")
                continue
            x = s.d.values * 2.0 ** off[e]
            filled = e in deciding
            al = 1.0 if filled else 0.45                        # non-deciding endpoints are subordinate (open, lighter)
            ax.plot(x, s.point.clip(lo, hi), color=COLOR[e], linewidth=1.4, zorder=3, solid_capstyle="round", alpha=al)
            bars(ax, x, s.q05.clip(lo, hi), s.q95.clip(lo, hi), s.q025.clip(lo, hi) if ci95 else None,
                 s.q975.clip(lo, hi) if ci95 else None, COLOR[e], alpha=al)
            ax.scatter(x, s.point.clip(lo, hi), s=30, marker=MARKER[e], zorder=4, linewidths=1.2, alpha=al,
                       facecolors=COLOR[e] if filled else SURFACE, edgecolors=COLOR[e] if not filled else SURFACE)
            top, bot, ntop, nbot = (s.q975, s.q025, "q97.5", "q2.5") if ci95 else (s.q95, s.q05, "q95", "q05")
            for d_, p, a, b in zip(s.d.values, s.point, bot, top):
                if not filled:   # open marker (reported, not deciding): clipped without a label (see the legend)
                    open_clipped = open_clipped or b > hi or a < lo
                    continue
                if b > hi:   # interval or value off the axis: the clipped number goes to the caption line (no in-panel label)
                    clipped.append(f"{FAMSHORT[f]} d = {d_} {e} {ntop if p <= hi else 'R'} {b if p <= hi else p:.2f}")
                if a < lo:
                    clipped.append(f"{FAMSHORT[f]} d = {d_} {e} {nbot} {a:.2f}")
        ds = dstar(t, f, deciding)
        verdict = {"untestable": f"untestable ({'+'.join(untested(t, f, deciding))})", None: "d* = none"}.get(ds, f"d* = {ds}")
        ax.set_title(f"{FAMNAME[f]}:  {verdict}")
        xaxis(ax)
        ax.set_ylim(lo, hi)
        ax.set_yticks([0, 0.5, RET, 1.0, 1.5])
        ax.set_xlabel("trust-state dimension d")
    axes[0].set_ylabel("share of the memory benefit kept, R(d)")
    hs = [plt.Line2D([], [], color=COLOR[e], marker=MARKER[e], linewidth=1.4, markersize=5, label=LABEL[e]) for e in ENDPOINTS]
    hs += [plt.Line2D([], [], color=INK2, marker="o", markerfacecolor=SURFACE, linewidth=0, markersize=5,
                      label="open marker: not deciding (shift families); clipped at the axis" if open_clipped
                      else "open marker: reported, not deciding (shift families)"),
           plt.Line2D([], [], color=INK2, linewidth=0.8, label="R = 1: raw-history GRU;  R = 0: no memory"),
           plt.Line2D([], [], color="#9b9a95", linewidth=0.8, label=f"R = {RET}: pre-registered retention threshold")]
    if ci95:
        hs += [plt.Line2D([], [], color=INK2, linewidth=0.7, label="thin: 95 % interval (plan §10.6)"),
               plt.Line2D([], [], color=INK2, linewidth=2.2, label="thick: 90 % interval; lower end = deciding one-sided 95 % bound")]
    pubstyle.label_panels(axes)
    fig.legend(handles=hs, loc="upper center", ncol=2, fontsize=6, bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
    n_lines = 0
    if clipped:
        import textwrap
        txt = textwrap.fill("notes: " + "; ".join(clipped), width=165)
        n_lines = txt.count(chr(10)) + 1
        pubstyle.caption_line(fig, txt)
    fig.tight_layout(rect=(0, 0.045 * n_lines, 1, 0.78 if ci95 else 0.82))
    pubstyle.save(fig, os.path.join(out, f"fig_h1_sweep{suffix}"))
    plt.close(fig)


def fig_diff(t, out, plt, suffix=""):
    ci95 = "q025" in t.columns
    rows = (("D_E1", 100, "Δ Viol_trust at α (pp)"), ("S", 100, "SE loss (% of OLLA SE)"),
            ("D_E2", 100, "Δ risk-coverage area (pp)"), ("D_E3", 1, "Δ log-loss (nats)"))
    fig, axes = pubstyle.figure("double", 150, len(rows), len(FAMILIES), sharex=True)
    for j, f in enumerate(FAMILIES):
        for i, (qn, sc, lab) in enumerate(rows):
            ax = axes[i, j]
            s = t[(t.family == f) & (t.quantity == qn) & (t.d > 0)].sort_values("d")
            ref0 = t[(t.family == f) & (t.quantity == qn) & (t.d == 0)].iloc[0]
            ax.axhline(0, color=INK2, linewidth=0.8, zorder=1)
            b_lo, b_hi = (ref0.q025, ref0.q975) if ci95 else (ref0.q05, ref0.q95)
            ax.axhspan(sc * b_lo, sc * b_hi, color="#9b9a95", alpha=0.12, linewidth=0, zorder=0)
            ax.axhline(sc * ref0.point, color="#9b9a95", linewidth=0.8, zorder=1)
            ax.plot(s.d, sc * s.point, color=COLOR["E1"], linewidth=1.4, zorder=3)
            bars(ax, s.d, sc * s.q05, sc * s.q95, sc * s.q025 if ci95 else None, sc * s.q975 if ci95 else None, COLOR["E1"])
            ax.scatter(s.d, sc * s.point, s=24, color=COLOR["E1"], edgecolors=SURFACE, linewidths=1.0, zorder=4)
            if i == 0:
                ax.set_title(FAMNAME[f])
            if j == 0:
                ax.set_ylabel(lab)
            xaxis(ax)
            if i == len(rows) - 1:
                ax.set_xlabel("trust-state dimension d")
    iv = "thin: 95 % interval, thick: 90 % interval" if ci95 else "90 % interval"
    hs = [plt.Line2D([], [], color=COLOR["E1"], marker="o", markeredgecolor=SURFACE, linewidth=1.4, markersize=5,
                     label=f"trust-state gate of dimension d minus raw-history GRU ({iv})"),
          plt.Line2D([], [], color="#9b9a95", linewidth=0.8,
                     label=f"no-memory gate minus raw-history GRU (band: {'95' if ci95 else '90'} % interval)"),
          plt.Line2D([], [], color=INK2, linewidth=0.8, label="0 = raw-history GRU; above 0 = worse than it")]
    pubstyle.label_panels(axes)
    fig.legend(handles=hs, loc="upper center", ncol=1, fontsize=6, bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    pubstyle.save(fig, os.path.join(out, f"fig_h1_paired_diff{suffix}"))
    plt.close(fig)


def main():
    global REF, DIMS, SEQUENCE, FAMILIES
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cluster", choices=("episode", "tile"), default="tile")
    ap.add_argument("--data", default=None)
    ap.add_argument("--check", default=None, help="deciding h1c_tests*.csv to reproduce exactly before plotting")
    ap.add_argument("--ref", default=REF, help="raw-history reference gate (V4: raw_full)")
    ap.add_argument("--dims", default=",".join(map(str, DIMS)), help="trust-state sizes (comma list)")
    ap.add_argument("--sequence", default=None, help="fixed test sequence, descending (default: every size below 128)")
    ap.add_argument("--families", default=",".join(FAMILIES), help="families (comma list)")
    ap.add_argument("--replot", action="store_true", help="only redraw the figures from <out>/sweep_quantiles.csv")
    ap.add_argument("--table-name", default="sweep_quantiles.csv",
                    help="file name of the quantile table; the table with the 95 %% columns of 2026-10-06 is "
                         "sweep_quantiles_ci95.csv (plan 10.6)")
    ap.add_argument("--no-figures", action="store_true", help="write the table only; leave the committed figures untouched")
    ap.add_argument("--fig-suffix", default="", help="appended to the figure names, e.g. _ci95 for the figures drawn "
                                                      "from sweep_quantiles_ci95.csv (thin 95 %% and thick 90 %% intervals)")
    args = ap.parse_args()
    REF, FAMILIES = args.ref, tuple(args.families.split(","))
    DIMS = [int(x) for x in args.dims.split(",")]
    SEQUENCE = [int(x) for x in args.sequence.split(",")] if args.sequence else sorted((d for d in DIMS if d < 128), reverse=True)
    if args.cluster == "tile" and not args.data and not args.replot:
        ap.error("--cluster tile needs --data")
    os.makedirs(args.out, exist_ok=True)
    if args.replot:
        t = pd.read_csv(os.path.join(args.out, args.table_name))
        if args.check:
            check(t, args.check)
    else:
        rep, S = replay(args)
        t = summarise(rep)
        if args.check:
            check(t, args.check)
        t.to_csv(os.path.join(args.out, args.table_name), index=False)
    if args.no_figures:
        print(f"[sweep] wrote {os.path.join(args.out, args.table_name)} (no figures)")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    fig_sweep(t, args.out, plt, args.fig_suffix)
    fig_diff(t, args.out, plt, args.fig_suffix)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    r = t[t.quantity.str.startswith("R_")].pivot_table(index=["family", "d"], columns="quantity", values=["point", "q05", "q95"])
    print(r.round(3).to_string())
    s = args.fig_suffix
    print(f"[sweep] wrote {args.out}: {'' if args.replot else args.table_name + ', '}fig_h1_sweep{s}.png/pdf, fig_h1_paired_diff{s}.png/pdf")


if __name__ == "__main__":
    main()
