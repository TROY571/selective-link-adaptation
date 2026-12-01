#!/usr/bin/env python
"""Figures of the confirmatory study (V5 log 38, part 2 item 2; plan 10.4 figures 1-5; A2.10, A2.13, A2.14), from the
committed analysis outputs only (runs/v5/analysis/L<level>/, runs/v5/report/sweep_<level>.csv, runs/v5/m7/<level>/prof/).
House style of the thesis: thesis width 150 mm, 9 pt base, colour + marker dual encoding, keys
below the panels, every mean with its two-sided 95 % interval (two-level tile bootstrap, 2,000 resamples), the trust state
in sequential blue by d (legend: light = small d, dark = large d); every figure goes through the pubstyle QA audits. No figure
carries a note line: the level (R3), the interval definition and the reference's same-architecture wording (A2.17 R1) are
in the file name and the thesis captions (V5 log 63: the 6 pt notes were below the 8 pt rule).

  operating   F1: SE gain over OLLA against Viol_trust at the operating point; ID, mild, hard (+ single-factor companion)
  retention   F2: gain retention against the fallback rate; ID, mild, hard
  dimension   F3: SE and Viol_trust against d, and the H1 shares R_E1-3 with their one-sided 95 % bounds; ID test
  families    F4: ID, mild and hard compared for the main gates (SE gain, Viol_trust, gain retention)
  sweep       F5: the closed-loop risk-coverage curve of the trust state d = 16 (15 quantile candidates), the reference and
              the no-memory gate; operating points marked apart; always-AI at coverage 1
  reliability F6: reliability diagrams of the violation head (d = 16, reference, no-memory gate), before and after scaling
  latency     part 3: median T_gate per call against d on the GPU and one CPU thread, in µs
  cost        part 3: accuracy against cost (A2.14): gain retention and Viol_trust against T_gate per call

  python scripts/plot_v5.py --level L2 [--figs operating,retention,...] [--out runs/v5/report/figures]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plotting import pubstyle  # noqa: E402

pubstyle.apply(pubstyle.THESIS_PT)
plt = pubstyle.plt
P = pubstyle.PALETTE
SMALL = pubstyle.THESIS_PT - 1
DIMS = (2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 128)
FNAME = {"id": "ID test", "mild": "mild shift", "hard": "hard shift", "f_delay": "delay shift", "f_cqi": "CQI shift",
         "f_mobility": "mobility shift", "f_load": "load shift"}
STYLE = {
    "always_ai": ("always-AI", P["red_strong"], "s", True),
    "always_safe": ("OLLA (always safe)", P["green"], "s", True),
    "oracle_gate": ("oracle gate (non-causal)", P["orange"], "D", True),
    "confidence": ("confidence gate", P["neutral_mid"], "v", True),
    "heuristic_excess": ("rule: MCS excess", P["neutral_mid"], "<", False),
    "heuristic_nack": ("rule: NACK rate", P["neutral_mid"], ">", False),
    "heuristic_offset": ("rule: OLLA offset", P["neutral_mid"], "P", False),
    "safety_mlp": ("safety MLP, 8 steps", P["violet"], "^", True),
    "current_only": ("no-memory gate", P["teal"], "D", True),
    "trust_d256": ("256-d reference", P["neutral_black"], "s", False),
}
ENDPOINT = {"E1": ("E1: SE at the operating point", P["blue_main"], "o", False),
            "E2": ("E2: risk-coverage area", P["orange"], "s", True),
            "E3": ("E3: log-loss", P["teal"], "^", True)}


def blue(d):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("trust", ["#A9C4E4", "#072C58"])
    return cmap((np.log2(d) - 1.0) / 6.0)


def style(g):
    if g.startswith("trust_d") and g != "trust_d256":
        d = int(g[7:])
        return (f"trust state, d = {d}", blue(d), "o", True)
    return STYLE[g]


def mark(ax, x, y, g, size=4.5, zorder=4):
    lab, c, m, filled = style(g)
    ax.plot([x], [y], ls="none", marker=m, ms=size, color=c, mfc=c if filled else "white", mec=c, mew=0.9, zorder=zorder)


def key(g, size=4.5, line=None, label=None):
    from matplotlib.lines import Line2D
    lab, c, m, filled = style(g)
    return Line2D([], [], color=c, ls=line or "none", lw=1.0, marker=m, ms=size, mfc=c if filled else "white", mec=c,
                  label=label or lab)


def line_key(label, color, ls, lw=0.7):
    from matplotlib.lines import Line2D
    return Line2D([], [], color=color, ls=ls, lw=lw, label=label)


def bars(ax, r, x, y, scale_y=1.0, c=None, lw=0.8):
    """two-sided 95 % intervals of column pair x, y of row r (both axes)."""
    ax.errorbar(r[x], scale_y * r[y], xerr=[[r[x] - r[x + "_lo"]], [r[x + "_hi"] - r[x]]],
                yerr=[[scale_y * (r[y] - r[y + "_lo"])], [scale_y * (r[y + "_hi"] - r[y])]], fmt="none", ecolor=c, elinewidth=lw,
                capsize=0, zorder=3)


class Data:
    def __init__(self, level):
        self.level = level
        a = ROOT / "runs/v5/analysis" / level
        self.main = pd.read_csv(a / "main.csv")
        self.h1 = pd.read_csv(a / "h1.csv")
        self.rel = pd.read_csv(a / "reliability.csv")
        self.s = json.load(open(a / "summary.json"))
        self.alpha = float(self.s["alpha"])
        self.heur = self.s["H4"]["competitors"][1]
        sw = ROOT / "runs/v5/report" / f"sweep_{level}.csv"
        self.sweep = pd.read_csv(sw) if sw.exists() else None
        m7 = ROOT / "runs/v5/m7" / level / "prof"
        self.lat = pd.read_csv(m7 / "latency.csv") if (m7 / "latency.csv").exists() else None
        self.mem = pd.read_csv(m7 / "memory.csv") if (m7 / "memory.csv").exists() else None
        fl = ROOT / "runs/v5/m7" / level / "floor" / "floor.csv"     # the ONNX Runtime floor (A2.13 item 3)
        self.floor = pd.read_csv(fl) if fl.exists() else None
        gp = ROOT / "runs/v5/report" / f"gain_{level}.csv"          # the gain inside each resample (E46; scripts/v5_gain.py)
        if not gp.exists():
            raise SystemExit(f"{gp} missing: the gain over OLLA comes from scripts/v5_gain.py (E46) -> stop")
        g = pd.read_csv(gp, float_precision="round_trip")
        self.main = self.main.merge(g[["family", "gate", "se", "gain", "gain_lo", "gain_hi"]].rename(columns={"se": "_se_g"}),
                                    on=["family", "gate"], how="left", validate="one_to_one")
        if self.main.gain.isna().any() or not np.allclose(self.main.se, self.main._se_g, rtol=1e-12, atol=0):
            raise SystemExit(f"{gp} does not match main.csv (rows or SE) -> stop")
        self.main = self.main.drop(columns="_se_g")

    def row(self, f, g):
        return self.main[(self.main.family == f) & (self.main.gate == g)].iloc[0]


def finish(fig, keys, out, name, ncol=3, bottom=0.2):
    fig.legend(handles=keys, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.035), handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, bottom, 1, 1), w_pad=1.6)
    pubstyle.save(fig, os.path.join(out, name))
    plt.close(fig)


MAIN_GATES = ("always_ai", "confidence", "safety_mlp", "current_only", "trust_d256", "trust_d16")


def fig_operating(D, out, fams=("id", "mild", "hard"), tag=""):
    """F1: SE gain over OLLA against Viol_trust at the registered operating point."""
    gates = MAIN_GATES[:2] + (D.heur,) + MAIN_GATES[2:]
    # the single-factor companion compares the panels with each other, so they share the x-range
    fig, axes = plt.subplots(1, len(fams), figsize=(pubstyle.THESIS_MM * pubstyle.MM, 78 * pubstyle.MM), sharey=True,
                             sharex=bool(tag))
    for a, f in zip(np.atleast_1d(axes), fams):
        for g in gates:
            bars(a, D.row(f, g), "viol_trust", "gain", 100.0, style(g)[1])
        for g in gates:
            r = D.row(f, g)
            mark(a, r.viol_trust, 100 * r.gain, g, size=4.6, zorder=5)
        for d in DIMS:
            r = D.row(f, f"trust_d{d}")
            mark(a, r.viol_trust, 100 * r.gain, f"trust_d{d}", size=3.0, zorder=6)
        a.axvline(D.alpha, color=P["ink2"], lw=0.7, ls="--", zorder=1)
        a.axhline(0, color=P["green"], lw=0.8, ls=":", zorder=1)
        a.set_title(FNAME[f])
        a.set_xlabel(r"Viol$_{\mathrm{trust}}$")
        pubstyle.grid(a, "y")
    np.atleast_1d(axes)[0].set_ylabel("SE gain over OLLA [%]")
    pubstyle.label_panels(list(np.atleast_1d(axes)))
    # key grouped by column: references | training-free gates and the safety MLP | the recurrent family
    keys = [key(gates[0]), line_key(r"$\alpha$ (OLLA, ID val)", P["ink2"], "--"), line_key("OLLA (gain 0)", P["green"], ":", 0.8)]
    keys += [key(g) for g in gates[1:4]]
    keys += [key(g) for g in gates[4:-1]] + [key("trust_d16", label="trust state, d = 2 (light) to 128 (dark)")]
    finish(fig, keys, out, f"fig_v5_operating{tag}_{D.level}", ncol=3, bottom=0.27)


def fig_retention(D, out, fams=("id", "mild", "hard")):
    """F2: gain retention against the fallback rate at the operating point."""
    gates = ("confidence", D.heur) + MAIN_GATES[2:]
    fig, axes = plt.subplots(1, len(fams), figsize=(pubstyle.THESIS_MM * pubstyle.MM, 78 * pubstyle.MM), sharey=True)
    for a, f in zip(axes, fams):
        for g in gates:
            bars(a, D.row(f, g), "fallback", "retention", 100.0, style(g)[1])
        for g in gates:
            r = D.row(f, g)
            mark(a, r.fallback, 100 * r.retention, g, size=4.6, zorder=5)
        for d in DIMS:
            r = D.row(f, f"trust_d{d}")
            mark(a, r.fallback, 100 * r.retention, f"trust_d{d}", size=3.0, zorder=6)
        a.axhline(100, color=P["red_strong"], lw=0.7, ls="-.", zorder=1)   # dashed is alpha in every figure
        a.axhline(50, color=P["ink2"], lw=0.7, ls=":", zorder=1)
        a.set_title(FNAME[f])
        a.set_xlabel("fallback rate")
        pubstyle.grid(a, "y")
    axes[0].set_ylabel("gain retention [%]")
    pubstyle.label_panels(list(axes))
    keys = [key(g) for g in gates[:-1]] + [key("trust_d16", label="trust state, d = 2 (light) to 128 (dark)")]
    keys += [line_key("always-AI (100 %)", P["red_strong"], "-."), line_key("rule 2 threshold (50 %)", P["ink2"], ":")]
    finish(fig, keys, out, f"fig_v5_retention_{D.level}", ncol=3, bottom=0.27)


def fig_dimension(D, out):
    """F3: (a) SE and (b) Viol_trust against d on ID test; (c) the H1 shares with their one-sided 95 % bounds."""
    f = "id"
    fig = plt.figure(figsize=(pubstyle.THESIS_MM * pubstyle.MM, 112 * pubstyle.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.15))
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    h = D.h1[(D.h1.bootstrap == "tile") & (D.h1.family == f)].sort_values("d")
    for ax, col, lim, lab, ttl in ((a, "S", float(D.s["s_max"]), "S(d)", "throughput loss against the reference"),
                                   (b, "V", float(D.s["v_max"]), "V(d)", r"Viol$_{\mathrm{trust}}$ minus the reference")):
        xx = np.log2(h.d.values.astype(float))
        ax.plot(xx, h[col], color=P["blue_main"], lw=0.8, zorder=3)
        for d, xi, (_, r) in zip(h.d, xx, h.iterrows()):
            ax.plot([xi, xi], [r[col], r[col + "_q95"]], color=blue(int(d)), lw=1.6, zorder=3, solid_capstyle="butt")
            mark(ax, xi, r[col], f"trust_d{int(d)}", size=3.6, zorder=5)
        ax.axhline(lim, color=P["red_strong"], lw=0.8, ls="--", zorder=1)
        ax.axhline(0.0, color=P["ink2"], lw=0.6, zorder=1)
        ax.set_xticks(np.log2([2, 4, 8, 16, 32, 64, 128]), ["2", "4", "8", "16", "32", "64", "128"])
        ax.set_xlabel("trust-state dimension d")
        ax.set_ylabel(lab)
        ax.set_title(ttl)
        pubstyle.grid(ax, "y")
    off = {"E1": -0.12, "E2": 0.0, "E3": 0.12}
    for ep, (lab, col, m, filled) in ENDPOINT.items():
        q = h.sort_values("d")
        xx = np.log2(q.d.values.astype(float)) + off[ep]
        c.plot(xx, q[f"R_{ep}"], color=col, lw=0.6, alpha=0.7, zorder=2)
        for xi, (_, r) in zip(xx, q.iterrows()):
            c.plot([xi, xi], [r[f"R_{ep}_q05"], r[f"R_{ep}"]], color=col, lw=1.6, zorder=3, solid_capstyle="butt")
            c.plot([xi], [r[f"R_{ep}"]], marker=m, ms=3.6, color=col, mfc=col if filled else "white", mec=col, mew=0.8, zorder=5)
    c.axhline(1.0, color=P["ink"], lw=0.6, zorder=1)
    c.axhline(0.0, color=P["ink2"], lw=0.6, zorder=1)
    c.axhline(float(D.s["share_min"]), color=P["ink2"], lw=0.7, ls="--", zorder=1)
    dstar = D.s["H1"]["id"]["d_star"]
    if dstar:
        c.axvline(np.log2(dstar), color=P["ink2"], lw=0.7, ls=":", zorder=1)
    c.set_xticks(np.log2([2, 4, 8, 16, 32, 64, 128]), ["2", "4", "8", "16", "32", "64", "128"])
    c.set_xlim(0.6, 7.4)
    c.set_ylim(min(0.0, float(h[[f"R_{e}_q05" for e in ENDPOINT]].min().min()) - 0.05), 1.15)
    c.set_xlabel("trust-state dimension d")
    c.set_ylabel("share R(d)")                       # the long label ran past the axis; the caption defines R
    pubstyle.grid(c, "y")
    pubstyle.label_panels([a, b, c])
    from matplotlib.lines import Line2D
    keys = [key("trust_d16", line="-", label="trust state, d = 2 to 128"), line_key("limit 0.01 (S and V)", P["red_strong"], "--", 0.8)]
    keys += [Line2D([], [], color=col, lw=1.6, marker=m, ms=4, mfc=col if filled else "white", label=lab) for lab, col, m, filled in ENDPOINT.values()]
    keys += [line_key("bar: to the one-sided 95 % bound", P["ink"], "-", 1.6), line_key("H1 threshold R = 0.8", P["ink2"], "--"),
             line_key(f"d* = {dstar}", P["ink2"], ":")]       # plain text: the mathtext star was badly spaced
    finish(fig, keys, out, f"fig_v5_dimension_{D.level}", ncol=3, bottom=0.2)


def fig_families(D, out):
    """F4: ID, mild and hard compared for the main gates."""
    gates = ("always_ai", "always_safe", "confidence", D.heur, "safety_mlp", "current_only", "trust_d256", "trust_d16")
    fams = ("id", "mild", "hard")
    fig, axes = plt.subplots(1, 3, figsize=(pubstyle.THESIS_MM * pubstyle.MM, 80 * pubstyle.MM))
    for a, (col, lab, sc) in zip(axes, (("gain", "SE gain over OLLA [%]", 100), ("viol_trust", r"Viol$_{\mathrm{trust}}$", 1),
                                        ("retention", "gain retention [%]", 100))):
        for j, g in enumerate(gates):
            if col == "viol_trust" and g == "always_safe":
                continue
            xs = np.arange(3) + (j - (len(gates) - 1) / 2) * 0.09
            rows = [D.row(f, g) for f in fams]
            c = style(g)[1]
            a.plot(xs, [sc * r[col] for r in rows], color=c, lw=0.5, alpha=0.6, zorder=2)
            for xi, r in zip(xs, rows):
                if pd.notna(r.get(col + "_lo")):
                    a.plot([xi, xi], [sc * r[col + "_lo"], sc * r[col + "_hi"]], color=c, lw=0.8, zorder=3)
                mark(a, xi, sc * r[col], g, size=3.8, zorder=5)
        if col == "viol_trust":
            a.axhline(D.alpha, color=P["ink2"], lw=0.7, ls="--", zorder=1)
        a.set_xticks(range(3), [{"id": "ID", "mild": "mild", "hard": "hard"}[f] for f in fams])   # short: the long names overlap
        a.set_ylabel(lab)
        pubstyle.grid(a, "y")
    pubstyle.label_panels(list(axes))
    # key grouped by column: references | training-free gates and the safety MLP | the recurrent family
    keys = [key(g) for g in gates[:2]] + [line_key(r"$\alpha$", P["ink2"], "--")] + [key(g) for g in gates[2:]]
    finish(fig, keys, out, f"fig_v5_families_{D.level}", ncol=3, bottom=0.24)


def fig_sweep(D, out, fams=("id", "mild", "hard")):
    """F5: the closed-loop risk-coverage curve over the 15 quantile candidates (descriptive)."""
    if D.sweep is None:
        print(f"[fig] no sweep_{D.level}.csv: F5 skipped")
        return
    fig, axes = plt.subplots(1, len(fams), figsize=(pubstyle.THESIS_MM * pubstyle.MM, 78 * pubstyle.MM), sharey=True)
    for a, f in zip(axes, fams):
        s = D.sweep[D.sweep.family == f]
        for g in ("current_only", "trust_d256", "trust_d16"):
            q = s[(s.gate == g) & (s.point.str.startswith("q"))].sort_values("coverage")
            c = style(g)[1]
            a.plot(q.coverage, q.risk, color=c, lw=0.9, zorder=3)
            a.errorbar(q.coverage, q.risk, xerr=[q.coverage - q.coverage_lo, q.coverage_hi - q.coverage],
                       yerr=[q.risk - q.risk_lo, q.risk_hi - q.risk], fmt="none", ecolor=c, elinewidth=0.5, capsize=0, zorder=2)
            for _, r in q.iterrows():
                mark(a, r.coverage, r.risk, g, size=2.6, zorder=4)
            o = s[(s.gate == g) & (s.point == "op")].iloc[0]
            a.plot([o.coverage], [o.risk], marker="*", ms=11, color=c, mec=P["ink"], mew=0.6, zorder=6)   # larger, dark edge
        ai = s[s.gate == "always_ai"].iloc[0]
        a.errorbar([1.0], [ai.risk], yerr=[[ai.risk - ai.risk_lo], [ai.risk_hi - ai.risk]], fmt="none", ecolor=style("always_ai")[1],
                   elinewidth=0.8, capsize=0, zorder=3)
        mark(a, 1.0, ai.risk, "always_ai", size=4.6, zorder=5)
        a.axhline(D.alpha, color=P["ink2"], lw=0.7, ls="--", zorder=1)
        a.axvspan(0.5, 1.0, color=P["grid"], alpha=0.35, lw=0, zorder=0)
        a.set_title(FNAME[f])
        a.set_xlabel("coverage (trust rate)")
        a.set_xlim(0.0, 1.03)
        pubstyle.grid(a, "y")
    axes[0].set_ylabel(r"risk (Viol$_{\mathrm{trust}}$)")
    pubstyle.label_panels(list(axes))
    from matplotlib.lines import Line2D
    keys = [key(g, line="-", size=3) for g in ("trust_d16", "trust_d256", "current_only")] + [key("always_ai")]
    keys += [Line2D([], [], ls="none", marker="*", ms=10, color=P["ink2"], mec=P["ink"], mew=0.6, label="registered operating point"),
             line_key(r"$\alpha$", P["ink2"], "--"), Line2D([], [], color=P["grid"], lw=6, alpha=0.6, label="E2 range (coverage 0.5 to 1)")]
    finish(fig, keys, out, f"fig_v5_sweep_{D.level}", ncol=4, bottom=0.25)


def fig_reliability(D, out, fams=("id", "mild", "hard", "f_cqi")):
    """F6: reliability diagrams of the violation head on the gate's own closed loop at its operating point (set a).
    The CQI-shift panel was added on 2026-11-15 (V5 log 105): the calibration argument of the thesis rests on that
    family, and its bins are in the same registered file as the other three."""
    # 56 mm high: with four panels across the text width the axes are then about square, as a diagonal reference asks
    fig, axes = plt.subplots(1, len(fams), figsize=(pubstyle.THESIS_MM * pubstyle.MM, 56 * pubstyle.MM), sharey=True, sharex=True)
    for a, f in zip(axes, fams):
        for g in ("current_only", "trust_d256", "trust_d16"):
            for cs, ls, filled in (("a", "-", True), ("ts_a", ":", False)):
                r = D.rel[(D.rel.family == f) & (D.rel.gate == g) & (D.rel.set == cs) & (D.rel.n > 0)].sort_values("bin")
                pm, ym = r.p_sum / r.n, r.y_sum / r.n
                c = style(g)[1]
                a.plot(pm, ym, color=c, lw=0.9, ls=ls, marker=style(g)[2], ms=2.8, mfc=c if filled else "white", mec=c, zorder=3)
        a.plot([0, 1], [0, 1], color=P["ink2"], lw=0.6, zorder=1)
        a.set_title(FNAME[f])
        a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        pubstyle.grid(a, "y")
    axes[0].set_ylabel("observed violation rate")
    for a in axes:                                    # one label per panel: a single label is off-centre with four panels
        a.set_xlabel("predicted probability")
    pubstyle.label_panels(list(axes))
    keys = [key(g, line="-", size=3) for g in ("trust_d16", "trust_d256", "current_only")]
    keys += [line_key("before temperature scaling", P["ink"], "-"), line_key("after (T fitted on ID val)", P["ink"], ":"),
             line_key("perfect calibration", P["ink2"], "-", 0.6)]
    finish(fig, keys, out, f"fig_v5_reliability_{D.level}", ncol=3, bottom=0.27)


def fig_latency(D, out):
    """part 3: median T_gate per call against d (GPU CUDA-event time, CPU one thread), in µs as Table 10.1; the p95 and
    p99 lie within a few per cent of the median and are given in the table."""
    if D.lat is None:
        print(f"[fig] no latency table for {D.level}: latency skipped")
        return
    t = D.lat[(D.lat.quantity == "T_gate")]
    us = 1000.0                                                      # the latency records are in ms
    fig, axes = plt.subplots(1, 2, figsize=(pubstyle.THESIS_MM * pubstyle.MM, 76 * pubstyle.MM), sharey=True)
    for a, (dev, clock, title) in zip(axes, (("cuda", "event", "GPU (RTX 5090), CUDA-event time"), ("cpu", "wall", "CPU, one thread"))):
        s = t[(t.device == dev) & (t.clock == clock)].set_index("gate")
        x = [d for d in DIMS if f"trust_d{d}" in s.index]
        a.plot(np.log2(x), [us * s.loc[f"trust_d{d}", "median"] for d in x], marker="o", ms=3, lw=1.0, color="#072C58",
               label="trust state")
        for g, ls in (("trust_d256", "-"), ("current_only", "-."), ("safety_mlp", ":"), ("confidence", "--")):
            if g in s.index:
                a.axhline(us * s.loc[g, "median"], color=style(g)[1], lw=0.8, ls=ls)
        for y, ls in ((0.5, "-."), (5.0, (0, (4, 2, 1, 2)))):
            a.axhline(us * y, color=P["green"], lw=0.8, ls=ls)
        a.set_yscale("log")
        pubstyle.plain_log(a, "y")
        a.set_xticks(np.log2([2, 4, 8, 16, 32, 64, 128]), ["2", "4", "8", "16", "32", "64", "128"])
        a.set_xlabel("trust-state dimension d")
        a.set_title(title)
        pubstyle.grid(a, "y")
    axes[0].set_ylabel("T$_{\\mathrm{gate}}$ per call [µs]")
    pubstyle.label_panels(list(axes))
    keys = [line_key("trust state (median)", "#072C58", "-", 1.0)]
    keys += [line_key(style(g)[0] + " (median)", style(g)[1], ls, 0.8) for g, ls in
             (("trust_d256", "-"), ("current_only", "-."), ("safety_mlp", ":"), ("confidence", "--"))]
    keys += [line_key("0.5 ms PDSCH slot", P["green"], "-.", 0.8), line_key("5 ms transmission opportunity", P["green"], (0, (4, 2, 1, 2)), 0.8)]
    finish(fig, keys, out, f"fig_v5_latency_{D.level}", ncol=3, bottom=0.27)


def fig_cost(D, out, fams=("id", "mild", "hard")):
    """part 3 (A2.14; V5 log 38.3 item 5: "accuracy with intervals from main.csv, cost from items 2 and 3"): Viol_trust
    (top) and gain retention (bottom) at the operating point on ID, mild and hard test against T_gate per call on one CPU
    thread: the gate's marker at the PyTorch call (item 2), a cross at the ONNX Runtime floor of the same gate (item 3),
    joined by a thin line; the trust-state sizes joined in order of d; bars (95 % intervals) on every gate, of the
    trust-state sizes on d = 16 only."""
    if D.lat is None or D.floor is None:
        print(f"[fig] no latency or floor table for {D.level}: cost skipped")
        return
    t = D.lat[(D.lat.quantity == "T_gate") & (D.lat.device == "cpu") & (D.lat.clock == "wall")].set_index("gate").copy()
    fl = D.floor[D.floor.quantity == "T_floor_call"].set_index("gate").copy()
    t["median"], fl["median"] = 1000.0 * t["median"], 1000.0 * fl["median"]   # ms -> µs, the unit of Table 10.1
    gates = [g for g in ("confidence", D.heur, "safety_mlp", "current_only", "trust_d256") if g in t.index]
    dims = [d for d in DIMS if f"trust_d{d}" in t.index]
    fig, axes = plt.subplots(2, len(fams), figsize=(pubstyle.THESIS_MM * pubstyle.MM, 112 * pubstyle.MM), sharex=True, sharey="row")
    for j, f in enumerate(fams):
        for i, (col, lab, sc) in enumerate((("viol_trust", r"Viol$_{\mathrm{trust}}$", 1), ("retention", "gain retention [%]", 100))):
            a = axes[i, j]
            xs = [t.loc[f"trust_d{d}", "median"] for d in dims]
            rows = [D.row(f, f"trust_d{d}") for d in dims]
            a.plot(xs, [sc * r[col] for r in rows], color=P["blue_main"], lw=0.6, alpha=0.7, zorder=2)
            for d, xx, r in zip(dims, xs, rows):
                y = sc * r[col]
                if f"trust_d{d}" in fl.index:                        # the floor of the same gate, same accuracy
                    xf = fl.loc[f"trust_d{d}", "median"]
                    a.plot([xf, xx], [y, y], color=blue(d), lw=0.4, alpha=0.6, zorder=2)
                    a.plot([xf], [y], ls="none", marker="x", ms=3.0, color=blue(d), mew=0.8, zorder=4)   # the floor: a cross
                if d == 16:
                    a.plot([xx, xx], [sc * r[col + "_lo"], sc * r[col + "_hi"]], color=blue(d), lw=0.8, zorder=3)
                mark(a, xx, y, f"trust_d{d}", size=3.4, zorder=5)
            for g in gates:
                r = D.row(f, g)
                xx, y = t.loc[g, "median"], sc * r[col]
                c, m = style(g)[1], style(g)[2]
                if g in fl.index:
                    xf = fl.loc[g, "median"]
                    a.plot([xf, xx], [y, y], color=c, lw=0.4, alpha=0.6, zorder=2)
                    a.plot([xf], [y], ls="none", marker="x", ms=3.0, color=c, mew=0.8, zorder=4)
                a.plot([xx, xx], [sc * r[col + "_lo"], sc * r[col + "_hi"]], color=c, lw=0.8, zorder=3)
                mark(a, xx, y, g, size=4.2, zorder=5)
            ai = D.row(f, "always_ai")
            a.axhline(sc * ai[col], color=P["red_strong"], lw=0.7, ls="-.", zorder=1)
            if col == "viol_trust":
                a.axhline(D.alpha, color=P["ink2"], lw=0.7, ls="--", zorder=1)   # dashed is alpha in every figure
                a.set_title(FNAME[f])
            a.set_xscale("log")
            pubstyle.plain_log(a, "x")
            if i == 1:
                a.set_xlabel("T$_{\\mathrm{gate}}$, one CPU thread [µs]")
            if j == 0:
                a.set_ylabel(lab)
            pubstyle.grid(a, "y")
    pubstyle.label_panels(list(axes.flat))
    from matplotlib.lines import Line2D
    # key grouped by column, with the floor marker and its joining line
    keys = [key(g) for g in gates[:3]] + [key(g) for g in gates[3:]]
    keys += [key("trust_d16", label="trust state, d = 2 (light) to 128 (dark)")]
    keys += [Line2D([], [], color=P["ink2"], ls="-", lw=0.4, marker="x", ms=3.0, mew=0.8, label="ONNX Runtime floor of a learned gate"),
             line_key(r"$\alpha$", P["ink2"], "--"), line_key("always-AI", P["red_strong"], "-.")]
    finish(fig, keys, out, f"fig_v5_cost_{D.level}", ncol=3, bottom=0.2)


FIGS = {"operating": fig_operating, "retention": fig_retention, "dimension": fig_dimension, "families": fig_families,
        "sweep": fig_sweep, "reliability": fig_reliability, "latency": fig_latency, "cost": fig_cost}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L2")
    ap.add_argument("--figs", default=",".join(FIGS))
    ap.add_argument("--out", default=str(ROOT / "runs/v5/report/figures"))
    args = ap.parse_args(argv)
    D = Data(args.level)
    for name in args.figs.split(","):
        FIGS[name](D, args.out)
        if name == "operating":
            fig_operating(D, args.out, fams=("f_delay", "f_cqi", "f_mobility", "f_load"), tag="_single")
    return 0


if __name__ == "__main__":
    sys.exit(main())
