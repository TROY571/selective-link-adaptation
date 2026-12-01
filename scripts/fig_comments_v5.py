#!/usr/bin/env python
"""Figures of the thesis added on 2026-11-30 and 2026-12-01 (V5 log 113), from committed
records only. Nothing here computes a new result: every plotted value is a value of a record of the study.

  proposers   gain over OLLA against the violation rate of the executed actions for all 15 proposer candidates of each
              level on the ID, hard-shift and delay-shift test splits, with the selected checkpoint, the candidate of
              lowest validation loss (the candidate of the post hoc paired comparison, thesis Table B.1), the gated system
              (trust state, d = 16) and OLLA (runs/v5/m3/test/proposers_test.csv;
              runs/v5/posthoc/ungated_paired/paired_<L>.csv/.json; runs/v5/analysis/<L>/main.csv)
  deployment  a summary for deployment, level 2: (a) gain over OLLA and (b) conditional violation rate on the seven test
              families at the frozen in-distribution thresholds, (c) the time per transmission opportunity on one CPU
              thread by stage, (d) the time of a gate call per link against the number of links per call
              (runs/v5/report/gain_L2.csv; runs/v5/analysis/L2/main.csv, ub.csv, summary.json;
              runs/v5/m7/L2/e2e/e2e.csv; runs/v5/m7/L2/batch/batch.csv)
  scene       the Munich scene with the serving sites of the seven network drops, the 18 interferers of drop D0, the area
              where an episode may start, and the starts of the ID episodes of the confirmatory data set by split
              (runs/v5/report/scene_map_inputs.json, extracted by --extract-scene; runs/v5/data/episodes.csv)
  ablation    the input ablations of plan Section 9.7 at level 2 as a forest plot: change of E1, E2 and E3 when a channel
              group is removed, against the full trust state of the same d (runs/v5/analysis/L2/abl.csv); the same values
              and sign convention as the generated table (scripts/v5_tables.py, "ablation"), which the thesis prints in
              Appendix B as Table B.2
  h4          the H4 test as a forest plot: difference of the loss advantage of the trust state (d = 16) and of each
              competitor with its 95 % interval and the deciding one-sided bound, both levels, and the number of learned
              gates for which H4 holds (runs/v5/analysis/<L>/h4.csv, summary.json); the values of the table it replaces
              (scripts/v5_tables.py, "h4"), including its check against the verdicts of summary.json

House style of scripts/plot_v5.py: thesis width 150 mm, 9 pt base, colour + marker dual encoding, every mean with its
two-sided 95 % interval where the record has one, keys below the panels; every figure goes through the pubstyle QA audits
(panel alignment, 5 pt glyph floor, collisions).
Revised on 2026-12-01 (V5 log 115): a neutral lambda ramp in
the proposers figure (the orange one fell below the colour-vision floor against OLLA's green), ink instead of teal for the
box of the lowest-validation-loss candidate, one marker per split in the scene map, a marker of its own for d = 64 and
named reference lines in the deployment summary, an axis label on both rows of the ablation plot, and the same day
the lambda intervals without transparency, the H4 plot's axis labelled with its unit on both
rows, and the log axes of the deployment summary's panel (d) named.
  python scripts/fig_comments_v5.py [--figs proposers,deployment,scene,ablation,h4] [--out runs/v5/report/figures]
  python scripts/fig_comments_v5.py --extract-scene      # once: writes runs/v5/report/scene_map_inputs.json
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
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
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch  # noqa: E402

FAMS = ("id", "mild", "hard", "f_delay", "f_cqi", "f_mobility", "f_load")
FSHORT = {"id": "ID", "mild": "mild", "hard": "hard", "f_delay": "delay", "f_cqi": "CQI", "f_mobility": "mobility",
          "f_load": "load"}
# the proposer's weight on the BLER excess: from careful (10) to aggressive (0.1); an ordinal neutral ramp, darker = more
# aggressive, and one marker per value (dual encoding). Neutral, so that colour is left to the gated system (blue) and
# OLLA (green), as usual for the many baselines of a comparison. The ramp passes a palette validator's
# ordinal checks (monotone lightness, adjacent steps >= 0.06, light end 2.02:1 on the
# validator's surface #fcfcfb and 2.07:1 on white, one hue), and every step stays apart from OLLA's green and the gate's blue (all pairs: worst
# Delta E 11.4 under protanopia or deuteranopia, 18.2 in normal vision). Its lightness skips the band of the gate's blue,
# so the two careful values are light and the three others dark. The orange ramp used until 2026-12-01 fell below the
# colour-vision floor against OLLA's green (Delta E 4.1 to 5.4; V5 log 115).
LAMBDAS = (10.0, 3.0, 1.0, 0.3, 0.1)
LAM_COL = {10.0: "#B4B4B4", 3.0: "#9E9E9E", 1.0: "#4D4D4D", 0.3: "#383838", 0.1: "#242424"}
LAM_MK = {10.0: "^", 3.0: "v", 1.0: "o", 0.3: "s", 0.1: "D"}
GATED = pubstyle.TRUST_BLUE[16]
RULE = pubstyle.ROLE["heuristic_excess"][1]                 # the rules' grey of every other thesis figure, drawn hollow
LEARNED = ("trust_d", "current_only", "safety_mlp")          # the learned gates of the H4 count (scripts/v5_tables.py)
SCENE_SRC = ROOT / "runs/routes/m2_munich_v3s_final/routes_viewer.json"
SCENE_IN = ROOT / "runs/v5/report/scene_map_inputs.json"
SMALL = plt.rcParams["legend.fontsize"]


def lam_label(x):
    return f"λ$_{{prop}}$ = {x:g}"


# ------------------------------------------------------------------------------------------------------------ proposers
def fig_proposers(out):
    """gain over OLLA against the violation rate of the executed actions, 15 candidates per level, ID, hard and delay."""
    prop = pd.read_csv(ROOT / "runs/v5/m3/test/proposers_test.csv", float_precision="round_trip")
    levels = ("L2", "L1")
    fams = ("id", "hard", "f_delay")
    fam_name = {"id": "ID", "hard": "hard shift", "f_delay": "delay shift"}
    fig, axes = plt.subplots(2, 3, figsize=(pubstyle.THESIS_MM * pubstyle.MM, 112 * pubstyle.MM), sharex=True)
    for i, L in enumerate(levels):
        pj = json.load(open(ROOT / f"runs/v5/posthoc/ungated_paired/paired_{L}.json"))
        cand = pj["candidate"]["name"]
        paired = pd.read_csv(ROOT / f"runs/v5/posthoc/ungated_paired/paired_{L}.csv", float_precision="round_trip")
        main = pd.read_csv(ROOT / f"runs/v5/analysis/{L}/main.csv", float_precision="round_trip")
        for j, f in enumerate(fams):
            a = axes[i, j]
            q = prop[(prop.level == L) & (prop.family == f)]
            if len(q) != 15 or q.selected.sum() != 1 or (q.candidate == cand).sum() != 1:
                raise SystemExit(f"{L} {f}: expected 15 candidates, one selected and the paired candidate {cand} -> stop")
            for _, r in q.iterrows():
                lam = float(r["lambda"])
                x, y = r.viol_exec, 100 * r.gain
                # intervals in the ramp's own shade, without transparency: at alpha 0.7 the two light steps fell below the
                # ramp's 2:1 floor on white (1.62:1 and 1.92:1; V5 log 115)
                a.plot([r.viol_exec_lo, r.viol_exec_hi], [y, y], color=LAM_COL[lam], lw=0.5, zorder=2)
                a.plot([x, x], [100 * r.gain_lo, 100 * r.gain_hi], color=LAM_COL[lam], lw=0.5, zorder=2)
                # a white ring separates overlapping marks; the selected checkpoint and the candidate of
                # lowest validation loss are drawn above their neighbours, so the ringed mark is theirs
                a.plot([x], [y], ls="none", marker=LAM_MK[lam], ms=4.4, mfc=LAM_COL[lam], mec="white", mew=0.5,
                       zorder=4.6 if (bool(r.selected) or r.candidate == cand) else 4)
                if bool(r.selected):
                    a.plot([x], [y], ls="none", marker="o", ms=9.5, mfc="none", mec=P["ink"], mew=0.9, zorder=5)
                if r.candidate == cand:                        # ink like the ring: both mark a candidate, neither is a series
                    a.plot([x], [y], ls="none", marker="s", ms=9.0, mfc="none", mec=P["ink"], mew=1.1, zorder=5)
            # the gated system (trust state, d = 16, primary threshold) from the paired comparison's own record
            g = paired[paired.family == f].iloc[0]
            gx, gy = g.gated_viol_exec, 100 * g.gated_gain
            a.plot([g.gated_viol_exec_lo, g.gated_viol_exec_hi], [gy, gy], color=GATED, lw=0.9, zorder=3)
            a.plot([gx, gx], [100 * g.gated_gain_lo, 100 * g.gated_gain_hi], color=GATED, lw=0.9, zorder=3)
            a.plot([gx], [gy], ls="none", marker="o", ms=5.2, mfc=GATED, mec="white", mew=0.6, zorder=6)
            if L == "L2" and f == "id":                       # the gate's effect on the selected proposer, in one arrow
                s = q[q.selected].iloc[0]
                # below the cluster, from the selected checkpoint to the gated system: same gain, half the violation rate
                a.add_patch(FancyArrowPatch((s.viol_exec - 0.010, 100 * s.gain - 1.0), (gx + 0.010, gy - 0.8),
                                            connectionstyle="arc3,rad=-0.40", arrowstyle="-|>", mutation_scale=7,
                                            color=P["ink2"], lw=0.8, zorder=7))
                a.text(0.258, 18.7, "gate", ha="center", va="top", color=P["ink2"], fontsize=SMALL)  # between grid lines
            # OLLA: gain 0 at its own violation rate
            o = main[(main.family == f) & (main.gate == "always_safe")].iloc[0]
            a.plot([o.viol_exec_lo, o.viol_exec_hi], [0, 0], color=P["green"], lw=0.9, zorder=3)
            a.plot([o.viol_exec], [0], ls="none", marker="s", ms=4.4, mfc=P["green"], mec="white", mew=0.5, zorder=6)
            a.axhline(0, color=P["ink2"], lw=0.5, zorder=1)
            a.set_title(f"level {L[1]}, {fam_name[f]}")
            if i == 1 and j == 1:                             # one x label, centred under the three columns
                a.set_xlabel("violation rate of the executed actions")
            if j == 0:
                a.set_ylabel("SE gain over OLLA [%]")
            pubstyle.grid(a, "y")
            pubstyle.grid(a, "x")
    for a in axes.flat:
        a.set_xlim(0.0, 0.53)              # every interval inside the axes (upper ends up to 0.519, level 1, hard shift)
        a.set_xticks([0.0, 0.2, 0.4])
    pubstyle.label_panels(list(axes.flat))
    keys = [Line2D([], [], ls="none", marker=LAM_MK[x], ms=4.4, mfc=LAM_COL[x], mec="white", mew=0.5, label=lam_label(x))
            for x in LAMBDAS]
    keys += [Line2D([], [], ls="none", marker="o", ms=8.0, mfc="none", mec=P["ink"], mew=0.9, label="selected checkpoint"),
             Line2D([], [], ls="none", marker="s", ms=7.5, mfc="none", mec=P["ink"], mew=1.1, label="lowest validation loss"),
             Line2D([], [], ls="-", lw=0.9, marker="o", ms=5.2, color=GATED, mfc=GATED, mec="white", mew=0.6,
                    label="gated system (trust state, d = 16)"),
             Line2D([], [], ls="-", lw=0.9, marker="s", ms=4.4, color=P["green"], mfc=P["green"], mec="white", mew=0.5,
                    label="OLLA")]
    fig.legend(handles=keys, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.005), handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.125, 1, 1), w_pad=0.9, h_pad=0.8)
    pubstyle.save(fig, os.path.join(out, "fig_v5_proposers"))
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------- deployment
def fig_deployment(out):
    """level 2: gain and conditional violation rate per family, time per opportunity, time per link in batched calls."""
    L = "L2"
    main = pd.read_csv(ROOT / f"runs/v5/analysis/{L}/main.csv", float_precision="round_trip")
    gain = pd.read_csv(ROOT / f"runs/v5/report/gain_{L}.csv", float_precision="round_trip")
    ub = pd.read_csv(ROOT / f"runs/v5/analysis/{L}/ub.csv", float_precision="round_trip")
    summ = json.load(open(ROOT / f"runs/v5/analysis/{L}/summary.json"))
    alpha = float(summ["alpha"])
    heur = summ["H4"]["competitors"][1]                      # the heuristic rule chosen on validation (MCS excess at level 2)
    if heur != "heuristic_excess":
        raise SystemExit(f"the rule chosen on validation is {heur}, not the MCS-excess rule -> stop")
    e2e = pd.read_csv(ROOT / f"runs/v5/m7/{L}/e2e/e2e.csv", float_precision="round_trip")
    bat = pd.read_csv(ROOT / f"runs/v5/m7/{L}/batch/batch.csv", float_precision="round_trip")

    fig = plt.figure(figsize=(pubstyle.THESIS_MM * pubstyle.MM, 132 * pubstyle.MM))
    gs = fig.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 0.95), hspace=0.62, wspace=0.28)
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, :], sharex=a)
    c = fig.add_subplot(gs[2, 0])
    d = fig.add_subplot(gs[2, 1])
    xs = np.arange(len(FAMS))
    series = (("always_ai", "always-AI", P["red_strong"], "s", -0.24, True),
              ("trust_d16", "trust state, d = 16", GATED, "o", -0.08, True),
              ("trust_d16_ub", "trust state, d = 16, upper-bound rule", GATED, "o", 0.08, False),
              (heur, "rule: MCS excess", RULE, "<", 0.24, False))
    for g, lab, col, mk, dx, filled in series:
        for k, f in enumerate(FAMS):
            if g == "trust_d16_ub":
                # (a) the upper-bound rule's gain: point estimate only (the gain record holds no resampled interval for
                # this rule, and a gain interval is taken only from code that holds the resamples)
                r = ub[(ub.family == f) & (ub.gate == "trust_d16")].iloc[0]
                olla = gain[(gain.family == f) & (gain.gate == "always_safe")].iloc[0].se
                prim = gain[(gain.family == f) & (gain.gate == "trust_d16")].iloc[0]
                if abs(r.primary_se / olla - 1 - prim.gain) > 1e-9:
                    raise SystemExit(f"{f}: the primary gain of ub.csv and gain_L2.csv differ -> stop")
                a.plot([xs[k] + dx], [100 * (r.ub_se / olla - 1)], ls="none", marker=mk, ms=4.6, mfc="white", mec=col,
                       mew=0.9, zorder=4)
                y, lo, hi = r.ub_viol_trust, r.ub_viol_trust_lo, r.ub_viol_trust_hi
            else:
                r = gain[(gain.family == f) & (gain.gate == g)].iloc[0]     # (a) gain over OLLA, resampled
                yy, lo, hi = 100 * r.gain, 100 * r.gain_lo, 100 * r.gain_hi
                a.plot([xs[k] + dx] * 2, [lo, hi], color=col, lw=0.8, zorder=3)
                a.plot([xs[k] + dx], [yy], ls="none", marker=mk, ms=4.6, mfc=col if filled else "white", mec=col,
                       mew=0.9, zorder=4)
                r = main[(main.family == f) & (main.gate == g)].iloc[0]     # (b) conditional violation rate
                y, lo, hi = r.viol_trust, r.viol_trust_lo, r.viol_trust_hi
            b.plot([xs[k] + dx] * 2, [lo, hi], color=col, lw=0.8, zorder=3)
            b.plot([xs[k] + dx], [y], ls="none", marker=mk, ms=4.6, mfc=col if filled else "white", mec=col, mew=0.9, zorder=4)
    for k, f in enumerate(FAMS):                              # OLLA's own violation rate, the reference of (b)
        o = main[(main.family == f) & (main.gate == "always_safe")].iloc[0]
        b.plot([xs[k] - 0.38, xs[k] + 0.38], [o.viol_exec] * 2, color=P["green"], lw=1.1, zorder=2)
    a.axhline(0, color=P["green"], lw=1.1, zorder=1)
    b.axhline(alpha, color=P["ink2"], lw=0.7, ls="--", zorder=1)
    a.set_ylabel("SE gain over\nOLLA [%]")                   # two lines: the panel is shorter than the one-line label
    b.set_ylabel("Viol$_{trust}$")
    b.set_xticks(xs)
    b.set_xticklabels([FSHORT[f] for f in FAMS])
    plt.setp(a.get_xticklabels(), visible=False)
    a.set_xlim(-0.55, len(FAMS) - 0.45)
    a.set_title("gain on the seven test families")
    b.set_title("conditional violation rate of the trusted proposals")
    pubstyle.grid(a, "y")
    pubstyle.grid(b, "y")
    keys = [Line2D([], [], ls="-", lw=0.8, marker=mk, ms=4.6, color=col, mfc=col if filled else "white", mec=col, mew=0.9, label=lab)
            for _, lab, col, mk, _, filled in series]
    keys += [Line2D([], [], color=P["green"], lw=1.1, label="OLLA"), Line2D([], [], color=P["ink2"], lw=0.7, ls="--", label="α")]

    # (c) time per transmission opportunity on one CPU thread with the trust state (d = 16), median of five roll-outs: one
    # bar per stage and one for the whole path, named with their values next to the bars (identity by position, not by
    # colour, so no key is needed); the two vertical lines are named in the panel, since the key's dashed line is α of (b)
    # (dashed: a slot, dotted: the interval to the next opportunity); the proposer's bar takes always-AI's red
    t = e2e[(e2e.gate == "trust_d16") & (e2e.device == "cpu")].set_index("quantity")["median"]
    stages = (("T_feat", "features", P["neutral_mid"]), ("T_prop", "proposer", P["red_strong"]), ("T_gate", "gate", GATED),
              ("T_safe", "OLLA update", P["green"]))
    total = sum(t[q] for q, _, _ in stages)
    if abs(total - t["T_e2e_with_fallback"]) > 2e-3:
        raise SystemExit(f"the stages add up to {total:.4f} ms, not to T_e2e_with_fallback {t['T_e2e_with_fallback']:.4f} -> stop")
    rows = list(stages) + [("T_e2e_with_fallback", "whole path", P["neutral_black"])]
    ys = np.arange(len(rows))[::-1]
    for y, (q, lab, col) in zip(ys, rows):
        c.barh([y], [t[q]], height=0.62, color=col, edgecolor="none", zorder=3)
        # one column of names and values right of the longest bar and left of the dotted 5 ms line
        c.text(1.85, y, f"{lab}: {t[q]:.3f} ms", ha="left", va="center", color=P["ink"], fontsize=SMALL)
    c.set_yticks([])
    c.spines["left"].set_visible(False)
    c.axvline(0.5, color=P["ink2"], lw=0.7, ls="--", zorder=2)
    c.axvline(5.0, color=P["ink2"], lw=0.7, ls=":", zorder=2)
    c.set_xlim(0, 5.4)
    c.set_ylim(-0.6, len(rows) + 0.15)                      # one free row above the bars for the names of the two lines
    c.annotate("slot", (0.5, len(rows) - 0.25), xytext=(2, 0), textcoords="offset points", ha="left", va="center",
               fontsize=SMALL, color=P["ink2"])
    c.annotate("next opportunity", (5.0, len(rows) - 0.25), xytext=(-2, 0), textcoords="offset points", ha="right",
               va="center", fontsize=SMALL, color=P["ink2"])
    c.set_xlabel("time, one CPU thread [ms]")
    c.set_title("time per transmission opportunity")   # no grid: the values stand next to the bars

    # (d) time of a gate call per link against the links per call, one CPU thread; the trust state with d = 16 keeps its
    # key from (a) and (b), the other three gates join the figure's key
    for g, lab, col, mk in (("current_only", "no-memory gate", P["teal"], "D"), ("trust_d16", None, GATED, "o"),
                            ("trust_d64", "trust state, d = 64", pubstyle.TRUST_BLUE[64], "v"),   # not by colour alone
                            ("trust_d256", "256-d reference", P["neutral_black"], "s")):
        r = bat[(bat.gate == g) & (bat.device == "cpu")].sort_values("batch")
        if list(r.batch) != [1, 8, 64, 500]:
            raise SystemExit(f"{g}: batch sizes {list(r.batch)} -> stop")
        d.plot(r.batch, r.us_per_link, color=col, lw=0.9, marker=mk, ms=4.0, mfc=col, mec="white", mew=0.4, zorder=3)
        if lab:
            keys.append(Line2D([], [], color=col, lw=0.9, marker=mk, ms=4.0, mfc=col, mec="white", mew=0.4, label=lab))
    d.set_xscale("log")
    d.set_yscale("log")
    pubstyle.plain_log(d, "both")
    d.set_xlabel("links per call")
    d.set_ylabel("time per link [µs]")
    d.set_title("batched gate calls (log axes)")      # a log scale is named
    pubstyle.grid(d, "y")
    pubstyle.label_panels([a, b, c, d])
    fig.legend(handles=keys, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005), handletextpad=0.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.96, bottom=0.215)
    pubstyle.save(fig, os.path.join(out, "fig_v5_deployment_L2"))
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------- scene
def extract_scene():
    """Keep from the route inspection of the development data set only what depends on configuration keys that the
    confirmatory data set shares (scene, drop layout, radio-map settings, start window of the ID family): the background
    raster, the sites of the seven drops with their interferers, and the area where an episode may start."""
    raw = open(SCENE_SRC, "rb").read()
    v = json.loads(raw)
    keep = {"source": str(SCENE_SRC.relative_to(ROOT)).replace(os.sep, "/"),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "note": ("written by scripts/inspect_routes.py on the development data set m2_munich_v3s_final; configs/data/"
                     "m2_munich_v3s.yaml and m2_munich_v5.yaml differ only in name, seed, split salt, routes file and the four "
                     "single-factor families, and the radio-map cache key holds no seed; fig_comments_v5.py checks the "
                     "confirmatory starts against these sites before drawing"),
            "bg_png": v["bg_png"], "bg_extent": v["bg_extent"], "drops": v["drops"], "usable": v["usable"], "view": v["view"]}
    with open(SCENE_IN, "w", newline="\n", encoding="utf-8") as fh:
        json.dump(keep, fh)
    print(f"-> {SCENE_IN} ({SCENE_IN.stat().st_size / 1e3:.0f} kB) from {SCENE_SRC.name}, sha256 {keep['source_sha256'][:12]}")


def fig_scene(out):
    """(a) serving sites of the seven drops, the 18 interferers of drop D0 and the area where an episode may start;
    (b) the starts of the confirmatory ID episodes by split, on the same map."""
    import matplotlib.image as mpimg
    v = json.load(open(SCENE_IN))
    rgba = np.flipud(mpimg.imread(io.BytesIO(base64.b64decode(v["bg_png"])), format="png"))   # stored top-down
    img = (rgba[..., :3] * 255).round().astype(np.int32) if rgba.dtype != np.uint8 else rgba[..., :3].astype(np.int32)
    levels = np.array([[40, 40, 46], [120, 120, 128], [205, 210, 214], [236, 232, 222]], np.int32)  # inspect_routes levels
    lvl = np.abs(img[..., None, :] - levels[None, None]).sum(-1).argmin(-1)
    light = np.array([[156, 156, 156], [224, 224, 224], [243, 243, 243], [255, 255, 255]], np.uint8)[lvl]
    ext = v["bg_extent"]
    drops = {int(dd["site"]): dd for dd in v["drops"]}
    usable = np.asarray(v["usable"], float)

    # (1) the stored sites must be the confirmatory ones: every serving site and every interferer equal, within the stored
    # rounding to 0.1 m, to the single definition per site in the route-planning logs of the confirmatory data set
    import glob
    import re
    pat = re.compile(r"\[site (\d+)\] serving BS at (\[[^\]]*\]), 18 interferers at (\[\[.*?\]\])")
    defs = {}
    logs = sorted(glob.glob(str(ROOT / "runs/v5/data/routes/plan_s*.log")))
    for f in logs:
        for line in open(f, encoding="utf-8"):
            m = pat.search(line)
            if m:
                defs.setdefault(int(m.group(1)), set()).add(json.dumps([json.loads(m.group(2)), json.loads(m.group(3))]))
    if not logs or sorted(defs) != sorted(drops) or any(len(v) != 1 for v in defs.values()):
        raise SystemExit("the planning logs do not give one definition of each of the stored sites -> stop")
    worst = 0.0
    for k, v in defs.items():
        bs, its = json.loads(next(iter(v)))
        st_bs, st_it = np.asarray(drops[k]["xy"], float), np.asarray(drops[k]["int"], float)
        lg_it = np.asarray(its, float)[:, :2]
        if st_it.shape != lg_it.shape:
            raise SystemExit(f"site {k}: {len(st_it)} stored interferers, {len(lg_it)} in the logs -> stop")
        worst = max(worst, float(np.abs(st_bs - np.asarray(bs, float)[:2]).max()), float(np.abs(st_it - lg_it).max()))
    if worst > 0.06:
        raise SystemExit(f"stored sites differ from the confirmatory planning logs by up to {worst:.3f} m -> stop")
    e = pd.read_csv(ROOT / "runs/v5/data/episodes.csv")
    sel = e[e.selected.astype(bool)].copy()
    if len(sel) != 13200:
        raise SystemExit(f"{len(sel)} selected episodes, expected 13,200 -> stop")
    site = np.array([drops[int(k)]["xy"] for k in sel["drop"]], float)
    dist = np.hypot(sel.start_x.to_numpy() - site[:, 0], sel.start_y.to_numpy() - site[:, 1])
    if dist.min() < 33.5 or dist.max() > 351.0:          # the 35 to 350 m ring, up to the planner's rounding
        raise SystemExit(f"starts {dist.min():.1f} to {dist.max():.1f} m from the stored sites: not the confirmatory sites -> stop")
    # (2) the stored start area must hold the confirmatory starts (every third radio-map cell is stored, 2 m apart)
    cell = 4.0
    buckets = {}
    for px, py in usable:
        buckets.setdefault((int(px // cell), int(py // cell)), []).append((px, py))
    buckets = {kk: np.asarray(vv) for kk, vv in buckets.items()}
    near = 0
    for sx, sy in sel[["start_x", "start_y"]].to_numpy():
        kx, ky = int(sx // cell), int(sy // cell)
        best = np.inf
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                c = buckets.get((kx + dx, ky + dy))
                if c is not None:
                    best = min(best, float(np.hypot(c[:, 0] - sx, c[:, 1] - sy).min()))
        near += best <= 4.0
    share = near / len(sel)
    if share < 0.99:
        raise SystemExit(f"only {share:.3f} of the starts lie within 4 m of the stored start area -> stop")
    tiles = {s: set(zip(g.tile_x, g.tile_y)) for s, g in sel.groupby("split")}
    if tiles["train"] & tiles["test"] or tiles["train"] & tiles["val"] or tiles["val"] & tiles["test"]:
        raise SystemExit("the splits share a 20 m tile -> stop")
    idf = sel[sel.family == "id"]
    n_split = idf.split.value_counts().to_dict()
    if n_split != {"train": 3000, "val": 500, "test": 500}:
        raise SystemExit(f"ID splits {n_split} -> stop")

    d0 = np.asarray(drops[0]["int"], float)
    sites = np.array([drops[k]["xy"] for k in sorted(drops)], float)
    pts = np.vstack([d0, sites, idf[["start_x", "start_y"]].to_numpy()])
    (x0, y0), (x1, y1) = pts.min(0) - 30.0, pts.max(0) + 30.0
    w_mm = (pubstyle.THESIS_MM - 22) / 2
    h_map = w_mm * (y1 - y0) / (x1 - x0)
    fig, axs = plt.subplots(1, 2, figsize=(pubstyle.THESIS_MM * pubstyle.MM, (h_map + 17) * pubstyle.MM))
    halo = [patheffects.withStroke(linewidth=1.6, foreground="white")]
    # the area where an episode may start: the stored radio-map cells (every third kept), filled on a 5 m grid
    res = 5.0
    gx, gy = np.arange(x0, x1 + res, res), np.arange(y0, y1 + res, res)
    h2, _, _ = np.histogram2d(usable[:, 0], usable[:, 1], bins=[gx, gy])
    m = h2.T > 0
    md = m.copy()
    md[1:, :] |= m[:-1, :]
    md[:-1, :] |= m[1:, :]
    md[:, 1:] |= m[:, :-1]
    md[:, :-1] |= m[:, 1:]
    area = np.zeros(md.shape + (4,))
    area[md] = (0.60, 0.74, 0.88, 0.85)
    # one marker per split as well as one colour (dual encoding); training neutral, as the background of the other two
    split_style = (("train", "training", P["neutral_black"], 1.1, 2, "o"), ("val", "validation", P["orange"], 2.3, 3, "s"),
                   ("test", "test", P["blue_secondary"], 2.5, 4, "D"))
    for k, ax in enumerate(axs):
        ax.imshow(light, origin="lower", extent=ext, interpolation="nearest", zorder=0)
        if k == 0:
            ax.imshow(area, origin="lower", extent=(gx[0], gx[-1], gy[0], gy[-1]), interpolation="nearest", zorder=1)
            # above the site triangles: one interferer of D0 stands on the rooftop that serves drop D6
            ax.plot(d0[:, 0], d0[:, 1], ls="none", marker="x", ms=4.2, mec=P["neutral_dark"], mew=1.0, zorder=6.5)
            for s_ in sorted(drops):
                xy = drops[s_]["xy"]
                # D2: left of its triangle; an interferer of D0 stands 31 m to its north-east
                kw = dict(xytext=(-3.5, 3.0), ha="right") if s_ == 2 else dict(xytext=(3.5, 3.0))
                ax.annotate(f"D{s_}", xy, fontsize=SMALL, textcoords="offset points", zorder=6,
                            path_effects=halo, color=P["ink"], **kw)
            # 100 m scale bar, bottom right
            sx, sy = x1 - 40 - 100, y0 + 35
            ax.plot([sx, sx + 100], [sy, sy], color=P["ink"], lw=1.6, solid_capstyle="butt", zorder=6)
            ax.text(sx + 50, sy + 14, "100 m", ha="center", va="bottom", fontsize=SMALL, color=P["ink"], zorder=6,
                    path_effects=halo)
            ax.set_title("sites and start area")
        else:
            for sp, lab, col, ms, z, mk in split_style:
                q = idf[idf.split == sp]
                ax.plot(q.start_x, q.start_y, ls="none", marker=mk, ms=ms, mfc=col, mec="none", alpha=0.9 if sp != "train" else 0.7,
                        zorder=z)
            ax.set_title("ID episode starts by split")
        ax.plot(sites[:, 0], sites[:, 1], ls="none", marker="^", ms=5.6 if k == 0 else 4.4, mfc=P["ink"], mec="white",
                mew=0.6, zorder=5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.6)
    pubstyle.label_panels(list(axs))
    keys = [Line2D([], [], ls="none", marker="^", ms=5.6, mfc=P["ink"], mec="white", mew=0.6, label="serving site"),
            Line2D([], [], ls="none", marker="x", ms=4.2, mec=P["neutral_dark"], mew=1.0, label="interferer of D0"),
            Patch(facecolor=(0.60, 0.74, 0.88, 0.85), edgecolor="none", label="start area")]
    keys += [Line2D([], [], ls="none", marker=mk, ms=3.6, mfc=col, mec="none", label=f"{lab} start")
             for _, lab, col, _, _, mk in split_style]
    fig.legend(handles=keys, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), handletextpad=0.25, columnspacing=0.9)
    fig.subplots_adjust(left=0.06, right=0.94, top=1 - 6.5 / (h_map + 17), bottom=8.5 / (h_map + 17), wspace=0.08)
    pubstyle.save(fig, os.path.join(out, "fig_v5_scene"))
    plt.close(fig)
    print(f"[scene] sites equal to the planning logs within {worst:.4f} m ({len(logs)} logs); ID starts {n_split}; "
          f"test tiles {len(set(zip(idf[idf.split == 'test'].tile_x, idf[idf.split == 'test'].tile_y)))}; "
          f"start-to-site distance {dist.min():.1f} to {dist.max():.1f} m; starts within 4 m of the start area {share:.4f}")


# ------------------------------------------------------------------------------------------------------------- ablation
def fig_ablation(out):
    """forest plot of the input ablations at level 2 (the values of the table it replaces)."""
    ab = pd.read_csv(ROOT / "runs/v5/analysis/L2/abl.csv", float_precision="round_trip")
    groups = (("no_harq", "ACK/NACK history"), ("no_olla", "OLLA offset"), ("no_safe_state", "offset and safe proposal"),
              ("no_meta", "scenario metadata"))
    ends = (("E1", "se_minus_full", -1.0, "E1: efficiency"), ("E2", "E2_minus_full", 1.0, "E2: risk–coverage"),
            ("E3", "E3_minus_full", 1.0, "E3: log-loss"))
    fam_style = {"id": ("ID", P["blue_main"], "o"), "mild": ("mild shift", P["orange"], "s"), "hard": ("hard shift", P["neutral_dark"], "^")}
    row_fams = (("id", "mild"), ("hard",))
    fig, axes = plt.subplots(2, 3, figsize=(pubstyle.THESIS_MM * pubstyle.MM, 108 * pubstyle.MM), sharey=True)
    ny = len(groups)
    for i, fams in enumerate(row_fams):
        slots = [(f, d) for f in fams for d in (16, 64)]
        offs = np.linspace(0.27, -0.27, len(slots)) if len(slots) > 2 else np.array([0.13, -0.13])
        for j, (e, col, sign, title) in enumerate(ends):
            a = axes[i, j]
            for k, (base, _) in enumerate(groups):
                for (f, dsz), off in zip(slots, offs):
                    r = ab[(ab.family == f) & (ab.ablation == f"{base}_d{dsz}")].iloc[0]
                    v = sign * 1e3 * r[col]
                    lo = sign * 1e3 * r[col + ("_hi" if sign < 0 else "_lo")]
                    hi = sign * 1e3 * r[col + ("_lo" if sign < 0 else "_hi")]
                    y = ny - 1 - k + off
                    _, c_, mk = fam_style[f]
                    a.plot([lo, hi], [y, y], color=c_, lw=0.8, zorder=3)
                    a.plot([v], [y], ls="none", marker=mk, ms=4.2, mfc=c_ if dsz == 16 else "white", mec=c_, mew=0.9, zorder=4)
            a.axvline(0, color=P["ink2"], lw=0.6, zorder=1)
            for k in range(ny - 1):
                a.axhline(k + 0.5, color=P["grid"], lw=0.6, zorder=0)
            if i == 0:
                a.set_title(title)
            # every row its axis label with the unit: the two rows have their own scales
            a.set_xlabel("change [10$^{-3}$ bit/RE]" if e == "E1" else "change [10$^{-3}$]")
            pubstyle.grid(a, "x")
    for a in axes[:, 0]:
        a.set_yticks(np.arange(ny))
        a.set_yticklabels([lab for _, lab in groups][::-1])
    axes[0, 0].set_ylim(-0.55, ny - 0.45)
    pubstyle.label_panels(list(axes.flat))
    keys = []
    for f in ("id", "mild", "hard"):
        lab, c_, mk = fam_style[f]
        for dsz in (16, 64):
            keys.append(Line2D([], [], ls="-", lw=0.8, marker=mk, ms=4.2, color=c_, mfc=c_ if dsz == 16 else "white", mec=c_,
                               mew=0.9, label=f"{lab}, d = {dsz}"))
    fig.legend(handles=keys, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=0.8, h_pad=0.9)
    pubstyle.save(fig, os.path.join(out, "fig_v5_ablation_L2"))
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------------- h4
def fig_h4(out):
    """forest plot of the H4 test at both levels, with the number of learned gates for which H4 holds."""
    fams = FAMS
    name = {"confidence": "confidence gate", "heuristic_excess": "rule: MCS excess", "heuristic_nack": "rule: NACK rate"}
    fig, axes = plt.subplots(2, 2, figsize=(pubstyle.THESIS_MM * pubstyle.MM, 100 * pubstyle.MM), sharey=True)
    ny = len(fams)
    for i, L in enumerate(("L2", "L1")):
        s = json.load(open(ROOT / f"runs/v5/analysis/{L}/summary.json"))["H4"]
        comp = s["competitors"]
        h4 = pd.read_csv(ROOT / f"runs/v5/analysis/{L}/h4.csv", float_precision="round_trip")
        for j, c in enumerate(comp):
            a = axes[i, j]
            for k, f in enumerate(fams):
                r = h4[(h4.family == f) & (h4.gate == "trust_d16") & (h4.competitor == c)].iloc[0]
                y = ny - 1 - k
                a.plot([r.level_lo, r.level_hi], [y, y], color=GATED, lw=0.9, zorder=3)
                a.plot([r.level_q05] * 2, [y - 0.24, y + 0.24], color=P["ink"], lw=1.1, zorder=4)
                a.plot([r.level], [y], ls="none", marker="o", ms=4.8, mfc=GATED if r.level_q05 > 0 else "white", mec=GATED,
                       mew=0.9, zorder=5)
            a.axvline(0, color=P["ink2"], lw=0.6, zorder=1)
            a.axhspan(ny - 1.5, ny - 0.5, color=P["grid"], lw=0, zorder=0)      # ID: not a test family of H4
            a.set_title(f"level {L[1]}, {name[c]}")
            # both rows, with the unit: the levels have their own scales, and the stage-one loss is in bit/RE (thesis 6.3)
            a.set_xlabel("loss-advantage difference [bit/RE]")
            pubstyle.grid(a, "x")
        # the verdict per family: H4 holds for the trust state if both bounds are positive; and over the 14 learned gates
        for k, f in enumerate(fams):
            lg = h4[(h4.family == f) & h4.gate.str.startswith(LEARNED)]
            holds = lg.groupby("gate").level_q05.apply(lambda q: bool(np.isfinite(q).all() and (q > 0).all()))
            if len(holds) != 14:
                raise SystemExit(f"{L} {f}: {len(holds)} learned gates, expected 14 -> stop")
            if f != "id" and bool(s["families"][f]) != bool(holds.loc["trust_d16"]):
                raise SystemExit(f"{L} {f}: summary.json and the recomputed verdict disagree -> stop")
            txt = "–" if f == "id" else f"{'yes' if holds.loc['trust_d16'] else 'no'}, {int(holds.sum())}/14"
            axes[i, 1].annotate(txt, (1.0, ny - 1 - k), xycoords=("axes fraction", "data"), xytext=(6, 0),
                                textcoords="offset points", ha="left", va="center", fontsize=SMALL, color=P["ink"])
        if i == 0:                                           # the header of the verdict column, above the axes' frame
            axes[i, 1].annotate("H4 holds", (1.0, 1.0), xycoords="axes fraction", xytext=(6, 4),
                                textcoords="offset points", ha="left", va="bottom", fontsize=SMALL, color=P["ink2"])
    for a in axes[:, 0]:
        a.set_yticks(np.arange(ny))
        a.set_yticklabels([FSHORT[f] + ("*" if f in ("mild", "hard") else "") for f in fams][::-1])
    axes[0, 0].set_ylim(-0.6, ny - 0.4)
    pubstyle.label_panels(list(axes.flat))
    keys = [Line2D([], [], ls="-", lw=0.9, marker="o", ms=4.8, color=GATED, mfc=GATED, mec=GATED, mew=0.9,
                   label="difference, 95 % interval (filled: bound above 0)"),
            Line2D([], [], ls="none", marker="|", ms=7, mec=P["ink"], mew=1.1, label="one-sided 95 % bound"),
            Patch(facecolor=P["grid"], edgecolor="none", label="ID: not a test family")]
    fig.legend(handles=keys, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.075, 0.885, 1), w_pad=1.0, h_pad=0.9)
    pubstyle.save(fig, os.path.join(out, "fig_v5_h4"))
    plt.close(fig)


FIGS = {"proposers": fig_proposers, "deployment": fig_deployment, "scene": fig_scene, "ablation": fig_ablation, "h4": fig_h4}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", default=",".join(FIGS))
    ap.add_argument("--out", default=str(ROOT / "runs/v5/report/figures"))
    ap.add_argument("--extract-scene", action="store_true", help="write runs/v5/report/scene_map_inputs.json and stop")
    args = ap.parse_args(argv)
    if args.extract_scene:
        extract_scene()
        return 0
    for name in args.figs.split(","):
        FIGS[name](args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
