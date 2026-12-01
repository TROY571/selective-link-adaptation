#!/usr/bin/env python
"""Figure 1.1 of the thesis: how the observation history enters the trust state, drawn with matplotlib (no data).

Time is unrolled over three transmission opportunities. Every observation enters the recurrent update once; only the
trust state, d numbers, is carried on. At the current opportunity the risk head reads the state and the AI proposal,
and the gate trusts the proposal when the estimated risk is at most the threshold (thesis Eqs. 3.6 and 3.7):
    xi_t = Phi_theta(xi_{t-1}, o_t, u_{t-1}),    kappa_t = 1{ R_psi(xi_t, u_t^AI) <= eta }.
Figure 3.1 (scripts/fig_loop.py) shows the closed loop of one opportunity; this figure shows the memory.

Coordinates are centimetres on a canvas of the thesis text width (150 mm), so nothing is scaled in the thesis. Text is
Arial at the base size of the thesis figures; symbols are set in Computer Modern, with staggered sub- and superscripts
(the overlap audit of the figure pipeline reads stacked scripts as two colliding text boxes).

  python scripts/fig_trust_state.py [--out runs/v5/report/figures]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plotting import pubstyle  # noqa: E402

pubstyle.apply(pubstyle.THESIS_PT)
plt = pubstyle.plt
plt.rcParams.update({"mathtext.fontset": "cm", "mathtext.default": "it"})
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

P = pubstyle.PALETTE
CM = 1 / 2.54
X0, X1, Y0, Y1 = 0.0, 15.0, 0.0, 5.3                 # canvas in cm: 15.0 wide
INK = P["ink"]
TXT, LBL = pubstyle.THESIS_PT, pubstyle.THESIS_PT - 1
STYLE = {                                             # role: (edge, fill, line width)
    "obs": ("#404040", "#ECECEC", 0.6),
    "gate": (P["blue_main"], "#E9EFF7", 0.9),
    "ai": (P["red_strong"], "#F8ECEC", 0.9),
    "safe": (P["green"], "#EAF5EC", 0.9),
}
Y_OBS, Y_STATE = 3.85, 2.2
COLS = (2.55, 5.15, 7.75)                             # opportunities t-2, t-1, t
# name: (centre x, centre y, width, height, role) in cm
BOX = {
    "o2": (COLS[0], Y_OBS, 1.9, 0.95, "obs"), "o1": (COLS[1], Y_OBS, 1.9, 0.95, "obs"), "o0": (COLS[2], Y_OBS, 1.9, 0.95, "obs"),
    "x2": (COLS[0], Y_STATE, 1.7, 1.0, "gate"), "x1": (COLS[1], Y_STATE, 1.7, 1.0, "gate"), "x0": (COLS[2], Y_STATE, 1.7, 1.0, "gate"),
    "head": (10.35, Y_STATE, 1.9, 1.0, "gate"),
    "rule": (13.35, Y_STATE, 3.1, 1.0, "gate"),
    "prop": (10.35, Y_OBS, 1.9, 0.95, "ai"),
    "yes": (13.35, Y_OBS, 3.1, 0.95, "ai"),
    "no": (13.35, 0.55, 3.1, 0.95, "safe"),
}


def edge(name, side):
    x, y, w, h, _ = BOX[name]
    return {"n": (x, y + h / 2), "s": (x, y - h / 2), "e": (x + w / 2, y), "w": (x - w / 2, y)}[side]


def box(ax, name, text):
    x, y, w, h, role = BOX[name]
    ec, fc, lw = STYLE[role]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=TXT, color=INK, linespacing=1.3, zorder=3)


def arrow(ax, a, b, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.6, ls=ls, color=INK, shrinkA=0, shrinkB=0, zorder=1))


def label(ax, x, y, text, ha="center", va="bottom", **kw):
    ax.text(x, y, text, ha=ha, va=va, fontsize=LBL, color=INK, zorder=3, **kw)


def draw(out):
    fig = plt.figure(figsize=((X1 - X0) * CM, (Y1 - Y0) * CM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_aspect("equal")
    ax.axis("off")

    # the history: one observation per opportunity
    for name, sub in (("o2", "t-2"), ("o1", "t-1"), ("o0", "t")):
        box(ax, name, "observation\n" + rf"$o_{{{sub}}}$")
    xl, xr = BOX["o2"][0] - BOX["o2"][2] / 2, BOX["o0"][0] + BOX["o0"][2] / 2
    yb = Y_OBS + 0.95 / 2 + 0.28
    ax.plot([1.3, xr], [yb, yb], color=INK, lw=0.6, zorder=1)                                   # open on the left: the history starts earlier
    ax.plot([xr, xr], [yb - 0.1, yb + 0.1], color=INK, lw=0.6, zorder=1)
    label(ax, 0.95, yb, "...", va="center")
    label(ax, (1.3 + xr) / 2, yb + 0.12, r"history $H_t$: one more observation at every opportunity")
    label(ax, 0.95, Y_OBS, "...", va="center")

    # the trust state: carried on, always d numbers
    for name, sub in (("x2", "t-2"), ("x1", "t-1"), ("x0", "t")):
        box(ax, name, "trust state\n" + rf"$\xi_{{{sub}}}$")
    label(ax, 0.95, Y_STATE, "...", va="center")
    arrow(ax, (1.2, Y_STATE), edge("x2", "w"))
    arrow(ax, edge("x2", "e"), edge("x1", "w"))
    arrow(ax, edge("x1", "e"), edge("x0", "w"))
    for a in ("x2", "x1"):
        label(ax, BOX[a][0] + (COLS[1] - COLS[0]) / 2, Y_STATE + 0.07, r"$\Phi_\theta$")
    for o, x in (("o2", "x2"), ("o1", "x1"), ("o0", "x0")):
        arrow(ax, edge(o, "s"), edge(x, "n"))
    label(ax, (xl + xr) / 2, Y_STATE - 1.0 / 2 - 0.2, r"$\xi_t = \Phi_\theta(\xi_{t-1},\, o_t,\, u_{t-1})$: always $d$ numbers", va="top")

    # the decision at opportunity t
    box(ax, "prop", "AI proposal\n" + r"$u_t{}^{\mathrm{AI}}$")
    box(ax, "head", "risk head\n" + r"$\hat{R}_\psi$")
    box(ax, "rule", "trust if\n" + r"$\hat{R}_\psi(\xi_t,\, u_t{}^{\mathrm{AI}}) \leq \eta$")
    box(ax, "yes", "yes: the AI proposal\nis executed")
    box(ax, "no", "no: OLLA's MCS\nis executed")
    arrow(ax, edge("x0", "e"), edge("head", "w"))
    arrow(ax, edge("prop", "s"), edge("head", "n"))
    arrow(ax, edge("head", "e"), edge("rule", "w"))
    xr2 = BOX["rule"][0] - 0.45
    arrow(ax, (xr2, edge("rule", "n")[1]), (xr2, edge("yes", "s")[1]))
    arrow(ax, (xr2, edge("rule", "s")[1]), (xr2, edge("no", "n")[1]))
    label(ax, xr2 + 0.1, (edge("rule", "n")[1] + edge("yes", "s")[1]) / 2, r"$\kappa_t = 1$", ha="left", va="center")
    label(ax, xr2 + 0.1, (edge("rule", "s")[1] + edge("no", "n")[1]) / 2, r"$\kappa_t = 0$", ha="left", va="center")

    base = os.path.join(out, "fig_v5_trust_state")
    qa = pubstyle.save(fig, base, alignment=False)
    plt.close(fig)
    return qa


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs/v5/report/figures"))
    args = ap.parse_args(argv)
    draw(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
