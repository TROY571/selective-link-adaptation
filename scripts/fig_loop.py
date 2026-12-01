#!/usr/bin/env python
"""Figure 3.1 of the thesis: the closed loop of selective link adaptation at one transmission opportunity, as a block
diagram drawn with matplotlib (no data). The diagram follows the order of events of src/sim/replay_env.py: the delayed
feedback arrives, OLLA updates and proposes, the observation is formed, the proposer proposes, the gate decides, the
chosen MCS is transmitted, and its outcome and report return with their delays.

Coordinates are centimetres on a canvas of the thesis text width (150 mm), so nothing is scaled in the thesis. Text is
Arial at the base size of the thesis figures; the symbols are set in Computer Modern, the math font of the thesis body.
A symbol with a sub- and a superscript is set with staggered scripts (u_t then AI), because the overlap audit of the
figure pipeline reads stacked scripts as two colliding text boxes.

  python scripts/fig_loop.py [--out runs/v5/report/figures]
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
X0, X1, Y0, Y1 = -1.25, 13.75, -4.35, 2.45          # canvas in cm: 15.0 wide
INK = P["ink"]
BOX_EDGE, BOX_FILL = "#404040", "#ECECEC"
GATE_EDGE, GATE_FILL = P["blue_main"], "#E9EFF7"
TXT, LBL = pubstyle.THESIS_PT, pubstyle.THESIS_PT - 1

# name: (centre x, centre y, width, height) in cm
BOX = {
    "obs": (0.0, 0.0, 1.95, 1.0),
    "prop": (3.4, 1.7, 2.35, 1.0),
    "olla": (3.4, -1.7, 2.35, 1.0),
    "gate": (7.35, 0.0, 4.3, 1.9),
    "sel": (10.5, 0.0, 1.15, 0.7),
    "link": (12.55, 0.0, 2.1, 1.45),
    "hist": (6.15, -3.5, 11.9, 1.45),
}


def edge(name, side):
    x, y, w, h = BOX[name]
    return {"n": (x, y + h / 2), "s": (x, y - h / 2), "e": (x + w / 2, y), "w": (x - w / 2, y)}[side]


def box(ax, name, text, gate=False, **kw):
    x, y, w, h = BOX[name]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=GATE_FILL if gate else BOX_FILL, ec=GATE_EDGE if gate else BOX_EDGE,
                                lw=0.9 if gate else 0.6, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=TXT, color=INK, linespacing=1.25, zorder=3, **kw)


def path(ax, pts, arrow=True):
    """A polyline through pts (cm); the last segment ends in an arrow head."""
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=INK, lw=0.6, solid_capstyle="butt", solid_joinstyle="miter", zorder=1)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if arrow else "-", mutation_scale=7, lw=0.6,
                                 color=INK, shrinkA=0, shrinkB=0, zorder=1))


def label(ax, x, y, text, ha="center", va="bottom"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=LBL, color=INK, zorder=3)


def draw(out):
    fig = plt.figure(figsize=((X1 - X0) * CM, (Y1 - Y0) * CM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_aspect("equal")
    ax.axis("off")

    box(ax, "obs", "observation\n" + r"$o_t$")
    box(ax, "prop", "AI proposer\n" + r"$\pi^{\mathrm{AI}}$")
    box(ax, "olla", r"OLLA $\pi^{\mathrm{safe}}$" + "\n" + r"offset $\Delta_t$")
    x, y, w, h = BOX["gate"]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=GATE_FILL,
                                ec=GATE_EDGE, lw=0.9, zorder=2))
    ax.text(x, y + 0.6, "gate", ha="center", va="center", fontsize=TXT, fontweight="bold", color=INK, zorder=3)
    ax.text(x, y, r"$\xi_t = \Phi_\theta(\xi_{t-1},\, o_t,\, u_{t-1})$", ha="center", va="center", fontsize=TXT, color=INK, zorder=3)
    ax.text(x, y - 0.6, r"trust if $\hat{R}_\psi(\xi_t,\, u_t{}^{\mathrm{AI}}) \leq \eta$", ha="center", va="center", fontsize=TXT,
            color=INK, zorder=3)
    box(ax, "sel", "select")
    box(ax, "link", "downlink:\nchannel and\ninterference")
    box(ax, "hist", r"history, with delay: HARQ outcome $a_t$ after $D_{\mathrm{h}}$ opportunities;" + "\n"
        + r"channel report $r_t$ (noise, bias, quantisation) after $D_{\mathrm{c}}$ opportunities;" + "\n"
        + r"$u_t$ and $\kappa_t$ at the next opportunity")

    # forward path
    path(ax, [edge("obs", "n"), (0.0, 1.7), edge("prop", "w")])
    path(ax, [edge("obs", "e"), edge("gate", "w")])
    label(ax, 2.3, 0.06, r"$o_t$")
    path(ax, [edge("prop", "e"), (10.5, 1.7), edge("sel", "n")])
    label(ax, 5.7, 1.76, r"$u_t{}^{\mathrm{AI}}$")
    path(ax, [(7.35, 1.7), edge("gate", "n")])
    ax.plot([7.35], [1.7], marker="o", ms=2.0, color=INK, zorder=3)
    path(ax, [edge("olla", "e"), (10.5, -1.7), edge("sel", "s")])
    label(ax, 5.7, -1.78, r"$u_t{}^{\mathrm{safe}}$", va="top")
    path(ax, [edge("gate", "e"), edge("sel", "w")])
    label(ax, (edge("gate", "e")[0] + edge("sel", "w")[0]) / 2, 0.06, r"$\kappa_t$")
    path(ax, [edge("sel", "e"), edge("link", "w")])
    label(ax, (edge("sel", "e")[0] + edge("link", "w")[0]) / 2, 0.06, r"$u_t$")
    # return path
    path(ax, [edge("link", "s"), (BOX["link"][0], BOX["hist"][1]), edge("hist", "e")])
    label(ax, BOX["link"][0] + 0.1, -1.9, r"$a_t$, $r_t$", ha="left", va="center")
    path(ax, [(10.85, edge("sel", "s")[1]), (10.85, edge("hist", "n")[1])])
    label(ax, 10.95, -2.25, r"$u_t$, $\kappa_t$", ha="left", va="center")
    path(ax, [(3.4, edge("hist", "n")[1]), edge("olla", "s")])
    path(ax, [edge("hist", "w"), (-0.45, BOX["hist"][1]), (-0.45, edge("obs", "s")[1])])
    path(ax, [edge("olla", "w"), (0.45, -1.7), (0.45, edge("obs", "s")[1])])
    label(ax, 1.35, -1.78, r"$\Delta_t$, $u_t{}^{\mathrm{safe}}$", va="top")

    base = os.path.join(out, "fig_v5_loop")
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
