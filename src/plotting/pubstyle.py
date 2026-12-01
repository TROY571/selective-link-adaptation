"""Publication style shared by every thesis figure (presentation only; M7 log 10).

The rules follow a figure contract for journal figures: journal widths (89 mm single, 183 mm
double column), 7 pt text with a 5 pt glyph floor, a sans-serif family with Arial first, editable text in PDF and SVG,
no top / right spines, one restrained palette with fixed roles (the trust-state gate is the hero family, baselines are
neutral, red / green only for the always-AI / always-safe references), lowercase bold panel labels with a fixed point
offset, and a render-time panel-alignment gate plus PDF collision / glyph audits on every export (``save``).

The audit scripts are external (folder given by ``NATURE_FIGURE_SCRIPTS``); when they are absent the
figure is still written and the QA line says so. Nothing here reads or changes a result: the scripts keep reading
the committed tables.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

MM = 1 / 25.4
WIDTH_MM = {"single": 89.0, "onehalf": 120.0, "double": 183.0}
THESIS_MM = 150.0   # DTU thesis text width (A4, margins 35 / 25 mm): thesis figures are drawn at this width, never scaled
THESIS_PT = 9.0     # base font of thesis figures (ticks 8.5 pt, legend 8 pt): >= 8 pt in print

# ---------------------------------------------------------------- palette (roles fixed here)
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "neutral_light": "#CFCECE", "neutral_mid": "#767676",
           "neutral_dark": "#4D4D4D", "neutral_black": "#272727", "red_strong": "#B64342", "green": "#2E9E44",
           "teal": "#42949E", "violet": "#9A4D8E", "orange": "#E28E2C", "orange_light": "#F0B27A", "grid": "#E4E3DF",
           "ink": "#0B0B0B", "ink2": "#52514E"}
# the trust-state dimension is ordinal: one sequential blue family, darker = larger d (the hero family of every figure)
TRUST_BLUE = {2: "#A9C4E4", 4: "#8BAFDA", 8: "#6B98CF", 16: "#3775BA", 32: "#2A5F9E", 64: "#0F4D92", 128: "#072C58"}
# gate -> (display label, colour, marker)
ROLE = {
    "raw_gru": ("Raw-history GRU", PALETTE["neutral_black"], "s"),
    "safety_mlp": ("Safety MLP", PALETTE["violet"], "^"),
    "current_only": ("No-memory gate", PALETTE["teal"], "D"),
    "confidence": ("Confidence gate", PALETTE["neutral_mid"], "v"),
    "heuristic_excess": ("Rule: MCS excess", "#9A9A9A", "<"),
    "heuristic_nack": ("Rule: NACK rate", "#9A9A9A", ">"),
    "heuristic_offset": ("Rule: OLLA offset", "#9A9A9A", "P"),
    "always_ai": ("Always AI", PALETTE["red_strong"], "s"),
    "always_safe": ("Always safe (OLLA)", PALETTE["green"], "s"),
    "oracle_gate": ("Oracle gate (non-causal)", PALETTE["orange"], "D"),
    "proposer": ("Proposer, level 2", PALETTE["orange"], "x"),
    "proposer_lvl1": ("Proposer, level 1", PALETTE["orange_light"], "x"),
}
FAMILY = {"id": "ID test", "mild": "mild-shift test", "hard": "hard-shift test",
          # V4 single-factor families (plan amendment A1.4): one factor at the hard range, everything else at ID values
          "f_delay": "delay-shift test", "f_cqi": "CQI-shift test", "f_mobility": "mobility-shift test", "f_load": "load-shift test"}
FAMILY_ORDER = ("id", "mild", "hard", "f_delay", "f_cqi", "f_mobility", "f_load")


def role(gate):
    """(label, colour, marker) of a gate name; trust_d<k> from the blue family."""
    if gate in ROLE:
        return ROLE[gate]
    if gate.startswith("trust_d"):
        d = int(gate.split("trust_d")[1].split("_")[0])
        return (f"Trust state, d = {d}", TRUST_BLUE.get(d, PALETTE["blue_main"]), "o")
    return (gate, PALETTE["neutral_dark"], "o")


# ---------------------------------------------------------------- rcParams
def apply(font_size: float = 7.0):
    """Call once before any figure. The three font / SVG lines are mandatory."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": font_size, "axes.titlesize": font_size, "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 0.5, "ytick.labelsize": font_size - 0.5, "legend.fontsize": font_size - 1,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
        "axes.edgecolor": PALETTE["ink2"], "axes.labelcolor": PALETTE["ink"], "xtick.color": PALETTE["ink2"],
        "ytick.color": PALETTE["ink2"], "text.color": PALETTE["ink"], "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 100,
        "axes.titlelocation": "left", "axes.titleweight": "normal", "mathtext.default": "regular",
        # subscripts and symbols in the text font (they were set in DejaVu Sans)
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
    })


def figure(width="double", height_mm=60.0, nrows=1, ncols=1, **kw):
    """fig, axes at the journal width (mm) and the given height (mm)."""
    w = WIDTH_MM[width] if isinstance(width, str) else float(width)
    return plt.subplots(nrows, ncols, figsize=(w * MM, height_mm * MM), **kw)


def panel_label(ax, label, x=0, y=1, x_offset_pt=-11, y_offset_pt=3, fontsize=8):
    """Lowercase bold panel letter with a fixed physical offset from the axes corner."""
    offset = ScaledTranslation(x_offset_pt / 72, y_offset_pt / 72, ax.figure.dpi_scale_trans)
    return ax.text(x, y, label, transform=ax.transAxes + offset, fontsize=fontsize, fontweight="bold", ha="left", va="bottom")


def label_panels(axes, start="a", **kw):
    axs = [a for a in (axes.flat if hasattr(axes, "flat") else axes)]
    for i, ax in enumerate(axs):
        panel_label(ax, chr(ord(start) + i), **kw)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=PALETTE["grid"], linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def plain_log(ax, which="y"):
    """Plain decimal tick labels on a log axis (the default mathtext 10^k labels render their exponent at 0.7 x the
    tick size, below the 5 pt glyph floor)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    def fmt(v, _):
        if v <= 0:
            return ""
        return f"{v:g}" if v < 1e4 else f"{v:.0e}".replace("e+0", "e")
    for axis in ((ax.xaxis, ax.yaxis) if which == "both" else ((ax.xaxis,) if which == "x" else (ax.yaxis,))):
        axis.set_major_locator(LogLocator(base=10, numticks=12))
        axis.set_major_formatter(FuncFormatter(fmt))
        axis.set_minor_formatter(NullFormatter())


def direct_label(ax, x, y, text, color, dx=3, dy=0, ha="left", va="center", fontsize=None):
    """A label next to its mark (direct labels instead of a legend where the position is fixed)."""
    return ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, color=color,
                       fontsize=fontsize or plt.rcParams["legend.fontsize"])


def caption_line(fig, text, y=0.005):
    """One line of figure-internal notes (n, uncertainty definition) at the bottom, 6 pt."""
    return fig.text(0.5, y, text, ha="center", va="bottom", fontsize=6, color=PALETTE["ink2"])


# ---------------------------------------------------------------- export with the QA audits
def _audit_scripts():
    cands = [os.environ.get("NATURE_FIGURE_SCRIPTS", "")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "audit_panel_alignment.py")):
            return c
    return None


def save(fig, base, formats=("pdf", "png", "svg"), dpi=300, alignment=True, strict=True, **align_kw):
    """Write base.<ext> for every format after (1) the render-time panel-alignment gate and run (2) the PDF glyph
    audit (5 pt floor) and (3) the PDF collision audit; the QA verdicts go to base.qa.json and to stdout. A failing
    alignment gate raises (strict) so that the layout is fixed, never silently exported."""
    base = str(base)
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    qa = {"figure": base, "alignment": "not run", "glyph_floor": "not run", "collisions": "not run"}
    sk = _audit_scripts()
    n_axes = len([a for a in fig.get_axes() if a.get_visible()])
    if alignment and n_axes > 1:
        if sk:
            if sk not in sys.path:
                sys.path.insert(0, sk)
            from audit_panel_alignment import require_matplotlib_panel_alignment
            fig.canvas.draw()
            res = require_matplotlib_panel_alignment(fig, json_out=base + ".alignment.json", strict=strict, **align_kw)
            qa["alignment"] = res.get("verdict", str(res)[:80]) if isinstance(res, dict) else str(res)[:80]
        else:
            qa["alignment"] = "auditor unavailable"
    elif n_axes <= 1:
        qa["alignment"] = "single panel: not applicable"
    for ext in formats:
        if ext == "svg":                                   # text formats are written with LF line ends (server files are LF)
            with open(f"{base}.svg", "w", newline=LF, encoding="utf-8") as f:
                fig.savefig(f, format="svg", dpi=dpi)
        else:
            fig.savefig(f"{base}.{ext}", dpi=dpi)
    if sk and "pdf" in formats:
        qa["glyph_floor"] = _run([sys.executable, os.path.join(sk, "audit_pdf_text.py"), f"{base}.pdf", "--min-pt", "5"])
        qa["collisions"] = _run([sys.executable, os.path.join(sk, "audit_figure_collisions.py"), f"{base}.pdf",
                                 "--json-out", f"{base}.collision-audit.json"])
    with open(base + ".qa.json", "w", newline=LF, encoding="utf-8") as f:
        json.dump(qa, f, indent=1)
    for aux in (base + ".alignment.json", base + ".collision-audit.json"):
        _to_lf(aux)
    print(f"[fig] {Path(base).name}: alignment {qa['alignment']}; glyph floor {qa['glyph_floor']}; collisions {qa['collisions']}", flush=True)
    return qa


LF = chr(10)


def _to_lf(path):
    """Rewrite a text file written by an audit script with LF line ends (Windows writes CRLF)."""
    try:
        raw = open(path, "rb").read()
    except OSError:
        return
    crlf, lf = bytes([13, 10]), bytes([10])
    if crlf in raw:
        open(path, "wb").write(raw.replace(crlf, lf))


def _run(cmd):
    try:
        # UTF-8 on both sides: an audit that prints the symbols of a figure (Greek letters) cannot be read back in the
        # console's code page on Windows, and stdout then comes back as None
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                             env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}"
    text = (out.stdout or "") + (out.stderr or "")
    verdict = [ln for ln in text.splitlines() if ln.startswith("verdict:")]
    summary = [ln for ln in text.splitlines() if ln.startswith("summary:")]
    return (verdict[-1].split(":", 1)[1].strip() if verdict else f"exit {out.returncode}") + (f" ({summary[-1].split(':', 1)[1].strip()})" if summary else "")
