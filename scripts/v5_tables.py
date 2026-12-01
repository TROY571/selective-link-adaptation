#!/usr/bin/env python
"""Report tables of the confirmatory study (V5 log 38, part 2 items 1 and 4; plan 10.4; A2.8-A2.14), formatting only:
every number is a cell of a committed table (runs/v5/analysis/L<level>/*.csv and summary.json, runs/v5/report/m1.csv,
runs/v5/report/gain_<L>.csv (the gain over OLLA inside each resample, scripts/v5_gain.py, E46; every table stops without it),
the M3 records, runs/v5/m7/<level>/), printed with its two-sided 95 % interval where the source has one, with the text-mode
minus (U+2212). Nothing is recomputed. A round-trip check parses every printed number of the main tables back and
compares it with its source cell (within half a unit of the last printed digit); exit 1 on a failure.
Tables (runs/v5/report/tables/, CSV; the key ones also as LaTeX booktabs):
  main_<L>        every gate, reference and classical row on every family at the operating point
  rules_<L>       rule 1 / H2 and rule 2 / H3 (with R4), H1 per family (d*, sensitivity), H4 per family
  h1walk_<L>      the H1 walk per family: R_E1-3, S and V with the two-sided 95 % interval (h1ci_<L>.csv) and the one-sided bound, pass, walked
  h4_<L>          H4: the trust state d = 16 minus each competitor, per family; the factor reading
  shift_<L>       the change from ID per family for the main gates (SE, Viol_trust, retention)
  ablation_L2     the ablations against the full trust state of the same d (id, mild, hard)
  calibration_<L> ECE, Brier, log-loss of the learned gates before and after temperature scaling
  ub_<L>          the threshold-rule sensitivity (A2.11) next to the primary rule
  undefined_<L>   the undefined-value counts
  m1              OLLA, ILLA and the oracle MCS per family (registered intervals)
  proposers       the M3 candidates per level (training records only; the selected proposers' always-AI rows are in main_<L>)
  cost_<L>        latency and model size per gate type (part 3), if the part-3 tables exist
  models          the learned gates: parameters, carried state, seeds, learning rate, median steps, share stopped by the
                  convergence rule (record D2, both levels); models_rows.tex holds the rows printed in thesis chapter 5
  python scripts/v5_tables.py
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "runs/v5/analysis"
OUT = ROOT / "runs/v5/report/tables"
MINUS = "−"
FAMS = ("id", "mild", "hard", "f_delay", "f_cqi", "f_mobility", "f_load")
ORDER = (["always_safe", "always_ai", "oracle_gate", "salad", "salad_cqi", "lts", "lts_v", "confidence", "heuristic_excess",
          "heuristic_nack", "heuristic_offset", "safety_mlp", "current_only"] + [f"trust_d{d}" for d in (2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 128)]
         + ["trust_d256"])
NAME = {"always_safe": "OLLA (always safe)", "always_ai": "always-AI", "oracle_gate": "oracle gate (non-causal)", "salad": "SALAD",
        "salad_cqi": "SALAD, CQI offset", "lts": "latent Thompson sampling", "lts_v": "latent Thompson sampling, variant",
        "confidence": "confidence gate", "heuristic_excess": "rule: MCS excess", "heuristic_nack": "rule: NACK rate",
        "heuristic_offset": "rule: OLLA offset", "safety_mlp": "safety MLP, 8 steps", "current_only": "no-memory gate",
        "trust_d256": "256-d reference"}


ABLATION = {"no_harq": "no ACK/NACK history", "no_olla": "no OLLA offset", "no_safe_state": "no offset, no safe proposal",
            "no_meta": "no scenario metadata"}                       # A2.4 input ablations (1), (2), (2b), (3)


def nm(g):
    if g.startswith("no_") and "_d" in g:
        base, d = g.rsplit("_d", 1)
        return f"ablation: {ABLATION.get(base, base)}, d = {d}"
    return NAME.get(g, f"trust state, d = {g[7:]}" if g.startswith("trust_d") else g)


def num(v, d=3, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "undefined"
    x = 100.0 * v if pct else v
    s = f"{x:.{d}f}"
    return s.replace("-", MINUS)


def ci(r, k, d=3, pct=False):
    v, lo, hi = r.get(k), r.get(k + "_lo"), r.get(k + "_hi")
    if v is None or not np.isfinite(v):
        return "undefined"
    if lo is None or not np.isfinite(lo):
        return num(v, d, pct)
    return f"{num(v, d, pct)} [{num(lo, d, pct)}, {num(hi, d, pct)}]"


def with_gain(m, lv):
    """main.csv rows with the gain over OLLA from runs/v5/report/gain_<L>.csv (scripts/v5_gain.py): SE(g) / SE(OLLA) - 1
    computed inside each resample of the registered draws (A2.9; E46). Never the SE interval divided by OLLA's point SE.
    The gain file must hold every row of main.csv, with main.csv's SE (np.allclose without equal_nan: main.csv has no
    undefined SE; an undefined one would stop here, which is the safe side)."""
    p = ROOT / "runs/v5/report" / f"gain_{lv}.csv"
    if not p.exists():
        raise SystemExit(f"{p} missing: the gain over OLLA comes from scripts/v5_gain.py (E46) -> stop")
    g = pd.read_csv(p, float_precision="round_trip")
    out = m.merge(g[["family", "gate", "se", "gain", "gain_lo", "gain_hi"]].rename(columns={"se": "_se_gain_file"}),
                  on=["family", "gate"], how="left", validate="one_to_one")
    if out.gain.isna().any() or not np.allclose(out.se, out._se_gain_file, rtol=1e-12, atol=0):
        raise SystemExit(f"{p} does not match main.csv (rows or SE) -> stop")
    return out.drop(columns="_se_gain_file")


def with_h1ci(lv):
    """The two-sided 95 % intervals of the H1 quantities (A2.9) from runs/v5/report/h1ci_<L>.csv and h1ci_memory_<L>.csv
    (scripts/v5_h1ci.py, V5 log 52), checked here again against the analysis: the same tile rows, and the points and
    one-sided bounds equal to h1.csv's and h1_memory.csv's exactly. Returns (h1ci rows, memory rows)."""
    p, q = ROOT / "runs/v5/report" / f"h1ci_{lv}.csv", ROOT / "runs/v5/report" / f"h1ci_memory_{lv}.csv"
    if not (p.exists() and q.exists()):
        raise SystemExit(f"{p} or {q} missing: the H1 intervals come from scripts/v5_h1ci.py (A2.9) -> stop")
    c, cm = pd.read_csv(p, float_precision="round_trip"), pd.read_csv(q, float_precision="round_trip")
    h = pd.read_csv(A / lv / "h1.csv", float_precision="round_trip")
    hm = pd.read_csv(A / lv / "h1_memory.csv", float_precision="round_trip")
    j = h[h.bootstrap == "tile"].merge(c, on=["family", "d"], how="outer", suffixes=("", "_c"), validate="one_to_one", indicator=True)
    jm = hm[hm.bootstrap == "tile"].merge(cm, on=["family", "endpoint"], how="outer", suffixes=("", "_c"), validate="one_to_one", indicator=True)
    cols = [f"R_{e}{s}" for e in ("E1", "E2", "E3") for s in ("", "_q05")] + ["S", "S_q95", "V", "V_q95"]
    ok = (j._merge == "both").all() and (jm._merge == "both").all() and \
        all(np.array_equal(j[k].to_numpy(), j[k + "_c"].to_numpy(), equal_nan=True) for k in cols) and \
        all(np.array_equal(jm[k].to_numpy(), jm[k + "_c"].to_numpy(), equal_nan=True) for k in ("point", "q05"))
    if not ok:
        raise SystemExit(f"{p} / {q} do not match the analysis's h1.csv / h1_memory.csv (rows, points or bounds) -> stop")
    return c, cm


def tex(df, path, caption):
    cols = list(df.columns)
    lines = ["% generated by scripts/v5_tables.py from committed tables; do not edit by hand", r"\begin{tabular}{" + "l" * len(cols) + "}",
             r"\toprule", " & ".join(str(c).replace("%", r"\%").replace("_", r"\_") for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(x).replace("%", r"\%").replace("_", r"\_") for x in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", f"% {caption}"]
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")


def roundtrip(fmt_df, src, keys, d, pct_keys=()):
    """every printed number of fmt_df parses back to its source cell within half a unit of the last digit."""
    bad = 0
    for i, r in fmt_df.iterrows():
        s = src.loc[i]
        for k in keys:
            txt = r[k]
            if txt == "undefined":
                bad += int(np.isfinite(s[k]) if k in s and s[k] is not None else 0)
                continue
            vals = [float(x.replace(MINUS, "-")) for x in re.findall(r"[−-]?\d+\.\d+", txt)]
            sc = 100.0 if k in pct_keys else 1.0
            want = [s[k]] + ([s[k + "_lo"], s[k + "_hi"]] if len(vals) == 3 else [])
            bad += sum(abs(v - sc * w) > 0.5 * 10 ** (-d) + 1e-12 for v, w in zip(vals, want))
    return bad


LR_TEX = {0.0005: "0.5", 0.001: "1", 0.002: "2"}               # the learning rate in units of 10^-3 (the chapter's column head)
MODEL_ORDER = (["current_only"] + [f"trust_d{d}" for d in (2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 128)] + ["trust_d256", "safety_mlp"]
               + [f"{a}_d{d}" for a in ("no_harq", "no_olla", "no_safe_state", "no_meta") for d in (16, 64)])


def models_table():
    """The learned gates of the confirmatory study (thesis chapter 5): parameters and carried state (part-3 memory record),
    seeds, the chosen learning rate, the median steps and the share stopped by the convergence rule (record D2), per level.
    Writes models.csv and models_rows.tex (the LaTeX body rows the chapter prints); returns the round-trip mismatches."""
    d2 = {lv: pd.read_csv(ROOT / f"runs/v5/gates/{lv}/checkpoints.csv") for lv in ("L2", "L1")}
    mem = pd.read_csv(ROOT / "runs/v5/m7/L2/prof/memory.csv")
    mem = mem[mem.device == "cpu"].set_index("gate")
    rows, tex_rows, bad = [], [], 0
    for g in MODEL_ORDER:
        st = {}
        for lv, df in d2.items():
            x = df[df.type == g]
            if len(x) == 0:
                continue
            assert x.lr.nunique() == 1 and x.params.nunique() == 1, g
            med = float(x.steps.median())
            assert med == int(med), (g, lv, med)
            st[lv] = {"seeds": len(x), "lr": float(x.lr.iloc[0]), "params": int(x.params.iloc[0]), "steps": int(med),
                      "stopped": 100.0 * float(x.early_stopped.astype(bool).mean())}
        if "L1" in st:
            assert st["L1"]["seeds"] == st["L2"]["seeds"] and st["L1"]["params"] == st["L2"]["params"], g
        p = st["L2"]
        assert int(mem.loc[g, "params"]) == p["params"], g
        state = int(mem.loc[g, "carried_state_bytes"])
        two = lambda k, f: " / ".join(f(st[lv][k]) if lv in st else "--" for lv in ("L2", "L1"))
        label = ("no-memory gate" if g == "current_only" else "256-d reference" if g == "trust_d256" else
                 "safety MLP, 8 steps" if g == "safety_mlp" else
                 f"trust state, $d = {g[7:]}$" if g.startswith("trust_d") else
                 f"{ABLATION[g.rsplit('_d', 1)[0]]}, $d = {g.rsplit('_d', 1)[1]}$")          # under the chapter's ablation heading
        r = {"gate": g, "label": label, "parameters": f"{p['params']:,}", "state [bytes]": f"{state:,}", "seeds": str(p["seeds"]),
             "learning rate [1e-3] L2 / L1": two("lr", lambda v: LR_TEX[v]), "median steps L2 / L1": two("steps", lambda v: f"{v:,}"),
             "stopped by the rule [%] L2 / L1": two("stopped", lambda v: f"{v:.1f}")}
        rows.append(r)
        tex_rows.append(" & ".join([label] + [r[k] for k in list(r)[2:]]) + r" \\")
        # round trip: every printed number back to its source value
        bad += int(int(r["parameters"].replace(",", "")) != p["params"]) + int(int(r["state [bytes]"].replace(",", "")) != state)
        bad += int(int(r["seeds"]) != p["seeds"])
        inv = {v: k for k, v in LR_TEX.items()}
        for lv, part_lr, part_st, part_sp in zip(("L2", "L1"), r["learning rate [1e-3] L2 / L1"].split(" / "),
                                                  r["median steps L2 / L1"].split(" / "), r["stopped by the rule [%] L2 / L1"].split(" / ")):
            if lv not in st:
                bad += int(part_lr != "--" or part_st != "--" or part_sp != "--")
                continue
            bad += int(inv[part_lr] != st[lv]["lr"]) + int(int(part_st.replace(",", "")) != st[lv]["steps"])
            bad += int(abs(float(part_sp) - st[lv]["stopped"]) > 0.05 + 1e-12)
    pd.DataFrame(rows).to_csv(OUT / "models.csv", index=False, lineterminator="\n")
    open(OUT / "models_rows.tex", "w", encoding="utf-8", newline="\n").write(
        "% generated by scripts/v5_tables.py (models_table) from record D2 and the part-3 memory record; do not edit by hand\n"
        + "\n".join(tex_rows) + "\n")
    print(f"[tables] models: {len(rows)} rows; round-trip {'ok' if bad == 0 else f'{bad} mismatches'}")
    return bad


CH7_FAMS = ("id", "mild", "hard", "f_delay", "f_cqi", "f_mobility", "f_load")
CH7_FNAME = {"id": "ID", "mild": "mild", "hard": "hard", "f_delay": r"f\_delay", "f_cqi": r"f\_cqi", "f_mobility": r"f\_mobility",
             "f_load": r"f\_load"}


def _f(v, d):
    s = f"{v:.{d}f}"
    if float(s) == 0.0:                                              # a value that rounds to zero prints without a sign
        s = s.lstrip("-")
    return s.replace("-", MINUS)


def _b(v, d):
    """an interval bound: keeps its sign when it rounds to zero, so that a reader sees on which side of zero it lies."""
    return f"{v:.{d}f}".replace("-", MINUS)


def _ci(v, lo, hi, d):
    return f"{_f(v, d)} [{_b(lo, d)}, {_b(hi, d)}]"


def _gain(v, lo, hi):
    """gain in % with an explicit sign on the point (the interval's endpoints carry a minus only when negative)."""
    p = 100.0 * v
    return f"{'+' if p >= 0.05 else ''}{_f(p, 1)} [{_b(100.0 * lo, 1)}, {_b(100.0 * hi, 1)}]".replace("+-", MINUS)


def _parse(s):
    """every number of a printed cell, in order (the round trip)."""
    return [float(x.replace(MINUS, "-")) for x in re.findall(r"[−+-]?\d+\.\d+|[−+-]?\d+", s)]


def ch7_tables():
    """The rows of thesis chapter 7's tables (proposers and baselines), from committed records only: runs/v5/report/m1.csv
    (OLLA, ILLA, oracle MCS; registered intervals), runs/v5/m3/<L>/sweep_summary.csv (the selection on ID val),
    runs/v5/m3/test/proposers_test.csv (the 15 candidates per level, A2.2), runs/v5/analysis/<L>/main.csv and
    runs/v5/report/gain_<L>.csv (always-AI, the oracle gate, the classical rows; the gain inside each resample, E46).
    Writes ch7_<table>_rows.tex; returns the round-trip mismatches."""
    bad = 0
    out = {}

    def check(cell, want):
        nonlocal bad
        got = _parse(cell)
        ok = len(got) == len(want) and all(abs(a - b) <= 0.5 * 10 ** (-dd) + 1e-12 for a, (b, dd) in zip(got, want))
        bad += 0 if ok else 1
        return cell

    m1 = pd.read_csv(ROOT / "runs/v5/report/m1.csv").set_index(["family", "policy"])
    rows = []                                                       # Table 7.1: OLLA
    for f in CH7_FAMS:
        r = m1.loc[(f, "olla")]
        cells = [check(_ci(r.se, r.se_lo, r.se_hi, 2), [(r.se, 2), (r.se_lo, 2), (r.se_hi, 2)]),
                 check(_ci(r.bler, r.bler_lo, r.bler_hi, 3), [(r.bler, 3), (r.bler_lo, 3), (r.bler_hi, 3)]),
                 check(_ci(r.viol_exec, r.viol_exec_lo, r.viol_exec_hi, 3), [(r.viol_exec, 3), (r.viol_exec_lo, 3), (r.viol_exec_hi, 3)])]
        rows.append(" & ".join([CH7_FNAME[f]] + cells) + r" \\")
    out["olla"] = rows
    rows = []                                                       # Table 7.2: ILLA and the oracle MCS
    for pol, title in (("illa", "ILLA"), ("oracle_mcs", "oracle MCS (non-causal)")):
        rows.append(r"\multicolumn{5}{l}{\emph{" + title + r"}} \\")
        for f in CH7_FAMS:
            r = m1.loc[(f, pol)]
            cells = [check(_ci(r.se, r.se_lo, r.se_hi, 2), [(r.se, 2), (r.se_lo, 2), (r.se_hi, 2)]),
                     check(_gain(r.gain, r.gain_lo, r.gain_hi), [(100 * r.gain, 1), (100 * r.gain_lo, 1), (100 * r.gain_hi, 1)]),
                     check(_ci(r.bler, r.bler_lo, r.bler_hi, 3), [(r.bler, 3), (r.bler_lo, 3), (r.bler_hi, 3)]),
                     check(_ci(r.viol_exec, r.viol_exec_lo, r.viol_exec_hi, 3), [(r.viol_exec, 3), (r.viol_exec_lo, 3), (r.viol_exec_hi, 3)])]
            rows.append(" & ".join([CH7_FNAME[f]] + cells) + r" \\")
        if pol == "illa":
            rows.append(r"\midrule")
    out["illa_oracle"] = rows
    sw = {lv: pd.read_csv(ROOT / f"runs/v5/m3/{lv}/sweep_summary.csv").query("family == 'id' and split == 'val' and seed == 0").set_index("lam")
          for lv in ("L2", "L1")}
    sel = {lv: open(ROOT / f"runs/v5/m3/{lv}/selection.txt", encoding="utf-8").read().split()[-1] for lv in ("L2", "L1")}
    rows = []                                                       # Table 7.3: the selection on ID val
    for lam in (10.0, 3.0, 1.0, 0.3, 0.1):
        cells = [f"{lam:g}"]
        for lv in ("L2", "L1"):
            r = sw[lv].loc[lam]
            ratio = r.viol_ai_exec / r.viol_safe
            c3 = [check(_f(r.se_ai, 2), [(r.se_ai, 2)]), check(_f(r.viol_ai_exec, 3), [(r.viol_ai_exec, 3)]), check(_f(ratio, 2), [(ratio, 2)])]
            if r["name"] == sel[lv]:
                c3 = [r"\textbf{" + c + "}" for c in c3]
            cells += c3
        rows.append(" & ".join(cells) + r" \\")
    out["selection"] = rows
    pt = pd.read_csv(ROOT / "runs/v5/m3/test/proposers_test.csv").query("family == 'id'").set_index(["level", "lambda", "seed"])
    rows = []                                                       # Table 7.4: the 15 candidates per level on ID test
    for lam in (10.0, 3.0, 1.0, 0.3, 0.1):
        for s in (0, 1, 2):
            cells = []
            for lv in ("L2", "L1"):
                r = pt.loc[(lv, lam, s)]
                c2 = [check(_gain(r.gain, r.gain_lo, r.gain_hi), [(100 * r.gain, 1), (100 * r.gain_lo, 1), (100 * r.gain_hi, 1)]),
                      check(_ci(r.viol_trust, r.viol_trust_lo, r.viol_trust_hi, 3), [(r.viol_trust, 3), (r.viol_trust_lo, 3), (r.viol_trust_hi, 3)])]
                if bool(r.selected):
                    c2 = [r"\textbf{" + c + "}" for c in c2]
                cells += c2
            rows.append(" & ".join([f"{lam:g}" if s == 0 else "", str(s)] + cells) + r" \\")
        if lam != 0.1:
            rows.append(r"\addlinespace")
    out["proposers"] = rows
    rows = []                                                       # Table 7.5: always-AI and the oracle gate, every family
    for lv, title in (("L2", r"level 2 (transformer, $\lambda_{\mathrm{prop}} = 0.3$)"), ("L1", r"level 1 (MLP, $\lambda_{\mathrm{prop}} = 1$)")):
        mn = pd.read_csv(A / lv / "main.csv").set_index(["family", "gate"])
        gn = pd.read_csv(ROOT / f"runs/v5/report/gain_{lv}.csv").set_index(["family", "gate"])
        rows.append(r"\multicolumn{5}{l}{\emph{" + title + r"}} \\")
        for f in CH7_FAMS:
            cells = []
            for g in ("always_ai", "oracle_gate"):
                r, q = mn.loc[(f, g)], gn.loc[(f, g)]
                cells += [check(_gain(q.gain, q.gain_lo, q.gain_hi), [(100 * q.gain, 1), (100 * q.gain_lo, 1), (100 * q.gain_hi, 1)]),
                          check(_ci(r.viol_trust, r.viol_trust_lo, r.viol_trust_hi, 3), [(r.viol_trust, 3), (r.viol_trust_lo, 3), (r.viol_trust_hi, 3)])]
            rows.append(" & ".join([CH7_FNAME[f]] + cells) + r" \\")
        if lv == "L2":
            rows.append(r"\midrule")
    out["ai"] = rows
    mn = pd.read_csv(A / "L2" / "main.csv").set_index(["family", "gate"])
    gn = pd.read_csv(ROOT / "runs/v5/report/gain_L2.csv").set_index(["family", "gate"])
    rows = [r"\multicolumn{5}{l}{\emph{gain over OLLA (\%)}} \\"]   # Table 7.6: the classical rows (level-2 intervals)
    for f in CH7_FAMS:
        rows.append(" & ".join([CH7_FNAME[f]] + [check(_gain(gn.loc[(f, p)].gain, gn.loc[(f, p)].gain_lo, gn.loc[(f, p)].gain_hi),
                                                       [(100 * gn.loc[(f, p)].gain, 1), (100 * gn.loc[(f, p)].gain_lo, 1), (100 * gn.loc[(f, p)].gain_hi, 1)])
                                                 for p in ("salad", "salad_cqi", "lts", "lts_v")]) + r" \\")
    rows += [r"\midrule", r"\multicolumn{5}{l}{\emph{violation rate}} \\"]
    for f in CH7_FAMS:
        rows.append(" & ".join([CH7_FNAME[f]] + [check(_ci(mn.loc[(f, p)].viol_exec, mn.loc[(f, p)].viol_exec_lo, mn.loc[(f, p)].viol_exec_hi, 3),
                                                       [(mn.loc[(f, p)].viol_exec, 3), (mn.loc[(f, p)].viol_exec_lo, 3), (mn.loc[(f, p)].viol_exec_hi, 3)])
                                                 for p in ("salad", "salad_cqi", "lts", "lts_v")]) + r" \\")
    out["classical"] = rows
    # derived values that chapter 7's text prints (each a column of a committed source, combined here once)
    cv = pd.read_csv(ROOT / "runs/v5/m1/curves.csv")
    cur = []
    for f in CH7_FAMS:
        o = cv[(cv.family == f) & (cv.policy == "olla")].sort_values("t")
        off, bl = o.olla_offset_db.to_numpy(), o.bler.to_numpy()
        cur.append({"family": f, "offset_end_of_warmup_share": off[127] / off[128:].mean(), "offset_mean_after_warmup": off[128:].mean(),
                    "offset_first128_after_warmup": off[128:256].mean(), "offset_last128": off[896:].mean(),
                    "offset_rise_db": off[896:].mean() - off[128:256].mean(),
                    "bler_roll16_max_after_warmup": pd.Series(bl).rolling(16, center=True, min_periods=1).mean().to_numpy()[128:].max(),
                    "bler_first64": bl[:64].mean(), "bler_128_to_895": bl[128:896].mean(), "bler_last128": bl[896:].mean()})
    pd.DataFrame(cur).to_csv(OUT / "ch7_m1_curves.csv", index=False, lineterminator="\n")
    der = []
    for lv in ("L2", "L1"):
        mn = pd.read_csv(A / lv / "main.csv").set_index(["family", "gate"])
        gn = pd.read_csv(ROOT / f"runs/v5/report/gain_{lv}.csv").set_index(["family", "gate"])
        for f in CH7_FAMS:
            ai, orc, sf = mn.loc[(f, "always_ai")], mn.loc[(f, "oracle_gate")], mn.loc[(f, "always_safe")]
            der.append({"level": lv, "family": f, "ai_gain": gn.loc[(f, "always_ai")].gain, "ai_viol": ai.viol_trust,
                        "olla_viol": sf.viol_exec, "ai_viol_over_olla": ai.viol_trust / sf.viol_exec,
                        "oracle_gain": gn.loc[(f, "oracle_gate")].gain, "oracle_viol_trust": orc.viol_trust,
                        "oracle_minus_ai_gain_pp": 100.0 * (gn.loc[(f, "oracle_gate")].gain - gn.loc[(f, "always_ai")].gain),
                        "oracle_viol_exec_minus_olla": orc.viol_exec - sf.viol_exec,
                        "best_classical_gain": max(gn.loc[(f, p)].gain for p in ("salad", "salad_cqi", "lts", "lts_v"))})
    d = pd.DataFrame(der)
    l2, l1 = d[d.level == "L2"].set_index("family"), d[d.level == "L1"].set_index("family")
    d["ai_gain_L2_minus_L1_pp"] = d.family.map(100.0 * (l2.ai_gain - l1.ai_gain))
    d.to_csv(OUT / "ch7_derived.csv", index=False, lineterminator="\n")
    seeds = []                                                      # the rule of A2.2 applied to seeds 1 and 2 (descriptive)
    for lv in ("L2", "L1"):
        s = pd.read_csv(ROOT / f"runs/v5/m3/{lv}/sweep_summary.csv").query("family == 'id' and split == 'val'")
        for k in (0, 1, 2):
            x = s[s.seed == k]
            ok = x[(x.se_ai > x.se_safe) & (x.viol_ai_exec >= 1.5 * x.viol_safe)]
            seeds.append({"level": lv, "seed": k, "selected_lambda": float(ok.lam.max()) if len(ok) else float("nan")})
    pd.DataFrame(seeds).to_csv(OUT / "ch7_selection_seeds.csv", index=False, lineterminator="\n")
    for k, rr in out.items():
        open(OUT / f"ch7_{k}_rows.tex", "w", encoding="utf-8", newline="\n").write(
            f"% generated by scripts/v5_tables.py (ch7_tables) from committed records; do not edit by hand\n" + "\n".join(rr) + "\n")
    print(f"[tables] ch7: {sum(len(v) for v in out.values())} rows in {len(out)} tables; round-trip {'ok' if bad == 0 else f'{bad} mismatches'}")
    return bad


CH8_MAIN = [("always_ai", "always-AI"), ("oracle_gate", "oracle gate$^\\ast$"), ("confidence", "confidence gate"), (None, "heuristic"),
            ("midrule", ""), ("safety_mlp", "safety MLP, 8 steps"), ("current_only", "no-memory gate"), ("midrule", "")] + \
           [(f"trust_d{d}", f"trust state, $d = {d}$") for d in (2, 8, 16, 32, 64, 128)] + [("trust_d256", "256-d reference")]


def _pct(v, lo, hi):
    return f"{_f(100.0 * v, 1)} [{_b(100.0 * lo, 1)}, {_b(100.0 * hi, 1)}]"


def ch8_tables():
    """The rows of thesis chapter 8's tables (sufficiency, H1-H3), from committed records only: runs/v5/analysis/<L>/
    main.csv, h1.csv, abl.csv, summary.json and runs/v5/report/gain_<L>.csv (the gain inside each resample, E46), with
    the memory benefit on E1 per family from runs/v5/report/h1ci_memory_<L>.csv next to d* (Table 8.4).
    Writes ch8_<table>_rows.tex and ch8_derived.csv; returns the round-trip mismatches."""
    bad = 0
    out = {}

    def check(cell, want):
        nonlocal bad
        got = _parse(cell)
        ok = len(got) == len(want) and all(abs(a - b) <= 0.5 * 10 ** (-dd) + 1e-12 for a, (b, dd) in zip(got, want))
        bad += 0 if ok else 1
        return cell

    def three(r, k, d=3, pct=False):
        sc = 100.0 if pct else 1.0
        return [(sc * r[k], 1 if pct else d), (sc * r[k + "_lo"], 1 if pct else d), (sc * r[k + "_hi"], 1 if pct else d)]

    def main_rows(lv):
        mn = pd.read_csv(A / lv / "main.csv").set_index(["family", "gate"])
        gn = pd.read_csv(ROOT / f"runs/v5/report/gain_{lv}.csv").set_index(["family", "gate"])
        heur = json.load(open(A / lv / "summary.json"))["H4"]["competitors"][1]
        rows, sec = [], []
        for g, label in CH8_MAIN:
            if g == "midrule":
                rows.append(r"\midrule")
                sec.append(r"\midrule")
                continue
            if g is None:
                g, label = heur, NAME[heur]
            r, q = mn.loc[("id", g)], gn.loc[("id", g)]
            if g == "confidence" and int(r.seeds_feasible_on_id_val or 0) == 0:
                label += "$^\\dagger$"
            ret = "100.0" if g == "always_ai" else check(_pct(r.retention, r.retention_lo, r.retention_hi), three(r, "retention", pct=True))
            fb = "0.000" if g == "always_ai" else check(_ci(r.fallback, r.fallback_lo, r.fallback_hi, 3), three(r, "fallback"))
            rows.append(" & ".join([label, check(_gain(q.gain, q.gain_lo, q.gain_hi), [(100 * q.gain, 1), (100 * q.gain_lo, 1), (100 * q.gain_hi, 1)]),
                                    ret, check(_ci(r.viol_trust, r.viol_trust_lo, r.viol_trust_hi, 3), three(r, "viol_trust")), fb]) + r" \\")
            prec = "--" if not np.isfinite(r.precision) else ("100.0" if g in ("oracle_gate",) else check(_pct(r.precision, r.precision_lo, r.precision_hi), three(r, "precision", pct=True)))
            rec = ("100.0" if g in ("always_ai", "oracle_gate") else check(_pct(r.recall, r.recall_lo, r.recall_hi), three(r, "recall", pct=True)))
            sec.append(" & ".join([label, check(_ci(r.bler, r.bler_lo, r.bler_hi, 3), three(r, "bler")),
                                   check(_ci(r.viol_exec, r.viol_exec_lo, r.viol_exec_hi, 3), three(r, "viol_exec")), prec, rec]) + r" \\")
        r = mn.loc[("id", "always_safe")]
        sec.insert(0, " & ".join(["OLLA (always safe)", check(_ci(r.bler, r.bler_lo, r.bler_hi, 3), three(r, "bler")),
                                  check(_ci(r.viol_exec, r.viol_exec_lo, r.viol_exec_hi, 3), three(r, "viol_exec")), "--", "0.0"]) + r" \\")
        return rows, sec

    out["main_L2"], out["secondary_L2"] = main_rows("L2")
    out["main_L1"], _ = main_rows("L1")
    h1 = pd.read_csv(A / "L2" / "h1.csv")
    x = h1[(h1.bootstrap == "tile") & (h1.family == "id")].sort_values("d", ascending=False)
    hc = with_h1ci("L2")[0].set_index(["family", "d"])
    rows = []
    for _, r in x.iterrows():                                       # line 1: point [two-sided 95 %]; line 2: (the rule's bound)
        c = hc.loc[("id", int(r.d))]
        top, low = [str(int(r.d))], [""]
        for e in ("E1", "E2", "E3"):
            top.append(check(_ci(c[f"R_{e}"], c[f"R_{e}_lo"], c[f"R_{e}_hi"], 2), [(c[f"R_{e}"], 2), (c[f"R_{e}_lo"], 2), (c[f"R_{e}_hi"], 2)]))
            low.append(check(f"({_b(r[f'R_{e}_q05'], 3)})", [(r[f"R_{e}_q05"], 3)]))   # the bound decides at 0.8: 3 decimals; a bound keeps its sign
        for k in ("S", "V"):                                        # in units of 10^-3 (the limit 0.01 = 10)
            top.append(check(_ci(1e3 * c[k], 1e3 * c[f"{k}_lo"], 1e3 * c[f"{k}_hi"], 1),
                             [(1e3 * c[k], 1), (1e3 * c[f"{k}_lo"], 1), (1e3 * c[f"{k}_hi"], 1)]))
            low.append(check(f"({_b(1e3 * r[f'{k}_q95'], 1)})", [(1e3 * r[f"{k}_q95"], 1)]))
        top.append(("passes" if bool(r["pass"]) else "fails") if bool(r.in_sequence) else "--")
        low.append("")
        rows += [" & ".join(top) + r" \\", " & ".join(low) + r" \\"]
    out["h1"] = rows
    fams = [("id", "ID (deciding)"), ("mild", "mild"), ("hard", "hard"), ("f_delay", r"f\_delay"), ("f_cqi", r"f\_cqi"),
            ("f_mobility", r"f\_mobility"), ("f_load", r"f\_load")]
    sm = {lv: json.load(open(A / lv / "summary.json"))["H1"] for lv in ("L2", "L1")}
    mem = {lv: with_h1ci(lv)[1].set_index(["family", "endpoint"]) for lv in ("L2", "L1")}
    rows = []
    for f, label in fams:
        cells = [label]
        for lv in ("L2", "L1"):
            v = sm[lv][f]
            b = mem[lv].loc[(f, "E1")]                              # the memory benefit on E1 with its two-sided interval, in
            cells.append(check(_ci(1e3 * b.point, 1e3 * b.lo, 1e3 * b.hi, 1),      # units of 10^-3 bit/RE (V5 log 105)
                               [(1e3 * b.point, 1), (1e3 * b.lo, 1), (1e3 * b.hi, 1)]))
            ds = "none" if v["d_star"] is None else str(int(v["d_star"]))
            if v["testable"] != ["E1", "E2", "E3"]:
                ds += " (" + ", ".join(v["testable"]) + ")"
            cells.append(ds)
        rows.append(" & ".join(cells) + r" \\")
    out["dstar"] = rows
    ab = pd.read_csv(A / "L2" / "abl.csv")
    rows = []
    names = {"no_harq": "ACK/NACK history", "no_olla": "OLLA offset", "no_safe_state": "offset and safe proposal", "no_meta": "scenario metadata"}
    for base in ("no_harq", "no_olla", "no_safe_state", "no_meta"):
        for d in (16, 64):
            g = f"{base}_d{d}"
            for e, col, sign in (("E1", "se_minus_full", -1.0), ("E2", "E2_minus_full", 1.0), ("E3", "E3_minus_full", 1.0)):
                cells = [(f"{names[base]}, $d = {d}$" if e == "E1" else ""), e]
                for f in ("id", "mild", "hard"):
                    r = ab[(ab.family == f) & (ab.ablation == g)].iloc[0]
                    v, lo, hi = sign * 1e3 * r[col], sign * 1e3 * r[col + ("_hi" if sign < 0 else "_lo")], sign * 1e3 * r[col + ("_lo" if sign < 0 else "_hi")]
                    cells.append(check(_ci(v, lo, hi, 2), [(v, 2), (lo, 2), (hi, 2)]))
                rows.append(" & ".join(cells) + r" \\")
            if not (base == "no_meta" and d == 64):
                rows.append(r"\addlinespace")
    out["ablation"] = rows
    der = []                                                        # values the text derives (each once)
    for lv in ("L2", "L1"):
        mn = pd.read_csv(A / lv / "main.csv")
        idr = mn[mn.family == "id"]
        learned = idr[idr.gate.str.startswith(("trust_d", "current_only", "safety_mlp"))]
        der.append({"level": lv, "learned_gain_min": None, "learned_viol_min": learned.viol_trust.min(), "learned_viol_max": learned.viol_trust.max(),
                    "learned_ret_min": learned.retention.min(), "learned_ret_max": learned.retention.max(),
                    "learned_fallback_min": learned.fallback.min(), "learned_fallback_max": learned.fallback.max(),
                    "learned_prec_min": learned.precision.min(), "learned_prec_max": learned.precision.max(),
                    "learned_recall_min": learned.recall.min(), "learned_recall_max": learned.recall.max(),
                    "learned_bler_min": learned.bler.min(), "learned_bler_max": learned.bler.max(),
                    "learned_viol_exec_min": learned.viol_exec.min(), "learned_viol_exec_max": learned.viol_exec.max(),
                    "learned_seeds_feasible_share": float((learned.seeds_feasible_on_id_val / learned.seeds).min())})
        gn = pd.read_csv(ROOT / f"runs/v5/report/gain_{lv}.csv")
        gl = gn[(gn.family == "id") & gn.gate.str.startswith(("trust_d", "current_only", "safety_mlp"))]
        der[-1]["learned_gain_min"], der[-1]["learned_gain_max"] = gl.gain.min(), gl.gain.max()
    pd.DataFrame(der).to_csv(OUT / "ch8_derived.csv", index=False, lineterminator="\n")
    sw = []                                                         # sweep: trust d16 minus the reference, candidate by candidate
    for lv in ("L2", "L1"):
        s = pd.read_csv(ROOT / f"runs/v5/report/sweep_{lv}.csv")
        s = s[(s.family == "id") & s.point.str.startswith("q")]
        a, b = s[s.gate == "trust_d16"].set_index("point"), s[s.gate == "trust_d256"].set_index("point")
        for q in a.index:
            sw.append({"level": lv, "point": q, "coverage_d16": a.loc[q, "coverage"], "coverage_d256": b.loc[q, "coverage"],
                       "risk_d16_minus_d256": a.loc[q, "risk"] - b.loc[q, "risk"]})
    pd.DataFrame(sw).to_csv(OUT / "ch8_sweep_derived.csv", index=False, lineterminator="\n")
    for k, rr in out.items():
        open(OUT / f"ch8_{k}_rows.tex", "w", encoding="utf-8", newline="\n").write(
            f"% generated by scripts/v5_tables.py (ch8_tables) from committed records; do not edit by hand\n" + "\n".join(rr) + "\n")
    print(f"[tables] ch8: {sum(len(v) for v in out.values())} rows in {len(out)} tables; round-trip {'ok' if bad == 0 else f'{bad} mismatches'}")
    return bad


def _s(v, d):
    """a signed value (H4 differences and bounds): an explicit sign, also on a value that rounds to zero."""
    return f"{v:+.{d}f}".replace("-", MINUS)


LEARNED = ("trust_d", "current_only", "safety_mlp")              # the learned gates of the main comparison (no ablations)


def ch9_tables():
    """The rows of thesis chapter 9's tables (distribution shift, H4, calibration, the upper-bound rule), from committed
    records only: runs/v5/analysis/<L>/main.csv, h4.csv, h4_factor.csv, cal.csv, temperature.csv, ub.csv, ub_seed.csv,
    per_seed.csv and summary.json. Writes ch9_<table>_rows.tex and ch9_derived.csv; returns the round-trip mismatches."""
    bad = 0
    out = {}

    def check(cell, want):
        nonlocal bad
        got = _parse(cell)
        ok = len(got) == len(want) and all(abs(a - b) <= 0.5 * 10 ** (-dd) + 1e-12 for a, (b, dd) in zip(got, want))
        bad += 0 if ok else 1
        return cell

    def ci3(r, k, d):
        return check(_ci(r[k], r[k + "_lo"], r[k + "_hi"], d), [(r[k], d), (r[k + "_lo"], d), (r[k + "_hi"], d)])

    s2 = json.load(open(A / "L2" / "summary.json"))
    heur2 = s2["H4"]["competitors"][1]
    mn = pd.read_csv(A / "L2" / "main.csv").set_index(["family", "gate"])
    gates = ["confidence", heur2, "trust_d256", "trust_d16"]
    rows = [r"\multicolumn{5}{l}{\emph{conditional violation rate $\mathrm{Viol}_{\mathrm{trust}}$}} \\"]   # Table 9.1: shift
    for f in CH7_FAMS:
        rows.append(" & ".join([CH7_FNAME[f]] + [ci3(mn.loc[(f, g)], "viol_trust", 3) for g in gates]) + r" \\")
    rows += [r"\midrule", r"\multicolumn{5}{l}{\emph{gain retention (\%)}} \\"]
    for f in CH7_FAMS:
        rows.append(" & ".join([CH7_FNAME[f]] + [check(_pct(mn.loc[(f, g)].retention, mn.loc[(f, g)].retention_lo, mn.loc[(f, g)].retention_hi),
                                                        [(100 * mn.loc[(f, g)].retention, 1), (100 * mn.loc[(f, g)].retention_lo, 1),
                                                         (100 * mn.loc[(f, g)].retention_hi, 1)]) for g in gates]) + r" \\")
    rows += [r"\midrule", r"\multicolumn{5}{l}{\emph{loss advantage over OLLA, $A_f$}} \\"]
    for f in CH7_FAMS:
        rows.append(" & ".join([CH7_FNAME[f]] + [ci3(mn.loc[(f, g)], "loss_adv", 2) for g in gates]) + r" \\")
    out["shift"] = rows
    rows = []                                                       # Table 9.2: H4 at both levels
    hcount = []
    for lv in ("L2", "L1"):
        s = json.load(open(A / lv / "summary.json"))["H4"]
        comp = s["competitors"]
        h4 = pd.read_csv(A / lv / "h4.csv")
        rows.append(r"\multicolumn{7}{l}{\emph{level " + lv[1] + ", heuristic rule: " + NAME[comp[1]].replace("rule: ", "") + r"}} \\")
        for f in CH7_FAMS:
            cells = [CH7_FNAME[f] + ("$^\\ast$" if f in ("mild", "hard") else "")]
            for c in comp:
                r = h4[(h4.family == f) & (h4.gate == "trust_d16") & (h4.competitor == c)].iloc[0]
                cells += [check(f"{_s(r.level, 3)} [{_b(r.level_lo, 3)}, {_b(r.level_hi, 3)}]", [(r.level, 3), (r.level_lo, 3), (r.level_hi, 3)]),
                          check(_s(r.level_q05, 3), [(r.level_q05, 3)])]
            lg = h4[(h4.family == f) & h4.gate.str.startswith(LEARNED)]
            holds = lg.groupby("gate").level_q05.apply(lambda q: bool(np.isfinite(q).all() and (q > 0).all()))
            if bool(s["families"][f]) != bool(holds.loc["trust_d16"]):
                bad += 1                                            # the verdict of summary.json and the table must agree
            hcount.append({"level": lv, "family": f, "holds_d16": bool(holds.loc["trust_d16"]), "learned_holding": int(holds.sum()),
                           "learned_h4": int(len(holds)), "learned_holding_names": ",".join(sorted(holds.index[holds]))})
            cells += (["--", "--"] if f == "id" else [("yes" if holds.loc["trust_d16"] else "no"), f"{int(holds.sum())}/{len(holds)}"])
            rows.append(" & ".join(cells) + r" \\")
        if lv == "L2":
            rows.append(r"\midrule")
    out["h4"] = rows
    cal = pd.read_csv(A / "L2" / "cal.csv")                         # Table 9.3: calibration (closed loop at the operating point)
    cal = cal[cal.set == "a"].set_index(["family", "gate"])
    cg = ["current_only", "trust_d16", "trust_d64", "trust_d256"]
    rows = [r"\multicolumn{5}{l}{\emph{expected calibration error}} \\"]
    for f in CH7_FAMS:
        rows.append(" & ".join([CH7_FNAME[f]] + [ci3(cal.loc[(f, g)], "ece", 3) for g in cg]) + r" \\")
    rows += [r"\midrule", r"\multicolumn{5}{l}{\emph{maximum calibration error}} \\"]
    for f in CH7_FAMS:
        rows.append(" & ".join([CH7_FNAME[f]] + [ci3(cal.loc[(f, g)], "mce", 3) for g in cg]) + r" \\")
    out["calibration"] = rows
    ub = pd.read_csv(A / "L2" / "ub.csv").set_index(["family", "gate"])   # Table 9.4: the upper-bound rule, trust d16
    rows = []
    for f in CH7_FAMS:
        u = ub.loc[(f, "trust_d16")]
        r = mn.loc[(f, "trust_d16")]
        rows.append(" & ".join([CH7_FNAME[f], ci3(r, "viol_trust", 3),
                                check(_ci(u.ub_viol_trust, u.ub_viol_trust_lo, u.ub_viol_trust_hi, 3),
                                      [(u.ub_viol_trust, 3), (u.ub_viol_trust_lo, 3), (u.ub_viol_trust_hi, 3)]),
                                check(_pct(r.retention, r.retention_lo, r.retention_hi),
                                      [(100 * r.retention, 1), (100 * r.retention_lo, 1), (100 * r.retention_hi, 1)]),
                                check(_pct(u.ub_retention, u.ub_retention_lo, u.ub_retention_hi),
                                      [(100 * u.ub_retention, 1), (100 * u.ub_retention_lo, 1), (100 * u.ub_retention_hi, 1)])]) + r" \\")
        if abs(u.primary_viol_trust - r.viol_trust) > 1e-12:
            bad += 1                                                # ub.csv's primary column is main.csv's operating point
    out["ub"] = rows
    der = []                                                        # values the text derives (each once)
    for lv in ("L2", "L1"):
        m = pd.read_csv(A / lv / "main.csv")
        lg = m[m.gate.str.startswith(LEARNED)]
        ps = pd.read_csv(A / lv / "per_seed.csv")
        cl = pd.read_csv(A / lv / "cal.csv")
        cl = cl[cl.gate.str.startswith(LEARNED)]
        ca, cb = cl[cl.set == "a"].set_index(["family", "gate"]), cl[cl.set == "ts_a"].set_index(["family", "gate"])
        tp = pd.read_csv(A / lv / "temperature.csv")
        tp = tp[tp.gate.str.startswith(LEARNED)]
        us = pd.read_csv(A / lv / "ub_seed.csv")
        for f in CH7_FAMS:
            x = lg[lg.family == f]
            row = {"level": lv, "family": f, "learned": int(len(x)),
                   "learned_viol_min": x.viol_trust.min(), "learned_viol_max": x.viol_trust.max(),
                   "learned_viol_lo_min": x.viol_trust_lo.min(), "learned_ret_min": x.retention.min(), "learned_ret_max": x.retention.max(),
                   "learned_fallback_min": x.fallback.min(), "learned_fallback_max": x.fallback.max(),
                   "learned_loss_adv_min": x.loss_adv.min(), "learned_loss_adv_max": x.loss_adv.max()}
            for g in ("trust_d16", "trust_d256", "current_only"):
                y = ps[(ps.family == f) & (ps.gate == g)]
                row[f"seeds_{g}"] = int(len(y))
                row[f"seed_viol_min_{g}"], row[f"seed_viol_max_{g}"] = y.viol_trust.min(), y.viol_trust.max()
                row[f"seed_ret_min_{g}"], row[f"seed_ret_max_{g}"] = y.retention.min(), y.retention.max()
            ks = ["ece", "mce", "brier", "logloss"]
            d = cb.loc[f][ks] - ca.loc[f][ks]                       # after minus before temperature scaling, every learned gate
            for k in ks:
                row[f"scaling_abs_change_max_{k}"] = float(d[k].abs().max())
            der.append(row)
        der[-1]["temperature_min"], der[-1]["temperature_max"] = float(tp.T_min.min()), float(tp.T_max.max())
        der[-1]["temperature_seeds_at_bound"] = int(tp.seeds_at_search_bound.sum())
        ubl = pd.read_csv(A / lv / "ub.csv")                         # the upper-bound rule over the 14 learned gates, per family
        ubl = ubl[ubl.gate.str.startswith(LEARNED)]
        alpha = float(json.load(open(A / lv / "summary.json"))["alpha"])
        for row in der[-len(CH7_FAMS):]:
            y = ubl[ubl.family == row["family"]]
            row.update({"ub_learned": int(len(y)), "ub_learned_viol_min": y.ub_viol_trust.min(), "ub_learned_viol_max": y.ub_viol_trust.max(),
                        "ub_learned_all_include_alpha": int(((y.ub_viol_trust_lo <= alpha) & (y.ub_viol_trust_hi >= alpha)).all()),
                        "ub_learned_all_above_alpha": int((y.ub_viol_trust_lo > alpha).all()),
                        "ub_learned_ret_min": y.ub_retention.min(), "ub_learned_ret_max": y.ub_retention.max()})
        cands, etas, n_sd = [], [], 0                                # temperature scaling (A2.10): every learned-gate candidate
        for sd in sorted((A.parent / "eval" / lv).glob("s[0-9]*")):  # threshold and operating threshold, from the committed
            mt = json.load(open(sd / "meta.json"))                  # meta.json / operating.csv of every seed
            op = pd.read_csv(sd / "operating.csv")
            for gname, cl in mt.get("candidates", {}).items():
                if gname.startswith(LEARNED):
                    cands += [float(e) for e in cl]
                    n_sd += 1
            etas += [float(e) for e in op[op.gate.str.startswith(LEARNED)].eta]
        der[-1]["ts_gate_seeds_checked"] = n_sd
        der[-1]["ts_candidates_min"], der[-1]["ts_candidates_max"] = min(cands), max(cands)
        der[-1]["ts_operating_eta_min"], der[-1]["ts_operating_eta_max"] = min(etas), max(etas)
        der[-1]["ts_all_inside_clip"] = int(all(1e-6 < e < 1 - 1e-6 for e in cands + etas))   # v5_analysis P_CLIP
        u16 = us[us.gate == "trust_d16"]
        der[-1]["ub_d16_seeds_passed"], der[-1]["ub_d16_seeds"] = int(u16.passed.sum()), int(len(u16))
        der[-1]["ub_d16_chosen_unique"] = ",".join(sorted(u16.chosen.unique()))
        sq = pd.read_csv(ROOT / f"runs/v5/report/sweep_{lv}.csv")         # the quantile level of a candidate name (q00 .. q14)
        sq = sq[(sq.family == "id") & (sq.gate == "trust_d16") & sq.point.str.startswith("q")].set_index("point")["quantile"]
        ch = u16.chosen.unique()
        der[-1]["ub_d16_chosen_quantile"] = float(sq.loc[ch[0]]) if len(ch) == 1 and ch[0] in sq.index else float("nan")
    d = pd.DataFrame(der).merge(pd.DataFrame(hcount), on=["level", "family"], how="left")
    d.to_csv(OUT / "ch9_derived.csv", index=False, lineterminator="\n")
    rl = []                                                         # the reliability diagrams (set a, pooled bins): largest gaps
    for lv in ("L2", "L1"):
        r = pd.read_csv(A / lv / "reliability.csv")
        r = r[(r.set == "a") & (r.n > 0)].copy()
        r["pred"], r["obs"] = r.p_sum / r.n, r.y_sum / r.n
        r["gap"] = r.obs - r.pred
        for (f, g), x in r.groupby(["family", "gate"]):
            if not str(g).startswith(LEARNED):
                continue
            hi, lo = x.loc[x.gap.idxmax()], x.loc[x.gap.idxmin()]
            rl.append({"level": lv, "family": f, "gate": g, "gap_max": hi.gap, "pred_at_gap_max": hi.pred, "gap_min": lo.gap,
                       "pred_at_gap_min": lo.pred, "abs_gap_max": float(x.gap.abs().max())})
    pd.DataFrame(rl).to_csv(OUT / "ch9_reliability.csv", index=False, lineterminator="\n")
    for k, rr in out.items():
        open(OUT / f"ch9_{k}_rows.tex", "w", encoding="utf-8", newline="\n").write(
            f"% generated by scripts/v5_tables.py (ch9_tables) from committed records; do not edit by hand\n" + "\n".join(rr) + "\n")
    print(f"[tables] ch9: {sum(len(v) for v in out.values())} rows in {len(out)} tables; round-trip {'ok' if bad == 0 else f'{bad} mismatches'}")
    return bad


def _sig(v, n=3):
    """a positive time with n significant digits (µs): (text, decimals); 1,000 and above with a thousands comma."""
    if v >= 10 ** (n - 1):
        return f"{v:,.0f}", 0
    d = n - 1 - int(np.floor(np.log10(v)))
    return f"{v:.{d}f}", d


def ch10_tables():
    """The rows of thesis chapter 10's tables (latency and memory), from the committed part-3 records only:
    runs/v5/m7/<L>/prof/latency.csv and memory.csv, floor/floor.csv, floor/flops.csv and floor/parity.csv,
    batch/batch.csv and e2e/e2e.csv. Times in µs (Tables 10.1-10.2) or ms (Table 10.3). Writes ch10_<table>_rows.tex
    and ch10_derived.csv; returns the round-trip mismatches."""
    bad = 0
    out = {}

    def check(cell, want):
        nonlocal bad
        got = _parse(cell.replace(",", "").replace(r"\,M", ""))
        ok = len(got) == len(want) and all(abs(a - b) <= 0.5 * 10 ** (-dd) + 1e-9 for a, (b, dd) in zip(got, want))
        bad += 0 if ok else 1
        return cell

    def us(v):                                                       # ms -> µs cell with 3 significant digits, checked
        s, d = _sig(1000.0 * v)
        return check(s, [(1000.0 * v, d)])

    M7 = ROOT / "runs/v5/m7"
    lat = pd.read_csv(M7 / "L2/prof/latency.csv")
    mem = pd.read_csv(M7 / "L2/prof/memory.csv")
    flr = pd.read_csv(M7 / "L2/floor/floor.csv")
    mac = pd.read_csv(M7 / "L2/floor/flops.csv").set_index("gate")
    tg = {dev: lat[(lat.quantity == "T_gate") & (lat.device == dev) & (lat.clock == ("wall" if dev == "cpu" else "event"))].set_index("gate")
          for dev in ("cpu", "cuda")}
    fc = flr[flr.quantity == "T_floor_call"].set_index("gate")
    mm = mem[mem.device == "cpu"].set_index("gate")
    s2 = json.load(open(A / "L2" / "summary.json"))
    heur = s2["H4"]["competitors"][1]
    order = [("confidence", "confidence gate"), (heur, NAME[heur]), ("midrule", ""), ("safety_mlp", "safety MLP, 8 steps"),
             ("current_only", "no-memory gate"), ("midrule", "")] + \
            [(f"trust_d{d}", f"trust state, $d = {d}$") for d in (2, 8, 16, 32, 64, 128)] + \
            [("trust_d256", "256-d reference"), ("midrule", ""), ("proposer", "level-2 proposer")]
    rows = []                                                       # Table 10.1: latency and model size (plan 10.4)
    for g, label in order:
        if g == "midrule":
            rows.append(r"\midrule")
            continue
        p = int(mm.loc[g, "params"])
        st = "--" if g == "proposer" else f"{int(mm.loc[g, 'carried_state_bytes']):,}"
        if g in mac.index:
            mv = float(mac.loc[g, "mac"])
            ms = check(f"{mv / 1e6:.2f}" + r"\,M", [(mv / 1e6, 2)]) if mv >= 1e6 else check(f"{int(mv):,}", [(mv, 0)])
        else:
            ms = "--"
        cells = [label, check(f"{p:,}", [(p, 0)]), st, ms]
        for dev in ("cpu", "cuda"):
            r = tg[dev].loc[g]
            cells += [us(r["median"]), us(r.p95), us(r.p99)]
        cells.append(us(fc.loc[g, "median"]) if g in fc.index else "--")
        rows.append(" & ".join(cells) + r" \\")
    out["cost"] = rows
    bt = pd.read_csv(M7 / "L2/batch/batch.csv")                       # Table 10.2: time per link against the batch size
    rows = []
    for g, label in [("confidence", "confidence gate"), (heur, NAME[heur]), ("trust_d16", "trust state, $d = 16$"),
                     ("trust_d64", "trust state, $d = 64$"), ("trust_d256", "256-d reference"), ("current_only", "no-memory gate"),
                     ("safety_mlp", "safety MLP, 8 steps"), ("proposer", "level-2 proposer")]:
        cells = [label]
        for dev in ("cpu", "cuda"):
            for b in (1, 8, 64, 500):
                v = float(bt[(bt.gate == g) & (bt.device == dev) & (bt.batch == b)].us_per_link.iloc[0])
                s, d = _sig(v)
                cells.append(check(s, [(v, d)]))
        rows.append(" & ".join(cells) + r" \\")
    out["batch"] = rows
    e2 = pd.read_csv(M7 / "L2/e2e/e2e.csv")                           # Table 10.3: the whole opportunity, one CPU thread (ms)
    rows = []
    for g, label in [("confidence", "confidence gate"), (heur, NAME[heur]), ("safety_mlp", "safety MLP, 8 steps"),
                     ("current_only", "no-memory gate"), ("trust_d16", "trust state, $d = 16$"), ("trust_d64", "trust state, $d = 64$"),
                     ("trust_d256", "256-d reference")]:
        x = e2[(e2.gate == g) & (e2.device == "cpu")].set_index("quantity")
        cells = [label] + [check(f"{x.loc[q, 'median']:.3f}", [(x.loc[q, "median"], 3)]) for q in ("T_feat", "T_prop", "T_gate")]
        cells.append(check(f"{x.loc['T_e2e', 'median']:.3f} [{x.loc['T_e2e', 'p99']:.3f}]", [(x.loc["T_e2e", "median"], 3), (x.loc["T_e2e", "p99"], 3)]))
        cells.append(check(f"{x.loc['T_safe', 'median']:.3f}", [(x.loc["T_safe", "median"], 3)]))   # the OLLA update (A2.13 split)
        cells.append(check(f"{x.loc['T_e2e_with_fallback', 'median']:.3f}", [(x.loc["T_e2e_with_fallback", "median"], 3)]))
        rows.append(" & ".join(cells) + r" \\")
    out["e2e"] = rows
    der = {}                                                        # values the text derives (each once)
    trust = [f"trust_d{d}" for d in (2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 128)]
    learned = trust + ["trust_d256", "current_only", "safety_mlp"]
    for dev, k in (("cpu", "cpu"), ("cuda", "gpu")):
        der[f"trust_{k}_median_min"], der[f"trust_{k}_median_max"] = tg[dev].loc[trust, "median"].min(), tg[dev].loc[trust, "median"].max()
        der[f"trust_{k}_p99_max"] = tg[dev].loc[trust, "p99"].max()
        der[f"gates_{k}_p99_max"] = tg[dev].loc[learned + ["confidence", heur], "p99"].max()
        sp = lat[(lat.quantity == "T_gate") & (lat.device == dev) & (lat.clock == ("wall" if dev == "cpu" else "event")) & lat.gate.isin(learned + ["proposer"])]
        der[f"repeat_spread_{k}_max"] = float(((sp.median_max - sp.median_min) / sp["median"]).max())
    der["trust_params_min"], der["trust_params_max"] = int(mm.loc[trust, "params"].min()), int(mm.loc[trust, "params"].max())
    der["trust_state_min"], der["trust_state_max"] = int(mm.loc[trust, "carried_state_bytes"].min()), int(mm.loc[trust, "carried_state_bytes"].max())
    der["trust_floor_min"], der["trust_floor_max"] = fc.loc[trust, "median"].min(), fc.loc[trust, "median"].max()
    rat = tg["cpu"].loc[trust, "median"] / fc.loc[trust, "median"]
    der["trust_pytorch_over_floor_min"], der["trust_pytorch_over_floor_max"] = float(rat.min()), float(rat.max())
    for q in ("T_phi", "T_R"):
        for dev, clk, k in (("cpu", "wall", "cpu"), ("cuda", "event", "gpu")):
            der[f"d16_{q}_{k}"] = float(lat[(lat.gate == "trust_d16") & (lat.quantity == q) & (lat.device == dev) & (lat.clock == clk)]["median"].iloc[0])
    der["d16_floor_net"] = float(flr[(flr.gate == "trust_d16") & (flr.quantity == "T_floor_net")]["median"].iloc[0])
    for g in ("trust_d16", "trust_d32"):
        der[f"{g}_params_share_of_ref"] = float(mm.loc[g, "params"] / mm.loc["trust_d256", "params"])
        der[f"{g}_mac_share_of_ref"] = float(mac.loc[g, "mac"] / mac.loc["trust_d256", "mac"])
    der["ref_over_d16_params"] = float(mm.loc["trust_d256", "params"] / mm.loc["trust_d16", "params"])
    der["ref_over_d16_mac"] = float(mac.loc["trust_d256", "mac"] / mac.loc["trust_d16", "mac"])
    der["ref_over_d16_cpu"] = float(tg["cpu"].loc["trust_d256", "median"] / tg["cpu"].loc["trust_d16", "median"])
    der["ref_over_d16_floor"] = float(fc.loc["trust_d256", "median"] / fc.loc["trust_d16", "median"])
    der["ref_over_d16_gpu"] = float(tg["cuda"].loc["trust_d256", "median"] / tg["cuda"].loc["trust_d16", "median"])
    gm = mem[mem.device == "cuda"].set_index("gate")
    der["trust_gpu_overhead_mb_min"], der["trust_gpu_overhead_mb_max"] = gm.loc[trust, "cuda_overhead"].min() / 1e6, gm.loc[trust, "cuda_overhead"].max() / 1e6
    der["ref_gpu_overhead_mb"] = gm.loc["trust_d256", "cuda_overhead"] / 1e6
    der["small_gpu_overhead_kb_max"] = gm.loc[["current_only", "safety_mlp"], "cuda_overhead"].max() / 1e3
    der["d16_weights_kb"], der["ref_weights_kb"] = mm.loc["trust_d16", "state_dict_bytes"] / 1e3, mm.loc["trust_d256", "state_dict_bytes"] / 1e3
    par = pd.read_csv(M7 / "L2/floor/parity.csv")
    der["parity_gates_max"] = float(par[par.gate != "proposer"].parity_max_abs_diff.max())
    der["parity_proposer_max"] = float(par[par.gate == "proposer"].parity_max_abs_diff.max())
    der["parity_all_ok"] = int(par.parity_ok.all())
    der["mac_checks_exact"] = int((mac.check == "exact").all())
    lat1 = pd.read_csv(M7 / "L1/prof/latency.csv")
    for dev, clk, k in (("cpu", "wall", "cpu"), ("cuda", "event", "gpu")):
        t1 = lat1[(lat1.quantity == "T_gate") & (lat1.device == dev) & (lat1.clock == clk)].set_index("gate")
        common = [g for g in learned if g in t1.index]
        rel = t1.loc[common, "median"] / tg[dev].loc[common, "median"] - 1.0
        der[f"l1_vs_l2_{k}_min"], der[f"l1_vs_l2_{k}_max"] = float(rel.min()), float(rel.max())
        der[f"l1_proposer_{k}"] = float(t1.loc["proposer", "median"])
    x = e2[(e2.gate == "trust_d16")].set_index(["device", "quantity"])
    der["d16_e2e_olla_cpu"] = float(x.loc[("cpu", "T_e2e_with_fallback"), "median"] - x.loc[("cpu", "T_e2e"), "median"])
    der["d16_e2e_gpu"], der["d16_e2e_with_olla_gpu"] = float(x.loc[("cuda", "T_e2e"), "median"]), float(x.loc[("cuda", "T_e2e_with_fallback"), "median"])
    der["d16_feat_plus_prop_cpu"] = float(x.loc[("cpu", "T_feat"), "median"] + x.loc[("cpu", "T_prop"), "median"])
    der["ref_over_d16_state"] = float(mm.loc["trust_d256", "carried_state_bytes"] / mm.loc["trust_d16", "carried_state_bytes"])
    der["learned_cpu_median_min"], der["learned_cpu_median_max"] = tg["cpu"].loc[learned, "median"].min(), tg["cpu"].loc[learned, "median"].max()
    der["learned_floor_min"], der["learned_floor_max"] = fc.loc[learned, "median"].min(), fc.loc[learned, "median"].max()
    b500 = bt[(bt.device == "cpu") & (bt.batch == 500)].set_index("gate").us_per_link
    der["ref_over_d16_per_link_cpu_500"] = float(b500.loc["trust_d256"] / b500.loc["trust_d16"])
    cd = pd.read_csv(M7 / "conditions.csv")                          # the machine before every timed block (V5 log 38)
    der["conditions_blocks"], der["conditions_load_max"] = int(len(cd)), float(cd.load1.max())
    der["conditions_gpu_other_processes_max"] = int(cd.gpu_other_processes.max())
    der["conditions_governor_all_performance"] = int((cd.governor == "performance").all())
    mi = pd.read_csv(A / "L2" / "main.csv")
    tr = mi[(mi.family == "id") & mi.gate.isin(trust)]
    der["trust_id_viol_min"], der["trust_id_viol_max"] = tr.viol_trust.min(), tr.viol_trust.max()
    der["trust_id_ret_min"], der["trust_id_ret_max"] = tr.retention.min(), tr.retention.max()
    ri = mi[mi.family == "id"].set_index("gate").retention
    der["id_ret_ref_minus_d16_pp"] = float(100.0 * (ri.loc["trust_d256"] - ri.loc["trust_d16"]))
    for q in ("T_phi", "T_R"):                                       # the plan's two forward passes over the trust-state sizes
        for dev, clk, k in (("cpu", "wall", "cpu"), ("cuda", "event", "gpu")):
            y = lat[(lat.quantity == q) & (lat.device == dev) & (lat.clock == clk) & lat.gate.isin(trust)]["median"]
            der[f"trust_{q}_{k}_min"], der[f"trust_{q}_{k}_max"] = float(y.min()), float(y.max())
    for dev, k in (("cpu", "cpu"), ("cuda", "gpu")):                 # host memory of the profiling process, every gate
        y = mem[mem.device == dev]
        der[f"rss_after_{k}_gb_min"], der[f"rss_after_{k}_gb_max"] = y.rss_after.min() / 1e9, y.rss_after.max() / 1e9
        der[f"rss_peak_{k}_gb_min"], der[f"rss_peak_{k}_gb_max"] = y.rss_peak.min() / 1e9, y.rss_peak.max() / 1e9
    der["gpu_baseline_mb_min"], der["gpu_baseline_mb_max"] = gm.cuda_baseline.min() / 1e6, gm.cuda_baseline.max() / 1e6
    der["gpu_peak_mb_max"] = gm.cuda_peak.max() / 1e6
    der["ref_over_slowest_trust_gpu"] = float(tg["cuda"].loc["trust_d256", "median"] / tg["cuda"].loc[trust, "median"].max())
    der["ref_margin_over_slowest_trust_gpu"] = der["ref_over_slowest_trust_gpu"] - 1.0
    der["slowest_trust_gpu_d"] = int(tg["cuda"].loc[trust, "median"].idxmax().split("_d")[1])
    der["olla_update_cpu_min"] = float(e2[(e2.device == "cpu") & (e2.quantity == "T_safe")]["median"].min())
    der["olla_update_cpu_max"] = float(e2[(e2.device == "cpu") & (e2.quantity == "T_safe")]["median"].max())
    pd.DataFrame([der]).to_csv(OUT / "ch10_derived.csv", index=False, lineterminator="\n")
    for k, rr in out.items():
        open(OUT / f"ch10_{k}_rows.tex", "w", encoding="utf-8", newline="\n").write(
            f"% generated by scripts/v5_tables.py (ch10_tables) from committed records; do not edit by hand\n" + "\n".join(rr) + "\n")
    print(f"[tables] ch10: {sum(len(v) for v in out.values())} rows in {len(out)} tables; round-trip {'ok' if bad == 0 else f'{bad} mismatches'}")
    return bad


def appB_tables():
    """The rows of the thesis appendix table on the post hoc paired comparison (V5 log 106): the proposer candidate
    with the lowest validation loss, run without a gate, minus the gated system (trust state, d = 16), per level and
    test family, from runs/v5/posthoc/ungated_paired/paired_<L>.csv and .json (scripts/v5_posthoc_ungated_paired.py).
    Per family, for level 2 and level 1 side by side: the gain difference in percentage points and the difference of the
    violation rate of the executed actions, each with its two-sided 95 % interval (the BLER and loss differences stay in
    the output files). The first line is the header that names each level's candidate (lambda and seed from the json).
    Writes appB_paired_rows.tex; returns the round-trip mismatches. Skipped if the post hoc outputs do not exist."""
    src = ROOT / "runs/v5/posthoc/ungated_paired"
    if not all((src / f"paired_{lv}.{e}").exists() for lv in ("L2", "L1") for e in ("csv", "json")):
        print("[tables] appB: no post hoc paired outputs: skipped")
        return 0
    bad, t, head = 0, {}, [""]
    for lv in ("L2", "L1"):
        t[lv] = pd.read_csv(src / f"paired_{lv}.csv", float_precision="round_trip").set_index("family")
        c = json.load(open(src / f"paired_{lv}.json", encoding="utf-8"))["candidate"]
        if list(t[lv].index) != list(CH7_FAMS) or t[lv].candidate.nunique() != 1 or t[lv].candidate.iloc[0] != c["name"]:
            raise SystemExit(f"appB: paired_{lv}.csv does not list the seven families for {c['name']} -> stop")
        head.append(r"\multicolumn{2}{c}{level " + lv[1] + r": $\lambda_{\mathrm{prop}} = " + f"{c['lambda']:g}" + r"$, seed "
                    + f"{int(c['seed'])}" + "}")
    rows = [" & ".join(head) + r" \\"]
    for f in CH7_FAMS:
        cells = [CH7_FNAME[f]]
        for lv in ("L2", "L1"):
            r = t[lv].loc[f]
            for k, sc, d in (("gain", 100.0, 1), ("viol_exec", 1.0, 3)):
                v, lo, hi = sc * r[f"d_{k}"], sc * r[f"d_{k}_lo"], sc * r[f"d_{k}_hi"]
                cell = f"{_s(v, d)} [{_b(lo, d)}, {_b(hi, d)}]"
                got = _parse(cell)
                ok = len(got) == 3 and all(abs(a - b) <= 0.5 * 10 ** (-d) + 1e-12 for a, b in zip(got, (v, lo, hi)))
                bad += 0 if ok else 1
                cells.append(cell)
        rows.append(" & ".join(cells) + r" \\")
    open(OUT / "appB_paired_rows.tex", "w", encoding="utf-8", newline="\n").write(
        "% generated by scripts/v5_tables.py (appB_tables) from the post hoc paired comparison; do not edit by hand\n" + "\n".join(rows) + "\n")
    print(f"[tables] appB: {len(rows)} rows; round-trip {'ok' if bad == 0 else f'{bad} mismatches'}")
    return bad


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bad_total = 0
    for lv in ("L2", "L1"):
        m = pd.read_csv(A / lv / "main.csv")
        s = json.load(open(A / lv / "summary.json"))
        m = with_gain(m, lv)                                         # computed inside each resample (E46)
        m["o"] = m.gate.map({g: i for i, g in enumerate(ORDER)}).fillna(99)
        m["fo"] = m.family.map({f: i for i, f in enumerate(FAMS)})
        m = m[m.gate.isin(ORDER)].sort_values(["fo", "o"]).reset_index(drop=True)
        cols = {"se": ("SE [bit/s/Hz]", 3, False), "gain": ("SE gain over OLLA [%]", 1, True), "viol_trust": ("Viol_trust", 3, False),
                "fallback": ("fallback rate", 3, False), "retention": ("gain retention [%]", 1, True), "bler": ("BLER", 3, False),
                "precision": ("precision", 3, False), "recall": ("recall", 3, False)}
        f_ = pd.DataFrame({"family": m.family, "gate": m.gate.map(nm), "seeds": m.seeds})
        for k, (lab, d, pct) in cols.items():
            f_[k] = [ci(r, k, d, pct) for _, r in m.iterrows()]
        rt = sum(roundtrip(f_, m, [k], cols[k][1], [k] if cols[k][2] else ()) for k in cols)
        bad_total += rt
        print(f"[tables] main_{lv}: {len(f_)} rows; round-trip {'ok' if rt == 0 else f'{rt} mismatches'}")
        f_.rename(columns={k: v[0] for k, v in cols.items()}).to_csv(OUT / f"main_{lv}.csv", index=False, lineterminator="\n")
        tex(f_[f_.family == "id"].drop(columns=["family"]).rename(columns={k: v[0] for k, v in cols.items()})
            [["gate", "seeds", "SE gain over OLLA [%]", "Viol_trust", "fallback rate", "gain retention [%]"]],
            OUT / f"main_id_{lv}.tex", f"{lv}, ID test, registered operating points; seed means with 95 % intervals")
        # rules
        rows = []
        for h in ("H2", "H3"):
            x = s[h]
            rows.append({"hypothesis": h, "rule": "1: relative reduction of Viol_trust against always-AI" if h == "H2" else "2: gain retention",
                         "point": num(x["point"]), "one-sided 95 % bound": num(x["q05"]), "95 % interval": f"[{num(x['lo'])}, {num(x['hi'])}]",
                         "threshold": num(x["threshold"], 2), "verdict": "supported" if x["supported"] else "not supported",
                         "episode bootstrap agrees": x["agree"],
                         "R4": (f"Viol_trust(always-AI)/alpha = {num(x['R4_viol_ai_over_alpha'], 2)}; reduction implied by alpha "
                                f"{num(x['R4_reduction_implied_by_alpha'])}") if h == "H2" else ""})
        for f in FAMS:
            if f in s["H1"]:
                x = s["H1"][f]
                rows.append({"hypothesis": "H1", "rule": f"3: d* on {f}", "point": x["d_star"], "one-sided 95 % bound": "",
                             "95 % interval": f"d* at share 0.7: {x['d_star_share_0.7']}, 0.9: {x['d_star_share_0.9']}", "threshold": "d* <= 16",
                             "verdict": x["verdict"] + (" (decides)" if f == "id" and lv == s["primary_level"] else ""),
                             "episode bootstrap agrees": x["agree"], "R4": f"testable: {x['testable']}"})
        for f, v in s["H4"]["families"].items():
            rows.append({"hypothesis": "H4", "rule": f"holds on {f}", "point": "", "one-sided 95 % bound": "", "95 % interval": "",
                         "threshold": "bound > 0 against both competitors", "verdict": "holds" if v else "does not hold",
                         "episode bootstrap agrees": "", "R4": f"competitors: {', '.join(s['H4']['competitors'])}"})
        rows.append({"hypothesis": "H4", "rule": "supported iff it holds under mild and hard", "point": "", "one-sided 95 % bound": "",
                     "95 % interval": "", "threshold": "", "verdict": "supported" if s["H4"]["supported"] else "not supported",
                     "episode bootstrap agrees": s["H4"]["agree"], "R4": ""})
        pd.DataFrame(rows).to_csv(OUT / f"rules_{lv}.csv", index=False, lineterminator="\n")
        # H1 walk
        h1 = pd.read_csv(A / lv / "h1.csv")
        h1 = h1[h1.bootstrap == "tile"].copy()
        hc = with_h1ci(lv)[0].set_index(["family", "d"])           # the two-sided intervals (A2.9; scripts/v5_h1ci.py)
        cw = [hc.loc[(f, int(d))] for f, d in zip(h1.family, h1.d)]
        w = pd.DataFrame({"family": h1.family, "d": h1.d})
        for e in ("E1", "E2", "E3"):
            w[f"R_{e} [95 % interval] (bound)"] = [f"{num(c[f'R_{e}'])} [{num(c[f'R_{e}_lo'])}, {num(c[f'R_{e}_hi'])}] ({num(b)})"
                                                   for c, b in zip(cw, h1[f"R_{e}_q05"])]
        for k in ("S", "V"):
            w[f"{k} [95 % interval] (bound)"] = [f"{num(c[k], 4)} [{num(c[f'{k}_lo'], 4)}, {num(c[f'{k}_hi'], 4)}] ({num(b, 4)})"
                                                 for c, b in zip(cw, h1[f"{k}_q95"])]
        w["pass"], w["walked"] = h1["pass"].values, h1.in_sequence.values
        w.to_csv(OUT / f"h1walk_{lv}.csv", index=False, lineterminator="\n")
        tex(w[w.family == "id"].drop(columns=["family"]), OUT / f"h1walk_id_{lv}.tex",
            f"{lv}, ID test: R(d), S and V with the two-sided 95 % interval and, in parentheses, the one-sided 95 % bound of the rule")
        # H4
        h4 = pd.read_csv(A / lv / "h4.csv")
        h4 = h4[h4.gate == s["gate_h2_h3_h4"]]
        pd.DataFrame({"family": h4.family, "competitor": h4.competitor.map(nm),
                      "A(d=16) - A(competitor)": [ci(r, "level") for _, r in h4.iterrows()],
                      "one-sided 95 % bound": [num(x) for x in h4.level_q05]}).to_csv(OUT / f"h4_{lv}.csv", index=False, lineterminator="\n")
        fac = pd.read_csv(A / lv / "h4_factor.csv")
        fac.to_csv(OUT / f"h4factor_{lv}.csv", index=False, lineterminator="\n")
        # shift
        sh = pd.read_csv(A / lv / "shift.csv")
        keep = sh[sh.gate.isin(["always_ai", "confidence", s["H4"]["competitors"][1], "safety_mlp", "current_only", "trust_d16", "trust_d256"])
                  & sh.metric.isin(["se", "viol_trust", "retention"])].copy()
        keep["change from ID [95 % interval]"] = [f"{num(r.change_from_id)} [{num(r.change_lo)}, {num(r.change_hi)}]" if "change_lo" in r else num(r.change_from_id)
                                                 for _, r in keep.iterrows()]
        keep["gate"] = keep.gate.map(nm)
        keep[["family", "gate", "metric", "change from ID [95 % interval]"]].to_csv(OUT / f"shift_{lv}.csv", index=False, lineterminator="\n")
        # calibration, ub, undefined
        cal = pd.read_csv(A / lv / "cal.csv")
        cal = cal[cal.set.isin(["a", "ts_a"])]
        pd.DataFrame({"family": cal.family, "gate": cal.gate.map(nm), "set": cal.set.map({"a": "before scaling", "ts_a": "after scaling"}),
                      "ECE": [ci(r, "ece") for _, r in cal.iterrows()], "Brier": [ci(r, "brier") for _, r in cal.iterrows()],
                      "log-loss": [ci(r, "logloss") for _, r in cal.iterrows()]}).to_csv(OUT / f"calibration_{lv}.csv", index=False, lineterminator="\n")
        ub = pd.read_csv(A / lv / "ub.csv")
        ub.to_csv(OUT / f"ub_{lv}.csv", index=False, lineterminator="\n")
        pd.read_csv(A / lv / "nan.csv").to_csv(OUT / f"undefined_{lv}.csv", index=False, lineterminator="\n")
        if lv == "L2" and (A / lv / "abl.csv").exists():
            ab = pd.read_csv(A / lv / "abl.csv")
            out = pd.DataFrame({"family": ab.ablation.map(lambda x: x), "ablation": ab.ablation, "family_": ab.family})
            cols_ab = [c for c in ("se", "viol_trust", "retention", "E2", "E3") if c in ab.columns]
            out = pd.DataFrame({"family": ab.family, "ablation": ab.ablation, "full": ab.full})
            for c in cols_ab:
                out[c] = [ci(r, c) for _, r in ab.iterrows()]
                if c + "_minus_full" in ab.columns:
                    out[c + " minus full"] = [f"{num(r[c + '_minus_full'])} [{num(r[c + '_minus_full_lo'])}, {num(r[c + '_minus_full_hi'])}]" for _, r in ab.iterrows()]
            out.to_csv(OUT / "ablation_L2.csv", index=False, lineterminator="\n")
        # cost (part 3)
        lat_p, mem_p = ROOT / "runs/v5/m7" / lv / "prof" / "latency.csv", ROOT / "runs/v5/m7" / lv / "prof" / "memory.csv"
        if lat_p.exists() and mem_p.exists():
            lat, mem = pd.read_csv(lat_p), pd.read_csv(mem_p)
            t = lat[lat.quantity == "T_gate"]
            rows = []
            for g in pd.unique(t.gate):
                gq = t[(t.gate == g) & (t.device == "cuda") & (t.clock == "event")]
                cq = t[(t.gate == g) & (t.device == "cpu") & (t.clock == "wall")]
                mm = mem[mem.gate == g].iloc[0]
                rows.append({"gate": nm(g) if g != "proposer" else "proposer (context)", "parameters": int(mm.params),
                             "carried state [bytes]": int(mm.carried_state_bytes),
                             "GPU median / p95 / p99 [ms]": " / ".join(num(gq.iloc[0][q], 4) for q in ("median", "p95", "p99")) if len(gq) else "",
                             "CPU median / p95 / p99 [ms]": " / ".join(num(cq.iloc[0][q], 4) for q in ("median", "p95", "p99")) if len(cq) else "",
                             "repeats": int(cq.iloc[0].repeats) if len(cq) else ""})
            pd.DataFrame(rows).to_csv(OUT / f"cost_{lv}.csv", index=False, lineterminator="\n")
            tex(pd.DataFrame(rows), OUT / f"cost_{lv}.tex", f"{lv} checkpoints: T_gate per call at batch 1 (plan 10.4, second table)")
    bad_total += models_table()
    bad_total += ch7_tables()
    bad_total += ch8_tables()
    bad_total += ch9_tables()
    bad_total += ch10_tables()
    bad_total += appB_tables()
    # M1 (registered intervals)
    m1 = pd.read_csv(ROOT / "runs/v5/report/m1.csv")
    pd.DataFrame({"family": m1.family, "policy": m1.policy, "SE [bit/s/Hz]": [ci(r, "se") for _, r in m1.iterrows()],
                  "gain over OLLA [%]": [ci(r, "gain", 1, True) for _, r in m1.iterrows()],
                  "BLER": [ci(r, "bler") for _, r in m1.iterrows()], "violation rate": [ci(r, "viol_exec") for _, r in m1.iterrows()],
                  "mean MCS": [ci(r, "mcs_mean", 2) for _, r in m1.iterrows()]}).to_csv(OUT / "m1.csv", index=False, lineterminator="\n")
    # proposers
    rows = []
    for lv in ("L2", "L1"):
        sel = open(ROOT / f"runs/v5/m3/{lv}/selection.txt").read().split()[-1] if (ROOT / f"runs/v5/m3/{lv}/selection.txt").exists() else None
        for r in csv.DictReader(open(ROOT / f"runs/v5/m3/{lv}/checkpoints.csv")):
            rows.append({"level": lv, "candidate": r["name"], "lambda": r["lam"], "seed": r["seed"], "best DAgger iteration": r["best_iter"],
                         "best ID-val loss (AI)": num(float(r["best_val_loss_ai"]), 4), "selected": r["name"] == sel})
    pd.DataFrame(rows).to_csv(OUT / "proposers.csv", index=False, lineterminator="\n")
    print(f"[tables] written to {OUT}; round-trip {'PASSED' if bad_total == 0 else f'FAILED ({bad_total})'}")
    return 1 if bad_total else 0


if __name__ == "__main__":
    sys.exit(main())
