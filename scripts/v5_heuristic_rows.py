#!/usr/bin/env python
"""Appendix rows of the heuristic rules that were not chosen on ID validation (A2.4: "The rule chosen on ID val ... is the
Table 7 heuristic; the others are appendix rows"; thesis chapter 5; V5 log 71). Read only on committed records:
runs/v5/analysis/<L>/summary.json (H4.heuristic_choice_on_id_val: ID-val Viol_trust and feasibility of every rule;
H4.competitors: the chosen one) and runs/v5/analysis/<L>/main.csv (operating point on the test families, two-level
tile-bootstrap intervals). Number formats are those of scripts/v5_tables.py (imported). Writes
runs/v5/report/tables/appD_heuristics_rows.tex and appD_heuristics.csv, and checks every printed cell against its source
at the printed rounding (round trip); exit 1 on a mismatch.
  python scripts/v5_heuristic_rows.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v5_tables import _ci, _f, _parse, _pct  # noqa: E402  (the thesis's own formats)

A = ROOT / "runs/v5/analysis"
OUT = ROOT / "runs/v5/report/tables"
NAME = {"heuristic_excess": "MCS excess", "heuristic_nack": "NACK rate", "heuristic_offset": "OLLA offset"}
FAMS = ("id", "mild", "hard")


def main():
    rows, tex, bad = [], [], []
    for lv, label in (("L2", "2"), ("L1", "1")):
        s = json.load(open(A / lv / "summary.json"))
        chosen = [c for c in s["H4"]["competitors"] if c.startswith("heuristic_")]
        assert len(chosen) == 1, chosen
        val = {r["gate"]: r for r in s["H4"]["heuristic_choice_on_id_val"]}
        m = pd.read_csv(A / lv / "main.csv").set_index(["family", "gate"])
        for g in sorted(set(NAME) - set(chosen), key=lambda x: NAME[x]):
            r = {"level": lv, "gate": g, "val_viol": val[g]["viol"], "val_feasible": bool(val[g]["feasible"])}
            cells = [label, NAME[g], _f(r["val_viol"], 3) + ("" if r["val_feasible"] else r"$^\dagger$")]
            x = m.loc[("id", g)]
            r.update(ret=x.retention, ret_lo=x.retention_lo, ret_hi=x.retention_hi)
            cells.append(_pct(x.retention, x.retention_lo, x.retention_hi))
            for f in FAMS:
                y = m.loc[(f, g)]
                r.update({f"viol_{f}": y.viol_trust, f"viol_{f}_lo": y.viol_trust_lo, f"viol_{f}_hi": y.viol_trust_hi})
                cells.append(_ci(y.viol_trust, y.viol_trust_lo, y.viol_trust_hi, 3))
            want = [float(label), r["val_viol"], 100 * r["ret"], 100 * r["ret_lo"], 100 * r["ret_hi"]] + \
                   [r[f"viol_{f}{e}"] for f in FAMS for e in ("", "_lo", "_hi")]
            got = _parse(" ".join(c for i, c in enumerate(cells) if i != 1).replace(r"$^\dagger$", ""))
            dec = [0, 3, 1, 1, 1] + [3] * 9
            for w, gv, d in zip(want, got, dec):
                if abs(round(w, d) - gv) > 0.5 * 10 ** -d + 1e-12:
                    bad.append((lv, g, w, gv))
            if len(got) != len(want):
                bad.append((lv, g, "cell count", len(got), len(want)))
            rows.append(r)
            tex.append("    " + " & ".join(cells) + r" \\")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "appD_heuristics.csv", index=False, lineterminator="\n")
    (OUT / "appD_heuristics_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(tex))
    print(f"round trip: {len(bad)} mismatches {bad[:3]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
