"""Test of scripts/v5_sweep.py (plan figure 5 data, V5 log 38-39) on the synthetic evaluation tree (tests/v5_synth.py):
its self-checks pass on the analysis's own outputs (the operating point reproduces main.csv; always-AI; R_E2 from the
candidate points reproduces h1.csv), and the written curve has 15 candidates, the operating point and the always-AI end.
Run: python -m pytest tests/test_v5_sweep.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    sys.path.insert(0, str(p))

import v5_analysis as va  # noqa: E402
import v5_sweep  # noqa: E402
import v5_synth  # noqa: E402


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sweep")
    man = v5_synth.make_tree(str(tmp))
    out, rec = tmp / "out", tmp / "rec"
    va.main(["--level", "L2", "--manifest", man, "--episodes", str(tmp / "episodes.csv"), "--out", str(out),
             "--records", str(rec), "--alpha", str(v5_synth.ALPHA), "--boot", "200", "--seed", "0"])
    return tmp, man, out, rec


def test_sweep_checks_pass_and_curve_shape(tree, capsys):
    tmp, man, out, rec = tree
    rep = tmp / "report"
    rc = v5_sweep.main(["--level", "L2", "--manifest", man, "--eval", str(tmp / "eval" / "L2"), "--out", str(out),
                        "--records", str(rec), "--report", str(rep)])
    o = capsys.readouterr().out
    assert rc == 0, o
    assert "SWEEP PASSED (0 failed)" in o
    assert "FAIL" not in o
    s = pd.read_csv(rep / "sweep_L2.csv")
    g = s[(s.family == "id") & (s.gate == "trust_d16")]
    assert len(g) == 16 and (g.point == "op").sum() == 1
    assert ((s.gate == "always_ai") & (s.coverage == 1.0)).sum() == s.family.nunique()
    assert (g.coverage_lo <= g.coverage + 1e-12).all() and (g.coverage <= g.coverage_hi + 1e-12).all()


def test_sweep_fails_when_main_table_differs(tree, tmp_path, capsys):
    tmp, man, out, rec = tree
    alt = tmp_path / "out"
    alt.mkdir()
    for name in ("main", "h1"):
        df = pd.read_csv(out / f"{name}.csv")
        if name == "main":
            df.loc[(df.family == "id") & (df.gate == "trust_d16"), "trust_rate"] *= 1 + 1e-6
        df.to_csv(alt / f"{name}.csv", index=False)
    rc = v5_sweep.main(["--level", "L2", "--manifest", man, "--eval", str(tmp / "eval" / "L2"), "--out", str(alt),
                        "--records", str(rec), "--report", str(tmp_path / "report")])
    o = capsys.readouterr().out
    assert rc == 1 and "SWEEP FAILED (1 failed)" in o and "FAIL 1 id trust_d16" in o
