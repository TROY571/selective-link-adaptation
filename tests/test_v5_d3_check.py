"""Tests of scripts/v5_d3_check.py on the synthetic evaluation tree (tests/v5_synth.py), before any v5 test-set result is
read (V5 log 36): the check passes on the analysis's own outputs and fails when one of the values it checks is changed.
Run: python -m pytest tests/test_v5_d3_check.py -q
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
import v5_d3_check as d3  # noqa: E402
import v5_synth  # noqa: E402


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("d3")
    man = v5_synth.make_tree(str(tmp))
    out, rec = tmp / "out", tmp / "rec"
    va.main(["--level", "L2", "--manifest", man, "--episodes", str(tmp / "episodes.csv"), "--out", str(out),
             "--records", str(rec), "--alpha", str(v5_synth.ALPHA), "--boot", "200", "--seed", "0"])
    return tmp, man, out, rec


def cli(tmp, man, out, rec):
    return ["--level", "L2", "--manifest", man, "--eval", str(tmp / "eval" / "L2"), "--out", str(out), "--records", str(rec)]


def test_passes_on_the_analysis_outputs(tree, capsys):
    assert d3.main(cli(*tree)) == 0
    assert "D3 CHECK PASSED (0 of 9 differ" in capsys.readouterr().out


@pytest.mark.parametrize("table", ["main", "h2h3", "h1"])
def test_fails_when_a_checked_value_changes(tree, tmp_path, table, capsys):
    tmp, man, out, rec = tree
    alt = tmp_path / "out"
    alt.mkdir()
    for name in ("main", "h2h3", "h1"):
        df = pd.read_csv(out / f"{name}.csv")
        if name == table == "main":
            df.loc[(df.family == "id") & (df.gate == "trust_d16"), "se_lo"] *= 1 + 1e-6
        elif name == table == "h2h3":
            df.loc[(df.bootstrap == "tile") & (df.rule == "2 / H3"), "q05"] *= 1 + 1e-6
        elif name == table == "h1":
            df.loc[(df.bootstrap == "tile") & (df.family == "id") & (df.d == 16), "R_E2_q05"] *= 1 + 1e-6
        df.to_csv(alt / f"{name}.csv", index=False)
    assert d3.main(cli(tmp, man, alt, rec)) == 1
    o = capsys.readouterr().out
    assert "D3 CHECK FAILED (1 of 9 differ" in o
    assert {"main": "FAIL main se_lo", "h2h3": "FAIL h2h3 2 / H3", "h1": "FAIL h1 R_E2_q05"}[table] in o
