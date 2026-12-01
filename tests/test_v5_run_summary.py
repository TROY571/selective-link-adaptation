"""Tests of scripts/v5_run_summary.py (plan 7.7, V5 log 38-39) on the synthetic evaluation tree (tests/v5_synth.py) with a
stand-in record D2: one row per gate run with its per-seed metrics, the seed means of BLER, precision, recall, ECE, Brier
and log-loss reproduce the analysis's point values, and a changed analysis value fails the check.
Run: python -m pytest tests/test_v5_run_summary.py -q
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    sys.path.insert(0, str(p))

import v5_analysis as va  # noqa: E402
import v5_run_summary as rs  # noqa: E402
import v5_synth  # noqa: E402


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("runsum")
    man = v5_synth.make_tree(str(tmp))
    gdir = tmp / "gates"
    gdir.mkdir()
    text = Path(man).read_text().replace("    ablations: {no_harq_d16:", f"    gates_dir: {gdir.as_posix()}\n    ablations: {{no_harq_d16:", 1)
    Path(man).write_text(text, newline="\n")
    types = {"current_only": 4, "trust_d2": 4, "trust_d4": 4, "trust_d16": 4, "trust_d256": 4, "safety_mlp": 2, "no_harq_d16": 3}
    with open(gdir / "checkpoints.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "seed", "lr", "steps", "early_stopped", "best_val_bce", "params", "proposer", "deterministic",
                    "code_version", "path", "sha256", "bytes"])
        for t, n in types.items():
            for k in range(n):
                w.writerow([t, k, 0.001, 1000, True, 0.3, 100, "prop.pt", True, "abc1234", f"{gdir.as_posix()}/{t}_s{k}/gate.pt", "0" * 64, 1])
    va.main(["--level", "L2", "--manifest", man, "--episodes", str(tmp / "episodes.csv"), "--out", str(tmp / "analysis" / "L2"),
             "--records", str(tmp / "rec"), "--alpha", str(v5_synth.ALPHA), "--boot", "200", "--seed", "0"])
    return tmp, man, types


def test_rows_and_seed_means(tree, capsys):
    tmp, man, types = tree
    out = tmp / "report" / "run_summary.csv"
    rc = rs.main(["--manifest", man, "--analysis", str(tmp / "analysis"), "--out", str(out), "--allow-no-latency"])
    o = capsys.readouterr().out
    assert rc == 0, o
    assert "RUN SUMMARY PASSED (0 failed)" in o and "(0 differ)" in o
    t = pd.read_csv(out)
    g = t[t.kind == "gate"]
    assert len(g) == sum(types.values())
    assert g.run_id.is_unique
    r = g[(g.type == "trust_d16") & (g.seed == 0)].iloc[0]
    for col in ("se_id", "viol_trust_id", "fallback_id", "retention_id", "bler_id", "precision_id", "ece_id", "logloss_behaviour_id"):
        assert col in t.columns and pd.notna(r[col]), col
    assert pd.isna(g[g.type == "no_harq_d16"].iloc[0].get("se_f_cqi", float("nan")))      # ablations: id, mild, hard only


def test_changed_analysis_value_fails(tree, tmp_path, capsys):
    tmp, man, types = tree
    alt = tmp_path / "analysis" / "L2"
    alt.mkdir(parents=True)
    for f in (tmp / "analysis" / "L2").glob("*.csv"):
        df = pd.read_csv(f)
        if f.name == "main.csv":
            df.loc[(df.family == "id") & (df.gate == "trust_d16"), "bler"] *= 1 + 1e-6
        df.to_csv(alt / f.name, index=False)
    rc = rs.main(["--manifest", man, "--analysis", str(tmp_path / "analysis"), "--out", str(tmp_path / "rs.csv"), "--allow-no-latency"])
    o = capsys.readouterr().out
    assert rc == 1 and "RUN SUMMARY FAILED (1 failed)" in o and "(1 differ)" in o
