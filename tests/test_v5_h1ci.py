"""Test of scripts/v5_h1ci.py (A2.9 two-sided intervals of the H1 quantities, V5 log 52) on the synthetic evaluation tree
(tests/v5_synth.py): after the analysis has run on the tree, the step passes (its points, one-sided bounds and undefined
counts equal h1.csv's and h1_memory.csv's tile rows exactly; every interval holds the bound of the same resamples), it
writes its provenance; a family subset covers only its rows; a changed h1.csv or h1_memory.csv value, an evaluation file
that is not the frozen one, a family outside record D3 or an existing output stops it before anything is written.
Run: python -m pytest tests/test_v5_h1ci.py -q
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    sys.path.insert(0, str(p))

import v5_analysis as va  # noqa: E402
import v5_h1ci  # noqa: E402
import v5_synth  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("h1ci")
    man = v5_synth.make_tree(str(tmp))
    out, rec = tmp / "out", tmp / "rec"
    va.main(["--level", "L2", "--manifest", man, "--episodes", str(tmp / "episodes.csv"), "--out", str(out),
             "--records", str(rec), "--alpha", str(v5_synth.ALPHA), "--boot", "200", "--seed", "0"])
    frozen = tmp / "frozen.csv"
    ins = json.load(open(rec / "bootstrap.json"))["inputs_sha256"]
    with open(frozen, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "bytes", "sha256"])
        for p, h in ins.items():
            w.writerow([p, 0, h])
            for side in ("meta.json", "operating.csv"):
                q = os.path.join(os.path.dirname(p), side)
                if os.path.exists(q):
                    w.writerow([q, 0, sha(q)])
    return tmp, man, out, rec, frozen


def args(tmp, man, out, rec, frozen, report, fams=None):
    a = ["--level", "L2", "--manifest", man, "--eval", str(tmp / "eval" / "L2"), "--out", str(out), "--records", str(rec),
         "--report", str(report), "--frozen", str(frozen)]
    return a + (["--families", fams] if fams else [])


def copy_analysis(tree, tmp_path):
    tmp, man, out, rec, frozen = tree
    alt, alt_rec = tmp_path / "out", tmp_path / "rec"
    shutil.copytree(out, alt)
    shutil.copytree(rec, alt_rec)
    b = json.load(open(alt_rec / "bootstrap.json"))
    b["analysis_out"] = str(alt)                                # the copied analysis folder is the record's
    json.dump(b, open(alt_rec / "bootstrap.json", "w"))
    return alt, alt_rec


def test_passes_equals_the_analysis_and_holds_the_bounds(tree, tmp_path, capsys):
    tmp, man, out, rec, frozen = tree
    rep = tmp_path / "report"
    assert v5_h1ci.main(args(tmp, man, out, rec, frozen, rep)) == 0, capsys.readouterr().out
    assert "H1CI PASSED" in capsys.readouterr().out
    g = pd.read_csv(rep / "h1ci_L2.csv", float_precision="round_trip")
    h1 = pd.read_csv(out / "h1.csv", float_precision="round_trip")
    h1 = h1[h1.bootstrap == "tile"]
    assert set(zip(g.family, g.d)) == set(zip(h1.family, h1.d)) and len(g) == len(h1)
    j = g.merge(h1, on=["family", "d"], suffixes=("", "_a"))
    for c in ("R_E1", "R_E2", "R_E3", "R_E1_q05", "R_E2_q05", "R_E3_q05", "S", "S_q95", "V", "V_q95"):
        assert np.array_equal(j[c].to_numpy(), j[c + "_a"].to_numpy(), equal_nan=True), c
    for e in ("E1", "E2", "E3"):
        ok = np.isfinite(j[f"R_{e}_q05"])
        assert (j.loc[ok, f"R_{e}_lo"] <= j.loc[ok, f"R_{e}_q05"]).all() and (j.loc[ok, f"R_{e}_q05"] <= j.loc[ok, f"R_{e}_hi"]).all()
        assert (j.loc[ok, f"R_{e}_lo"] < j.loc[ok, f"R_{e}_hi"]).any()          # a real interval, not a point
    for k in ("S", "V"):
        assert (j[f"{k}_lo"] <= j[f"{k}_q95"]).all() and (j[f"{k}_q95"] <= j[f"{k}_hi"]).all()
    mem = pd.read_csv(rep / "h1ci_memory_L2.csv", float_precision="round_trip")
    hm = pd.read_csv(out / "h1_memory.csv", float_precision="round_trip")
    hm = hm[hm.bootstrap == "tile"]
    jm = mem.merge(hm, on=["family", "endpoint"], suffixes=("", "_a"))
    assert len(jm) == len(hm) == len(mem)
    assert np.array_equal(jm.point.to_numpy(), jm.point_a.to_numpy(), equal_nan=True)
    assert np.array_equal(jm.q05.to_numpy(), jm.q05_a.to_numpy(), equal_nan=True) and (jm.powered == jm.powered_a).all()
    prov = json.load(open(rep / "h1ci_L2.json"))
    assert all(prov["checks"].values()) and prov["analysis"]["resamples"] == 200 and prov["rows"] == len(g)
    assert prov["inputs"]["compared_sha256"][str(out / "h1.csv")] == sha(out / "h1.csv")


def test_family_subset_covers_only_its_rows(tree, tmp_path, capsys):
    tmp, man, out, rec, frozen = tree
    rep = tmp_path / "report"
    assert v5_h1ci.main(args(tmp, man, out, rec, frozen, rep, fams="id")) == 0, capsys.readouterr().out
    g = pd.read_csv(rep / "h1ci_L2.csv")
    assert set(g.family) == {"id"} and json.load(open(rep / "h1ci_L2.json"))["families"] == ["id"]


def test_family_subset_without_own_report_folder_stops(tree, tmp_path, capsys):
    tmp, man, out, rec, frozen = tree
    a = [x for x in args(tmp, man, out, rec, frozen, tmp_path / "unused", fams="id")]
    i = a.index("--report")
    del a[i:i + 2]                                              # no --report: the manifest's report folder would be used
    assert v5_h1ci.main(a) == 1
    assert "needs its own --report folder" in capsys.readouterr().out


def test_family_outside_record_d3_stops(tree, tmp_path, capsys):
    tmp, man, out, rec, frozen = tree
    rep = tmp_path / "report"
    assert v5_h1ci.main(args(tmp, man, out, rec, frozen, rep, fams="id,nowhere")) == 1
    o = capsys.readouterr().out
    assert "FAIL 2 --families" in o and "H1CI FAILED" in o and not rep.exists()


def test_existing_output_is_never_overwritten(tree, tmp_path, capsys):
    tmp, man, out, rec, frozen = tree
    rep = tmp_path / "report"
    rep.mkdir()
    (rep / "h1ci_memory_L2.csv").write_text("old\n")
    assert v5_h1ci.main(args(tmp, man, out, rec, frozen, rep)) == 1
    assert (rep / "h1ci_memory_L2.csv").read_text() == "old\n" and "nothing is overwritten" in capsys.readouterr().out
    assert not (rep / "h1ci_L2.csv").exists()


@pytest.mark.parametrize("which", ["h1", "memory"])
def test_changed_analysis_value_stops(tree, tmp_path, capsys, which):
    tmp, man, out, rec, frozen = tree
    alt, alt_rec = copy_analysis(tree, tmp_path)
    if which == "h1":
        df = pd.read_csv(alt / "h1.csv", float_precision="round_trip")
        df.loc[(df.bootstrap == "tile") & (df.family == "id") & (df.d == 16), "R_E2_q05"] *= 1 + 1e-9
        df.to_csv(alt / "h1.csv", index=False)
    else:
        df = pd.read_csv(alt / "h1_memory.csv", float_precision="round_trip")
        df.loc[(df.bootstrap == "tile") & (df.family == "id") & (df.endpoint == "E3"), "q05"] *= 1 + 1e-9
        df.to_csv(alt / "h1_memory.csv", index=False)
    rep = tmp_path / "report"
    assert v5_h1ci.main(args(tmp, man, alt, alt_rec, frozen, rep)) == 1
    o = capsys.readouterr().out
    want = "FAIL 3 id d=16 R_E2_q05" if which == "h1" else "FAIL 4 id E3 q05"
    assert want in o and "H1CI FAILED" in o and not rep.exists()


def test_unfrozen_file_stops(tree, tmp_path, capsys):
    tmp, man, out, rec, frozen = tree
    bad = tmp_path / "frozen.csv"
    rows = list(csv.reader(open(frozen)))
    i = next(k for k, r in enumerate(rows) if k > 0 and r[0].endswith("episodes.npz"))
    rows[i][2] = "0" * 64
    with open(bad, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    rep = tmp_path / "report"
    assert v5_h1ci.main(args(tmp, man, out, rec, bad, rep)) == 1
    o = capsys.readouterr().out
    assert "FAIL 1" in o and "H1CI FAILED" in o and not rep.exists()
