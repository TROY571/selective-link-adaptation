"""Test of scripts/v5_gain.py (E46, V5 log 47) on the synthetic evaluation tree (tests/v5_synth.py): after the analysis has
run on the tree, the gain step passes (its SE equals main.csv's exactly for every row, OLLA's gain is 0, always-AI's gain
is its SE ratio), the gain interval is computed inside each resample, and the provenance record is written; a changed
main.csv value, an evaluation file or a meta.json that is not the frozen one, or an existing gain file stops it before
anything is written.
Run: python -m pytest tests/test_v5_gain.py -q
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    sys.path.insert(0, str(p))

import v5_analysis as va  # noqa: E402
import v5_gain  # noqa: E402
import v5_synth  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gain")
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


def args(tmp, man, out, rec, frozen, report):
    return ["--level", "L2", "--manifest", man, "--eval", str(tmp / "eval" / "L2"), "--out", str(out), "--records", str(rec),
            "--report", str(report), "--frozen", str(frozen)]


def test_gain_passes_is_paired_and_has_provenance(tree, tmp_path, capsys):
    tmp, man, out, rec, frozen = tree
    rep = tmp_path / "report"
    assert v5_gain.main(args(tmp, man, out, rec, frozen, rep)) == 0, capsys.readouterr().out
    assert "GAIN PASSED" in capsys.readouterr().out
    g = pd.read_csv(rep / "gain_L2.csv")
    main = pd.read_csv(out / "main.csv")
    assert len(g) == len(main) and set(zip(g.family, g.gate)) == set(zip(main.family, main.gate))
    s = g[g.gate == "always_safe"]
    assert (s.gain == 0).all() and (s.gain_lo == 0).all() and (s.gain_hi == 0).all()
    for f in g.family.unique():
        ai, sf = g[(g.family == f) & (g.gate == "always_ai")].iloc[0], g[(g.family == f) & (g.gate == "always_safe")].iloc[0]
        assert ai.gain == pytest.approx(ai.se / sf.se - 1.0, rel=1e-12)
        # the paired interval differs from the SE interval divided by OLLA's point SE (the old printing)
        assert (ai.gain_lo, ai.gain_hi) != pytest.approx((ai.se_lo / sf.se - 1.0, ai.se_hi / sf.se - 1.0), rel=1e-9)
    prov = json.load(open(rep / "gain_L2.json"))
    assert prov["rows"] == len(g) and all(prov["checks"].values()) and prov["analysis"]["resamples"] == 200


def test_existing_gain_file_is_never_overwritten(tree, tmp_path, capsys):
    tmp, man, out, rec, frozen = tree
    rep = tmp_path / "report"
    rep.mkdir()
    (rep / "gain_L2.csv").write_text("old\n")
    assert v5_gain.main(args(tmp, man, out, rec, frozen, rep)) == 1
    assert (rep / "gain_L2.csv").read_text() == "old\n" and "nothing is overwritten" in capsys.readouterr().out


def test_changed_main_value_stops(tree, tmp_path, capsys):
    tmp, man, out, rec, frozen = tree
    alt, alt_rec = tmp_path / "out", tmp_path / "rec"
    shutil.copytree(out, alt)
    shutil.copytree(rec, alt_rec)
    b = json.load(open(alt_rec / "bootstrap.json"))
    b["analysis_out"] = str(alt)                                # the copied analysis folder is the record's
    json.dump(b, open(alt_rec / "bootstrap.json", "w"))
    df = pd.read_csv(alt / "main.csv")
    df.loc[(df.family == "id") & (df.gate == "trust_d16"), "se_hi"] *= 1 + 1e-6
    df.to_csv(alt / "main.csv", index=False)
    rep = tmp_path / "report"
    assert v5_gain.main(args(tmp, man, alt, alt_rec, frozen, rep)) == 1
    o = capsys.readouterr().out
    assert "FAIL 3 id trust_d16" in o and "GAIN FAILED" in o and not (rep / "gain_L2.csv").exists()


@pytest.mark.parametrize("which", ["npz", "meta"])
def test_unfrozen_file_stops(tree, tmp_path, capsys, which):
    tmp, man, out, rec, frozen = tree
    bad = tmp_path / "frozen.csv"
    rows = list(csv.reader(open(frozen)))
    i = next(k for k, r in enumerate(rows) if k > 0 and r[0].endswith("episodes.npz" if which == "npz" else "meta.json"))
    rows[i][2] = "0" * 64
    with open(bad, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    rep = tmp_path / "report"
    assert v5_gain.main(args(tmp, man, out, rec, bad, rep)) == 1
    o = capsys.readouterr().out
    assert "FAIL 1" in o and "GAIN FAILED" in o and not (rep / "gain_L2.csv").exists()
