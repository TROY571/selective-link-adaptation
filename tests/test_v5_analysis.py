"""End-to-end tests of scripts/v5_analysis.py on a synthetic evaluation tree with known effects (tests/v5_synth.py), before
any v5 test-set result exists (A2.1; A2.15 items 4 and 6; V5 log 16.5 tests 1, 2 and 5).
Run: python -m pytest tests/test_v5_analysis.py -q
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    sys.path.insert(0, str(p))

import v5_analysis as va  # noqa: E402
import v5_synth  # noqa: E402


def run(tmp, boot=200, seed=0, tag="", **kw):
    man = v5_synth.make_tree(str(tmp), **kw)
    out, rec = tmp / f"out{tag}_s{seed}", tmp / f"rec{tag}_s{seed}"
    va.main(["--level", "L2", "--manifest", man, "--episodes", str(tmp / "episodes.csv"), "--out", str(out), "--records", str(rec),
             "--alpha", str(v5_synth.ALPHA), "--boot", str(boot), "--seed", str(seed)])
    return out, rec


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v5a")
    out, rec = run(tmp)
    return tmp, out, rec


# ---------------------------------------------------------------- verdicts and tables as constructed
def test_verdicts_as_constructed(tree):
    _, out, _ = tree
    s = json.load(open(out / "summary.json"))
    h1 = s["H1"]
    assert h1["id"]["d_star"] == 4 and h1["id"]["verdict"] == "supported" and h1["decision"] == "supported"
    assert h1["id"]["testable"] == ["E1", "E2", "E3"] and h1["id"]["rule"].startswith("primary")
    assert h1["id"]["d_star_share_0.9"] == 16 and h1["id"]["d_star_share_0.7"] == 4          # sensitivity walks (A2.8)
    assert h1["hard"]["testable"] == ["E2", "E3"] and h1["hard"]["d_star"] is None and h1["hard"]["verdict"] == "not supported"
    assert h1["f_cqi"]["verdict"] == "untestable" and h1["f_cqi"]["testable"] == []
    assert s["H2"]["supported"] and s["H2"]["point"] == pytest.approx((0.25 - 0.131) / 0.25, abs=0.005)
    assert s["H2"]["R4_viol_ai_over_alpha"] == pytest.approx(0.25 / 0.131)                   # A2.17 R4
    assert s["H2"]["R4_reduction_implied_by_alpha"] == pytest.approx(1 - 0.131 / 0.25)
    assert s["H3"]["supported"] and s["H3"]["point"] == pytest.approx(0.3995 / 0.45, abs=0.002)
    assert s["H4"]["competitors"] == ["confidence", "heuristic_excess"]
    assert s["H4"]["families"]["mild"] is True and s["H4"]["families"]["hard"] is False and s["H4"]["supported"] is False
    assert s["checks"]["ablation_families"] == {"no_harq_d16": ["id", "mild", "hard"]}          # A2.6
    assert all(s[h]["agree"] for h in ("H2", "H3", "H4")) and s["H1"]["id"]["agree"]


def test_h1_table_rows(tree):
    _, out, _ = tree
    h = pd.read_csv(out / "h1.csv")
    t = h[(h.bootstrap == "tile") & (h.family == "id")].set_index("d")
    assert list(t.index) == [16, 4, 2]                                                        # the manifest's sequence, in order
    assert t.loc[16, "pass"] and t.loc[4, "pass"] and not t.loc[2, "pass"]
    assert t.in_sequence.all()                                                                # 2 is the first failure: still walked
    assert t.loc[4, "R_E1"] == pytest.approx(0.875, abs=0.01) and t.loc[2, "R_E1"] == pytest.approx(0.5, abs=0.01)
    assert t.loc[4, "S"] == pytest.approx(0.0025 / 0.80, abs=4e-4)                            # (1.2 - 1.1975) / SE_OLLA
    assert bool(t.loc[2, "pass_S"]) is False and bool(t.loc[4, "pass_S"]) and t.pass_V.all()
    hd = h[(h.bootstrap == "tile") & (h.family == "hard")].set_index("d")
    assert not hd.loc[16, "pass"] and hd.loc[16, "in_sequence"] and not hd.loc[4, "in_sequence"]   # stop at the first failure
    mem = pd.read_csv(out / "h1_memory.csv")
    m_hard = mem[(mem.bootstrap == "tile") & (mem.family == "hard")].set_index("endpoint")
    assert not m_hard.loc["E1", "powered"] and m_hard.loc["E2", "powered"] and m_hard.loc["E3", "powered"]


def test_main_table_references(tree):
    _, out, _ = tree
    mt = pd.read_csv(out / "main.csv")
    r = mt.set_index(["family", "gate"])
    for f in ("id", "mild", "hard", "f_cqi"):
        assert r.loc[(f, "always_safe"), "retention"] == 0.0 and r.loc[(f, "always_ai"), "retention"] == 1.0
        assert np.isnan(r.loc[(f, "always_safe"), "viol_trust"])                              # never trusts: undefined, not 0
        assert r.loc[(f, "always_safe"), "loss_adv"] == 0.0
    assert r.loc[("id", "trust_d16"), "fallback"] == pytest.approx(0.3)
    assert r.loc[("id", "confidence"), "seeds_feasible_on_id_val"] == 0
    assert r.loc[("id", "trust_d16"), "seeds"] == 4 and ("f_cqi", "no_harq_d16") not in r.index     # ablations: id, mild, hard only
    nan = pd.read_csv(out / "nan.csv")
    assert ((nan.gate == "always_safe") & (nan.metric == "viol_trust")).any()


# ---------------------------------------------------------------- record D3: reproduction from the records alone
def _index_list(units_of_episode, rows, counts):
    return np.concatenate([np.repeat(rows[units_of_episode == u], c) for u, c in enumerate(counts) if c > 0])


def _aurc_ref(cov, risk, ai, lo=0.5):
    pts = sorted([(c, r) for c, r in zip(cov, risk) if np.isfinite(c) and np.isfinite(r)] + [(1.0, ai)], key=lambda t: t[0])
    grid = np.linspace(lo, 1.0, 101)
    y = np.interp(grid, [p[0] for p in pts], [p[1] for p in pts])
    return float(np.sum(np.diff(grid) * (y[1:] + y[:-1]) / 2.0) / (1.0 - lo))


def test_d3_reproduces_intervals_from_records(tree):
    tmp, out, rec = tree
    ev = tmp / "eval" / "L2"
    dr = np.load(rec / "draws.npz")
    sh = np.load(ev / "shared" / "episodes.npz")
    pos = {e: i for i, e in enumerate(sh["episode_id"])}
    eps, uoe, cnt = dr["tile|id|episodes"], dr["tile|id|unit_of_episode"], dr["tile|id|counts"]
    rows = np.array([pos[e] for e in eps])
    R = cnt.shape[0]
    # (1) the main-table interval of trust_d16's SE on ID test
    fs = [np.load(ev / f"s{k}" / "episodes.npz") for k in range(4)]
    se_sum = np.stack([f["trust_d16|op|se_sum"] for f in fs])
    n = np.stack([f["trust_d16|op|n"] for f in fs])
    vt_sum = np.stack([f["trust_d16|op|viol_trust"] for f in fs])
    tr_sum = np.stack([f["trust_d16|op|trust"] for f in fs])
    sd = dr["seeds|trust_d16"]
    se_b, rr_b = [], []
    for r in range(R):
        idx = _index_list(uoe, rows, cnt[r])
        seeds = np.repeat(np.arange(4), sd[r])
        se_b.append(np.mean([se_sum[s, idx].sum() / n[s, idx].sum() for s in seeds]))
        vt16 = np.mean([vt_sum[s, idx].sum() / tr_sum[s, idx].sum() for s in seeds])
        vai = sh["always_ai|op|viol_trust"][idx].sum() / sh["always_ai|op|trust"][idx].sum()
        rr_b.append((vai - vt16) / vai)
    mt = pd.read_csv(out / "main.csv").set_index(["family", "gate"])
    assert np.percentile(se_b, 2.5) == pytest.approx(mt.loc[("id", "trust_d16"), "se_lo"], rel=1e-12)
    assert np.percentile(se_b, 97.5) == pytest.approx(mt.loc[("id", "trust_d16"), "se_hi"], rel=1e-12)
    h23 = pd.read_csv(out / "h2h3.csv")
    q = h23[(h23.bootstrap == "tile") & (h23.rule == "1 / H2")].q05.iloc[0]
    assert np.percentile(rr_b, 5) == pytest.approx(q, rel=1e-12)
    # (2) the ablation table's E2 interval of no_harq_d16 on ID test: the 15 quantile candidates only
    fa = [np.load(ev / f"abl_s{k}" / "episodes.npz") for k in range(3)]
    pa = np.array([pos[e] for e in fa[0]["episode_id"]])
    full = lambda a: np.bincount(pa, weights=a, minlength=len(pos))  # noqa: E731  (subset file -> shared order)
    qs = [f"q{j:02d}" for j in range(15)]
    c = {k: np.stack([[full(f[f"no_harq_d16|{qq}|{k}"]) for qq in qs] for f in fa]) for k in ("n", "trust", "viol_trust")}
    sa = dr["seeds|no_harq_d16"]
    e2_b = []
    for r in range(R):
        idx = _index_list(uoe, rows, cnt[r])
        ai = sh["always_ai|op|viol_trust"][idx].sum() / sh["always_ai|op|trust"][idx].sum()
        per = [_aurc_ref(c["trust"][s][:, idx].sum(1) / c["n"][s][:, idx].sum(1),
                         c["viol_trust"][s][:, idx].sum(1) / c["trust"][s][:, idx].sum(1), ai) for s in range(3)]
        e2_b.append(np.mean([per[s] for s in np.repeat(np.arange(3), sa[r])]))
    ab = pd.read_csv(out / "abl.csv").set_index(["family", "ablation"])
    assert np.percentile(e2_b, 2.5) == pytest.approx(ab.loc[("id", "no_harq_d16"), "E2_lo"], rel=1e-12)
    assert np.percentile(e2_b, 97.5) == pytest.approx(ab.loc[("id", "no_harq_d16"), "E2_hi"], rel=1e-12)


def test_d3_reproduces_the_upper_bound_rule(tree):
    tmp, out, rec = tree
    ev = tmp / "eval" / "L2"
    dr = np.load(rec / "draws.npz")
    sh = np.load(ev / "shared" / "episodes.npz")
    pos = {e: i for i, e in enumerate(sh["episode_id"])}
    eps, uoe, cnt = dr["tile|id_val|episodes"], dr["tile|id_val|unit_of_episode"], dr["tile|id_val|counts"]
    rows = np.array([pos[e] for e in eps])
    g, etas = "heuristic_excess", v5_synth.ETAS
    ub, tr = [], []
    for j in range(15):
        t_, v_, n_ = (sh[f"{g}|q{j:02d}|{k}"] for k in ("trust", "viol_trust", "n"))
        draws = [v_[_index_list(uoe, rows, cnt[r])].sum() / t_[_index_list(uoe, rows, cnt[r])].sum() for r in range(cnt.shape[0])]
        ub.append(np.percentile(draws, 95))
        tr.append(t_[rows].sum() / n_[rows].sum())
    ok = [j for j in range(15) if ub[j] <= v5_synth.ALPHA]
    best = max(ok, key=lambda j: (tr[j], etas[j])) if ok else min(range(15), key=lambda j: (ub[j], -tr[j]))
    us = pd.read_csv(out / "ub_seed.csv")
    row = us[us.gate == g].iloc[0]
    assert row.chosen == f"q{best:02d}" and bool(row.passed) == bool(ok)
    assert row.upper_bound == pytest.approx(ub[best], rel=1e-12)


# ---------------------------------------------------------------- determinism, refusals, undefined values
def test_same_seed_same_files_other_seed_same_verdicts(tmp_path):
    out1, _ = run(tmp_path, seed=0, tag="a")
    out2, _ = run(tmp_path, seed=0, tag="b")
    out3, _ = run(tmp_path, seed=1, tag="c")
    for name in ("main.csv", "h1.csv", "h2h3.csv", "h4.csv", "ub.csv", "cal.csv", "abl.csv"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes(), name
    assert (out1 / "main.csv").read_bytes() != (out3 / "main.csv").read_bytes()
    s1, s3 = (json.load(open(o / "summary.json")) for o in (out1, out3))
    assert s1["H1"]["decision"] == s3["H1"]["decision"] and s1["H4"]["supported"] == s3["H4"]["supported"]


def va_eval_dir(man):
    import yaml
    return yaml.safe_load(open(man))["levels"]["L2"]["eval_dir"]


def test_paired_seeds_sensitivity(tmp_path):
    """--paired-seeds (V5 log 68): every H1 type takes the anchor's registered seed draw, every other draw stays the
    registered one, the registered summary has no paired key, and the option refuses the registered output paths."""
    out1, rec1 = run(tmp_path, seed=0, tag="reg")
    man = v5_synth.make_tree(str(tmp_path))
    base = ["--level", "L2", "--manifest", man, "--episodes", str(tmp_path / "episodes.csv"), "--alpha", str(v5_synth.ALPHA),
            "--boot", "200", "--seed", "0", "--paired-seeds"]
    out2, rec2 = tmp_path / "out_paired", tmp_path / "rec_paired"
    va.main(base + ["--out", str(out2), "--records", str(rec2)])
    d1, d2 = np.load(rec1 / "draws.npz"), np.load(rec2 / "draws.npz")
    s = json.load(open(out2 / "summary.json"))
    h1 = [s["anchor"], s["reference"]] + [f"trust_d{d}" for d in s["sequence"]]
    for t in h1:
        assert np.array_equal(d2[f"seeds|{t}"], d1[f"seeds|{s['anchor']}"]), t
    for k in d1.files:
        if not (k.startswith("seeds|") and k.split("|")[1] in h1):
            assert np.array_equal(d1[k], d2[k]), k
    assert "paired_seeds" in s and "paired_seeds" not in json.load(open(out1 / "summary.json"))
    b1, b2 = (json.load(open(r / "bootstrap.json")) for r in (rec1, rec2))
    assert b2["paired_seeds"]["anchor"] == s["anchor"] and b2["paired_seeds"]["types"] == h1 and "paired_seeds" not in b1
    m1, m2 = (pd.read_csv(o / "main.csv") for o in (out1, out2))         # rows outside the paired H1 types: as registered
    keep = ~m1.gate.isin(set(h1) - {s["anchor"]})
    pd.testing.assert_frame_equal(m1[keep].reset_index(drop=True), m2[keep].reset_index(drop=True))
    assert not m1[~keep].equals(m2[~keep])
    import v5_paired_check as vpc                                          # the server's check, on this tree
    chk = ["--level", "L2", "--manifest", man, "--registered-out", str(out1), "--registered-records", str(rec1)]
    assert vpc.main(chk + ["--out", str(out2), "--records", str(rec2)]) == 0
    rec3 = tmp_path / "rec_paired_bad"
    rec3.mkdir()
    d = {k: d2[k] for k in d2.files}
    d["seeds|trust_d4"] = d1["seeds|trust_d4"]                            # an H1 type off the anchor's draw
    np.savez_compressed(rec3 / "draws.npz", **d)
    (rec3 / "bootstrap.json").write_bytes((rec2 / "bootstrap.json").read_bytes())
    assert vpc.main(chk + ["--out", str(out2), "--records", str(rec3)]) == 1
    root = Path(man).parent                                                # never into a registered folder of any level
    for o, r in ((root / "out" / "analysis" / "L2", tmp_path / "r_a"), (root / "out" / "analysis" / "L1", tmp_path / "r_b"),
                 (tmp_path / "o_c", rec1.parent / "eval_like"), (None, None)):
        argv = base + ([] if o is None else ["--out", str(o), "--records", str(r)])
        if o is not None and str(r).endswith("eval_like"):
            argv = base + ["--out", str(o), "--records", os.path.join(va_eval_dir(man), "records")]
        with pytest.raises(SystemExit) as e:
            va.main(argv)
        assert "--paired-seeds writes only" in str(e.value)


@pytest.mark.parametrize("bad, words", [("order", "another order"), ("q16", "Q <= 15"), ("d1", "not selected episodes")])
def test_refuses_inconsistent_inputs(tmp_path, bad, words):
    with pytest.raises(SystemExit) as e:
        run(tmp_path, boot=20, seeds=2, safety_seeds=1, abl_seeds=1, bad=bad)
    assert words in str(e.value)


def test_zero_trust_seed_is_left_out_and_counted(tmp_path):
    out, _ = run(tmp_path, boot=50, zero_trust_seed=("trust_d2", 0))
    nan = pd.read_csv(out / "nan.csv")
    r = nan[(nan.gate == "trust_d2") & (nan.metric == "viol_trust") & (nan.family == "id")].iloc[0]
    assert r.point_undefined_seeds == 1
    ps = pd.read_csv(out / "per_seed.csv")
    p = ps[(ps.gate == "trust_d2") & (ps.family == "id")].sort_values("seed")
    assert np.isnan(p.viol_trust.iloc[0])
    mt = pd.read_csv(out / "main.csv").set_index(["family", "gate"])
    assert mt.loc[("id", "trust_d2"), "viol_trust"] == pytest.approx(p.viol_trust.iloc[1:].mean(), rel=1e-12)   # not pulled to 0


def test_calibration_and_temperature(tree):
    _, out, _ = tree
    cal = pd.read_csv(out / "cal.csv").set_index(["family", "gate", "set"])
    assert cal.loc[("id", "trust_d16", "a"), "ece"] == pytest.approx(0.1 * 0.5, rel=1e-9)     # y = 0.9 p, mean bin centre 0.5
    assert cal.loc[("id", "trust_d16", "ts_a"), "ece"] == pytest.approx(0.0, abs=1e-12)
    assert cal.loc[("id", "trust_d16", "a"), "mce"] == pytest.approx(0.1 * 29 / 30, rel=1e-9)  # the top bin's gap
    assert cal.loc[("id", "trust_d16", "c"), "brier"] == pytest.approx(0.1)
    tp = pd.read_csv(out / "temperature.csv").set_index("gate")
    assert tp.loc["trust_d16", "T_mean"] == pytest.approx(1.2) and tp.loc["trust_d16", "seeds_at_search_bound"] == 0
    rel = pd.read_csv(out / "reliability.csv")
    assert len(rel[(rel.gate == "trust_d16") & (rel.family == "id") & (rel.set == "a")]) == 15
