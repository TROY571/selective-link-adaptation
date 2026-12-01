"""scripts/v5_proposer_table.py, table mode, on a synthetic tree (the real manifest; ROOT pointed at the tree): with
candidate files whose selected rows equal the analysis's always_ai rows (computed here with the analysis's own Ctx /
bundle / ci on the same draws), checks 5-7 pass and the table is written in record D2's order with the gain computed
inside each resample; a changed count, a meta.json that differs from record D2, or a D1 tile that differs from D3 stops
the step before anything is written; an existing TABLE_DONE is never overwritten."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
import v5_analysis as va  # noqa: E402
from src.eval import v5_stats as st  # noqa: E402

R = 20
KEYS = ("n", "se_sum", "ack_sum", "trust", "viol_trust", "viol_exec", "tp", "fp", "fn", "se_oracle_sum", "loss_sum")
SHARED = "runs/v5/eval/L2/shared/episodes.npz"
NAMES = [(f"tf_l{t}_s{s}", lam, s) for t, lam in (("10", 10.0), ("3", 3.0), ("1", 1.0), ("03", 0.3), ("01", 0.1)) for s in (0, 1, 2)]


def load():
    spec = importlib.util.spec_from_file_location("v5_proposer_table", CODE / "scripts" / "v5_proposer_table.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v5_proposer_table"] = mod
    spec.loader.exec_module(mod)
    return mod


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lane(rng, B, ai):
    n = np.full(B, 896.0)
    trust = n.copy() if ai else np.zeros(B)
    v = rng.integers(50, 200, B).astype(float)
    return {"n": n, "se_sum": rng.uniform(1500, 3500, B), "ack_sum": n - rng.integers(50, 150, B), "trust": trust,
            "viol_trust": v if ai else np.zeros(B), "viol_exec": v if ai else rng.integers(80, 120, B).astype(float),
            "tp": trust * 0.5, "fp": trust * 0.5, "fn": rng.integers(0, 50, B).astype(float), "se_oracle_sum": rng.uniform(3000, 4000, B),
            "loss_sum": -rng.uniform(1500, 3500, B)}


def build(tmp, mod, selected_stream=1, d1_shift=False):
    rng = np.random.default_rng(5)
    ids = np.array([f"e{i}" for i in range(10)])
    fam = np.array(["id"] * 10)
    split = np.array(["test"] * 6 + ["val"] * 4)
    base = np.arange(6)
    uidx = np.array([0, 0, 1, 1, 2, 2])
    units = np.array(["0_0", "1_0", "2_0"])
    counts = rng.integers(0, 3, (R, 3)).astype(np.uint16)
    # records D1, D2, D3, the frozen list, the M3 sweep
    tx = [0, 0, 1, 1, 2, 2, 3, 3, 3, 3]
    if d1_shift:
        tx[3] = 2
    (tmp / "runs/v5/data").mkdir(parents=True)
    pd.DataFrame({"episode_id": ids, "selected": True, "tile_x": tx, "tile_y": 0}).to_csv(tmp / "runs/v5/data/episodes.csv", index=False)
    m3 = tmp / "runs/v5/m3/L2"
    m3.mkdir(parents=True)
    d2 = pd.DataFrame([{"name": n, "lam": lam, "seed": s, "path": f"runs/v5/m3/L2/{n}/best.pt", "sha256": f"{i:064x}"}
                       for i, (n, lam, s) in enumerate(NAMES)])
    d2.to_csv(m3 / "checkpoints.csv", index=False)
    pd.DataFrame([{"name": n, "family": "id", "split": "val", "se_ai": 3.0 + 0.01 * i, "viol_ai_exec": 0.1 + 0.01 * i,
                   "se_safe": 2.89, "viol_safe": 0.12} for i, (n, _, _) in enumerate(NAMES)]).to_csv(m3 / "sweep_summary.csv", index=False)
    (tmp / "runs/v5/eval").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"path": SHARED, "bytes": 1, "sha256": "abc"}]).to_csv(tmp / "runs/v5/eval/SHA256_EVAL.csv", index=False)
    rec = tmp / "runs/v5/eval/L2/records"
    rec.mkdir(parents=True)
    np.savez_compressed(rec / "draws.npz", **{"tile|id|episodes": ids[base], "tile|id|unit_of_episode": uidx,
                                               "tile|id|units": units, "tile|id|counts": counts})
    json.dump({"resamples": R, "families": ["id"], "inputs_sha256": {SHARED: "abc"}}, open(rec / "bootstrap.json", "w"))
    # the roll-out output of a trial: the selected candidate and one other
    out = tmp / "out" / "L2"
    out.mkdir(parents=True)
    safe = lane(rng, 10, False)
    cands = []
    for name, lam, s in (("tf_l03_s0", 0.3, 0), ("tf_l1_s0", 1.0, 0)):
        ai = lane(np.random.default_rng(selected_stream if name == "tf_l03_s0" else 9), 10, True)
        z = {"episode_id": ids, "family": fam, "split": split}
        for g, d in (("always_safe", safe), ("always_ai", ai)):
            z.update({f"{g}|{k}": np.asarray(d[k], np.float64) for k in KEYS})
        np.savez_compressed(out / f"{name}.npz", **z)
        cands.append({"name": name, "lam": lam, "seed": s, "sha256": d2.set_index("name").loc[name, "sha256"],
                      "selected": name == "tf_l03_s0", "file": f"{name}.npz", "file_sha256": sha(out / f"{name}.npz")})
    json.dump({"level": "L2", "shared_file": SHARED, "candidates": cands}, open(out / "meta.json", "w"))
    (out / "ROLLOUT_DONE").write_text("trial\n")
    # main.csv rows from the analysis's own path on the selected candidate (stream 1) and OLLA
    ctx = va.Ctx(base, uidx, counts, list(units))
    C1 = np.ones((R + 1, 1))
    sel = lane(np.random.default_rng(1), 10, True)
    rows = []
    for g, d in (("always_safe", safe), ("always_ai", sel)):
        vals, _, _ = va.bundle({k: np.asarray(d[k], np.float64)[None, :] for k in KEYS}, ctx, C1)
        r = {"family": "id", "gate": g}
        for k in ("se", "viol_trust", "bler", "viol_exec", "trust_rate"):
            r[k] = float(vals[k][0])
            r[k + "_lo"], r[k + "_hi"] = va.ci(vals[k])
        rows.append(r)
    a = tmp / "runs/v5/analysis/L2"
    a.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(a / "main.csv", index=False)
    mod.ROOT = tmp
    return tmp / "out", ctx, safe, sel


class Args:
    def __init__(self, out, partial=True):
        self.out, self.partial = str(out), partial


def test_table_passes_in_d2_order_with_paired_gain(tmp_path, capsys):
    mod = load()
    out, ctx, safe, sel = build(tmp_path, mod)
    assert mod.table(Args(out)) == 0
    t = pd.read_csv(out / "proposers_test.csv", float_precision="round_trip")
    assert list(t.candidate) == ["tf_l1_s0", "tf_l03_s0"]                    # record D2's order: lambda 1 before 0.3
    assert (out / "TABLE_DONE").exists() and "PROPOSER TABLE PASSED" in capsys.readouterr().out
    # the gain inside each resample: the point equals SE / OLLA SE - 1; the interval is the paired one
    C1 = np.ones((R + 1, 1))
    vs, _, _ = va.bundle({k: np.asarray(safe[k], np.float64)[None, :] for k in KEYS}, ctx, C1)
    va_, _, _ = va.bundle({k: np.asarray(sel[k], np.float64)[None, :] for k in KEYS}, ctx, C1)
    g = st.ratio(va_["se"], vs["se"]) - 1.0
    r = t[t.candidate == "tf_l03_s0"].iloc[0]
    assert r.gain == float(g[0]) and (r.gain_lo, r.gain_hi) == va.ci(g)
    assert r.idval_viol_ratio == pytest.approx((0.1 + 0.01 * 9) / 0.12)


def test_changed_count_fails_check5(tmp_path, capsys):
    mod = load()
    out, *_ = build(tmp_path, mod, selected_stream=2)       # the selected file no longer equals main.csv's always_ai
    with pytest.raises(SystemExit):
        mod.table(Args(out))
    assert "check 5 FAILED" in capsys.readouterr().out
    assert not (out / "TABLE_DONE").exists() and not (out / "proposers_test.csv").exists()


def test_meta_differing_from_d2_stops(tmp_path, capsys):
    mod = load()
    out, *_ = build(tmp_path, mod)
    p = out / "L2" / "meta.json"
    meta = json.load(open(p))
    meta["candidates"][1]["sha256"] = "f" * 64
    json.dump(meta, open(p, "w"))
    with pytest.raises(SystemExit):
        mod.table(Args(out))
    assert "does not match record D2" in capsys.readouterr().out and not (out / "TABLE_DONE").exists()


def test_d1_tile_differing_from_d3_stops(tmp_path, capsys):
    mod = load()
    out, *_ = build(tmp_path, mod, d1_shift=True)
    with pytest.raises(SystemExit):
        mod.table(Args(out))
    assert "differs from record D1" in capsys.readouterr().out and not (out / "TABLE_DONE").exists()


def test_existing_table_is_never_overwritten(tmp_path):
    mod = load()
    out, *_ = build(tmp_path, mod)
    assert mod.table(Args(out)) == 0
    with pytest.raises(SystemExit):
        mod.table(Args(out))


def test_full_mode_refuses_missing_level(tmp_path):
    mod = load()
    out, *_ = build(tmp_path, mod)
    with pytest.raises(SystemExit):
        mod.table(Args(out, partial=False))
