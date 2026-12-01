"""models_table of scripts/v5_tables.py (thesis chapter 5): known synthetic D2 records give the expected printed rows,
and a type whose seeds disagree on the learning rate stops the script."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("v5_tables", CODE / "scripts" / "v5_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v5_tables"] = mod
    spec.loader.exec_module(mod)
    return mod


def write_tree(root, lr_l2=0.001):
    types = ["current_only"] + [f"trust_d{d}" for d in (2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 128)] + ["trust_d256", "safety_mlp"]
    abl = [f"{a}_d{d}" for a in ("no_harq", "no_olla", "no_safe_state", "no_meta") for d in (16, 64)]
    mem = []
    for lv in ("L2", "L1"):
        rows = []
        for t in types + (abl if lv == "L2" else []):
            n = 10 if t == "safety_mlp" else (32 if t in abl else 4)
            params = 1000 + len(t)
            for s in range(n):
                rows.append({"type": t, "seed": s, "lr": lr_l2 if (lv == "L2" or t != "trust_d16") else 0.002,
                             "steps": 1000 + 250 * (s % 2), "early_stopped": s % 4 != 0, "params": params})
            if lv == "L2":
                mem.append({"gate": t, "device": "cpu", "params": params, "carried_state_bytes": 4 * (int(t.rsplit("d", 1)[1]) if "_d" in t else 0)})
        d = root / f"runs/v5/gates/{lv}"
        d.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(d / "checkpoints.csv", index=False)
    d = root / "runs/v5/m7/L2/prof"
    d.mkdir(parents=True)
    pd.DataFrame(mem).to_csv(d / "memory.csv", index=False)


def test_rows_and_roundtrip(tmp_path):
    m = load()
    write_tree(tmp_path)
    m.ROOT, m.OUT = tmp_path, tmp_path / "out"
    m.OUT.mkdir()
    assert m.models_table() == 0
    lines = (m.OUT / "models_rows.tex").read_text(encoding="utf-8").splitlines()[1:]
    assert len(lines) == 22
    d16 = [x for x in lines if x.startswith("trust state, $d = 16$")][0]
    # 4 seeds, lr 1e-3 at L2 and 2e-3 at L1, median of (1000, 1250, 1000, 1250) = 1125, stopped 3 of 4 = 75.0 %
    assert d16 == r"trust state, $d = 16$ & 1,009 & 64 & 4 & 1 / 2 & 1,125 / 1,125 & 75.0 / 75.0 \\"
    abl = [x for x in lines if x.startswith("no ACK/NACK history, $d = 64$")][0]
    assert abl.endswith(r"& 32 & 1 / -- & 1,125 / -- & 75.0 / -- \\")


def test_mixed_learning_rate_stops(tmp_path):
    m = load()
    write_tree(tmp_path)
    p = tmp_path / "runs/v5/gates/L2/checkpoints.csv"
    df = pd.read_csv(p)
    df.loc[(df.type == "trust_d8") & (df.seed == 0), "lr"] = 0.0005
    df.to_csv(p, index=False)
    m.ROOT, m.OUT = tmp_path, tmp_path / "out"
    m.OUT.mkdir()
    with pytest.raises(AssertionError):
        m.models_table()
