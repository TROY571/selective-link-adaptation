"""scripts/v5_replay_per_family.py (V5 log 60, E48): the selection rule, the outputs and the refusals, with the data
stage's replay check replaced by a stub (the real check runs on lab245, where the data are)."""
import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("v5_replay_per_family", CODE / "scripts" / "v5_replay_per_family.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fake_data(tmp, sizes):
    root = tmp / "data"
    for fam, splits in sizes.items():
        for sp, n in splits.items():
            d = root / fam / sp
            d.mkdir(parents=True)
            for i in range(n):
                (d / f"munich_{fam}_{sp}_{i:05d}.h5").write_bytes(b"")
    return {"data": {"root": str(root), "families": list(sizes), "sizes": sizes}}


def stub(monkeypatch, bad_name=""):
    mod = types.ModuleType("validate_traces")
    seen = []

    def replay_check(files, device=None):
        seen.extend(files)
        return int(any(Path(f).name == bad_name for f in files))
    mod.replay_check = replay_check
    monkeypatch.setitem(sys.modules, "validate_traces", mod)
    torch = types.ModuleType("torch")                     # the PC has no torch; the device is recorded only
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, get_device_name=lambda i: "")
    monkeypatch.setitem(sys.modules, "torch", torch)
    return seen


def test_select_is_a_fixed_stride_from_the_first():
    m = load()
    files = [f"f{i:04d}" for i in range(100)]
    pick, k = m.select(files, 30)
    assert k == 3 and len(pick) == 30 and pick[0] == "f0000" and pick[-1] == "f0087"
    pick, k = m.select([f"f{i:04d}" for i in range(4000)], 30)       # ID: 3,000 + 500 + 500 files
    assert k == 133 and len(pick) == 30 and pick[-1] == "f3857"


def test_every_family_replayed_and_recorded(tmp_path, monkeypatch, capsys):
    m = load()
    man = fake_data(tmp_path, {"id": {"test": 5, "train": 9}, "f_cqi": {"test": 6}})
    monkeypatch.setattr(m.v5_paths, "load", lambda: man)
    seen = stub(monkeypatch)
    out = tmp_path / "out"
    assert m.main(["--out", str(out), "--per-family", "3"]) == 0
    assert len(seen) == 6
    rows = list(csv.DictReader(open(out / "replay.csv")))
    assert [r["family"] for r in rows] == ["id"] * 3 + ["f_cqi"] * 3 and all(r["identical"] == "1" for r in rows)
    assert {r["split"] for r in rows if r["family"] == "id"} == {"test", "train"}   # the stride crosses the splits
    s = json.load(open(out / "summary.json"))
    assert s["replayed"] == 6 and s["identical"] == 6 and s["per_family"] == 3
    assert "REPLAY PER FAMILY PASSED (6 of 6 identical" in capsys.readouterr().out


def test_a_mismatch_fails(tmp_path, monkeypatch, capsys):
    m = load()
    man = fake_data(tmp_path, {"id": {"test": 4}})
    monkeypatch.setattr(m.v5_paths, "load", lambda: man)
    stub(monkeypatch, bad_name="munich_id_test_00002.h5")
    assert m.main(["--out", str(tmp_path / "out"), "--per-family", "2"]) == 1
    assert "REPLAY PER FAMILY FAILED (1 of 2 identical" in capsys.readouterr().out


def test_refusals(tmp_path, monkeypatch, capsys):
    m = load()
    man = fake_data(tmp_path, {"id": {"test": 4}})
    man["data"]["sizes"]["id"]["test"] = 5                            # the folder holds 4, the manifest expects 5
    monkeypatch.setattr(m.v5_paths, "load", lambda: man)
    seen = stub(monkeypatch)
    assert m.main(["--out", str(tmp_path / "a"), "--per-family", "2"]) == 1
    assert "the manifest expects 5 -> refused" in capsys.readouterr().out and not seen
    man["data"]["sizes"]["id"]["test"] = 4
    (tmp_path / "b").mkdir()
    assert m.main(["--out", str(tmp_path / "b"), "--per-family", "2"]) == 1   # an existing output folder
    assert m.main(["--out", str(tmp_path / "c"), "--per-family", "2", "--families", "zz"]) == 1
    assert m.main(["--out", str(tmp_path / "d"), "--per-family", "5"]) == 1   # only 4 episodes selectable
    assert not seen
