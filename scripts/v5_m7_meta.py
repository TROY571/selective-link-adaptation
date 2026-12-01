#!/usr/bin/env python
"""The input file of the M7 profilers for the confirmatory study (V5 log 38, part 3).

scripts/profile_gate.py, profile_floor.py and profile_e2e.py (the development study's audited M7 tools) read one file,
meta_<tag>.json, with the data root, the proposer and the gate specs. This script writes runs/v5/m7/<level>/meta_s0.json
from the v5 manifest: the data root, the level's selected proposer, the four training-free gates and every learned gate
type of A2.4 (the manifest's gates and ablations) at seed 0, by its record-D2 path. Refusals (minor item 6 of V5 log
38.4): a type without its seed-0 checkpoint, a checkpoint missing from record D2 or with another sha256, or one trained
with another proposer (E11). Nothing else is written.
  python scripts/v5_m7_meta.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import v5_paths  # noqa: E402

TRAINING_FREE = ("confidence", "heuristic_excess", "heuristic_nack", "heuristic_offset")   # as scripts/v5_eval.py


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    m = v5_paths.load(v5_paths.MANIFEST)
    for lv, L in m["levels"].items():
        prop = v5_paths.proposer(m, lv)
        types = {**L["gates"], **(L.get("ablations") or {})}
        d2 = {r["path"]: r for r in csv.DictReader(open(os.path.join(L["gates_dir"], "checkpoints.csv")))}
        specs = list(TRAINING_FREE)
        for t in types:
            p = os.path.join(L["gates_dir"], f"{t}_s0", "gate.pt")
            r = d2.get(p)
            if r is None or not os.path.isfile(p):
                raise SystemExit(f"{lv} {t}: the seed-0 checkpoint {p} is missing or not in record D2 -> stop")
            if sha256(p) != r["sha256"]:
                raise SystemExit(f"{lv} {t}: {p} differs from its record-D2 sha256 -> stop")
            if os.path.normpath(r["proposer"]) != os.path.normpath(prop):
                raise SystemExit(f"{lv} {t}: {p} was trained with {r['proposer']}, not the selected {prop} -> stop (E11)")
            specs.append(f"{t}={p}")
        out = os.path.join(m["out"], "m7", lv)
        os.makedirs(out, exist_ok=True)
        json.dump({"args": {"root": m["data"]["root"], "proposer": prop, "gates": specs},
                   "note": "input of the M7 profilers (V5 log 38): the selected proposer and the seed-0 checkpoint of every A2.4 "
                           "gate type, from the v5 manifest and record D2"},
                  open(os.path.join(out, "meta_s0.json"), "w"), indent=1)
        print(f"[v5m7] {lv}: {len(specs)} gate specs ({len(TRAINING_FREE)} training-free, {len(types)} learned at seed 0, "
              f"each its D2 checkpoint), proposer {prop} -> {out}/meta_s0.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
