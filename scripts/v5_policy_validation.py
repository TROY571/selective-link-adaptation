#!/usr/bin/env python
"""Validation of the classical rows before use (plan amendment A2.12; V5 log 17), on the v5 data set.

  SALAD and SALAD-CQI: their unit tests (tests/test_v4.py: test_salad_tracks_a_static_channel, test_salad_cqi_offset_form);
                       long-term BLER within +-0.02 of the target on 50 ID-train episodes; the synthetic step test
                       (scripts/v4_policy_check.py);
  LTS (both width readings): its unit test of posterior concentration and relaxation (test_lts_concentrates_on_a_static_channel);
                       no BLER criterion (it targets throughput), its BLER is reported.
A policy that fails is not used and is reported as not validated; no criterion is relaxed. Writes into --out:
validated.txt (one validated policy per line, read by scripts/v5_eval.py --mode shared), validation.json, the check's own
policy_check.json and the logs. Exit 0 if every policy is validated, 1 otherwise (the rows that pass are still listed).

  python scripts/v5_policy_validation.py --data data/raw/m2_munich_v5_final --out runs/v5/eval/policy_check
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# a process renamed with 'exec -a' (the chains name their processes masterC:<job>) has an empty sys.executable
PY = sys.executable or shutil.which("python3") or shutil.which("python") or "python"
UNIT = {"salad": "test_salad_tracks_a_static_channel", "salad_cqi": "test_salad_cqi_offset_form",
        "lts": "test_lts_concentrates_on_a_static_channel", "lts_v": "test_lts_concentrates_on_a_static_channel"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    unit = {}
    for test in sorted(set(UNIT.values())):
        r = subprocess.run([PY, "-m", "pytest", f"tests/test_v4.py::{test}", "-q"], cwd=str(ROOT),
                           capture_output=True, text=True)
        unit[test] = r.returncode == 0
        open(os.path.join(args.out, f"unit_{test}.log"), "w").write(r.stdout + r.stderr)
    r = subprocess.run([PY, "scripts/v4_policy_check.py", "--data", args.data, "--out", args.out], cwd=str(ROOT),
                       capture_output=True, text=True)
    open(os.path.join(args.out, "policy_check.log"), "w").write(r.stdout + r.stderr)
    pc = json.load(open(os.path.join(args.out, "policy_check.json")))
    tau = 0.1
    rows = pc.get("data", {})
    step = pc["step_test"]
    faster = step["salad"]["steps_to_oracle_mean"] < step["olla_textbook"]["steps_to_oracle_mean"]
    res, validated = {}, []
    for p in ("salad", "salad_cqi", "lts", "lts_v"):
        bler = float(rows[p]["bler"]) if p in rows else float("nan")
        ok_unit = unit[UNIT[p]]
        if p.startswith("salad"):
            ok_bler = abs(bler - tau) <= 0.02
            ok = ok_unit and ok_bler and faster
            res[p] = {"unit_test": ok_unit, "bler_50_id_train": bler, "bler_within_0.02": ok_bler, "step_test_faster_than_olla": faster, "validated": ok}
        else:
            ok = ok_unit
            res[p] = {"unit_test": ok_unit, "bler_50_id_train": bler, "bler_criterion": "none (targets throughput, A2.12)", "validated": ok}
        if ok:
            validated.append(p)
    open(os.path.join(args.out, "validated.txt"), "w", newline="\n").write("".join(f"{p}\n" for p in validated))
    json.dump({"data": args.data, "policies": res, "step_test": step, "unit_tests": unit}, open(os.path.join(args.out, "validation.json"), "w"),
              indent=1, default=float)
    for p, v in res.items():
        print(f"{p}: {'VALIDATED' if v['validated'] else 'NOT VALIDATED'} {v}")
    return 0 if len(validated) == 4 else 1


if __name__ == "__main__":
    sys.exit(main())
