#!/usr/bin/env python
"""Final dataset with EXACT sizes (M5 log 13.5): per family and split, the first N accepted
episodes in episode-index order, N = acceptance.target_accepted[split], overridable per family by
families.<fam>.target_accepted (v3s: 3,000 / 100 / 500, ID val 500). Episode seeds are a hash of the
index, so index order is unrelated to outcomes. The selected files are HARD-LINKED (no copy, no change) into a new
folder; the generated dataset stays complete. Writes <dst>/selection.csv (every generated episode: selected or why not)
and fails unless every (family, split) reaches its exact size. Only the splits a family is configured with are selected
(families.<fam>.splits, as scripts/topup_list.py does): the v5 single-factor families are test-only (A2.1), and taking
every split of target_accepted for every family demanded train and val sets that do not exist (V5 log 23, E39).
--dry-run counts the selection and writes nothing (the read-only test before a run).

  python scripts/select_final.py configs/data/m2_munich_v3s.yaml data/raw/m2_munich_v3s data/raw/m2_munich_v3s_final
  python scripts/select_final.py configs/data/m2_munich_v5.yaml data/raw/m2_munich_v5 /nonexistent --dry-run
"""
from __future__ import annotations

import glob
import os
import shutil
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.config import load_config  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    dry = "--dry-run" in sys.argv[1:]
    cfg, src, dst = load_config(args[0]), args[1], args[2]
    sizes = (cfg.get("acceptance") or {}).get("target_accepted")
    if not sizes:
        raise SystemExit("acceptance.target_accepted is not set in the config")
    if os.path.exists(dst) and not dry:
        raise SystemExit(f"{dst} exists - refusing (move it to the archive first)")
    rows, short = [], []
    for fam, fc in cfg["families"].items():
        tf = {**sizes, **(fc.get("target_accepted") or {})}                     # per-family override (v3s: ID val 500)
        for sp in fc["splits"]:                                                 # the family's own splits only (E39)
            if sp not in tf:
                continue
            n = int(tf[sp])
            files = sorted(glob.glob(os.path.join(src, fam, sp, "*.h5")), key=lambda p: int(os.path.basename(p)[:-3].split("_")[-1]))
            k = 0
            for p in files:
                with h5py.File(p, "r") as h:
                    acc = bool(h["meta/q_accepted"][()])
                    ver = bool(h["meta/route_verified"][()])
                if acc and k < n:
                    k += 1
                    status = "selected"
                    if not dry:
                        os.makedirs(os.path.join(dst, fam, sp), exist_ok=True)
                        os.link(p, os.path.join(dst, fam, sp, os.path.basename(p)))
                else:
                    status = "not accepted" if not acc else "beyond the exact size"
                rows.append({"episode_id": os.path.basename(p)[:-3], "family": fam, "split": sp, "accepted": acc,
                             "route_verified": ver, "status": status})
            print(f"{fam}/{sp}: {k}/{n} selected from {len(files)} generated")
            if k < n:
                short.append(f"{fam}/{sp} {k}/{n}")
    if not dry:
        for f in glob.glob(os.path.join(src, "provenance*.json")) + glob.glob(os.path.join(src, "redo_manifest*.txt")):
            shutil.copy2(f, dst)
        pd.DataFrame(rows).to_csv(os.path.join(dst, "selection.csv"), index=False)
    if short:
        print("SHORT: " + "; ".join(short))
        sys.exit(1)
    print("exact sizes reached" + (" (dry run: nothing written)" if dry else ""))


if __name__ == "__main__":
    main()
