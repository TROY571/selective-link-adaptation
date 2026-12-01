#!/usr/bin/env python
"""Is a generated dataset complete and homogeneous? One episode file per configured (family, split) slot, readable;
how many are accepted (q_accepted) and how many use a planner fallback route (meta/route_verified = False); and every
episode must carry the same git commit and config hash (a resumed run after a code / config change would mix them).
Exception: episodes listed in a <root>/redo_manifest*.txt (a documented targeted (re-)generation, M2 log 18.9) may carry
ONE other provenance per manifest; every unlisted episode must still share one, and no listed episode may carry it.
Exit 0 = complete and homogeneous; 1 = files missing or mixed provenance (listed).

  python scripts/check_complete.py configs/data/m2_munich_v3s.yaml data/raw/m2_munich_v3s
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py  # noqa: E402

from src.utils.config import load_config  # noqa: E402


def main():
    cfg, root = load_config(sys.argv[1]), sys.argv[2]
    missing, report, prov, fallback, fb_acc = [], [], set(), 0, 0
    manifests = {Path(m).name: {ln.split()[0] for ln in open(m) if ln.strip()}
                 for m in sorted(glob.glob(os.path.join(root, "redo_manifest*.txt")))}
    listed = {e: m for m, ids in manifests.items() for e in ids}
    prov_m = {m: set() for m in manifests}
    for fam, f in cfg["families"].items():
        for sp, n in f["splits"].items():
            files = glob.glob(os.path.join(root, fam, sp, "*.h5"))
            acc = bad = 0
            for p in files:
                try:
                    with h5py.File(p, "r") as h:
                        a = bool(h["meta/q_accepted"][()]) if "meta/q_accepted" in h else True
                        acc += a
                        g = lambda k: (h[k][()].decode() if isinstance(h[k][()], bytes) else str(h[k][()])) if k in h else "?"  # noqa: E731
                        pv = (g("meta/git_commit"), g("meta/config_hash"))
                        (prov_m[listed[Path(p).stem]] if Path(p).stem in listed else prov).add(pv)
                        fb = "meta/route_verified" in h and not bool(h["meta/route_verified"][()])
                        fallback += fb
                        fb_acc += fb and a
                except OSError:
                    bad += 1
            report.append(f"{fam}/{sp}: {len(files)}/{n} files, {acc} accepted, {bad} unreadable")
            if len(files) - bad < int(n):
                missing.append(f"{fam}/{sp} {len(files) - bad}/{n}")
    print("; ".join(report) + f"; fallback routes: {fallback} ({fb_acc} accepted); provenance (commit, config hash): {sorted(prov)}"
          + "".join(f"; {m} ({len(manifests[m])} listed): {sorted(prov_m[m])}" for m in manifests))
    if len(prov) > 1:
        missing.append(f"MIXED PROVENANCE {sorted(prov)}")
    for m, pm in prov_m.items():
        if len(pm) > 1 or (pm & prov):
            missing.append(f"MIXED PROVENANCE in {m}: {sorted(pm)}")
    print("complete" if not missing else "missing: " + "; ".join(missing))
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
