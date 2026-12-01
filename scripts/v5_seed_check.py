"""A2.1 / A2.15 data test: no episode of the confirmatory data set shares its seed with an existing trace or with
another new episode.

Episode seeds are stable_seed(scene, family, split, i, base) (src/sim/scenario_factory.py); top-ups take the indices
after the largest existing one (scripts/topup_list.py). Every index a (family, split) can reach is covered: the planned
count plus the accepted target (a generous bound on the top-ups). Existing seeds are read from meta/seed of every
trace under the given data folders (read only).
  check:  python scripts/v5_seed_check.py --config configs/data/m2_munich_v5.yaml --existing data/raw/m2_munich_v3s ...
  search: ... --search 50   prints the first base seed >= the configured one with no collision (A2.1, pre-registered:
          "the base seed is the first of 20261016, 20261017, ... whose episode seeds collide with no existing trace and
          with no other new episode").
Exit 0 = no collision (or a passing seed found); exit 1 = collisions (check) or no passing seed (search).
"""
import argparse
import glob
import os
import sys

import h5py
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.config import stable_seed  # noqa: E402


def index_ranges(cfg):
    target = (cfg.get("acceptance") or {}).get("target_accepted") or {}
    out = {}
    for fam, f in cfg["families"].items():
        tf = {**target, **(f.get("target_accepted") or {})}
        for sp, n in f["splits"].items():
            out[(fam, sp)] = int(n) + int(tf.get(sp, n))
    return out


def new_seeds(cfg, base, ranges):
    scene, seeds, dup = cfg["scene"]["name"], {}, 0
    for (fam, sp), m in ranges.items():
        for i in range(m):
            s = stable_seed(scene, fam, sp, i, base=base)
            if s in seeds:
                dup += 1
            seeds.setdefault(s, (fam, sp, i))
    return seeds, dup


def existing_seeds(roots):
    old, n = {}, 0
    for root in roots:
        for p in glob.glob(os.path.join(root, "**", "*.h5"), recursive=True):
            n += 1
            with h5py.File(p, "r") as f:
                old.setdefault(int(f["meta/seed"][()]), p)
    return old, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/m2_munich_v5.yaml")
    ap.add_argument("--existing", nargs="+", required=True)
    ap.add_argument("--search", type=int, default=0, help="try this many base seeds from the configured one upwards")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    ranges = index_ranges(cfg)
    old, nfiles = existing_seeds(args.existing)
    print(f"existing trace files read: {nfiles}; distinct seeds: {len(old)}")
    print(f"indices covered: {sum(ranges.values())} over {len(ranges)} (family, split) keys")
    base0 = int(cfg["experiment"]["seed"])
    for base in range(base0, base0 + max(1, args.search)):
        seeds, dup = new_seeds(cfg, base, ranges)
        hits = sorted(set(seeds) & set(old))
        print(f"base seed {base}: {len(hits)} collisions with existing traces, {dup} internal duplicates")
        for s in hits[:5]:
            print(f"  COLLISION seed {s}: new {seeds[s]} <-> existing {old[s]}")
        if not hits and not dup:
            print(f"SEED CHECK PASSED: base seed {base} has no collision")
            return 0
        if not args.search:
            break
    print("SEED CHECK FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
