#!/usr/bin/env python
"""Record D1 of the confirmatory study (plan amendment A2.14, revision 3): one row per generated episode and the split
check, written after the data stage (V5 log section 9). Read only on the data.

Inputs: the generation folder (every generated episode, accepted or not, top-ups included) and the final folder (the
exact-size selection, hard links into the generation folder, so the inode tells whether an episode was selected).
Outputs in --out:
  * episodes.csv     - file, episode_id, family, split, index, seed, drop, start position and start tile, route type,
                       route length, speed, acceptance statistics, accepted, route verified, selected, commit,
                       configuration hash, sha256, bytes;
  * split_check.txt  - the checks below and the overlap with the development study's test locations.
Checks (exit 1 if any fails):
  1. every episode's start tile, under the v5 split salt, belongs to the episode's split, and so does the guard band
     around the start (the generator's rule, src.sim.env.TraceGenerator._in_split, repeated here exactly);
  2. within each family the start tiles of train, val and test are disjoint;
  3. the selected episodes per (family, split) number exactly the accepted targets of configs/v5/study.yaml;
  4. every selected episode is accepted and has a verified (frozen, not fallback) route; one commit and one
     configuration hash across all episodes (the provenance rule of check_complete.py, top-ups listed in their manifests
     aside).
Reported, not checked: the share of v5 test start tiles that were test tiles of the development partition (salt 0;
chance level is 15 %), and the share that held an actual development test start (v3s and v4 test episodes).

  python scripts/v5_episode_manifest.py --gen data/raw/m2_munich_v5 --final data/raw/m2_munich_v5_final --out runs/v5/data
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sim.env import tile_split  # noqa: E402

SPLITS = ["train", "val", "test"]
GUARD_OFFSETS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))   # x guard (env._in_split)


def route_cfg(path):
    r = yaml.safe_load(open(path, encoding="utf-8"))["route"]
    return float(r.get("split_tile_m", 20.0)), tuple(r.get("split_fracs", (0.7, 0.15, 0.15))), int(r.get("split_salt", 0)), \
        float(r.get("split_guard_m", 1.5))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def s(v):
    return v.decode() if isinstance(v, bytes) else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/data/m2_munich_v5.yaml")
    ap.add_argument("--manifest", default="configs/v5/study.yaml")
    ap.add_argument("--dev-config", default="configs/data/m2_munich_v3s.yaml", help="the development partition (salt 0)")
    ap.add_argument("--dev-roots", default="data/raw/m2_munich_v3s_final,data/raw/m2_munich_v4_shift_final",
                    help="the development study's data sets, for the actual development test starts")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    tile_m, fracs, salt, guard = route_cfg(args.config)
    d_tile, d_fracs, d_salt, _ = route_cfg(args.dev_config)
    assert (d_tile, d_fracs) == (tile_m, fracs), "the development partition must use the same tiles and fractions"
    final_inodes = {os.stat(p).st_ino for p in glob.glob(os.path.join(args.final, "*", "*", "*.h5"))}
    files = sorted(glob.glob(os.path.join(args.gen, "*", "*", "*.h5")))
    rows = []
    for p in files:
        with h5py.File(p, "r") as f:
            m = f["meta"]
            g = lambda k, d=np.nan: s(m[k][()]) if k in m else d  # noqa: E731
            xy = np.asarray(f["env/ue_pos"][0, :2], np.float64)
            rows.append(dict(file=os.path.relpath(p), episode_id=s(f["episode_id"][()]), family=g("scenario_family"), split=g("split"),
                             index=int(Path(p).stem.rsplit("_", 1)[1]), seed=int(g("seed")), drop=int(g("bs_site_index", -1)),
                             start_x=float(xy[0]), start_y=float(xy[1]), tile_x=int(np.floor(xy[0] / tile_m)), tile_y=int(np.floor(xy[1] / tile_m)),
                             route_type=g("route_type"), route_len_m=float(g("route_len_m")), speed_kmh=float(g("speed_kmh")),
                             accepted=bool(g("q_accepted", False)), outage_frac=float(g("q_outage_frac")), outage_run_ms=float(g("q_outage_run_ms")),
                             orc_dom_share=float(g("q_orc_dom_share")), a3_ok=bool(g("a3_ok", False)), route_attempt=int(g("route_attempt", -1)),
                             route_verified=bool(g("route_verified", False)), selected=os.stat(p).st_ino in final_inodes,
                             git_commit=g("git_commit"), config_hash=g("config_hash"), bytes=os.path.getsize(p)))
    with ThreadPoolExecutor(args.threads) as ex:
        hashes = list(ex.map(sha256, files))
    for r, h in zip(rows, hashes):
        r["sha256"] = h
    e = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    e.to_csv(os.path.join(args.out, "episodes.csv"), index=False)

    rep, fails = [f"D1 split check: {len(e)} generated episodes in {args.gen}, {int(e.selected.sum())} selected in {args.final}; "
                  f"tiles {tile_m} m, fractions {fracs}, v5 salt {salt}, guard {guard} m; development salt {d_salt}"], []
    xy = e[["start_x", "start_y"]].to_numpy()
    k = np.array([SPLITS.index(x) for x in e.split])
    ok = np.ones(len(e), bool)
    for dx, dy in GUARD_OFFSETS:
        ok &= tile_split(xy + guard * np.array([dx, dy]), tile_m, fracs, salt) == k
    rep.append(f"1. start and guard band in a tile of the episode's split: {int(ok.sum())} of {len(e)}")
    if not ok.all():
        fails.append(f"check 1: {int((~ok).sum())} episodes start outside their split's tiles, e.g. {e.file[~ok].head(3).tolist()}")
    for fam, x in e.groupby("family"):
        t = {sp: set(zip(y.tile_x, y.tile_y)) for sp, y in x.groupby("split")}
        for a in range(len(SPLITS)):
            for b in range(a + 1, len(SPLITS)):
                inter = t.get(SPLITS[a], set()) & t.get(SPLITS[b], set())
                rep.append(f"2. {fam}: {SPLITS[a]} / {SPLITS[b]} start tiles shared: {len(inter)}")
                if inter:
                    fails.append(f"check 2: {fam} {SPLITS[a]}/{SPLITS[b]} share {len(inter)} start tiles")
    sizes = yaml.safe_load(open(args.manifest, encoding="utf-8"))["data"]["sizes"]
    for fam, sp_n in sizes.items():
        for sp, n in sp_n.items():
            have = int(((e.family == fam) & (e.split == sp) & e.selected).sum())
            rep.append(f"3. {fam}/{sp}: {have} selected (target {n})")
            if have != int(n):
                fails.append(f"check 3: {fam}/{sp} has {have} selected, target {n}")
    sel = e[e.selected]
    bad = sel[~(sel.accepted & sel.route_verified)]
    rep.append(f"4. selected episodes not accepted or without a verified route: {len(bad)}")
    if len(bad):
        fails.append(f"check 4: {len(bad)} selected episodes not accepted or with a fallback route")
    prov = sorted(set(zip(e.git_commit, e.config_hash)))
    rep.append(f"4. provenance (commit, configuration hash) over all generated episodes: {prov}")
    test = e[e.split == "test"]
    tt = test[["tile_x", "tile_y"]].drop_duplicates()
    centre = (tt.to_numpy() + 0.5) * tile_m
    dev_part = tile_split(centre, tile_m, fracs, d_salt) == SPLITS.index("test")
    rep.append(f"overlap (partition): {int(dev_part.sum())} of {len(tt)} v5 test start tiles ({dev_part.mean():.1%}) were test tiles "
               f"of the development partition (chance level {fracs[2] / sum(fracs):.0%})")
    dev_tiles = set()
    for root in [x for x in args.dev_roots.split(",") if x]:
        for p in glob.glob(os.path.join(root, "*", "test", "*.h5")):
            with h5py.File(p, "r") as f:
                q = np.asarray(f["env/ue_pos"][0, :2], np.float64)
            dev_tiles.add((int(np.floor(q[0] / tile_m)), int(np.floor(q[1] / tile_m))))
    held = np.array([(a, b) in dev_tiles for a, b in zip(tt.tile_x, tt.tile_y)])
    rep.append(f"overlap (actual): {int(held.sum())} of {len(tt)} v5 test start tiles ({held.mean():.1%}) held a development test start "
               f"({len(dev_tiles)} development test start tiles in {args.dev_roots})")
    rep += [f"FAIL {x}" for x in fails]
    rep.append("D1 SPLIT CHECK " + ("PASSED" if not fails else f"FAILED ({len(fails)})"))
    open(os.path.join(args.out, "split_check.txt"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
