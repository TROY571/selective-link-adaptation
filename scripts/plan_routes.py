#!/usr/bin/env python
"""Plan (but do not ray-trace per slot) the routes of ALL episodes of a config, so
they can be reviewed before the expensive trace generation.  Uses exactly the
same planning code and per-episode RNG as generate_traces.py.

  python scripts/plan_routes.py --config configs/data/m2_munich.yaml --shard 0 --num-shards 3
  python scripts/plan_routes.py --config ... --merge
  python scripts/inspect_routes.py --planned data/processed/routes/<exp>.npz
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.utils.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--max-redrops", type=int, default=None,
                    help="re-drop failed episodes into at most this many other drops (largest first)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out_dir = os.path.join("data", "processed", "routes")
    os.makedirs(out_dir, exist_ok=True)
    name = cfg["experiment"]["name"]
    if args.merge:
        import re
        parts = sorted(p for p in glob.glob(os.path.join(out_dir, f"{name}_part*.npz"))
                       if re.fullmatch(rf"{re.escape(name)}_part\d+\.npz", os.path.basename(p)))
        z = [np.load(p, allow_pickle=True) for p in parts]
        merged = {k: np.concatenate([x[k] for x in z]) for k in z[0].files}
        assert len(set(merged["episode_id"])) == len(merged["episode_id"]), "duplicate episode ids"
        np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), **merged)
        print(f"merged {len(parts)} parts, {len(merged['episode_id'])} routes -> {out_dir}/{name}.npz")
        return
    from src.utils.proc import set_title
    set_title(f"m2routes-s{args.shard}")
    from src.sim.env import TraceGenerator
    from src.sim.scenario_factory import build_episode_specs, route_rng

    # shard by (FAMILY, SPLIT) so that the global min-start-spacing registry of every
    # (family, split) lives in one process (up to 9 shards for 3 families x 3 splits)
    all_specs = build_episode_specs(cfg)
    keys = sorted({(s.family, s.split) for s in all_specs})[args.shard::args.num_shards]
    specs = [s for s in all_specs if (s.family, s.split) in keys]
    print(f"[routes] shard {args.shard}/{args.num_shards}: {keys} ({len(specs)} episodes)", flush=True)
    gen = TraceGenerator(cfg, log=lambda m: print(m, flush=True))
    rec = {k: [] for k in ("episode_id", "family", "split", "route_type", "speed_kmh", "site", "step_slots", "route_ok",
                           "target_len_m",
                           "pos", "vel", "track", "vel0", "bs", "int_pos")}
    t0 = time.time()
    from dataclasses import replace

    def record(b, pos, vel, rt, ks, oks, site):
        for s, p, v, r, kk, okk in zip(b, pos, vel, rt, ks, oks):
            rec["step_slots"].append(int(kk)); rec["route_ok"].append(bool(okk)); rec["target_len_m"].append(s.route_len_m)
            rec["episode_id"].append(s.episode_id); rec["family"].append(s.family); rec["split"].append(s.split)
            rec["route_type"].append(r); rec["speed_kmh"].append(s.speed_kmh)
            rec["site"].append(site)
            rec["pos"].append(np.asarray(p, np.float32)); rec["vel"].append(np.asarray(v, np.float32))
            rec["track"].append(np.asarray(p)[::4, :2].astype(np.float32)); rec["vel0"].append(np.asarray(v)[0, :2])
            rec["bs"].append(gen.sim.bs_pos[:2]); rec["int_pos"].append(np.asarray(gen.sim.int_pos, np.float32))

    def run(lst, site):
        """plan a list of specs in one drop; returns the specs whose route failed"""
        gen._use_site(site)
        failed = []
        for i in range(0, len(lst), args.batch):
            b = [replace(s, site_index=site) for s in lst[i:i + args.batch]]
            rngs = [route_rng(s.seed) for s in b]             # own stream, independent of the spec draws
            pos, vel, rt, ks, oks = gen.plan_routes(b, rngs)
            import drjit as dr
            dr.flush_kernel_cache()                           # bound host memory (M2 log 18.8)
            good = [j for j, o in enumerate(oks) if o]
            record([b[j] for j in good], [pos[j] for j in good], [vel[j] for j in good], [rt[j] for j in good],
                   [ks[j] for j in good], [True] * len(good), site)
            failed += [lst[i + j] for j, o in enumerate(oks) if not o]
            print(f"[routes] {len(rec['episode_id'])}/{len(specs)} ({time.time() - t0:.0f}s) site {site}", flush=True)
        return failed

    def save():   # checkpoint after every drop, so an interrupted run keeps its verified routes
        tmp = os.path.join(out_dir, f"{name}_part{args.shard}.tmp.npz")
        np.savez_compressed(tmp, **{k: np.array(v, dtype=object if k == "track" else None) for k, v in rec.items()})
        os.replace(tmp, os.path.join(out_dir, f"{name}_part{args.shard}.npz"))

    by_site = {}
    for s in specs:
        by_site.setdefault(s.site_index, []).append(s)
    failed = []
    for site, lst in sorted(by_site.items()):
        failed += run(lst, site)
        save()
    # re-drop: an episode whose drop cannot host its route is moved to the other drops,
    # largest usable area first (episode id, seed and dynamics unchanged; site recorded)
    w = (cfg["scene"].get("layout", {}).get("drops") or {}).get("episode_weights") or [1.0] * len(gen.cfg["scene"]["serving_sites"])
    order = list(np.argsort(-np.asarray(w, float)))
    if args.max_redrops is not None:
        order = order[:args.max_redrops]
    redropped = 0
    for alt in order:
        if not failed:
            break
        cand = [s for s in failed if s.site_index != alt]
        keep = [s for s in failed if s.site_index == alt]
        if cand:
            n0 = len(cand)
            still = run(cand, int(alt))
            redropped += n0 - len(still)
            failed = keep + still
            save()
    print(f"[routes] re-dropped {redropped} episodes to other drops; unresolved {len(failed)}: "
          f"{[s.episode_id for s in failed][:20]}", flush=True)
    save()
    # after merge: set episode.routes_file = data/processed/routes/<exp>.npz for generation
    print(f"[routes] done: {len(rec['episode_id'])}/{len(specs)} routes verified (unresolved episodes are omitted)", flush=True)


if __name__ == "__main__":
    main()
