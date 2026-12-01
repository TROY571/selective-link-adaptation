#!/usr/bin/env python
"""M2: generate ray-traced link-adaptation traces with oracle labels.

Examples
--------
  # single GPU, whole config
  python scripts/generate_traces.py --config configs/data/m2_munich.yaml

  # 4 GPUs: one process per GPU (see scripts/run_m2.sh)
  CUDA_VISIBLE_DEVICES=2 python scripts/generate_traces.py --config ... --shard 2 --num-shards 4

  # override anything from the CLI
  python scripts/generate_traces.py --config ... --set scene.name=etoile families.id.splits.train=10
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as _ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import drjit as dr  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.config import config_hash, git_commit, load_config  # noqa: E402


def parse_episode_id(eid: str, cfg: dict):
    """(family, split, index) of an episode id '<scene>_<family>_<split>_<index>' (src.sim.scenario_factory). Family
    names may contain '_' (f_delay, f_cqi, f_mobility, f_load), so the scene prefix is removed first and the rest is
    split from the right (V5 log section 19: the earlier rsplit("_", 3) read 'munich_f_delay_test_00510' as family
    'delay' and stopped the v5 top-ups)."""
    scene = f"{cfg['scene']['name']}_"
    if not eid.startswith(scene):
        raise ValueError(f"{eid}: not an episode id of scene {scene[:-1]}")
    fam, split, idx = eid[len(scene):].rsplit("_", 2)
    if fam not in cfg["families"] or split not in ("train", "val", "test") or not idx.isdigit():
        raise ValueError(f"{eid}: family {fam!r} / split {split!r} / index {idx!r} not in the configuration")
    return fam, split, int(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides a.b=value")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="max episodes for this shard (debug)")
    ap.add_argument("--sample-per-family", type=int, default=None,
                    help="deterministic subset: N episodes per family spread over splits/drops (preflight on frozen routes)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--redo", default=None,
                    help="targeted re-generation (M2 log 18.9): file of 'episode_id route_attempt' lines; only these "
                         "episodes, each from its listed attempt; their old files must have been archived first")
    ap.add_argument("--tag", default="redo", help="--redo: name of its provenance / summary files (provenance_<tag>_shard*)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    from src.utils.proc import set_title
    set_title(f"m2gen-s{args.shard}of{args.num_shards}")
    exp = cfg["experiment"]
    out_root = os.path.join(exp.get("out_dir", "data/raw"), exp["name"])
    os.makedirs(out_root, exist_ok=True)

    from src.sim.scenario_factory import build_episode_specs

    cfg_specs = cfg
    if args.redo:   # top-up episodes (scripts/topup_list.py) may lie beyond the configured split size: build their specs
        import copy  # from an extended copy; episode seeds depend only on the index, so existing specs are unchanged,
        cfg_specs = copy.deepcopy(cfg)   # and the provenance keeps the configured cfg (its config hash)
        for ln in open(args.redo):
            if ln.strip():
                fam_, split_, idx_ = parse_episode_id(ln.split()[0], cfg_specs)
                sp_ = cfg_specs["families"][fam_]["splits"]
                sp_[split_] = max(int(sp_.get(split_, 0)), int(idx_) + 1)
    specs = build_episode_specs(cfg_specs)
    rf = cfg["episode"].get("routes_file")
    if rf:   # frozen routes: drop (site) from the routes file (episodes may have been re-dropped);
        from dataclasses import replace   # episodes without a verified route are skipped
        z = np.load(rf, allow_pickle=True)
        site_of = {str(e): int(k) for e, k in zip(z["episode_id"], z["site"])}
        miss = [s.episode_id for s in specs if s.episode_id not in site_of]
        if miss:   # no verified route in the frozen plan: keep the episode (its drop from the spec) and
            # re-draw its route during generation (route_attempt 1..); the acceptance rules decide
            print(f"[m2] {len(miss)} episodes have no frozen route -> re-drawn during generation: {miss[:10]}",
                  flush=True)
        specs = [replace(s, site_index=site_of[s.episode_id]) if s.episode_id in site_of
                 else replace(s, route_attempt=max(1, s.route_attempt)) for s in specs]
    if args.families:
        specs = [s for s in specs if s.family in args.families]
    if args.splits:
        specs = [s for s in specs if s.split in args.splits]
    if args.sample_per_family:
        sub = []
        for fam in sorted({s.family for s in specs}):
            fs = [s for s in specs if s.family == fam]
            idx = np.linspace(0, len(fs) - 1, min(args.sample_per_family, len(fs))).round().astype(int)
            sub += [fs[i] for i in sorted(set(idx))]
        specs = sub
    if args.redo:
        from dataclasses import replace as _rd
        att_of = {ln.split()[0]: int(ln.split()[1]) for ln in open(args.redo) if ln.strip()}
        specs = [_rd(s, route_attempt=att_of[s.episode_id]) for s in specs if s.episode_id in att_of]
        assert len(specs) == len(att_of), f"--redo: {len(att_of) - len(specs)} listed episodes not found"
        for s in specs:
            p = os.path.join(out_root, s.family, s.split, f"{s.episode_id}.h5")
            if os.path.exists(p):
                raise SystemExit(f"--redo: {p} still exists - archive the old files first (never overwrite)")
    specs = specs[args.shard::args.num_shards]
    if not args.overwrite and not args.redo:
        # resume (e.g. after a server reboot): skip finished episodes; an existing episode that was
        # quality-rejected and still has re-draw attempts left is resumed at its next attempt
        import h5py
        from dataclasses import replace as _rp
        max_att0 = int((cfg.get("acceptance") or {}).get("max_attempts", 1))
        keep = []
        for s in specs:
            p = os.path.join(out_root, s.family, s.split, f"{s.episode_id}.h5")
            if not os.path.exists(p):
                keep.append(s)
                continue
            try:
                with h5py.File(p, "r") as f:
                    acc = bool(f["meta/q_accepted"][()]) if "meta/q_accepted" in f else True
                    att = int(f["meta/route_attempt"][()]) if "meta/route_attempt" in f else 0
            except OSError:            # truncated file from an interrupted write -> regenerate
                keep.append(s)
                continue
            if not acc and att + 1 < max_att0:
                keep.append(_rp(s, route_attempt=att + 1))
        specs = keep
    if args.limit:
        specs = specs[:args.limit]
    print(f"[m2] experiment={exp['name']} scene={cfg['scene']['name']} shard {args.shard}/{args.num_shards}: "
          f"{len(specs)} episodes to generate -> {out_root}", flush=True)
    if args.dry_run or not specs:
        for s in specs[:10]:
            print("  ", s.episode_id, f"site={s.site_index} v={s.speed_kmh:.1f}km/h", s.feedback)
        return

    # provenance (plan §8.5)
    prov = {"config": cfg, "config_hash": config_hash(cfg), "git_commit": git_commit(ROOT),
            "argv": sys.argv, "host": platform.node(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import sionna, torch, mitsuba, drjit  # noqa: E401
        prov["versions"] = {"sionna": sionna.__version__, "torch": torch.__version__,
                            "mitsuba": mitsuba.__version__, "drjit": drjit.__version__}
    except Exception as e:  # noqa: BLE001
        prov["versions"] = str(e)
    tag = f"_{args.tag}" if args.redo else ""   # a re-generation never overwrites the main run's provenance / summaries
    with open(os.path.join(out_root, f"provenance{tag}_shard{args.shard}.json"), "w") as f:
        json.dump(prov, f, indent=2, default=str)

    from src.sim.env import TraceGenerator

    gen = TraceGenerator(cfg, log=lambda m: print(m, flush=True))
    if args.redo:   # keep the minimum start spacing to every episode already in the dataset (incl. earlier re-draws)
        import h5py
        if cfg["episode"].get("routes_file"):
            gen.load_routes(cfg["episode"]["routes_file"])
        n0 = 0
        for s0 in {(s.family, s.split) for s in specs}:
            for p in glob.glob(os.path.join(out_root, s0[0], s0[1], "*.h5")):
                with h5py.File(p, "r") as f:
                    xy = np.asarray(f["env/ue_pos"][0])
                    key = gen._key(_ns(family=s0[0], split=s0[1], site_index=int(f["meta/bs_site_index"][()])))
                gen._taken.setdefault(key, []).append(xy)
                n0 += 1
        print(f"[m2] --redo: {n0} existing episode starts registered for the start spacing", flush=True)
    meta_extra = {"git_commit": prov["git_commit"], "config_hash": prov["config_hash"],
                  "sionna_version": str(prov["versions"].get("sionna", "?")) if isinstance(prov["versions"], dict) else "?"}

    bsz = int(cfg["episode"].get("episodes_per_batch", 8))
    by_site = defaultdict(list)
    for s in specs:
        by_site[s.site_index].append(s)
    summ_dir = os.path.join(out_root, "summaries")
    os.makedirs(summ_dir, exist_ok=True)
    summ_path = os.path.join(summ_dir, f"episodes{tag}_shard{args.shard}.csv")
    t0, done = time.time(), 0
    from dataclasses import replace as _rep
    max_att = int((cfg.get("acceptance") or {}).get("max_attempts", 1))
    queue = sorted(by_site.items())
    n_rej_total = 0
    while queue:
        retry = defaultdict(list)
        for site, lst in queue:
            for i in range(0, len(lst), bsz):
                batch = lst[i:i + bsz]
                rows = gen.generate(batch, out_root, meta_extra)
                # Dr.Jit keeps every compiled kernel in an in-memory cache; literal-specialised RT kernels grew it by
                # ~80-100 MB per episode (M2 log 18.8). Flushing after every batch bounds the host memory.
                dr.flush_kernel_cache()
                df = pd.DataFrame(rows)
                df.to_csv(summ_path, mode="a", header=not os.path.exists(summ_path), index=False)
                for spec, r in zip(batch, rows):
                    if not r.get("q_accepted", True):
                        n_rej_total += 1
                        if spec.route_attempt + 1 < max_att:   # quality rejection -> re-draw the route
                            retry[spec.site_index].append(_rep(spec, route_attempt=spec.route_attempt + 1))
                done += sum(1 for spec, r in zip(batch, rows) if r.get("q_accepted", True) or spec.route_attempt + 1 >= max_att)
                el = time.time() - t0
                print(f"[m2] {done}/{len(specs)} episodes final, {n_rej_total} quality rejections so far, "
                      f"{el / 60:.1f} min elapsed", flush=True)
        queue = sorted(retry.items())
        if queue:
            print(f"[m2] re-drawing {sum(len(v) for _, v in queue)} rejected episodes", flush=True)
    print("[m2] done", flush=True)


if __name__ == "__main__":
    main()
