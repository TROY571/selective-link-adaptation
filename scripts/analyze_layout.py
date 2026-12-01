#!/usr/bin/env python
"""Justify the interferer set: how much of the co-channel interference seen in
the serving cell comes from ring 1 vs ring 2 of the hexagonal layout.

Uses the RadioMapSolver maps (all 19 Tx) cached by preview_scene/generate_traces.
Reports, over the serving cell's usable start cells (best-server area):
  * share of total interference power from ring 1, ring 2, the strongest 1/3 sites
  * SIR (all on) with ring 1 only vs rings 1+2 -> the error made by dropping ring 2
  * per-site mean contribution

  python scripts/analyze_layout.py --config configs/data/m2_munich.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.utils.config import load_config  # noqa: E402


def site_table(gen):
    """Placement audit: nominal vs realised position, heights (AGL / above roof),
    realised inter-site distances, building density and distance to map edge."""
    from src.sim.scenes import rooftop_site

    from src.sim.scenes import site_position

    sc = gen.cfg["scene"]
    uniq = {}
    for sv in sc["serving_sites"]:
        for t in [sv] + sv.get("interferers", []):
            uniq.setdefault(t.get("site_id", len(uniq)), t)
    sites = [uniq[k] for k in sorted(uniq)]
    tx = np.array([site_position(gen.sim.scene, t) for t in sites])
    g = gen.sim.grid
    X, Y = np.meshgrid(g.x, g.y)
    built = ~g.outdoor
    bx, by = X[built], Y[built]
    print("\nsite  ring  nominal(x,y)      realised(x,y)     moved  z_roof  z_TX  h_AGL  h_above_roof  "
          "built<150m  d_edge")
    rows = []
    for k, (s, p) in enumerate(zip(sites, tx)):
        surf = float(rooftop_site(gen.sim.scene, s["xy"], 0.0)[2])
        gz = 0.0  # munich / flat scenes: ground plane at z = 0 (terrain scenes: see grid.surface_z)
        nom = s.get("grid_xy", s["xy"])
        d = np.hypot(X - p[0], Y - p[1])
        dens = float(built[d <= 150].mean())
        # distance to the edge of the modelled building area (outermost building in that direction)
        ang = np.arctan2(by - p[1], bx - p[0])
        rr = np.hypot(bx - p[0], by - p[1])
        edge = []
        for a0 in np.linspace(-np.pi, np.pi, 36, endpoint=False):
            m = np.abs(np.angle(np.exp(1j * (ang - a0)))) < np.pi / 36
            edge.append(rr[m].max() if m.any() else 0.0)
        rows.append((s.get("site_id", k), s.get("grid_ring", s.get("ring", 0)), nom, s["xy"], float(np.hypot(s["xy"][0] - nom[0], s["xy"][1] - nom[1])),
                     surf, float(p[2]), float(p[2] - gz), float(p[2] - surf), dens, float(np.min(edge))))
    for r in rows:
        print(f"{str(r[0]):>6}  {r[1]:4d}  ({r[2][0]:7.1f},{r[2][1]:7.1f})  ({r[3][0]:7.1f},{r[3][1]:7.1f})  {r[4]:5.1f}  "
              f"{r[5]:6.1f}  {r[6]:5.1f}  {r[7]:5.1f}  {r[8]:12.1f}  {r[9]:10.1%}  {r[10]:6.0f}")
    h = np.array([r[7] for r in rows])
    print(f"BS height AGL: {h.min():.1f}..{h.max():.1f} m (nominal 25 m); moves {min(r[4] for r in rows):.0f}..{max(r[4] for r in rows):.0f} m")
    # realised nearest-neighbour distances (nominal ISD 200 m)
    dd = np.hypot(tx[:, None, 0] - tx[None, :, 0], tx[:, None, 1] - tx[None, :, 1]) + np.eye(len(tx)) * 1e9
    drop = np.array([str(s.get("drop", 0)) for s in sites])
    dd[drop[:, None] != drop[None, :]] = 1e9          # distances within the same network drop only
    nn = dd.min(1)
    for j, dr in enumerate(sc.get("drops", [])):
        print(f"drop {j}: centre ({dr['center_xy'][0]:.0f},{dr['center_xy'][1]:.0f}) rotation {dr['rotation_deg']:.0f} deg "
              f"(feasible candidates: {dr.get('num_feasible', '?')})")
    print(f"realised nearest-site distance: min {nn.min():.0f} / median {np.median(nn):.0f} / max {nn.max():.0f} m (nominal ISD 200 m)")
    print("d_edge = distance from the site to the outer edge of the modelled buildings in the closest direction;"
          " small values mean paths beyond the site leave the modelled city (open ground).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/m2_munich.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--sites", default="all", help="serving-site indices, e.g. 0,3 (default all)")
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    from src.utils.proc import set_title
    set_title("m2layout")
    from src.sim.env import TraceGenerator

    gen = TraceGenerator(cfg)
    gen._use_site(0)
    site_table(gen)
    if args.table_only:
        return
    n = len(gen.cfg["scene"]["serving_sites"])
    for site in (range(n) if args.sites == "all" else map(int, args.sites.split(","))):
        print(f"\n================ serving site {site} ================")
        gen._use_site(site)
        interference_report(gen)


def interference_report(gen):
    centers, pg = gen.site_radio_map()
    ue = gen.cfg["families"]["id"]["ue"]
    ok = gen.start_mask(ue["min_dist_m"], ue["max_dist_m"], ue["pg_min_db"], ue["pg_max_db"])
    P = gen.sim.tx_power_dbm
    lin = 10 ** ((pg.reshape(pg.shape[0], -1)[:, ok] + P[:, None]) / 10)
    lin = np.nan_to_num(lin, nan=0.0, posinf=0.0, neginf=0.0)
    S, I = lin[0], lin[1:]
    inter = gen.cfg["scene"]["serving_sites"][gen._site]["interferers"]
    rings = np.array([s.get("ring", 1) for s in inter])
    tot = I.sum(0) + 1e-30
    r1 = I[rings == 1].sum(0) / tot
    srt = np.sort(I, 0)[::-1]
    top1, top3 = srt[0] / tot, srt[:3].sum(0) / tot
    n0 = gen.radio.noise_per_re_w * gen.radio.num_subcarriers * 1e3  # mW over the band
    def db(x):
        return 10 * np.log10(np.maximum(x, 1e-30))
    sir_all = db(S / tot)
    sir_r1 = db(S / (I[rings == 1].sum(0) + 1e-30))
    inr_all = db(tot / n0)
    print(f"usable cells: {ok.sum()}")
    print(f"share of interference from ring 1   : median {np.median(r1):.1%}, p10 {np.percentile(r1, 10):.1%}")
    print(f"share from strongest single site    : median {np.median(top1):.1%}")
    print(f"share from strongest 3 sites        : median {np.median(top3):.1%}")
    d = sir_r1 - sir_all
    print(f"SIR error if ring 2 is dropped [dB] : median {np.median(d):.2f}, p90 {np.percentile(d, 90):.2f}, max {d.max():.2f}")
    print(f"SIR all on [dB] p5/p50/p95          : {np.percentile(sir_all, [5, 50, 95]).round(1)}")
    print(f"INR all on [dB] p5/p50/p95          : {np.percentile(inr_all, [5, 50, 95]).round(1)}")
    frac_int_limited = (inr_all > 0).mean()
    print(f"cells interference-limited (INR>0 dB, all on): {frac_int_limited:.1%}")
    print("\nper-site mean share of interference:")
    share = (I / tot).mean(1)
    for k, (s, r) in enumerate(zip(share, rings)):
        xy = inter[k]["xy"]
        print(f"  int{k:02d} (site {inter[k].get('site_id')}) ring {r} at ({xy[0]:7.1f},{xy[1]:7.1f}): {s:6.1%}")


if __name__ == "__main__":
    main()
