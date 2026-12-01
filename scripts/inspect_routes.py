#!/usr/bin/env python
"""Inspect all generated UE routes and quantify their diversity.

  python scripts/inspect_routes.py data/raw/m2_munich_v1 [--out runs/routes/m2_munich_v1]

Outputs (in --out):
  routes.csv          one row per episode (start/end, heading, speed, length, route type,
                      LoS share, serving PG, SINR, nearest other start, ...)
  diversity.txt       summary metrics per family / split
  routes_map.png      all routes on the outdoor map (per family) + usable start area
  routes_stats.png    heading rose, start-PG / distance / speed / LoS histograms
  routes_viewer.json  compact data for the interactive viewer (routes_viewer.html)

Diversity metrics
  * tiles: distinct 10 m / 50 m tiles containing a start; normalised entropy of the
    50 m tile occupancy (1 = perfectly even)
  * area coverage: share of the usable start area (RadioMapSolver cells, best-server)
    lying within 10 m of at least one start
  * headings: 8-sector histogram + circular resultant length R (0 = uniform, 1 = all equal)
  * near-duplicates: pairs with starts < 3 m apart and headings < 30 deg apart
    (within a split, and train-vs-test = potential spatial leakage)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:                                   # the inspection needs h5py and the scene; --replot needs pandas / matplotlib only
    from src.io.hdf5_schema import read_episode  # noqa: E402
    from src.utils.config import load_config  # noqa: E402
except ImportError:
    read_episode = load_config = None


def load_routes(root):
    rows, tracks = [], []
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "*.h5"))):
        d = read_episode(f)
        p = d["/env/ue_pos"][:, :2].astype(float)
        v = d["/env/ue_vel"][:, :2].astype(float)
        mv = np.linalg.norm(v, axis=1) > 0
        hd = np.degrees(np.arctan2(v[mv, 1], v[mv, 0])) if mv.any() else np.array([np.nan])
        pg = d["/env/path_gain_db"]
        sinr = d["/oracle/grid/sinr_eff_db"][:, 0]
        rows.append({
            "episode_id": str(d["/episode_id"]), "family": str(d["/meta/scenario_family"]),
            "split": str(d["/meta/split"]), "route_type": str(d.get("/meta/route_type", "?")),
            "speed_kmh": float(d["/meta/speed_kmh"]),
            "x0": p[0, 0], "y0": p[0, 1], "x1": p[-1, 0], "y1": p[-1, 1],
            "heading0_deg": float(hd[0]), "heading_change_deg": float(np.abs(np.angle(np.exp(1j * np.radians(hd[-1] - hd[0])), deg=True))),
            "path_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
            "d_bs_m": float(np.hypot(*(p[0] - np.asarray(d["/meta/bs_pos"])[:2]))),
            "pg0_db": float(pg[0]), "pg_range_db": float(np.ptp(pg)),
            "los_share": float(d["/env/los"].mean()), "sinr_med_db": float(np.median(sinr)),
            "int_duty": float(d["/env/int_active"].mean()),
            "site": int(d["/meta/bs_site_index"]),
        })
        tracks.append(p[::16].round(2))
    return pd.DataFrame(rows), tracks


def load_planned(npz):
    zf = np.load(npz, allow_pickle=True)
    z = {k: zf[k] for k in zf.files}   # decompress each array once
    z_files = set(zf.files)
    rows, tracks = [], []
    for k in range(len(z["episode_id"])):
        p = np.asarray(z["track"][k], float)
        v = np.asarray(z["vel0"][k], float)
        if "pos" in z_files:   # full-resolution frozen route
            p = np.asarray(z["pos"][k], float)[::8, :2]
        d = np.diff(p, axis=0)
        hd = np.degrees(np.arctan2(d[:, 1], d[:, 0])) if len(d) else np.array([np.nan])
        rows.append({"episode_id": str(z["episode_id"][k]), "family": str(z["family"][k]), "split": str(z["split"][k]),
                     "route_type": str(z["route_type"][k]), "speed_kmh": float(z["speed_kmh"][k]),
                     "x0": p[0, 0], "y0": p[0, 1], "x1": p[-1, 0], "y1": p[-1, 1],
                     "heading0_deg": float(np.degrees(np.arctan2(v[1], v[0]))),
                     "heading_change_deg": float(np.abs(np.angle(np.exp(1j * np.radians(hd[-1] - hd[0])), deg=True))),
                     "path_m": float(np.linalg.norm(d, axis=1).sum()),
                     "d_bs_m": float(np.hypot(*(p[0] - np.asarray(z["bs"][k])))),
                     "site": int(z["site"][k]) if "site" in z_files else 0,
                     "step_ms": float(z["step_slots"][k]) * 0.5 if "step_slots" in z_files else np.nan,
                     "pg0_db": np.nan, "pg_range_db": np.nan, "los_share": np.nan, "sinr_med_db": np.nan, "int_duty": np.nan})
        tracks.append(p.round(2))
    return pd.DataFrame(rows), tracks


def circ_R(deg):
    a = np.radians(deg[np.isfinite(deg)])
    return float(np.hypot(np.cos(a).mean(), np.sin(a).mean())) if a.size else np.nan


def near_dupes(a, b, same):
    """count pairs (i in a, j in b) with start < 3 m and heading diff < 30 deg."""
    if len(a) == 0 or len(b) == 0:
        return 0, np.array([])
    pa, pb = a[["x0", "y0"]].to_numpy(), b[["x0", "y0"]].to_numpy()
    D = np.hypot(pa[:, None, 0] - pb[None, :, 0], pa[:, None, 1] - pb[None, :, 1])
    H = np.abs(np.angle(np.exp(1j * np.radians(a.heading0_deg.to_numpy()[:, None] - b.heading0_deg.to_numpy()[None, :])), deg=True))
    if same:
        np.fill_diagonal(D, np.inf)
    nn = D.min(1)
    dup = (D < 3) & (H < 30)
    n = int(dup.sum() // 2) if same else int(dup.any(1).sum())
    return n, nn


def background_rgba(outdoor, accessible, roadway):
    """The viewer's background levels: 0 building, 1 outdoor not accessible, 2 accessible (pedestrian), 3 roadway."""
    lvl = np.where(~outdoor, 0, 1) + accessible.astype(int) + roadway.astype(int)
    rgba = np.array([[40, 40, 46, 255], [120, 120, 128, 255], [205, 210, 214, 255], [236, 232, 222, 255]], np.uint8)[lvl]
    return rgba


def figures(df, tracks, rgba, extent, usable, bs_list, out):
    """routes_map and routes_stats in the publication style (src/plotting/pubstyle.py, 2026-10-08): the map draws every
    route (thin, translucent; n stated), the starts, the usable start area and the drop sites; the statistics draw the
    initial-heading roses and the per-family distributions of the route descriptors."""
    from src.plotting import pubstyle
    pubstyle.apply()
    plt = pubstyle.plt
    fam_col = {"id": pubstyle.PALETTE["blue_main"], "mild": pubstyle.PALETTE["orange"], "hard": pubstyle.PALETTE["red_strong"]}
    fams = [f for f in ("id", "mild", "hard") if f in set(df.family)]
    from matplotlib import patheffects
    usable = np.asarray(usable)
    x0, x1 = usable[:, 0].min() - 60, usable[:, 0].max() + 60
    y0, y1 = usable[:, 1].min() - 60, usable[:, 1].max() + 60
    # light cartographic scheme from the viewer's four levels (building, outdoor, accessible, roadway)
    img = np.asarray(rgba)
    img = img[..., :3] if img.dtype == np.uint8 else (img[..., :3] * 255).astype(np.uint8)
    levels = np.array([[40, 40, 46], [120, 120, 128], [205, 210, 214], [236, 232, 222]], np.int32)
    lvl = np.abs(img[..., None, :].astype(np.int32) - levels[None, None]).sum(-1).argmin(-1)
    light = np.array([[150, 150, 150], [225, 225, 225], [245, 245, 245], [255, 255, 255]], np.uint8)[lvl]
    # map: one panel per family, equal aspect, the whole figure 183 mm wide
    h_mm = (183 / len(fams) - 10) * (y1 - y0) / (x1 - x0) + 24
    fig, axs = pubstyle.figure("double", h_mm, 1, len(fams), squeeze=False)
    n_tot = len(df)
    halo = [patheffects.withStroke(linewidth=1.5, foreground="white")]
    for ax, fam in zip(axs[0], fams):
        ax.imshow(light, origin="lower", extent=extent, interpolation="nearest", zorder=0)
        ax.scatter(usable[:, 0], usable[:, 1], s=0.4, c="#9DBBDD", alpha=0.6, linewidths=0, zorder=1)
        idx = df.index[df.family == fam]
        alpha = 0.9 if len(idx) <= 800 else max(0.08, 0.9 * 800 / len(idx))
        for i in idx:
            tr = tracks[i]
            ax.plot(tr[:, 0], tr[:, 1], "-", color=fam_col[fam], lw=0.5, alpha=alpha, zorder=2)
        starts = np.array([tracks[i][0] for i in idx])
        ax.scatter(starts[:, 0], starts[:, 1], s=1.5, color=fam_col[fam], alpha=min(1.0, 2 * alpha), linewidths=0, zorder=3)
        for b in bs_list:
            ax.plot(*b["xy"], "^", color="black", ms=5, mec="white", mew=0.5, zorder=4)
            ax.annotate(f"D{b['site']}", b["xy"], fontsize=6, xytext=(3, 3), textcoords="offset points", zorder=5, path_effects=halo)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(f"{pubstyle.FAMILY[fam].replace(' test', '')}: {len(idx):,} routes")
        ax.set_xlabel("x [m]")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
        ax.tick_params(length=2)
    axs[0, 0].set_ylabel("y [m]")
    pubstyle.label_panels(axs[0])
    h = [plt.Line2D([], [], marker="o", color="#9DBBDD", lw=0, ms=4), plt.Line2D([], [], marker="o", color=pubstyle.PALETTE["blue_main"], lw=0, ms=3),
         plt.Line2D([], [], marker="^", color="black", mec="white", lw=0, ms=5)]
    lab = ["Usable start area", "Route start", "Drop site D0 … (serving BS of the drop)"]
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.035), handlelength=1.5, columnspacing=1.5)
    pubstyle.caption_line(fig, f"{n_tot:,} generated routes (thin lines); grey = buildings, light grey = outdoor, white = roadway")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    pubstyle.save(fig, os.path.join(out, "routes_map"))
    plt.close(fig)

    # statistics: heading roses (one per family) and the route descriptors per family
    stats = [("pg0_db", "serving path gain at start [dB]"), ("d_bs_m", "distance to the BS [m]"), ("speed_kmh", "speed [km/h]"),
             ("los_share", "line-of-sight share of slots"), ("sinr_med_db", "median SINR [dB]")]
    fig = plt.figure(figsize=(183 * pubstyle.MM, 95 * pubstyle.MM))
    gs = fig.add_gridspec(2, 4, hspace=0.75, wspace=0.45, left=0.06, right=0.97, top=0.86, bottom=0.19)
    axes_polar = []
    for k, fam in enumerate(fams):
        ax = fig.add_subplot(gs[0, k], projection="polar")
        hd = np.radians(df[df.family == fam].heading0_deg.dropna())
        ax.hist(hd, bins=16, color=fam_col[fam], alpha=0.9)
        ax.set_title(f"{pubstyle.FAMILY[fam].replace(' test', '')}: initial heading", pad=6)
        ax.set_theta_zero_location("E")
        ax.set_yticklabels([])
        ax.tick_params(labelsize=5.5)
        ax.grid(color=pubstyle.PALETTE["grid"], linewidth=0.5)
        axes_polar.append(ax)
    axes_hist = []
    for k, (col, lab) in enumerate(stats):
        ax = fig.add_subplot(gs[(k + 3) // 4, (k + 3) % 4])
        axes_hist.append(ax)
        if df[col].isna().all():
            ax.set_title(f"{lab}: n/a (planned routes)")
            continue
        allv = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        rng = (float(np.percentile(allv, 0.2)), float(np.percentile(allv, 99.8)))     # axis range only; every value is counted
        for fam in fams:
            v = df[df.family == fam][col].replace([np.inf, -np.inf], np.nan).dropna()
            ax.hist(v, bins=30, range=rng, histtype="step", color=fam_col[fam], label=pubstyle.FAMILY[fam].replace(" test", ""), density=True, lw=0.9)
        ax.set_xlabel(lab)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        pubstyle.grid(ax, "x")
    axes_hist[0].set_ylabel("density")
    for i, ax in enumerate(axes_polar + axes_hist):
        pubstyle.panel_label(ax, chr(ord("a") + i), x_offset_pt=-6 if ax in axes_polar else -11)
    h, lab = axes_hist[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.03), handlelength=1.8)
    pubstyle.caption_line(fig, f"{len(df):,} routes; histograms over the 0.2–99.8 % range of each descriptor (30 bins, density); the roses count initial headings in 16 sectors")
    pubstyle.save(fig, os.path.join(out, "routes_stats"), alignment=False)
    plt.close(fig)


def replot(out):
    """Redraw routes_map / routes_stats from routes_viewer.json and routes.csv of a finished run (no scene, no HDF5)."""
    import base64
    import io
    df = pd.read_csv(os.path.join(out, "routes.csv"))
    v = json.load(open(os.path.join(out, "routes_viewer.json")))
    import matplotlib.image as mpimg
    rgba = mpimg.imread(io.BytesIO(base64.b64decode(v["bg_png"])), format="png")
    rgba = np.flipud(rgba)                      # the viewer stores the image top-down
    tracks = {i: np.asarray(e["track"], np.float32) for i, e in enumerate(v["episodes"])}
    assert len(tracks) == len(df), (len(tracks), len(df))
    figures(df, tracks, rgba, v["bg_extent"], np.asarray(v["usable"]), v["drops"], out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=None, help="generated episodes dir")
    ap.add_argument("--planned", default=None, help="npz from plan_routes.py (review before generation)")
    ap.add_argument("--config", default="configs/data/m2_munich.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--replot", action="store_true", help="redraw routes_map / routes_stats from <out>/routes_viewer.json + routes.csv")
    args = ap.parse_args()
    if args.replot:
        return replot(args.out)
    src_name = os.path.basename(os.path.normpath(args.root)) if args.root else Path(args.planned).stem + "_planned"
    out = args.out or os.path.join("runs", "routes", src_name)
    os.makedirs(out, exist_ok=True)
    df, tracks = load_routes(args.root) if args.root else load_planned(args.planned)
    print(f"{len(df)} episodes")

    # usable start area (best-server, PG window, distance ring) from the radio map
    cfg = load_config(args.config, args.set)
    from src.sim.env import TraceGenerator

    gen = TraceGenerator(cfg, log=lambda m: None)
    ue = gen.cfg["families"]["id"]["ue"]
    rp = gen.cfg.get("route", {}).get("roads", {})
    from src.sim.roads import is_vehicle
    usable, bs_list = [], []
    df["mobility"] = ["vehicle" if is_vehicle(v, rp) else "pedestrian" for v in df.speed_kmh]
    for c in ("pg0_db", "los0", "axis_dev_deg", "rel_bs", "street_width_m"):
        if c not in df:
            df[c] = np.nan
    df["rel_bs"] = df["rel_bs"].astype(object)
    r = gen.roads
    for site in sorted(set(df.site)):
        gen._use_site(site)
        centers, pg = gen.site_radio_map()
        ok = gen.start_mask(ue["min_dist_m"], ue["max_dist_m"], ue["pg_min_db"], ue["pg_max_db"])
        ok &= r.lookup(r.accessible, centers.reshape(-1, 3)[:, :2]).astype(bool)
        usable.append(centers.reshape(-1, 3)[ok][:, :2])
        bs = gen.sim.bs_pos[:2].astype(float)
        bs_list.append({"site": int(site), "xy": bs.round(1).tolist(), "int": gen.sim.int_pos[:, :2].round(1).tolist()})
        m = df.site == site
        st = df.loc[m, ["x0", "y0"]].to_numpy()
        if np.isnan(df.loc[m, "pg0_db"]).all():
            pg0 = gen._pg_at(st).astype(float)
            df.loc[m, "pg0_db"] = np.where(np.isfinite(pg0), pg0, np.nan)
        df.loc[m, "d_bs_m"] = np.hypot(st[:, 0] - bs[0], st[:, 1] - bs[1])
        # heading relative to the BS: toward (< 45 deg), away (> 135 deg), tangential
        to_bs = np.degrees(np.arctan2(bs[1] - st[:, 1], bs[0] - st[:, 0]))
        rel = np.abs(np.angle(np.exp(1j * np.radians(df.loc[m, "heading0_deg"].to_numpy() - to_bs)), deg=True))
        df.loc[m, "rel_bs"] = np.where(rel < 45, "toward", np.where(rel > 135, "away", "tangential"))
    ax_ = np.degrees(r.lookup(r.axis, df[["x0", "y0"]].to_numpy()))
    dev = np.abs(np.angle(np.exp(2j * np.radians(df.heading0_deg.to_numpy() - ax_)), deg=True)) / 2
    df["axis_dev_deg"] = dev
    df["street_width_m"] = r.lookup(r.width, df[["x0", "y0"]].to_numpy())
    usable = np.unique(np.round(np.concatenate(usable), 1), axis=0)

    # nearest other start + near-duplicates
    lines = []
    df["nn_start_m"] = np.nan
    for (fam, split), g in df.groupby(["family", "split"]):
        n, nn = near_dupes(g, g, True)
        df.loc[g.index, "nn_start_m"] = nn
    lines.append("== per family / split")
    for (fam, split), g in df.groupby(["family", "split"]):
        t10 = set(zip((g.x0 // 10).astype(int), (g.y0 // 10).astype(int)))
        t50 = pd.Series(list(zip((g.x0 // 50).astype(int), (g.y0 // 50).astype(int)))).value_counts()
        ent = float(-(t50 / t50.sum() * np.log(t50 / t50.sum())).sum() / np.log(max(len(t50), 2)))
        dmin = np.hypot(usable[:, None, 0] - g.x0.to_numpy()[None, :], usable[:, None, 1] - g.y0.to_numpy()[None, :]).min(1)
        cov = float((dmin <= 10).mean())
        hist = np.histogram((g.heading0_deg + 360) % 360, bins=8, range=(0, 360))[0]
        ndup, _ = near_dupes(g, g, True)
        lines.append(
            f"{fam:5s} {split:6s} n={len(g):4d} | tiles10={len(t10):4d} tiles50={len(t50):3d} entropy50={ent:.2f} "
            f"| area within 10 m: {cov:.0%} | heading R={circ_R(g.heading0_deg.to_numpy()):.2f} sectors={hist.tolist()} "
            f"| near-dup pairs={ndup} | nn-start median {g.nn_start_m.median():.1f} m "
            f"| transition {np.mean(g.route_type == 'transition'):.0%} | LoS-share mean {g.los_share.mean():.2f} "
            f"| PG0 p5/p50/p95 {np.nanpercentile(g.pg0_db, [5, 50, 95]).round(0).tolist() if g.pg0_db.notna().any() else 'n/a'} "
            f"| d_BS p5/p95 {np.percentile(g.d_bs_m, [5, 95]).round(0).tolist()} m "
            f"| drops {np.bincount(g.site, minlength=len(bs_list)).tolist()} | vehicle {np.mean(g.mobility == 'vehicle'):.0%} "
            f"| vs BS toward/tang/away {[int((g.rel_bs == k).sum()) for k in ('toward', 'tangential', 'away')]} "
            f"| vehicle |heading-street axis| median {g[g.mobility == 'vehicle'].axis_dev_deg.median():.0f} deg")
    t10_all = set(zip((df.x0 // 10).astype(int), (df.y0 // 10).astype(int)))
    lines.append(f"\n== all: {len(df)} routes, distinct 10 m start tiles {len(t10_all)}, usable accessible area "
                 f"{len(usable) * float(gen.cfg.get('radio_map', {}).get('cell_size_m', 2.0)) ** 2 / 1e3:.0f}k m2")
    # cross-split distance over ALL route points (not only starts)
    lines.append("== route overlap: share of val/test route length within 3 m / 10 m of ANY train route (same family)")
    from scipy.spatial import cKDTree
    for fam, g in df.groupby("family"):
        pts = {sp: np.concatenate([tracks[i] for i in g.index[g.split == sp]]) for sp in set(g.split)}
        if "train" not in pts:
            continue
        tree = cKDTree(pts["train"])
        for b_ in ("val", "test"):
            if b_ in pts:
                d = tree.query(pts[b_])[0]
                lines.append(f"{fam:5s} {b_}: within 3 m {np.mean(d <= 3):.0%}, within 10 m {np.mean(d <= 10):.0%}")
    lines.append("== route length [m] / opportunity interval [ms] p5/p50/p95 per family")
    for fam, g in df.groupby("family"):
        lines.append(f"{fam:5s} length {np.percentile(g.path_m, [5, 50, 95]).round(0).tolist()} "
                     f"step {np.percentile(g.step_ms, [5, 50, 95]).round(1).tolist() if 'step_ms' in g else 'n/a'}")
    lines.append("\n== train vs test/val spatial overlap (same family): episodes with a train start < 3 m & heading < 30 deg")
    for fam, g in df.groupby("family"):
        tr = g[g.split == "train"]
        for sp in ("val", "test"):
            te = g[g.split == sp]
            if len(tr) and len(te):
                n, nn = near_dupes(te, tr, False)
                lines.append(f"{fam:5s} {sp:5s}: {n}/{len(te)} ({n / len(te):.0%}); nearest train start median {np.median(nn):.1f} m")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(out, "diversity.txt"), "w").write(txt + "\n")
    df.to_csv(os.path.join(out, "routes.csv"), index=False)

    # figures (publication style since 2026-10-08; --replot redraws them from routes_viewer.json + routes.csv)
    g = gen.sim.grid
    rgba = background_rgba(g.outdoor, r.accessible, r.roadway)
    figures(df, tracks, rgba, [float(g.x[0]), float(g.x[-1]), float(g.y[0]), float(g.y[-1])], usable, bs_list, out)

    # compact data for the HTML viewer
    import base64
    import io

    import matplotlib.pyplot as plt
    x0, x1 = usable[:, 0].min() - 60, usable[:, 0].max() + 60        # the viewer's initial view (as the map's)
    y0, y1 = usable[:, 1].min() - 60, usable[:, 1].max() + 60
    buf = io.BytesIO()
    plt.imsave(buf, np.flipud(rgba), format="png")       # background levels: see background_rgba
    viewer = {"bg_png": base64.b64encode(buf.getvalue()).decode(), "bg_extent": [float(g.x[0]), float(g.x[-1]), float(g.y[0]), float(g.y[-1])],
              "bs": bs_list[0]["xy"], "drops": bs_list, "usable": usable[::3].round(1).tolist(),
              "view": [float(x0), float(x1), float(y0), float(y1)],
              "episodes": [dict(r, track=tracks[i].tolist()) for i, r in df.round(2).iterrows()]}
    json.dump(viewer, open(os.path.join(out, "routes_viewer.json"), "w"),
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
