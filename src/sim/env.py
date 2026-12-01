"""M2 trace generator: built-in scene -> RT channels -> oracle grids -> closed-loop
roll-out (OLLA executed, placeholder AI proposer) -> Table-5 HDF5 episodes."""
from __future__ import annotations

import os
import time
from dataclasses import asdict, fields

import numpy as np
import torch

from .. import SCHEMA_VERSION
from ..utils.config import config_hash
from ..io.hdf5_schema import write_episode
from ..labels.oracle import LabelConfig, OracleLabeler, action_labels
from ..proposer.safe_wrappers import ILLAOnReport, OLLABaseline, TrendILLAProposer
from .channel import RadioConfig, RTChannelSimulator, RTConfig, post_eq_sinr
from .replay_env import FEATURE_NAMES, EpisodeBatch, ReplayRollout
from .scenario_factory import FAMILY_IDS, EpisodeSpec, interference_activity
from .roads import RoadMap, is_vehicle, road_follow
from .trajectory import sample_start_candidates, straight_walk


def _dc(cls, d):
    names = {f.name for f in fields(cls)}
    unknown = set(d or {}) - names
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    casts = {"float": float, "int": int, "bool": bool, "str | None": lambda v: None if v in (None, "null") else str(v)}
    kw = {}
    for f in fields(cls):
        if f.name in (d or {}):
            v = d[f.name]
            c = casts.get(str(f.type))
            kw[f.name] = c(float(v)) if c is int else (c(v) if c and v is not None else v)
    return cls(**kw)


SPLITS = ("train", "val", "test")


def tile_split(xy, tile_m: float, fracs=(0.7, 0.15, 0.15), salt: int = 0) -> np.ndarray:
    """Spatially disjoint splits: every tile_m x tile_m tile of the map (absolute
    coordinates, shared by all serving cells) belongs to exactly one split, chosen by
    a stable integer hash of the tile index.  Returns split index (0/1/2) per point."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    ix = np.floor(xy[:, 0] / tile_m).astype(np.int64) & 0xFFFFFFFF
    iy = np.floor(xy[:, 1] / tile_m).astype(np.int64) & 0xFFFFFFFF
    h = (ix * np.uint64(0x9E3779B1).astype(np.int64) + iy * 0x85EBCA77 + salt * 0xC2B2AE3D) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & 0xFFFFFFFF
    h ^= h >> 12
    h = (h * 0x297A2D39) & 0xFFFFFFFF
    h ^= h >> 15
    u = h / 2.0 ** 32
    c = np.cumsum(fracs) / np.sum(fracs)
    return np.searchsorted(c, u, side="right").clip(0, len(fracs) - 1)


class TraceGenerator:
    def __init__(self, cfg: dict, log=print):
        cfg = dict(cfg)
        self.cfg, self.log = cfg, log
        self.radio = _dc(RadioConfig, cfg.get("radio"))
        self.rtc = _dc(RTConfig, cfg.get("rt"))
        self.lab = _dc(LabelConfig, cfg.get("labels"))
        sc = cfg["scene"]
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        t0 = time.time()
        self.sim = RTChannelSimulator(sc["name"], self.radio, self.rtc, ground_ids=sc.get("ground_ids"),
                                      mask_cell_m=float(sc.get("mask_cell_m", 2.0)), device=self.device)
        from .scenes import expand_layout
        cfg["scene"] = expand_layout(cfg["scene"], self.sim.grid)
        self.log(f"[scene] {sc['name']} loaded, outdoor cells {self.sim.grid.outdoor.mean():.1%} "
                 f"({time.time() - t0:.1f}s), device={self.device}")
        self.labeler = OracleLabeler(self.lab, device=self.device)
        self.num_re = self.radio.num_ofdm_symbols * self.radio.num_subcarriers
        self._site = None
        self._taken: dict = {}      # (site, family, split) -> accepted start xy (min spacing)
        self._frozen = None

    @property
    def roads(self) -> RoadMap:
        if getattr(self, "_roads", None) is None:
            self._roads = RoadMap.build(self.sim.grid, self.cfg.get("route", {}).get("roads", {}))
            r = self._roads
            self.log(f"[roads] accessible {r.accessible.sum() * r.grid.cell ** 2 / 1e3:.0f}k m2, "
                     f"roadway {r.roadway.sum() * r.grid.cell ** 2 / 1e3:.0f}k m2")
        return self._roads

    def _vehicle(self, spec) -> bool:
        return is_vehicle(spec.speed_kmh, self.cfg.get("route", {}).get("roads", {}))

    def _class_ok(self, xy, spec) -> np.ndarray:
        r = self.roads
        return r.lookup(r.roadway if self._vehicle(spec) else r.accessible, xy).astype(bool)

    def _pg_at(self, xy):
        centers, pg = self.site_radio_map()
        x0, y0 = centers[0, 0, 0], centers[0, 0, 1]
        cx = float(centers[0, 1, 0] - x0) if centers.shape[1] > 1 else 1.0
        cy = float(centers[1, 0, 1] - y0) if centers.shape[0] > 1 else 1.0
        ix = np.clip(np.round((xy[..., 0] - x0) / cx).astype(int), 0, pg.shape[2] - 1)
        iy = np.clip(np.round((xy[..., 1] - y0) / cy).astype(int), 0, pg.shape[1] - 1)
        return pg[0][iy, ix]

    def _axis_transition(self, xy, reach):
        """Vehicles: largest |PG change| reachable ALONG the street axis (either
        direction) and the corresponding heading."""
        r = self.roads
        a = r.lookup(r.axis, xy).astype(np.float64)
        p0 = self._pg_at(xy)
        best = np.zeros(len(xy))
        head = a.copy()
        for sgn in (1.0, -1.0):
            u = np.stack([np.cos(a), np.sin(a)], -1) * sgn
            for f in (0.25, 0.5, 0.75, 1.0):
                q = xy + u * reach * f
                ok = r.lookup(r.accessible, q).astype(bool)
                dlt = np.where(ok, np.abs(np.nan_to_num(self._pg_at(q) - p0, nan=0.0)), 0.0)
                upd = dlt > best
                best[upd] = dlt[upd]
                head[upd] = a[upd] + (0.0 if sgn > 0 else np.pi)
        return best, head

    # ------------------------------------------------------------ splits / spacing
    def split_of(self, xy) -> np.ndarray:
        r = self.cfg.get("route", {})
        if not r.get("split_tiles", True):
            return None
        return tile_split(xy, float(r.get("split_tile_m", 20.0)), tuple(r.get("split_fracs", (0.7, 0.15, 0.15))),
                          int(r.get("split_salt", 0)))

    def _in_split(self, xy, split: str) -> np.ndarray:
        """True where the point AND a guard band of split_guard_m around it lie in tiles
        of `split` -> points of different splits are >= 2 x guard apart."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if self.split_of(xy[:1]) is None or split not in SPLITS:
            return np.ones(len(xy), bool)
        g = float(self.cfg.get("route", {}).get("split_guard_m", 1.5))
        k = SPLITS.index(split)
        ok = np.ones(len(xy), bool)
        for dx, dy in ((0, 0), (g, 0), (-g, 0), (0, g), (0, -g), (g, g), (g, -g), (-g, g), (-g, -g)):
            ok &= self.split_of(xy + np.array([dx, dy])) == k
        return ok

    # ------------------------------------------------------------ geometry
    def _use_site(self, idx: int):
        if self._site == idx:
            return
        sc = self.cfg["scene"]
        serving = sc["serving_sites"][idx]
        inter = serving.get("interferers", sc.get("interferer_sites", [])) or []
        pos = self.sim.set_sites(serving, inter)
        self._site = idx
        self.log(f"[site {idx}] serving BS at {np.round(pos[0], 1).tolist()}, "
                 f"{len(inter)} interferers at {[np.round(p, 1).tolist() for p in pos[1:]]}")

    def site_radio_map(self):
        """RadioMapSolver map of the current site (cached on disk per scene/site/rt)."""
        rmc = self.cfg.get("radio_map", {})
        key = (self._site, config_hash({"rt": asdict(self.rtc), "rm": rmc, "scene": self.cfg["scene"]["name"],
                                        "f": self.radio.carrier_frequency_hz,
                                        "tx": np.round(np.vstack([self.sim.bs_pos[None], self.sim.int_pos]), 2).tolist(),
                                        "ant": [self.radio.bs_pattern, self.radio.ut_pattern]}))
        if getattr(self, "_rm_key", None) == key:
            return self._rm
        cache_dir = rmc.get("cache_dir", "data/processed/radio_maps")
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"{self.cfg['scene']['name']}_{key[1]}.npz")
        if os.path.exists(path):
            z = np.load(path)
            centers, pg = z["centers"], z["pg_db"]
        else:
            t0 = time.time()
            centers, pg = self.sim.radio_map_db(float(rmc.get("cell_size_m", 2.0)),
                                                int(float(rmc.get("samples_per_tx", 1e7))),
                                                float(self.cfg["scene"].get("ue_height_m", 1.5)))
            tmp = f"{path}.{os.getpid()}.tmp.npz"  # atomic: shards may compute the same map concurrently
            np.savez_compressed(tmp, centers=centers, pg_db=pg, bs_pos=self.sim.bs_pos)
            os.replace(tmp, path)
            self.log(f"[radio map] site {self._site}: {time.time() - t0:.1f}s -> {path}")
        self._rm_key, self._rm = key, (centers, pg)
        return self._rm

    def _transition_field(self, reach_m: float):
        """For every radio-map cell: the largest |PG change| reachable within
        ``reach_m`` (outdoor cells only) and the heading towards it. Cached."""
        centers, pg = self.site_radio_map()
        key = (self._rm_key, round(reach_m))
        if getattr(self, "_tf_key", None) == key:
            return self._tf
        p = pg[0].astype(np.float64)
        ny, nx = p.shape
        cell = float(abs(centers[0, 1, 0] - centers[0, 0, 0])) if nx > 1 else 1.0
        outdoor = self.sim.grid.lookup(centers[..., :2].reshape(-1, 2)).reshape(ny, nx) & np.isfinite(p)
        pv = np.where(outdoor, p, np.nan)
        r = max(1, int(np.ceil(reach_m / cell)))
        best = np.zeros((ny, nx))
        head = np.full((ny, nx), np.nan)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if (dx or dy) and dx * dx + dy * dy <= r * r:
                    sh = np.full((ny, nx), np.nan)
                    ys, yd = (slice(dy, None), slice(0, ny - dy)) if dy >= 0 else (slice(0, ny + dy), slice(-dy, None))
                    xs, xd = (slice(dx, None), slice(0, nx - dx)) if dx >= 0 else (slice(0, nx + dx), slice(-dx, None))
                    sh[yd, xd] = pv[ys, xs]
                    dlt = np.abs(sh - pv)
                    upd = np.nan_to_num(dlt, nan=-1) > best
                    best[upd] = dlt[upd]
                    head[upd] = np.arctan2(dy, dx)
        self._tf_key, self._tf = key, (best.astype(np.float32), head.astype(np.float32))
        return self._tf

    def start_mask(self, min_dist, max_dist, pg_min, pg_max) -> np.ndarray:
        """Flat mask over radio-map cells: outdoor, in distance ring, serving PG in
        window and (3GPP best-server association) centre BS strongest RSRP."""
        centers, pg = self.site_radio_map()
        c = centers.reshape(-1, 3)
        p = pg[0].reshape(-1)
        d = np.hypot(c[:, 0] - self.sim.bs_pos[0], c[:, 1] - self.sim.bs_pos[1])
        ok = (p >= pg_min) & (p <= pg_max) & (d >= min_dist) & (d <= max_dist)
        ok &= self.sim.grid.lookup(c[:, :2])
        if pg.shape[0] > 1 and self.cfg["scene"].get("association", "best_server") == "best_server":
            rsrp = pg.reshape(pg.shape[0], -1) + self.sim.tx_power_dbm[:, None]
            rsrp = np.where(np.isfinite(rsrp), rsrp, -np.inf)
            ok &= rsrp[0] >= rsrp[1:].max(0) + float(self.cfg["scene"].get("association_margin_db", 0.0))
        return ok

    def _pool(self, spec: EpisodeSpec):
        """Radio-map cells inside the PG window (+-margin), distance ring and outdoor
        mask, with stratified sampling weights (5 dB PG bin x 50 m tile) so that
        episode starts cover the whole usable map, and transition info."""
        centers, pg = self.site_radio_map()
        pg0 = pg[0]
        rmc = self.cfg.get("radio_map", {})
        m = float(rmc.get("pg_margin_db", 3.0))
        c = centers.reshape(-1, 3)
        p = pg0.reshape(-1)
        d = np.hypot(c[:, 0] - self.sim.bs_pos[0], c[:, 1] - self.sim.bs_pos[1])
        ok = self.start_mask(spec.min_dist_m, spec.max_dist_m, spec.pg_min_db - m, spec.pg_max_db + m)
        ok &= self._in_split(c[:, :2], spec.split)
        ok &= self._class_ok(c[:, :2], spec)       # pedestrians: accessible space; vehicles: roadway
        idx = np.nonzero(ok)[0]
        route = self.cfg.get("route", {})
        tile = float(route.get("strata_tile_m", 50.0))
        pb = float(route.get("strata_pg_bin_db", 5.0))
        strata = np.stack([np.floor(p[idx] / pb), np.floor(c[idx, 0] / tile), np.floor(c[idx, 1] / tile)], 1)
        _, inv, cnt = np.unique(strata, axis=0, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv.reshape(-1)]
        reach = spec.speed_kmh / 3.6 * self.step_s(spec) * int(self.cfg["episode"]["num_slots"])
        cap = float(route.get("transition_reach_vehicle_m", 60.0) if self._vehicle(spec)
                    else route.get("transition_reach_pedestrian_m", 20.0))
        reach = min(reach, cap) + float(route.get("transition_extra_m", 3.0))
        if self._vehicle(spec):
            delta, heading = self._axis_transition(c[idx, :2], reach)
        else:
            best, head = self._transition_field(reach)
            delta, heading = best.reshape(-1)[idx], head.reshape(-1)[idx]
        return {"xy": c[idx, :2], "w": w / w.sum(), "delta": delta, "heading": heading}

    def _candidates(self, spec, rng, num, ue_h):
        """Returns (positions [num,3], headings [num] (nan = random), route_type)."""
        route = self.cfg.get("route", {})
        fam_route = self.cfg["families"][spec.family].get("route", {})
        t_frac = float(fam_route.get("transition_frac", route.get("transition_frac", 0.0)))
        rtype = "transition" if rng.random() < t_frac else "free"
        head = np.full(num, np.nan, np.float32)
        if self.cfg.get("radio_map", {}).get("enabled", True):
            pool = self._pool(spec)
            if len(pool["xy"]) == 0:
                raise RuntimeError(f"Radio map has no cells for {spec.episode_id} in PG/distance window")
            cell = float(self.cfg.get("radio_map", {}).get("cell_size_m", 2.0))
            if rtype == "transition":
                sel = pool["delta"] >= float(route.get("transition_min_db", 10.0))
                if sel.sum() < 1:
                    rtype, sel = "free", None
            if rtype == "transition":
                ii = np.nonzero(sel)[0]
                k = ii[rng.choice(len(ii), num, p=pool["w"][ii] / pool["w"][ii].sum())]
                jitter = np.deg2rad(float(route.get("transition_heading_jitter_deg", 15.0)))
                head = (pool["heading"][k] + rng.uniform(-jitter, jitter, num)).astype(np.float32)
                xy = pool["xy"][k]
            else:
                k = rng.choice(len(pool["xy"]), num, p=pool["w"])
                xy = pool["xy"][k] + (rng.random((num, 2)) - 0.5) * cell
                keep = self._class_ok(xy, spec) & self._in_split(xy, spec.split)
                xy = np.where(keep[:, None], xy, pool["xy"][k])
                if self._vehicle(spec):   # along the street, either direction
                    a = self.roads.lookup(self.roads.axis, xy).astype(np.float64)
                    head = (a + np.pi * rng.integers(0, 2, num)).astype(np.float32)
            z = self.sim.grid.ground_z(xy) + ue_h
            return np.concatenate([xy, z[:, None]], -1).astype(np.float32), head, rtype
        return sample_start_candidates(self.sim.grid, self.sim.bs_pos, num, spec.min_dist_m,
                                       spec.max_dist_m, rng, ue_h), head, "free"

    def _link_ok(self, pos, pg_min, pg_max, margin_db):
        """Exact PathSolver check: paths exist, serving PG in window and the serving
        TRxP is the best server by >= margin_db (RSRP incl. Tx power)."""
        pg, pgi, npath = self.sim.path_gain_db(pos, per_tx=True)
        ok = (npath > 0) & (pg >= pg_min) & (pg <= pg_max)
        if pgi.shape[1]:
            rs = pg + self.sim.tx_power_dbm[0]
            ri = (pgi + self.sim.tx_power_dbm[None, 1:]).max(1)
            ok &= rs >= ri + margin_db
        return ok

    def _key(self, s):
        # spacing scope: "global" = per (family, split) over ALL drops (drops' serving
        # areas can overlap); "site" = per (serving site, family, split)
        if self.cfg.get("route", {}).get("spacing_scope", "global") == "global":
            return (s.family, s.split)
        return (int(s.site_index), s.family, s.split)

    def _spaced(self, xy, key, extra) -> bool:
        d_min = float(self.cfg.get("route", {}).get("min_start_spacing_m", 0.0))
        if d_min <= 0:
            return True
        prev = list(self._taken.get(key, [])) + list(extra.get(key, []))
        if not prev:
            return True
        return bool(np.min(np.hypot(*(np.asarray(prev)[:, :2] - xy[:2]).T)) >= d_min)

    def _starts(self, specs: list[EpisodeSpec], rngs):
        """One start (+ initial heading, route type) per episode inside the distance
        ring and PG window. Candidates come from the RadioMapSolver map and are
        verified with the exact PathSolver path gain of the serving BS."""
        ep = self.cfg["episode"]
        factor = int(ep.get("start_candidates", 16))
        ue_h = float(self.cfg["scene"].get("ue_height_m", 1.5))
        starts, heads, types = [None] * len(specs), [np.nan] * len(specs), ["free"] * len(specs)
        pending: dict = {}
        for attempt in range(int(ep.get("start_max_rounds", 6))):
            todo = [i for i, s in enumerate(starts) if s is None]
            if not todo:
                break
            out = [self._candidates(specs[i], rngs[i], factor, ue_h) for i in todo]
            ok_all = self._link_ok(np.concatenate([o[0] for o in out], 0),
                                   np.repeat([specs[i].pg_min_db for i in todo], factor),
                                   np.repeat([specs[i].pg_max_db for i in todo], factor),
                                   float(self.cfg["scene"].get("association_margin_db", 3.0))).reshape(len(todo), factor)
            for j, i in enumerate(todo):
                key = self._key(specs[i])
                for c in np.nonzero(ok_all[j])[0]:
                    if self._spaced(out[j][0][c], key, pending):
                        starts[i], heads[i], types[i] = out[j][0][c], out[j][1][c], out[j][2]
                        pending.setdefault(key, []).append(out[j][0][c])
                        break
        missing = [specs[i].episode_id for i, s in enumerate(starts) if s is None]
        if missing:
            raise RuntimeError(f"No start in PG window / split tiles / spacing for {missing}; "
                               "widen ue.pg_*_db or distances, or reduce route.min_start_spacing_m")
        return np.stack(starts), np.array(heads, np.float32), types

    def step_s(self, spec) -> float:
        return int(getattr(spec, "step_slots", 1)) * self.radio.slot_duration_s

    def _rm_margin(self):
        """Radio-map association margin [ny, nx]: serving RSRP - strongest other RSRP (dB)."""
        centers, pg = self.site_radio_map()
        if getattr(self, "_mg_key", None) == self._rm_key:
            return self._mg
        rs = pg + self.sim.tx_power_dbm[:, None, None]
        rs = np.where(np.isfinite(rs), rs, -np.inf)
        other = rs[1:].max(0) if rs.shape[0] > 1 else np.full(rs.shape[1:], -np.inf)
        with np.errstate(invalid="ignore"):
            mg = np.where(np.isfinite(rs[0]), rs[0] - other, -np.inf)
        self._mg_key, self._mg = self._rm_key, mg.astype(np.float32)
        return self._mg

    def _rm_lookup(self, A, xy):
        centers, _ = self.site_radio_map()
        x0, y0 = centers[0, 0, 0], centers[0, 0, 1]
        cx = float(centers[0, 1, 0] - x0)
        cy = float(centers[1, 0, 1] - y0)
        ix = np.clip(np.round((xy[..., 0] - x0) / cx).astype(int), 0, A.shape[1] - 1)
        iy = np.clip(np.round((xy[..., 1] - y0) / cy).astype(int), 0, A.shape[0] - 1)
        return A[iy, ix]

    def _a3_ok(self, margins, spacing_s: float, margin_db: float, ttt_ms: float | None = None) -> bool:
        """NR-style handover trigger test on a margin series (serving - best other, dB)
        sampled every spacing_s: L3 exponential filter (a = scene.l3_filter_a), handover
        triggered if the filtered margin stays below margin_db for >= time-to-trigger."""
        sc = self.cfg["scene"]
        a = float(sc.get("l3_filter_a", 0.5))
        ttt = float(sc.get("a3_ttt_ms", 320.0) if ttt_ms is None else ttt_ms) * 1e-3
        m = np.asarray(margins, np.float64)
        # L1 measurement period (RSRP samples every meas_period_ms), then L3 filtering
        meas = float(sc.get("meas_period_ms", 40.0)) * 1e-3
        if spacing_s < meas:
            step = max(1, int(round(meas / spacing_s)))
            m, spacing_s = m[::step], spacing_s * step
        if not np.isfinite(m).all():
            return False
        f, run = m[0], 0
        need = max(1, int(np.ceil(ttt / max(spacing_s, 1e-9))))
        for k, x in enumerate(m):
            f = x if k == 0 else (1 - a) * f + a * x
            run = run + 1 if f < margin_db else 0
            if run >= need:
                return False
        return True

    def _eesm_db(self, sinr_lin: torch.Tensor) -> np.ndarray:
        """Effective SINR [dB] per MCS for [M, n] linear SINR samples (resource-grid order):
        the configured L2S mapping (labels.l2s_model; AWGN-equivalent SNR) or, by default,
        EESM with the configured beta table."""
        if self.labeler.l2s is not None:
            return self.labeler.grids_from_flat(sinr_lin, self.num_re)["sinr_eff_db"]
        if getattr(self, "_beta", None) is None:
            import json
            import sionna.sys as ssys
            path = self.lab.eesm_beta_table or os.path.join(os.path.dirname(ssys.__file__), "esm_params", "eesm_beta_table.json")
            tab = json.load(open(path))["index"][str(self.lab.mcs_table_index)]
            self._beta = torch.tensor([float(tab[int(m)]) for m in self.lab.mcs_values], dtype=torch.float32, device=self.device)
        x = sinr_lin.to(torch.float32)[:, :, None] / self._beta[None, None, :]          # [M, n, K]
        m = x.min(1, keepdim=True).values                                               # stable log-mean-exp
        v = self._beta[None, :] * (m[:, 0] - torch.log(torch.exp(-(x - m)).mean(1)))     # [M, K]
        lo, hi = self.lab.snr_db_min, self.lab.snr_db_max
        return (10 * torch.log10(v.clamp_min(1e-12))).clamp(lo, hi).cpu().numpy()

    # ------------------------------------------------------------ episode quality
    def quality_cfg(self) -> dict:
        return self.cfg.get("acceptance", {}) or {}

    def snr10_db(self) -> np.ndarray:
        """AWGN SNR [dB] at 10 % TBLER per candidate MCS (runtime tables, exact CBS)."""
        if getattr(self, "_snr10", None) is None:
            grid = np.arange(-10, 40, 0.05)
            x = torch.tensor(10 ** (grid / 10), dtype=torch.float32, device=self.device)
            out = []
            for s0 in range(0, len(grid), 128):
                xs = x[s0:s0 + 128][:, None, None].expand(-1, self.radio.num_ofdm_symbols, self.radio.num_subcarriers)
                out.append(self.labeler.grids(xs)["bler"])
            b = np.concatenate(out)                     # [len(grid), K]
            self._snr10 = np.array([grid[np.argmax(b[:, k] <= self.lab.bler_target)] for k in range(b.shape[1])])
        return self._snr10

    def predict_quality(self, p, spec, stride=8, draws=8, rng=None) -> dict:
        """Radio-map surrogate of the episode quality BEFORE ray tracing: large-scale SINR
        at every stride-th opportunity for `draws` random interferer on/off states (family
        load), mapped to the highest MCS meeting 10 % TBLER on AWGN."""
        centers, pg = self.site_radio_map()
        rng = rng or np.random.default_rng(0)
        xy = np.asarray(p)[::stride, :2]
        P = self.sim.tx_power_dbm
        g = np.stack([self._rm_lookup(np.where(np.isfinite(pg[k]), pg[k], -300.0), xy) for k in range(pg.shape[0])], 0)
        s_lin = 10 ** ((g[0] + P[0] - 30) / 10)
        i_lin = 10 ** ((g[1:] + P[1:, None] - 30) / 10)                  # [K, n]
        ic = spec.interference or {}
        a, b = float(ic.get("p_on", 0.0)), float(ic.get("p_off", 1.0))
        pon = a / (a + b) if (a + b) > 0 and ic.get("enabled", True) else 0.0
        noise = self.radio.noise_per_re_w * self.radio.num_subcarriers
        on = rng.random((draws,) + i_lin.shape) < pon                     # [D, K, n]
        sinr_db = 10 * np.log10(s_lin[None] / ((on * i_lin[None]).sum(1) + noise))
        thr = self.snr10_db()
        out = sinr_db < thr[0]
        mcs = np.clip(np.searchsorted(thr, sinr_db, side="right") - 1, 0, None)   # outage -> lowest MCS (oracle)
        _, cnt = np.unique(mcs, return_counts=True)
        dom = cnt.max() / mcs.size
        return {"outage": float(out.mean()), "dom": float(dom)}

    def episode_quality(self, bler0, orc, step_s) -> dict:
        warm = int(self.cfg["episode"].get("warmup_slots", 128))
        out = np.asarray(bler0)[warm:] > self.lab.bler_target
        run = cur = 0
        for m in out:
            cur = cur + 1 if m else 0
            run = max(run, cur)
        _, cnt = np.unique(np.asarray(orc)[warm:], return_counts=True)
        q = self.quality_cfg()
        res = {"outage_frac": float(out.mean()), "outage_run_ms": run * step_s * 1e3,
               "orc_dom_share": float(cnt.max() / cnt.sum())}
        res["accepted"] = bool(res["outage_frac"] <= float(q.get("max_outage_frac", 1.0))
                               and res["outage_run_ms"] <= float(q.get("max_outage_run_ms", 1e9))
                               and res["orc_dom_share"] <= float(q.get("max_oracle_mcs_share", 1.0)))
        return res

    def _route_prescreen(self, p, margin_db, stride=8) -> bool:
        """Cheap radio-map check of a whole route: serving TRxP inside the association
        margin at every stride-th point (a small tolerance absorbs map sampling noise)."""
        tol = float(self.cfg.get("route", {}).get("prescreen_tolerance_db", 1.0))
        m = self._rm_lookup(self._rm_margin(), np.asarray(p)[::stride, :2])
        return self._a3_ok(m, stride * getattr(self, "_cur_dt", 0.01), margin_db - tol,
                           float(self.cfg["scene"].get("route_ttt_ms", 1000.0)))

    def _walk(self, s, start, heading, rng):
        N = int(self.cfg["episode"]["num_slots"])
        dt = self.step_s(s)
        ue_h = float(self.cfg["scene"].get("ue_height_m", 1.5))
        if self._vehicle(s):
            h0 = float(heading) if not np.isnan(heading) else float(rng.uniform(0, 2 * np.pi))
            return road_follow(self.roads, start, h0, s.speed_kmh / 3.6, N, dt, rng, ue_h)
        return straight_walk(self.roads.mask_grid("accessible"), start, s.speed_kmh / 3.6, N, dt, rng,
                             float(self.cfg["episode"].get("heading_noise_deg_per_s", 10.0)), ue_h,
                             heading0=None if np.isnan(heading) else float(heading))

    def plan_routes(self, specs: list[EpisodeSpec], rngs):
        """Start, heading and trajectory for each episode.

        Per round and episode, up to `episode.route_candidates` candidate routes are built
        (start from the RadioMapSolver pool, min spacing, split) and pre-screened against
        the radio map of all 19 TRxPs (association margin along the whole route). The
        first survivor is verified with the exact PathSolver: start in the PG window with
        the start margin, and every route_check_stride-th point inside the route margin
        (A3 hysteresis). One step = one opportunity every spec.step_slots slots; routes
        that keep failing are shortened by 25 % per round after half of the rounds.
        Returns pos, vel, route_type, step_slots, ok (lists)."""
        from dataclasses import replace

        B = len(specs)
        specs = list(specs)
        pos, vel, rtypes, oks = [None] * B, [None] * B, [None] * B, [False] * B
        ep = self.cfg["episode"]
        stride = int(ep.get("route_check_stride", 32))
        rounds = int(ep.get("route_max_rounds", 8))
        C = int(ep.get("route_candidates", 12))
        whole = bool(self.cfg.get("route", {}).get("split_whole_route", False))
        m_start = float(self.cfg["scene"].get("association_margin_db", 0.0))
        m_route = float(self.cfg["scene"].get("route_association_margin_db", 0.0))
        ue_h = float(self.cfg["scene"].get("ue_height_m", 1.5))
        self.fail_stats = {"no_prescreen": 0, "pathsolver": 0}
        todo = list(range(B))
        for rnd in range(rounds):
            if not todo:
                break
            if rnd >= 3 and self.cfg["episode"].get("step_ms") is None:   # legacy variable-interval mode only
                for i in todo:
                    specs[i] = replace(specs[i], step_slots=max(1, int(specs[i].step_slots * 0.75)))
            pending: dict = {}
            prop = []
            for i in todo:
                s, rng = specs[i], rngs[i]
                key = self._key(s)
                xy, hd, rt = self._candidates(s, rng, C, ue_h)
                for c in range(C):
                    if not self._spaced(xy[c], key, pending):
                        continue
                    if self._rm_lookup(self._rm_margin(), xy[c][None, :2])[0] < m_start - 1.0:
                        continue
                    p, v = self._walk(s, xy[c], hd[c], rng)
                    self._cur_dt = self.step_s(s)
                    if self._vehicle(s) and getattr(road_follow, "last_max_avoid_deg", 0.0) > \
                            float(self.cfg.get("route", {}).get("roads", {}).get("max_avoid_turn_deg", 30.0)):
                        continue   # vehicle ran into a dead end / wall -> not a drivable route
                    if whole and not self._in_split(p[:, :2], s.split).all():
                        continue
                    q = self.quality_cfg()
                    if q.get("prescreen", False):
                        pq = self.predict_quality(p, s, rng=rng)
                        mf = float(q.get("prescreen_margin", 0.8))
                        if (pq["outage"] > mf * float(q.get("max_outage_frac", 1.0))
                                or pq["dom"] > mf * float(q.get("max_oracle_mcs_share", 1.0)) + (1 - mf) * 0.0):
                            continue
                    if (not self.cfg["scene"].get("enforce_route_association", True)) or self._route_prescreen(p, m_route):
                        pos[i], vel[i], rtypes[i] = p, v, rt
                        pending.setdefault(key, []).append(xy[c])
                        prop.append(i)
                        break
                else:
                    self.fail_stats["no_prescreen"] += 1
            if prop and not bool(self.cfg["scene"].get("verify_start_pathsolver", True)):
                # scene.verify_start_pathsolver=false: no PathSolver in planning at all. The start
                # already satisfies the PG window and association margin on the 2 m radio map
                # (_pool / _candidates), and the exact A3 and outage statistics are evaluated on the
                # traced episode. Keeps the planner at ~1 GB VRAM instead of ~15 GB (path buffers),
                # so many planners can share one GPU.
                for i in prop:
                    oks[i] = True
                    self._taken.setdefault(self._key(specs[i]), []).append(np.asarray(pos[i][0]))
            elif prop:
                # exact PathSolver verification: start (PG window + start margin) and route points
                # scene.verify_route_pathsolver=false: PathSolver checks the start only (the route
                # A3 statistic is computed exactly on the traced episode, meta/a3_ok); the radio-map
                # route pre-screen above still applies
                enf = self.cfg["scene"].get("enforce_route_association", True) and \
                    bool(self.cfg["scene"].get("verify_route_pathsolver", True))
                pts = [np.concatenate([pos[i][::stride], pos[i][-1:]]) if enf else pos[i][:1] for i in prop]
                npt = pts[0].shape[0]
                allp = np.concatenate(pts, 0)
                pg, pgi, npath = self.sim.path_gain_db(allp, per_tx=True)
                rs = pg + self.sim.tx_power_dbm[0]
                ri = (pgi + self.sim.tx_power_dbm[None, 1:]).max(1) if pgi.shape[1] else np.full_like(rs, -np.inf)
                mg = np.where(npath > 0, rs - ri, -np.inf).reshape(len(prop), npt)
                pg0 = pg.reshape(len(prop), npt)[:, 0]
                st_ok = (rs.reshape(len(prop), npt)[:, 0] >= ri.reshape(len(prop), npt)[:, 0] + m_start)
                for j, i in enumerate(prop):
                    s = specs[i]
                    # route: L3-filtered margin must not stay below the A3 hysteresis for >= TTT
                    route_ok = (self._a3_ok(mg[j], stride * self.step_s(s), m_route,
                                            float(self.cfg["scene"].get("route_ttt_ms", 1000.0)))
                                if enf else True)
                    good = route_ok and st_ok[j] and s.pg_min_db <= pg0[j] <= s.pg_max_db
                    if good:
                        oks[i] = True
                        self._taken.setdefault(self._key(s), []).append(np.asarray(pos[i][0]))
                    else:
                        self.fail_stats["pathsolver"] += 1
            todo = [i for i in todo if not oks[i]]
        for i in todo:   # keep a (last) route so that the spec list stays complete; flagged route_ok=False
            if pos[i] is None:
                xy, hd, rt = self._candidates(specs[i], rngs[i], 1, ue_h)
                pos[i], vel[i] = self._walk(specs[i], xy[0], hd[0], rngs[i])
                rtypes[i] = rt
        if todo:
            self.log(f"[warn] {len(todo)} routes failed after {rounds} rounds: {[specs[i].episode_id for i in todo][:10]}")
        self.log(f"[routes] rejections: {self.fail_stats}")
        return pos, vel, rtypes, [s.step_slots for s in specs], oks

    def load_routes(self, path: str):
        """Frozen routes (scripts/plan_routes.py): episode_id -> (pos, vel, route_type, site, step_slots)."""
        z = np.load(path, allow_pickle=True)
        # NB: every z[key] access decompresses the WHOLE array -> read each array once
        # (indexing z["pos"][k] inside the loop leaked ~50 MB per episode)
        ids, P, V = z["episode_id"], z["pos"], z["vel"]
        rt, site = z["route_type"], z["site"]
        ks = z["step_slots"] if "step_slots" in z.files else np.ones(len(ids), int)
        self._frozen = {str(e): (np.array(P[k]), np.array(V[k]), str(rt[k]), int(site[k]), int(ks[k]))
                        for k, e in enumerate(ids)}
        self._frozen_speed = ({str(e): float(v) for e, v in zip(ids, z["speed_kmh"])} if "speed_kmh" in z.files else {})
        # register the frozen starts in the spacing registry, so that routes re-drawn during generation keep the
        # minimum start spacing to them (M2 log 18; before, the registry of a generation process started empty)
        if "family" in z.files and "split" in z.files:
            fam, spl = z["family"], z["split"]
            glob_scope = self.cfg.get("route", {}).get("spacing_scope", "global") == "global"
            for k in range(len(ids)):
                key = (str(fam[k]), str(spl[k])) if glob_scope else (int(site[k]), str(fam[k]), str(spl[k]))
                self._taken.setdefault(key, []).append(np.asarray(P[k][0]))
        del P, V
        self.log(f"[routes] {len(self._frozen)} frozen routes from {path}")

    def routes_for(self, specs, rngs):
        """Frozen route for attempt 0 of an episode in the routes file; otherwise planned now
        (quality re-draws and episodes without a frozen route; bounded by acceptance.redraw_rounds)."""
        rf = self.cfg["episode"].get("routes_file")
        if rf and self._frozen is None:
            self.load_routes(rf)
        B = len(specs)
        live = [i for i, s in enumerate(specs)
                if self._frozen is None or getattr(s, "route_attempt", 0) > 0 or s.episode_id not in self._frozen]
        P, V, R, K = [None] * B, [None] * B, [None] * B, [None] * B
        ok = [True] * B                    # route verified (frozen routes were verified when planned)
        if live:
            ep = self.cfg["episode"]
            rr = (self.cfg.get("acceptance") or {}).get("redraw_rounds")
            old = ep.get("route_max_rounds")
            if self._frozen is not None and rr is not None:
                ep["route_max_rounds"] = int(rr)
            try:
                p, v, r, k, oks = self.plan_routes([specs[i] for i in live], [rngs[i] for i in live])
            finally:
                if old is None:
                    ep.pop("route_max_rounds", None)
                else:
                    ep["route_max_rounds"] = old
            for j, i in enumerate(live):
                P[i], V[i], R[i], K[i], ok[i] = p[j], v[j], r[j], k[j], bool(oks[j])
        for i, s in enumerate(specs):
            if P[i] is None:
                o = self._frozen[s.episode_id]
                if o[3] != self._site:
                    raise ValueError("frozen route belongs to another drop than the current batch")
                fs = getattr(self, "_frozen_speed", {}).get(s.episode_id)
                if fs is not None and abs(fs - float(s.speed_kmh)) > 1e-3:   # config drift between planning and generation
                    raise ValueError(f"frozen route of {s.episode_id} was planned for {fs} km/h, spec says {s.speed_kmh}")
                P[i], V[i], R[i], K[i] = o[0], o[1], o[2], o[4]
        self._route_ok = ok                # read by generate(): meta/route_verified
        return P, V, R, K

    # ------------------------------------------------------------ main
    def generate(self, specs: list[EpisodeSpec], out_root: str, meta_extra: dict) -> list[dict]:
        """Generate a batch of episodes that share one BS site."""
        assert len({s.site_index for s in specs}) == 1
        t0 = time.time()
        self._use_site(specs[0].site_index)
        N = int(self.cfg["episode"]["num_slots"])
        B = len(specs)
        from .scenario_factory import gen_rng          # own stream per (episode, attempt), independent of the spec draws
        rngs = [gen_rng(s.seed, int(getattr(s, "route_attempt", 0))) for s in specs]
        pos, vel, rtypes, ksteps = self.routes_for(specs, rngs)
        from dataclasses import replace as _rep
        specs = [_rep(s, step_slots=int(k)) for s, k in zip(specs, ksteps)]
        pos, vel = np.stack(pos).astype(np.float32), np.stack(vel).astype(np.float32)  # [B,N,3]
        t_geo = time.time()

        # ---------------- co-channel interference from the other BSs (ray traced)
        K = len(self.sim.int_pos)
        act = np.stack([interference_activity(s, N, K, rngs[i]) for i, s in enumerate(specs)])  # [B,N,K]
        p_int_re = 10 ** ((self.sim.tx_power_dbm[1:] - 30) / 10) / self.radio.num_subcarriers  # [K] W/RE
        w = (act * p_int_re[None, None, :]).reshape(B * N, K).astype(np.float32)
        h, aux = self.sim.cfr(pos.reshape(-1, 3), vel.reshape(-1, 3), int_weight=w)  # [B*N, R, Tx, T, F]
        t_rt = time.time()

        gain = (h.abs() ** 2).mean(dim=(1, 2)).clamp_min(1e-30)  # [B*N, T, F]
        pg_db = (10 * torch.log10(gain.mean(dim=(1, 2)))).cpu().numpy().reshape(B, N)
        snr_db = pg_db + 10 * np.log10(self.radio.power_per_re_w / self.radio.noise_per_re_w)
        int_pg_db = aux["int_pg_db"].reshape(B, N, K).astype(np.float32)
        # exact handover test on the traced channels (every step): L3-filtered serving
        # margin below the A3 hysteresis for >= TTT -> a handover would have been triggered
        P = self.sim.tx_power_dbm
        m_route = float(self.cfg["scene"].get("route_association_margin_db", 0.0))
        a3_ok, a3_frac = [], []
        for i, s in enumerate(specs):
            ri = (int_pg_db[i] + P[None, 1:]).max(1) if K else np.full(N, -np.inf)
            mg = pg_db[i] + P[0] - ri
            a3_ok.append(self._a3_ok(np.where(np.isfinite(mg), mg, -99.0), self.step_s(s), m_route))
            a3_frac.append(float((mg < m_route).mean()))
        num_paths, los = aux["num_paths"], aux["los"]
        i_all = aux["int_re"]                                      # [B*N, T, F] W per RE
        inr_db = (10 * torch.log10(i_all.mean(dim=(1, 2)) / self.radio.noise_per_re_w + 1e-12)).cpu().numpy().reshape(B, N)
        if K == 0:
            inr_db[:] = -120.0

        grids = {k: [] for k in ("bler", "se", "loss", "sinr_eff_db")}
        sb_list, sb_err = [], []
        for i in range(B):
            sl = slice(i * N, (i + 1) * N)
            no_i = self.radio.noise_per_re_w + i_all[sl]
            sinr = post_eq_sinr(h[sl], self.radio.power_per_re_w, no_i)
            g = self.labeler.grids(sinr)
            for k in grids:
                grids[k].append(g[k])
            se_nom = g["se_nominal"]
            # compressed channel record for later re-labelling (EESM / tables) without RT:
            # per OFDM symbol x subband (sb_size subcarriers) linear-mean SINR, float16 dB
            sbz = int(self.cfg.get("storage", {}).get("sinr_subband_size", 8))
            if sbz > 0:
                M_, T_, F_ = sinr.shape
                sb = sinr.reshape(M_, T_, F_ // sbz, sbz).mean(-1)
                sb_db = (10 * torch.log10(sb.clamp_min(1e-12))).to(torch.float16).cpu().numpy()
                sb_list.append(sb_db)
                # fidelity of the record: eff. SINR(subbands) vs eff. SINR(all REs), per MCS (L2S or EESM)
                eff_sb = self._eesm_db(sb.reshape(M_, -1))
                sb_err.append(float(np.percentile(np.abs(eff_sb - g["sinr_eff_db"]), 99)))
        del h, aux, i_all
        grids = {k: np.stack(v) for k, v in grids.items()}
        t_lab = time.time()
        inr = inr_db.astype(np.float32)
        # ---------------- closed-loop roll-out on the replayable episode
        uniform = np.stack([r.random(N) for r in rngs]).astype(np.float32)
        cqi_noise = np.stack([r.normal(0, s.feedback.cqi_noise_std_db, N) for r, s in zip(rngs, specs)]).astype(np.float32)
        batch = EpisodeBatch(bler=grids["bler"], sinr_eff_db=grids["sinr_eff_db"], se_nominal=se_nom,
                             uniform=uniform, cqi_noise_db=cqi_noise, num_re=self.num_re,
                             mcs_min=self.lab.mcs_min, speed_kmh=np.array([s.speed_kmh for s in specs], np.float32),
                             family_id=np.array([FAMILY_IDS[s.family] for s in specs], np.float32),
                             fb=[s.feedback for s in specs])
        roll = self.rollout(batch, rng=np.random.default_rng(specs[0].seed + 1))
        t_roll = time.time()

        rows = []
        for i, s in enumerate(specs):
            g_i = {k: grids[k][i] for k in grids}
            g_i["se_nominal"] = se_nom
            lab = action_labels(g_i, roll["u_ai"][i], roll["u_safe"][i], self.lab)
            qi = self.episode_quality(g_i["bler"][:, 0], lab["oracle_action"], self.step_s(s))
            # an unverified (planner fallback) route is never accepted: its start was not confirmed inside the serving
            # cell (v3s: 174 of 245 accepted fallbacks started > 3 dB below a neighbour; M2 log 18.9) -> next attempt
            qi["route_ok"] = bool(self._route_ok[i])
            qi["accepted"] = bool(qi["accepted"] and qi["route_ok"])
            ep = {
                "episode_id": s.episode_id,
                "meta": {"scenario_family": s.family, "seed": s.seed, "split": s.split,
                         "scene": self.cfg["scene"]["name"], "bs_site_index": s.site_index,
                         "bs_pos": self.sim.bs_pos, "speed_kmh": s.speed_kmh,
                         "feedback": str(asdict(s.feedback)), "interference": str(s.interference),
                         "int_pos": self.sim.int_pos, "tx_power_dbm": self.sim.tx_power_dbm,
                         "route_type": rtypes[i], "step_slots": int(s.step_slots),
                         "a3_ok": bool(a3_ok[i]), "a3_below_frac": a3_frac[i],
                         "route_attempt": int(getattr(s, "route_attempt", 0)),
                         "route_verified": bool(self._route_ok[i]),   # False = planner fallback route (M2 log 18)
                         "sinr_sb_size": int(self.cfg.get("storage", {}).get("sinr_subband_size", 8)),
                         "sinr_sb_eesm_err_p99_db": sb_err[i] if sb_err else -1.0,
                         **{f"q_{k}": v for k, v in qi.items()},
                         "cqi_age_ms": s.feedback.cqi_delay * self.step_s(s) * 1e3,
                         "harq_delay_ms": s.feedback.harq_delay * self.step_s(s) * 1e3,
                         "phy_tx_duration_s": self.radio.slot_duration_s,
                         "step_duration_s": self.step_s(s),
                         "route_len_m": float(np.linalg.norm(np.diff(pos[i][:, :2], axis=0), axis=1).sum()),
                         "phase": "M2", "schema_version": SCHEMA_VERSION, **meta_extra},
                "features": roll["features"][i], "feature_names": FEATURE_NAMES,
                "u_safe": roll["u_safe"][i], "olla_offset_db": roll["olla_offset_db"][i],
                "safe_type": "sionna.sys.OuterLoopLinkAdaptation",
                "u_ai": roll["u_ai"][i], "ai_est_db": roll["ai_est_db"][i],
                "proposer_type": self.proposer_name,
                "labels": lab, "grids": g_i, "mcs": self.lab.mcs_values,
                "rollout": {k: roll[k][i] for k in ("u_executed", "kappa", "harq", "se_realized", "cqi_report_db")},
                "env": {**({"sinr_sb_db": sb_list[i]} if sb_list else {}),
                        "t_s": (np.arange(N) * self.step_s(s)).astype(np.float64), "uniform": uniform[i], "cqi_noise_db": cqi_noise[i], "inr_db": inr[i],
                        "int_active": act[i].astype(bool), "int_pg_db": int_pg_db[i].astype(np.float32),
                        "ue_pos": pos[i], "ue_vel": vel[i], "path_gain_db": pg_db[i].astype(np.float32),
                        "snr_wideband_db": snr_db[i].astype(np.float32),
                        "num_paths": num_paths[i * N:(i + 1) * N],
                        "los": los[i * N:(i + 1) * N]},
                "attrs": {"lambda_bler": self.lab.lambda_bler, "bler_target": self.lab.bler_target,
                          "margin": self.lab.margin, "mcs_table_index": self.lab.mcs_table_index,
                          "mcs_category": self.lab.mcs_category, "num_re": self.num_re,
                          "slot_duration_s": self.radio.slot_duration_s,
                          "time_base": "one step = one transmission opportunity every meta/step_slots slots",
                          "radio": asdict(self.radio), "rt": asdict(self.rtc),
                          "proposer_cfg": self.cfg.get("proposer", {}), "baseline_cfg": self.cfg.get("baseline", {}),
                          "labels_cfg": asdict(self.lab)},
            }
            d = os.path.join(out_root, s.family, s.split)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{s.episode_id}.h5")
            write_episode(path, ep)
            warm = int(self.cfg["episode"].get("warmup_slots", 32))
            sl = slice(warm, None)
            rows.append({
                "episode_id": s.episode_id, "family": s.family, "split": s.split, "path": path,
                "site": s.site_index, "speed_kmh": round(s.speed_kmh, 2), "route_type": rtypes[i],
                "step_ms": round(self.step_s(s) * 1e3, 2), "a3_ok": bool(a3_ok[i]), "a3_below_frac": round(a3_frac[i], 4),
                "route_attempt": int(getattr(s, "route_attempt", 0)), **{f"q_{k}": v for k, v in qi.items()},
                "route_len_m": round(float(np.linalg.norm(np.diff(pos[i][:, :2], axis=0), axis=1).sum()), 1),
                "pg_range_db": float(pg_db[i].max() - pg_db[i].min()),
                "cqi_delay": s.feedback.cqi_delay, "cqi_bias_db": round(s.feedback.cqi_bias_db, 2),
                "snr_db_mean": float(snr_db[i].mean()), "snr_db_std": float(snr_db[i].std()),
                "inr_db_mean": float(inr[i].mean()), "int_duty": float(act[i].mean()) if act.shape[-1] else 0.0,
                "los_frac": float(los[i * N:(i + 1) * N].mean()),
                "safe_bler_realized": float(1 - roll["harq"][i][sl].mean()),
                "safe_se_realized": float(roll["se_realized"][i][sl].mean()),
                "safe_mcs_mean": float(roll["u_safe"][i][sl].mean()),
                "ai_mcs_mean": float(roll["u_ai"][i][sl].mean()),
                "exp_se_safe": float(lab["se_safe"][sl].mean()), "exp_se_ai": float(lab["se_ai"][sl].mean()),
                "exp_se_oracle": float(g_i["se"][np.arange(N), lab["oracle_action"] - self.lab.mcs_min][sl].mean()),
                "viol_rate_ai": float(lab["viol_ai"][sl].mean()),
                "viol_rate_safe": float((lab["bler_safe"][sl] > self.lab.bler_target).mean()),
                "trust_label_rate": float(lab["defer_label"][sl].mean()),
            })
        self.log(f"[batch] {B} eps site {specs[0].site_index}: geo {t_geo - t0:.1f}s rt {t_rt - t_geo:.1f}s "
                 f"labels {t_lab - t_rt:.1f}s rollout {t_roll - t_lab:.1f}s total {time.time() - t0:.1f}s")
        return rows

    def rollout(self, batch: EpisodeBatch, rng, safe=None, proposer=None, kappa_prob=None):
        c = self.cfg
        bl = c.get("baseline", {})
        safe = safe or OLLABaseline(self.labeler.phy_abs, batch.bler.shape[0], self.lab.bler_target,
                                    self.lab.mcs_table_index, self.lab.mcs_category,
                                    delta_up=float(bl.get("delta_up", 1.0)),
                                    offset_min=float(bl.get("offset_min", -20.0)),
                                    offset_max=float(bl.get("offset_max", 20.0)), device=self.device)
        if proposer is None:
            pc = c.get("proposer", {})
            illa = ILLAOnReport(self.labeler.phy_abs, self.lab.bler_target, self.lab.mcs_table_index,
                                self.lab.mcs_category, device=self.device)
            proposer = TrendILLAProposer(illa, window=int(c["episode"].get("feature_window", 8)),
                                         optimism_db=float(pc.get("optimism_db", 0.0)),
                                         max_extrapolation_db=float(pc.get("max_extrapolation_db", 3.0)))
        self.proposer_name = getattr(proposer, "name", type(proposer).__name__)
        kp = float(c.get("behavior", {}).get("kappa_prob", 0.0)) if kappa_prob is None else kappa_prob
        return ReplayRollout(batch, safe, proposer, kappa_prob=kp, rng=rng, device=self.device).run()
