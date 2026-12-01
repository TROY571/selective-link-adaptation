"""Accessible road space derived from the scene geometry.

Sionna's built-in scenes contain building meshes and a ground plane but no road
layer, so the street network is reconstructed from the outdoor raster:

* accessible  : outdoor cells with >= ``min_clearance_m`` to the nearest facade that
                belong to a connected open area of >= ``min_component_m2``
                (removes enclosed courtyards and slivers)
* clearance   : distance to the nearest building [m]
* width       : local street width ~ 2 x ridge clearance (max-filtered clearance)
* axis        : local street-axis direction (structure tensor of the building mask,
                axis = perpendicular to the dominant facade normal) and its coherence
                (1 = clean street canyon, 0 = open square / junction)
* roadway     : cells where vehicles/cyclists may drive: accessible, >= ``lane_clearance_m``
                from the facades, street width >= ``min_road_width_m`` and street-like
                (coherence >= ``min_coherence``)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scenes import SceneGrid


@dataclass
class RoadMap:
    grid: SceneGrid
    accessible: np.ndarray
    roadway: np.ndarray
    clearance: np.ndarray
    width: np.ndarray
    axis: np.ndarray        # [ny, nx] street-axis angle in [0, pi)
    coherence: np.ndarray

    @classmethod
    def build(cls, grid: SceneGrid, cfg: dict | None = None) -> "RoadMap":
        from scipy.ndimage import distance_transform_edt, gaussian_filter, label, maximum_filter, sobel

        cfg = cfg or {}
        c = grid.cell
        out = grid.outdoor.copy()
        clear = distance_transform_edt(out) * c
        acc = out & (clear >= float(cfg.get("min_clearance_m", 1.0)))
        lab, n = label(acc, structure=np.ones((3, 3)))
        if n:
            area = np.bincount(lab.ravel()) * c * c
            keep = area >= float(cfg.get("min_component_m2", 2000.0))
            keep[0] = False
            acc &= keep[lab]
        width = 2.0 * maximum_filter(clear, size=max(3, int(float(cfg.get("width_window_m", 16.0)) / c) | 1))
        # structure tensor of the (smoothed) building mask -> facade normal / street axis
        m = gaussian_filter((~out).astype(np.float32), 1.0)
        gx, gy = sobel(m, axis=1), sobel(m, axis=0)
        s = float(cfg.get("axis_sigma_m", 6.0)) / c
        jxx, jyy, jxy = gaussian_filter(gx * gx, s), gaussian_filter(gy * gy, s), gaussian_filter(gx * gy, s)
        normal = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
        axis = np.mod(normal + np.pi / 2, np.pi).astype(np.float32)
        coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)
        road = (acc & (clear >= float(cfg.get("lane_clearance_m", 2.0)))
                & (width >= float(cfg.get("min_road_width_m", 6.0)))
                & (width <= float(cfg.get("max_road_width_m", np.inf)))   # open squares / plazas are not roadway
                & (coh >= float(cfg.get("min_coherence", 0.5))))
        return cls(grid, acc, road, clear.astype(np.float32), width.astype(np.float32), axis,
                   coh.astype(np.float32))

    # ----------------------------------------------------------------- lookups
    def _idx(self, xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        g = self.grid
        ix = np.round((xy[:, 0] - g.x[0]) / g.cell).astype(int)
        iy = np.round((xy[:, 1] - g.y[0]) / g.cell).astype(int)
        ins = (ix >= 0) & (ix < g.x.size) & (iy >= 0) & (iy < g.y.size)
        return np.clip(ix, 0, g.x.size - 1), np.clip(iy, 0, g.y.size - 1), ins

    def lookup(self, A: np.ndarray, xy, fill=0):
        ix, iy, ins = self._idx(xy)
        v = A[iy, ix]
        return np.where(ins, v, fill)

    def mask_grid(self, which: str) -> SceneGrid:
        """SceneGrid whose 'outdoor' mask is the accessible / roadway space."""
        m = self.roadway if which == "roadway" else self.accessible
        return SceneGrid(self.grid.x, self.grid.y, m, self.grid.surface_z, self.grid.cell)


def is_vehicle(speed_kmh: float, cfg: dict | None) -> bool:
    return speed_kmh >= float((cfg or {}).get("vehicle_min_kmh", 7.0))


def road_follow(roads: RoadMap, start: np.ndarray, heading0: float, speed_mps: float, num_slots: int,
                slot_duration_s: float, rng: np.random.Generator, ue_height: float = 1.5,
                lane_jitter_deg: float = 2.0):
    """Vehicle / cyclist micro-trajectory: constant speed along the local street axis
    (direction chosen to be consistent with the current heading), i.e. the UE follows
    the street's curvature; in junctions / squares (low coherence) it keeps its heading.
    If the next point leaves the accessible space it turns by the smallest angle that
    keeps it outdoors; the largest such avoidance turn is returned (a vehicle that has to
    turn > ~60 deg hit a dead end / wall, i.e. an unrealistic route -> rejected by the planner)."""
    step = speed_mps * slot_duration_s
    pos = np.zeros((num_slots, 2))
    vel = np.zeros((num_slots, 2))
    p = np.asarray(start[:2], np.float64).copy()
    h = float(heading0)
    jit = np.deg2rad(lane_jitter_deg) * np.sqrt(slot_duration_s)
    acc_ok = lambda q: bool(roads.lookup(roads.accessible, q)[0])  # noqa: E731
    road_ok = lambda q: bool(roads.lookup(roads.roadway, q)[0])  # noqa: E731
    u = lambda a: np.array([np.cos(a), np.sin(a)])  # noqa: E731
    look = max(6.0, 3 * step)                  # look-ahead distance [m]
    max_rate = np.deg2rad(20.0) * step         # steering: <= 20 deg per metre travelled
    max_avoid, target = 0.0, None
    for t in range(num_slots):
        pos[t] = p
        if roads.lookup(roads.coherence, p)[0] >= 0.5:
            a = float(roads.lookup(roads.axis, p)[0])
            cand = np.array([a, a + np.pi])
            d = np.abs(np.angle(np.exp(1j * (cand - h))))
            # follow the axis only if it is a gentle correction (no U-turns)
            if d.min() < np.deg2rad(35) and target is None:
                h = float(cand[np.argmin(d)])
        # look ahead: if the road ends ahead, pick the smallest turn onto roadway (junction)
        if target is None and not road_ok(p + look * u(h)):
            for k in range(1, 13):
                for sgn in ((1, -1) if rng.random() < 0.5 else (-1, 1)):
                    hh = h + sgn * np.deg2rad(10 * k)
                    if road_ok(p + look * u(hh)) and acc_ok(p + 0.5 * look * u(hh)):
                        target = hh
                        break
                if target is not None:
                    break
        if target is not None:
            dlt = float(np.angle(np.exp(1j * (target - h))))
            h += float(np.clip(dlt, -max_rate, max_rate))
            if abs(dlt) <= max_rate:
                target = None
        h += rng.normal(0.0, jit)
        nxt = p + step * u(h)
        if step > 0 and not acc_ok(nxt):
            for k in range(1, 37):
                done = False
                for sgn in (1, -1):
                    hh = h + sgn * k * np.pi / 36
                    q = p + step * u(hh)
                    if acc_ok(q):
                        h, nxt, done = hh, q, True
                        max_avoid = max(max_avoid, k * 180.0 / 36)
                        break
                if done:
                    break
            else:
                nxt = p
                max_avoid = 180.0
        vel[t] = (nxt - p) / slot_duration_s
        p = nxt
    z = roads.grid.ground_z(pos) + ue_height
    road_follow.last_max_avoid_deg = max_avoid
    return (np.concatenate([pos, z[:, None]], -1).astype(np.float32),
            np.concatenate([vel, np.zeros((num_slots, 1))], -1).astype(np.float32))
