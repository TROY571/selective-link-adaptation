"""UE trajectories on the outdoor mask of a built-in scene."""
from __future__ import annotations

import numpy as np

from .scenes import SceneGrid


def sample_start_candidates(grid: SceneGrid, bs_pos: np.ndarray, num: int, min_dist: float,
                            max_dist: float, rng: np.random.Generator,
                            ue_height: float = 1.5) -> np.ndarray:
    """Uniformly sample outdoor positions whose horizontal BS distance is in
    [min_dist, max_dist]. Returns [num, 3]."""
    X, Y = np.meshgrid(grid.x, grid.y)
    d = np.hypot(X - bs_pos[0], Y - bs_pos[1])
    ok = grid.outdoor & (d >= min_dist) & (d <= max_dist)
    iy, ix = np.nonzero(ok)
    if iy.size == 0:
        raise RuntimeError("No outdoor cells in the requested distance ring; adjust ue.min/max_dist_m")
    k = rng.integers(0, iy.size, size=num)
    jitter = (rng.random((num, 2)) - 0.5) * grid.cell * 0.5
    xy = np.stack([grid.x[ix[k]], grid.y[iy[k]]], -1) + jitter
    z = grid.ground_z(xy) + ue_height
    return np.concatenate([xy, z[:, None]], -1).astype(np.float32)


def straight_walk(grid: SceneGrid, start: np.ndarray, speed_mps: float, num_slots: int,
                  slot_duration_s: float, rng: np.random.Generator,
                  heading_noise_deg_per_s: float = 10.0, ue_height: float = 1.5,
                  max_turn_tries: int = 36, heading0: float | None = None):
    """Constant-speed walk with slowly drifting heading, reflecting at walls.

    Returns (positions [N,3], velocities [N,3]); velocity is the instantaneous
    velocity vector used by Sionna RT for intra-slot Doppler.
    """
    step = speed_mps * slot_duration_s
    pos = np.zeros((num_slots, 2), dtype=np.float64)
    vel = np.zeros((num_slots, 2), dtype=np.float64)
    p = start[:2].astype(np.float64)
    heading = rng.uniform(0, 2 * np.pi) if heading0 is None else heading0
    sigma = np.deg2rad(heading_noise_deg_per_s) * np.sqrt(slot_duration_s)
    for t in range(num_slots):
        pos[t] = p
        heading += rng.normal(0.0, sigma)
        nxt = p + step * np.array([np.cos(heading), np.sin(heading)])
        if step > 0 and not grid.lookup(nxt[None])[0]:
            # try progressively larger turns, alternating sides
            found = False
            for k in range(1, max_turn_tries + 1):
                for sgn in (1, -1):
                    h = heading + sgn * k * (np.pi / max_turn_tries)
                    cand = p + step * np.array([np.cos(h), np.sin(h)])
                    if grid.lookup(cand[None])[0]:
                        heading, nxt, found = h, cand, True
                        break
                if found:
                    break
            if not found:
                nxt = p  # stuck: stand still for this slot
        vel[t] = (nxt - p) / slot_duration_s
        p = nxt
    z = grid.ground_z(pos) + ue_height
    pos3 = np.concatenate([pos, z[:, None]], -1).astype(np.float32)
    vel3 = np.concatenate([vel, np.zeros((num_slots, 1))], -1).astype(np.float32)
    return pos3, vel3
