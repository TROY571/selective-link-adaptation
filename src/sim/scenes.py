"""Built-in Sionna RT scene selection ("map selection").

Every scene shipped with Sionna RT 2.2 (``sionna.rt.scene.<name>``) can be used.
Two geometric helpers make arbitrary built-in maps usable without hand-tuning:

* :func:`ground_mask` rasterises the map and marks outdoor, street-level cells
  (downward ray hits the ground/terrain mesh first).  UE trajectories are
  constrained to this mask, so UEs never walk through buildings.
* :func:`rooftop_site` places a base station ``mast_height_m`` above whatever
  surface lies under a requested (x, y) location (roof or ground).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

# Mitsuba variant must be chosen before sionna.rt is imported the first time.
_VARIANT_ENV = "SLA_MI_VARIANT"


def init_mitsuba(variant: str | None = None) -> str:
    import mitsuba as mi

    variant = variant or os.environ.get(_VARIANT_ENV)
    if mi.variant() is None:
        if variant:
            mi.set_variant(variant)
        else:
            try:
                mi.set_variant("cuda_ad_mono_polarized")
            except Exception:  # noqa: BLE001  (no GPU / OptiX)
                mi.set_variant("llvm_ad_mono_polarized")
    return mi.variant()


# Built-in scenes in Sionna RT 2.2 (see sionna/rt/scene.py).  Extents are the
# vertex bounding boxes in metres (computed from the shipped meshes).
BUILTIN_SCENES = {
    "munich": "Frauenkirche area, Munich (OSM). x -806..670, y -689..517, z<=99",
    "etoile": "Arc de Triomphe, Paris (OSM). x +-427, y +-338, z<=50",
    "florence": "Florence Cathedral (OSM). x -479..521, y +-550, z<=115",
    "san_francisco": "Part of San Francisco with terrain (OSM). x -508..714, y -468..460",
    "simple_street_canyon": "Box buildings street canyon. x -94..92, y -60..61",
    "simple_street_canyon_with_cars": "Street canyon + cars car_1..car_8",
}

GROUND_NAME_HINTS = ("ground", "floor", "terrain", "plane")


@dataclass
class SceneGrid:
    """Rasterised map: outdoor mask and surface height per cell."""

    x: np.ndarray  # [nx] cell-centre x
    y: np.ndarray  # [ny] cell-centre y
    outdoor: np.ndarray  # [ny, nx] bool
    surface_z: np.ndarray  # [ny, nx] float, height of the first hit
    cell: float

    def lookup(self, xy: np.ndarray) -> np.ndarray:
        """Outdoor flag for points [..., 2] (False outside the map)."""
        xy = np.asarray(xy)
        ix = np.round((xy[..., 0] - self.x[0]) / self.cell).astype(int)
        iy = np.round((xy[..., 1] - self.y[0]) / self.cell).astype(int)
        inside = (ix >= 0) & (ix < self.x.size) & (iy >= 0) & (iy < self.y.size)
        out = np.zeros(xy.shape[:-1], dtype=bool)
        out[inside] = self.outdoor[iy[inside], ix[inside]]
        return out

    def ground_z(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy)
        ix = np.clip(np.round((xy[..., 0] - self.x[0]) / self.cell).astype(int), 0, self.x.size - 1)
        iy = np.clip(np.round((xy[..., 1] - self.y[0]) / self.cell).astype(int), 0, self.y.size - 1)
        return self.surface_z[iy, ix]


def load_builtin_scene(name: str, merge_shapes: bool = True):
    """Load ``sionna.rt.scene.<name>`` (or an XML path)."""
    init_mitsuba()
    import sionna.rt as rt
    from sionna.rt import load_scene

    if name.endswith(".xml"):
        return load_scene(name, merge_shapes=merge_shapes)
    if not hasattr(rt.scene, name):
        avail = [a for a in dir(rt.scene) if not a.startswith("_")]
        raise ValueError(f"Unknown built-in scene '{name}'. Available: {avail}")
    return load_scene(getattr(rt.scene, name), merge_shapes=merge_shapes)


def _ground_shapes(scene, ground_ids: list[str] | None = None):
    shapes = list(scene.mi_scene.shapes())
    if ground_ids:
        sel = [s for s in shapes if s.id() in ground_ids]
        if not sel:
            raise ValueError(f"None of ground_ids={ground_ids} found; ids={[s.id() for s in shapes]}")
        return sel
    sel = [s for s in shapes if any(h in s.id().lower() for h in GROUND_NAME_HINTS)]
    if sel:
        return sel
    # Fallback: flattest shape covering most of the map footprint.
    bb = scene.mi_scene.bbox()
    area = (bb.max[0] - bb.min[0]) * (bb.max[1] - bb.min[1])
    cands = []
    for s in shapes:
        b = s.bbox()
        a = (b.max[0] - b.min[0]) * (b.max[1] - b.min[1])
        if a > 0.5 * area:
            cands.append(((b.max[2] - b.min[2]), s))
    if not cands:
        raise RuntimeError("Could not identify the ground mesh; set scene.ground_ids in config")
    return [min(cands, key=lambda c: c[0])[1]]


def ground_mask(scene, cell: float = 2.0, ground_ids: list[str] | None = None,
                margin: float = 5.0) -> SceneGrid:
    """Cast vertical rays and mark cells whose first hit is the ground mesh."""
    import mitsuba as mi

    bb = scene.mi_scene.bbox()
    xs = np.arange(bb.min[0] + margin, bb.max[0] - margin, cell, dtype=np.float32)
    ys = np.arange(bb.min[1] + margin, bb.max[1] - margin, cell, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    top = float(bb.max[2]) + 10.0
    o = mi.Point3f(mi.Float(X.ravel()), mi.Float(Y.ravel()), mi.Float(np.full(X.size, top, np.float32)))
    si = scene.mi_scene.ray_intersect(mi.Ray3f(o, mi.Vector3f(0, 0, -1)))
    is_ground = mi.Bool(False)
    for g in _ground_shapes(scene, ground_ids):
        is_ground |= si.shape == mi.ShapePtr(g)
    valid = np.array(si.is_valid())
    outdoor = (np.array(is_ground) & valid).reshape(X.shape)
    z = np.where(valid, np.array(si.p.z), np.nan).reshape(X.shape)
    # Erode by one cell so UEs keep a small distance to walls.
    er = outdoor.copy()
    er[1:, :] &= outdoor[:-1, :]
    er[:-1, :] &= outdoor[1:, :]
    er[:, 1:] &= outdoor[:, :-1]
    er[:, :-1] &= outdoor[:, 1:]
    return SceneGrid(x=xs, y=ys, outdoor=er, surface_z=z.astype(np.float32), cell=cell)


def rooftop_site(scene, xy, mast_height_m: float = 3.0) -> np.ndarray:
    """3D BS position ``mast_height_m`` above the surface at ``xy``."""
    import mitsuba as mi

    bb = scene.mi_scene.bbox()
    o = mi.Point3f(float(xy[0]), float(xy[1]), float(bb.max[2]) + 10.0)
    si = scene.mi_scene.ray_intersect(mi.Ray3f(o, mi.Vector3f(0, 0, -1)))
    if not bool(np.array(si.is_valid())[0]):
        raise ValueError(f"BS site {xy} lies outside the scene geometry")
    z = float(np.array(si.p.z)[0])
    return np.array([xy[0], xy[1], z + mast_height_m], dtype=np.float32)


def hex_axial(rings: int) -> list[tuple[int, int]]:
    """Axial coordinates (q, r) of a hexagonal grid: centre, ring 1, ring 2, ..."""
    pts = [(0, 0)]
    dirs = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
    for r in range(1, rings + 1):
        q, s_ = r * dirs[4][0], r * dirs[4][1]
        for d in range(6):
            for _ in range(r):
                pts.append((q, s_))
                q, s_ = q + dirs[d][0], s_ + dirs[d][1]
    return pts


def hex_distance(a, b) -> int:
    dq, dr = a[0] - b[0], a[1] - b[1]
    return int((abs(dq) + abs(dr) + abs(dq + dr)) // 2)


def hex_layout(center_xy, isd_m: float, rings: int = 2, rotation_deg: float = 0.0) -> np.ndarray:
    """3GPP-style hexagonal site grid (TR 38.901 §7.2 / ITU-R M.2412): centre site,
    ring 1 (6 sites), ring 2 (12 sites) ... Returns [num_sites, 2], centre first."""
    pts = [(0, 0)]
    # axial coordinates of hexagonal rings
    dirs = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
    for r in range(1, rings + 1):
        q, s_ = r * dirs[4][0], r * dirs[4][1]
        for d in range(6):
            for _ in range(r):
                pts.append((q, s_))
                q, s_ = q + dirs[d][0], s_ + dirs[d][1]
    rot = np.deg2rad(rotation_deg)
    out = []
    for q, r_ in pts:
        x = isd_m * (q + r_ / 2.0)
        y = isd_m * (np.sqrt(3) / 2.0) * r_
        out.append((center_xy[0] + x * np.cos(rot) - y * np.sin(rot),
                    center_xy[1] + x * np.sin(rot) + y * np.cos(rot)))
    return np.array(out, np.float32)


def snap_rooftop(grid: "SceneGrid", xy, radius_m: float, min_roof_m: float, max_roof_m: float = np.inf):
    """Nearest building roof (surface >= min_roof_m, not ground) within radius_m of
    the ideal hexagonal position; keeps the ideal position if there is none."""
    X, Y = np.meshgrid(grid.x, grid.y)
    d = np.hypot(X - xy[0], Y - xy[1])
    z = np.nan_to_num(grid.surface_z)
    roof = (~grid.outdoor) & (z >= min_roof_m) & (z <= max_roof_m) & (d <= radius_m)
    if not roof.any():
        return [float(xy[0]), float(xy[1])]
    i = np.argmin(np.where(roof, d, np.inf))
    return [float(X.flat[i]), float(Y.flat[i])]


def _raster_lookup(grid: "SceneGrid", A: np.ndarray, xy: np.ndarray):
    ix = np.round((xy[:, 0] - grid.x[0]) / grid.cell).astype(int)
    iy = np.round((xy[:, 1] - grid.y[0]) / grid.cell).astype(int)
    ins = (ix >= 0) & (ix < A.shape[1]) & (iy >= 0) & (iy < A.shape[0])
    out = np.zeros(len(xy), A.dtype)
    out[ins] = A[iy[ins], ix[ins]]
    return out


def select_drops(grid: "SceneGrid", lay: dict) -> list[dict]:
    """Independent network drops: 2-ring hexagonal layouts (centre + rotation) whose
    EVERY site lies on the built-up city (a roof >= min_roof_m within roof_radius_m and
    building density >= min_density in a (2*density_radius_m)^2 window).  Candidates
    are scanned on a search grid x rotations; `num` drops are chosen deterministically
    by farthest-point sampling (min centre separation `min_sep_m`), starting from the
    feasible candidate closest to `center_xy`."""
    from scipy.ndimage import distance_transform_edt, uniform_filter

    d = lay["drops"]
    c = grid.cell
    built = ~grid.outdoor
    zs = np.nan_to_num(grid.surface_z)
    snap = lay.get("snap_to_rooftop") or {}
    roof = built & (zs >= float(snap.get("min_roof_m", 12.0))) & (zs <= float(snap.get("max_roof_m", np.inf)))
    dens = uniform_filter(built.astype(np.float32), size=max(1, int(2 * float(d.get("density_radius_m", 150.0)) / c)),
                          mode="constant")
    roof_near = distance_transform_edt(~roof) * c <= float(snap.get("radius_m", 50.0))
    step = float(d.get("search_step_m", 20.0))
    cand = []
    for rot in d.get("rotations_deg", [0, 10, 20, 30, 40, 50]):
        for cx in np.arange(grid.x[0], grid.x[-1], step):
            for cy in np.arange(grid.y[0], grid.y[-1], step):
                xy = hex_layout((cx, cy), float(lay["isd_m"]), int(lay.get("rings", 2)), float(rot))
                if ((_raster_lookup(grid, dens, xy) >= float(d.get("min_density", 0.35)))
                        & _raster_lookup(grid, roof_near, xy)).all():
                    cand.append((float(cx), float(cy), float(rot)))
    if not cand:
        raise RuntimeError("no feasible network drop inside the built-up city")
    cand = np.array(cand)
    c0 = np.asarray(lay.get("center_xy", [0.0, 0.0]), float)
    num, sep = int(d.get("num", 7)), float(d.get("min_sep_m", 100.0))
    D = np.hypot(cand[:, None, 0] - cand[None, :, 0], cand[:, None, 1] - cand[None, :, 1])

    def fps(first):
        pick = [first]
        while len(pick) < num:
            dist = D[:, pick].min(1)
            i = int(np.argmax(dist))
            if dist[i] < sep:
                break
            pick.append(i)
        return pick

    # deterministic multi-start farthest-point sampling: starts ordered by distance to
    # center_xy; the first start that yields `num` drops wins (else the best one)
    best = []
    for first in np.argsort(np.hypot(cand[:, 0] - c0[0], cand[:, 1] - c0[1]), kind="stable"):
        pick = fps(int(first))
        if len(pick) > len(best):
            best = pick
        if len(best) >= num:
            break
    pick = best
    if len(pick) < num:
        raise RuntimeError(f"only {len(pick)} drops with separation >= {sep} m fit the city")
    return [{"center_xy": cand[i, :2].tolist(), "rotation_deg": float(cand[i, 2]), "num_feasible": len(cand)}
            for i in pick]


def _drop_sites(grid, lay, center_xy, rotation_deg, drop_id):
    xy = hex_layout(center_xy, float(lay["isd_m"]), int(lay.get("rings", 2)), rotation_deg)
    ax = hex_axial(int(lay.get("rings", 2)))
    common = {"height_m": float(lay.get("bs_height_m", 25.0)),
              "min_clearance_m": float(lay.get("min_roof_clearance_m", 3.0))}
    snap = lay.get("snap_to_rooftop")
    sites = []
    for k, (p, a) in enumerate(zip(xy, ax)):
        g = [float(p[0]), float(p[1])]
        s = {"xy": g, "grid_xy": g, **common, "axial": list(a), "grid_ring": hex_distance(a, (0, 0)),
             "site_id": f"d{drop_id}s{k}", "drop": drop_id}
        if snap:
            s["xy"] = snap_rooftop(grid, g, float(snap.get("radius_m", 50.0)), float(snap.get("min_roof_m", 12.0)),
                                   float(snap.get("max_roof_m", np.inf)))
        sites.append(s)
    return sites


def expand_layout(scene_cfg: dict, grid: "SceneGrid | None" = None) -> dict:
    """If ``scene.layout`` is given, generate ``serving_sites`` (centre) and
    ``interferer_sites`` (rings) from it. Explicit lists are left untouched."""
    lay = scene_cfg.get("layout")
    if not lay or scene_cfg.get("serving_sites"):
        return scene_cfg
    if grid is not None:
        scene_cfg = dict(scene_cfg, _grid=grid)
    if lay.get("drops"):
        # independent network drops, each a complete 2-ring layout; serving = drop centre
        if grid is None:
            raise RuntimeError("layout.drops needs the scene grid")
        drops = lay["drops"].get("list") or select_drops(grid, lay)
        serving = []
        for j, dr in enumerate(drops):
            sites = _drop_sites(grid, lay, dr["center_xy"], float(dr["rotation_deg"]), j)
            sv = dict(sites[0], ring=0, drop_center_xy=list(dr["center_xy"]), drop_rotation_deg=float(dr["rotation_deg"]))
            inter = []
            for t in sites[1:]:
                it = dict(t, ring=t["grid_ring"])
                if lay.get("interferer_power_dbm") is not None:
                    it["power_dbm"] = float(lay["interferer_power_dbm"])
                inter.append(it)
            sv["interferers"] = inter
            serving.append(sv)
        out = {k: v for k, v in scene_cfg.items() if k != "_grid"}
        out["serving_sites"] = serving
        out["interferer_sites"] = serving[0]["interferers"]
        out["drops"] = drops
        return out
    xy = hex_layout(lay["center_xy"], float(lay["isd_m"]), int(lay.get("rings", 2)),
                    float(lay.get("rotation_deg", 0.0)))
    common = {"height_m": float(lay.get("bs_height_m", 25.0)),
              "min_clearance_m": float(lay.get("min_roof_clearance_m", 3.0))}
    sites = [{"xy": [float(a), float(b)], "grid_xy": [float(a), float(b)], **common} for a, b in xy]
    snap = lay.get("snap_to_rooftop")
    if snap:
        grid = scene_cfg.get("_grid")  # SceneGrid injected by the caller (needs the loaded scene)
        if grid is None:
            raise RuntimeError("snap_to_rooftop needs the scene grid; call expand_layout(scene_cfg, grid)")
        for s in sites:
            s["xy"] = snap_rooftop(grid, s["grid_xy"], float(snap.get("radius_m", 50.0)),
                                   float(snap.get("min_roof_m", 12.0)))
    ax = hex_axial(int(lay.get("rings", 2)))
    for k, s in enumerate(sites):
        s["axial"] = list(ax[k])
        s["site_id"] = k
        s["grid_ring"] = hex_distance(ax[k], (0, 0))
    # Serving TRxPs: every site within `serving_rings` of the centre. Each serving TRxP
    # gets its OWN full neighbourhood of `neighbour_rings` hex rings as interferers, so
    # every serving cell sees the same (complete) 2-ring interference environment.
    srv_rings = int(lay.get("serving_rings", 0))
    nb_rings = int(lay.get("neighbour_rings", lay.get("rings", 2)))
    if srv_rings + nb_rings > int(lay.get("rings", 2)):
        raise ValueError("layout.rings must be >= serving_rings + neighbour_rings")
    serving = []
    for s in sites:
        if s["grid_ring"] > srv_rings:
            continue
        sv = dict(s, ring=0)
        inter = []
        for t in sites:
            dist = hex_distance(s["axial"], t["axial"])
            if 1 <= dist <= nb_rings:
                it = dict(t, ring=dist)
                if lay.get("interferer_power_dbm") is not None:
                    it["power_dbm"] = float(lay["interferer_power_dbm"])
                inter.append(it)
        sv["interferers"] = inter
        serving.append(sv)
    out = {k: v for k, v in scene_cfg.items() if k != "_grid"}
    out["serving_sites"] = serving
    out["interferer_sites"] = serving[0]["interferers"]  # centre cell (back-compat)
    return out


def site_position(scene, site: dict) -> np.ndarray:
    """BS position for a site dict: absolute ``height_m`` (3GPP h_BS) raised to
    ``min_clearance_m`` above the roof if the building below is taller; or
    ``mast_height_m`` above the surface."""
    if "height_m" in site:
        base = rooftop_site(scene, site["xy"], 0.0)
        z = max(float(site["height_m"]), float(base[2]) + float(site.get("min_clearance_m", 3.0)))
        return np.array([base[0], base[1], z], np.float32)
    return rooftop_site(scene, site["xy"], float(site.get("mast_height_m", 3.0)))
