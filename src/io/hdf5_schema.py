"""HDF5 trace schema (plan Table 5, extended) — writer, reader and validator.

One file per episode.  Required Table-5 fields keep their exact paths; extra
groups (/oracle/grid, /env, /rollout extras) make the file sufficient for
closed-loop replay of any policy (see src.sim.replay_env).
"""
from __future__ import annotations

import json

import h5py
import numpy as np

from .. import SCHEMA_VERSION

TABLE5_REQUIRED = {
    "/episode_id": (), "/meta/scenario_family": (), "/meta/seed": (),
    "/obs/features": ("N", "F"), "/obs/feature_names": ("F",),
    "/baseline/u_safe": ("N",), "/proposer/u_ai": ("N",),
    "/oracle/bler_ai": ("N",), "/oracle/bler_safe": ("N",),
    "/oracle/se_ai": ("N",), "/oracle/se_safe": ("N",),
    "/oracle/loss_ai": ("N",), "/oracle/loss_safe": ("N",),
    "/oracle/defer_label": ("N",),
    "/rollout/u_executed": ("N",), "/rollout/kappa": ("N",),
}
EXTRA_REQUIRED = {
    "/oracle/grid/mcs": ("K",), "/oracle/grid/bler": ("N", "K"), "/oracle/grid/se": ("N", "K"),
    "/oracle/grid/loss": ("N", "K"), "/oracle/grid/sinr_eff_db": ("N", "K"),
    "/oracle/grid/se_nominal": ("K",), "/oracle/oracle_action": ("N",),
    "/oracle/safe_label": ("N",), "/oracle/viol_ai": ("N",), "/oracle/gain": ("N",),
    "/rollout/harq": ("N",), "/rollout/se_realized": ("N",), "/rollout/cqi_report_db": ("N",),
    "/baseline/olla_offset_db": ("N",), "/env/uniform": ("N",), "/env/cqi_noise_db": ("N",),
    "/env/inr_db": ("N",), "/env/ue_pos": ("N", 3), "/env/ue_vel": ("N", 3),
    "/env/path_gain_db": ("N",), "/env/snr_wideband_db": ("N",), "/env/num_paths": ("N",),
    "/env/los": ("N",), "/env/int_active": ("N", "I"), "/env/int_pg_db": ("N", "I"),
}

_GZ = dict(compression="gzip", compression_opts=4, shuffle=True)


def _ds(f, path, data, compress=False):
    data = np.asarray(data)
    kw = _GZ if (compress and data.size > 256) else {}
    f.create_dataset(path, data=data, **kw)


def write_episode(path: str, ep: dict) -> None:
    """``ep`` keys: episode_id, meta (dict), features, feature_names, u_safe,
    olla_offset_db, u_ai, labels (dict), grids (dict), rollout (dict), env (dict),
    mcs (K,), attrs (dict of label/config params)."""
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        f.attrs["schema_version"] = SCHEMA_VERSION
        for k, v in ep.get("attrs", {}).items():
            f.attrs[k] = v if not isinstance(v, (dict, list)) else json.dumps(v)
        f.create_dataset("episode_id", data=ep["episode_id"], dtype=h5py.string_dtype())
        for k, v in ep["meta"].items():
            if isinstance(v, str):
                f.create_dataset(f"meta/{k}", data=v, dtype=h5py.string_dtype())
            else:
                f.create_dataset(f"meta/{k}", data=v)
        _ds(f, "obs/features", ep["features"].astype(np.float32), True)
        f.create_dataset("obs/feature_names", data=np.array(ep["feature_names"], dtype=object),
                         dtype=h5py.string_dtype())
        _ds(f, "baseline/u_safe", ep["u_safe"].astype(np.int16))
        _ds(f, "baseline/olla_offset_db", ep["olla_offset_db"].astype(np.float32))
        f["baseline"].attrs["type"] = ep["safe_type"]
        _ds(f, "proposer/u_ai", ep["u_ai"].astype(np.int16))
        _ds(f, "proposer/est_sinr_db", ep["ai_est_db"].astype(np.float32))
        f["proposer"].attrs["type"] = ep["proposer_type"]
        lab = ep["labels"]
        for k in ("bler_ai", "bler_safe", "se_ai", "se_safe", "loss_ai", "loss_safe", "gain"):
            _ds(f, f"oracle/{k}", lab[k].astype(np.float32))
        for k in ("defer_label", "safe_label", "viol_ai"):
            _ds(f, f"oracle/{k}", lab[k].astype(bool))
        _ds(f, "oracle/oracle_action", lab["oracle_action"].astype(np.int16))
        _ds(f, "oracle/grid/mcs", ep["mcs"].astype(np.int16))
        for k in ("bler", "se", "loss", "sinr_eff_db"):
            _ds(f, f"oracle/grid/{k}", ep["grids"][k].astype(np.float32), True)
        _ds(f, "oracle/grid/se_nominal", ep["grids"]["se_nominal"].astype(np.float32))
        ro = ep["rollout"]
        _ds(f, "rollout/u_executed", ro["u_executed"].astype(np.int16))
        _ds(f, "rollout/kappa", ro["kappa"].astype(bool))
        _ds(f, "rollout/harq", ro["harq"].astype(np.int8))
        _ds(f, "rollout/se_realized", ro["se_realized"].astype(np.float32))
        _ds(f, "rollout/cqi_report_db", ro["cqi_report_db"].astype(np.float32))
        for k, v in ep["env"].items():
            _ds(f, f"env/{k}", v, True)
    import os
    os.replace(tmp, path)


def read_episode(path: str) -> dict:
    out = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                v = obj[()]
                if isinstance(v, bytes):
                    v = v.decode()
                elif obj.dtype.kind == "O":
                    v = np.array([x.decode() if isinstance(x, bytes) else x for x in v])
                out["/" + name] = v
        f.visititems(visit)
        out["attrs"] = dict(f.attrs)
    return out


def validate_episode(path: str, lambda_bler: float | None = None, bler_target: float | None = None,
                     margin: float | None = None, atol: float = 1e-5) -> list[str]:
    """Return a list of problems (empty = valid)."""
    errs: list[str] = []
    try:
        d = read_episode(path)
    except Exception as e:  # noqa: BLE001
        return [f"unreadable: {e}"]
    a = d["attrs"]
    lam = lambda_bler if lambda_bler is not None else float(a.get("lambda_bler", np.nan))
    beta = bler_target if bler_target is not None else float(a.get("bler_target", np.nan))
    m = margin if margin is not None else float(a.get("margin", 0.0))
    dims: dict[str, int] = {}
    for p, shape in {**TABLE5_REQUIRED, **EXTRA_REQUIRED}.items():
        if p not in d:
            errs.append(f"missing {p}")
            continue
        v = np.asarray(d[p])
        if len(shape) != v.ndim:
            errs.append(f"{p}: ndim {v.ndim} != {len(shape)}")
            continue
        for s, n in zip(shape, v.shape):
            if isinstance(s, int):
                if s != n:
                    errs.append(f"{p}: dim {n} != {s}")
            elif dims.setdefault(s, n) != n:
                errs.append(f"{p}: dim {s}={n} inconsistent with {dims[s]}")
        if v.dtype.kind == "f" and p != "/env/inr_db" and p != "/rollout/cqi_report_db" and not np.all(np.isfinite(v)):
            errs.append(f"{p}: non-finite values")
    if errs:
        return errs
    g_b, g_se, g_l = d["/oracle/grid/bler"], d["/oracle/grid/se"], d["/oracle/grid/loss"]
    mcs = d["/oracle/grid/mcs"]
    if (g_b < 0).any() or (g_b > 1).any():
        errs.append("grid bler outside [0,1]")
    if (g_se < -1e-6).any():
        errs.append("grid se negative")
    rec = -g_se + lam * np.maximum(g_b - beta, 0)
    if not np.allclose(rec, g_l, atol=1e-4):
        errs.append("grid loss != Eq.(13) recomputation")
    t = np.arange(g_b.shape[0])
    for name, u in (("ai", d["/proposer/u_ai"]), ("safe", d["/baseline/u_safe"])):
        if u.min() < mcs.min() or u.max() > mcs.max():
            errs.append(f"u_{name} outside MCS grid")
            continue
        c = u - mcs.min()
        for k, g in (("bler", g_b), ("se", g_se), ("loss", g_l)):
            if not np.allclose(d[f"/oracle/{k}_{name}"], g[t, c], atol=atol):
                errs.append(f"/oracle/{k}_{name} inconsistent with grid")
    dl = d["/oracle/loss_ai"] <= d["/oracle/loss_safe"] - m
    if not np.array_equal(dl, d["/oracle/defer_label"].astype(bool)):
        errs.append("defer_label != Eq.(14)")
    k = d["/rollout/kappa"].astype(bool)
    ue = d["/rollout/u_executed"]
    exp = np.where(k, d["/proposer/u_ai"], d["/baseline/u_safe"])
    if not np.array_equal(ue, exp):
        errs.append("u_executed != kappa ? u_ai : u_safe")
    ce = ue - mcs.min()
    ack_exp = (d["/env/uniform"] >= g_b[t, ce]).astype(np.int8)
    if not np.array_equal(ack_exp, d["/rollout/harq"].astype(np.int8)):
        errs.append("harq != CRN draw against grid bler")
    if not np.allclose(d["/rollout/se_realized"], d["/rollout/harq"] * d["/oracle/grid/se_nominal"][ce], atol=1e-5):
        errs.append("se_realized inconsistent")
    fn = list(d["/obs/feature_names"])
    if len(fn) != d["/obs/features"].shape[1]:
        errs.append("feature_names length mismatch")
    return errs
