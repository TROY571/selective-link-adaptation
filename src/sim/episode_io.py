"""Load stored M2 episodes as a replayable ``EpisodeBatch`` (shared by M3/M4/M5).

Everything a closed-loop roll-out needs is in each episode file: the action-independent
grids (/oracle/grid/bler, sinr_eff_db, se_nominal), the common random numbers
(/env/uniform, /env/cqi_noise_db), the per-episode feedback configuration (/meta/feedback)
and the full label / baseline configuration (attrs labels_cfg, baseline_cfg). Any policy can
therefore be rolled out "under the same environment" without ray tracing.
"""
from __future__ import annotations

import ast
import json

import h5py
import numpy as np

from .replay_env import EpisodeBatch, FeedbackConfig
from .scenario_factory import FAMILY_IDS

GRID_KEYS = ("bler", "se", "loss", "sinr_eff_db")


def _s(v):
    return v.decode() if isinstance(v, bytes) else v


def load_episodes(files: list[str], warmup: int | None = None) -> tuple[EpisodeBatch, dict]:
    """Returns (batch, info). All files must share N, K, num_re and the label config."""
    g = {k: [] for k in GRID_KEYS}
    uni, cqn, spd, fam, fbs, ids, meta = [], [], [], [], [], [], []
    se_nom = labels_cfg = baseline_cfg = num_re = None
    for p in files:
        with h5py.File(p, "r") as f:
            for k in GRID_KEYS:
                g[k].append(f[f"oracle/grid/{k}"][:])
            uni.append(f["env/uniform"][:])
            cqn.append(f["env/cqi_noise_db"][:])
            spd.append(float(f["meta/speed_kmh"][()]))
            fam.append(FAMILY_IDS[_s(f["meta/scenario_family"][()])])
            fbs.append(FeedbackConfig(**ast.literal_eval(_s(f["meta/feedback"][()]))))
            ids.append(_s(f["episode_id"][()]))
            meta.append({"split": _s(f["meta/split"][()]), "family": _s(f["meta/scenario_family"][()]),
                         "seed": int(f["meta/seed"][()]),
                         "route_attempt": int(f["meta/route_attempt"][()]) if "meta/route_attempt" in f else 0,
                         "step_duration_s": float(f["meta/step_duration_s"][()])})
            sn = f["oracle/grid/se_nominal"][:]
            lc = f.attrs["labels_cfg"]
            bc = f.attrs.get("baseline_cfg", "{}")
            nr = int(f.attrs["num_re"])
            if se_nom is None:
                se_nom, labels_cfg, baseline_cfg, num_re = sn, lc, bc, nr
            elif lc != labels_cfg or nr != num_re or not np.array_equal(sn, se_nom):
                raise ValueError(f"{p}: label/PHY config differs from the first file; roll out separately")
    if len({f.window for f in fbs}) != 1:
        raise ValueError("feature window must be common to a batch")
    lab = json.loads(labels_cfg)
    batch = EpisodeBatch(bler=np.stack(g["bler"]), sinr_eff_db=np.stack(g["sinr_eff_db"]), se_nominal=se_nom,
                         uniform=np.stack(uni), cqi_noise_db=np.stack(cqn), num_re=num_re,
                         mcs_min=int(lab["mcs_min"]), speed_kmh=np.array(spd, np.float32),
                         family_id=np.array(fam, np.float32), fb=fbs)
    info = {"episode_ids": ids, "meta": meta, "labels_cfg": lab, "baseline_cfg": json.loads(baseline_cfg),
            "grids": {"se": np.stack(g["se"]), "loss": np.stack(g["loss"])}, "files": list(files)}
    return batch, info


def make_safe(labels_cfg: dict, baseline_cfg: dict, num_episodes: int, device: str):
    """The OLLA safe baseline exactly as configured at generation time."""
    from ..labels.oracle import LabelConfig, OracleLabeler
    from ..proposer.safe_wrappers import OLLABaseline
    from .env import _dc

    lab = _dc(LabelConfig, labels_cfg)
    ol = OracleLabeler(lab, device=device)
    safe = OLLABaseline(ol.phy_abs, num_episodes, lab.bler_target, lab.mcs_table_index, lab.mcs_category,
                        delta_up=float(baseline_cfg.get("delta_up", 1.0)),
                        offset_min=float(baseline_cfg.get("offset_min", -20.0)),
                        offset_max=float(baseline_cfg.get("offset_max", 20.0)), device=device)
    return safe, ol, lab
