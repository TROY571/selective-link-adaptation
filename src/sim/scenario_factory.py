"""Scenario families (in-distribution / mild shift / hard shift) -> episode specs."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..utils.config import stable_seed
from .replay_env import FeedbackConfig

FAMILY_IDS = {"id": 0, "mild": 1, "hard": 2,
              # V4 (plan amendment A1.4): single-factor shift families at the hard ranges and the second-scene family
              "f_delay": 3, "f_cqi": 4, "f_mobility": 5, "f_load": 6}


@dataclass
class EpisodeSpec:
    episode_id: str
    family: str
    split: str
    index: int
    seed: int
    site_index: int
    speed_kmh: float
    min_dist_m: float
    max_dist_m: float
    pg_min_db: float
    pg_max_db: float
    feedback: FeedbackConfig
    interference: dict = field(default_factory=dict)
    # time base: one episode step = one transmission opportunity every step_slots slots
    step_slots: int = 1
    route_len_m: float = float("nan")      # target route length (drawn); realised length in the routes file
    route_attempt: int = 0                 # >0: route re-drawn after a quality rejection (seed offset)


def step_slots_for(route_len_m: float, speed_kmh: float, num_steps: int, slot_s: float,
                   max_step_ms: float) -> int:
    """Opportunity interval (in slots) so that num_steps opportunities at speed_kmh
    cover route_len_m, clipped to [1 slot, max_step_ms]."""
    k = route_len_m / (speed_kmh / 3.6 * num_steps * slot_s)
    return int(np.clip(np.round(k), 1, max(1, int(max_step_ms * 1e-3 / slot_s))))


# Independent random streams per episode (M2 log 18): the spec draws use default_rng(seed); route planning and
# generation each use their own stream derived from the same seed, so their draws are statistically independent of
# the spec factors (before: all three restarted default_rng(seed), coupling route type / interference to speed / feedback).
ROUTE_STREAM, GEN_STREAM = 0x524F555445, 0x47454E


def route_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), ROUTE_STREAM])


def gen_rng(seed: int, attempt: int = 0) -> np.random.Generator:
    return np.random.default_rng([int(seed), GEN_STREAM, int(attempt)])


def _draw(v, rng):
    """Scalar, [lo, hi] uniform range, or {'choices': [...]}."""
    if isinstance(v, dict) and "choices" in v:
        return float(rng.choice(v["choices"]))
    if isinstance(v, (list, tuple)):
        return float(rng.uniform(v[0], v[1]))
    return float(v)


def weighted_sequence(n: int, weights) -> list[int]:
    """Deterministic interleaved assignment of n items to len(weights) bins with counts
    proportional to the weights (smooth weighted round robin)."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    cur = np.zeros_like(w)
    out = []
    for _ in range(n):
        cur += w
        k = int(np.argmax(cur))
        out.append(k)
        cur[k] -= 1.0
    return out


def build_episode_specs(cfg: dict) -> list[EpisodeSpec]:
    base_seed = int(cfg["experiment"]["seed"])
    scene = cfg["scene"]["name"]
    from .scenes import expand_layout
    sc = cfg["scene"]
    if sc.get("serving_sites"):
        n_sites = len(sc["serving_sites"])
    elif sc.get("layout", {}).get("drops"):
        n_sites = int(sc["layout"]["drops"].get("num", 7))
    elif sc.get("layout"):
        from .scenes import hex_axial, hex_distance
        n_sites = sum(1 for a in hex_axial(int(sc["layout"].get("rings", 2)))
                      if hex_distance(a, (0, 0)) <= int(sc["layout"].get("serving_rings", 0)))
    else:
        n_sites = 1
    specs: list[EpisodeSpec] = []
    for fam, fcfg in cfg["families"].items():
        if fam not in FAMILY_IDS:
            raise ValueError(f"family must be one of {list(FAMILY_IDS)}")
        sites = fcfg.get("bs_site_indices", list(range(n_sites)))
        # uniform UE density over the union of serving areas: episodes per drop
        # proportional to its usable area (scene.layout.drops.episode_weights)
        dw = (sc.get("layout", {}).get("drops") or {}).get("episode_weights")
        for split, n in fcfg["splits"].items():
            seq = weighted_sequence(int(n), dw) if dw and len(dw) == len(sites) else [i % len(sites) for i in range(int(n))]
            for i in range(int(n)):
                seed = stable_seed(scene, fam, split, i, base=base_seed)
                rng = np.random.default_rng(seed)
                fb = fcfg.get("feedback", {})
                fbc = FeedbackConfig(
                    cqi_delay=int(_draw(fb.get("cqi_delay", 4), rng)),
                    harq_delay=int(_draw(fb.get("harq_delay", 1), rng)),
                    cqi_noise_std_db=_draw(fb.get("cqi_noise_std_db", 1.0), rng),
                    cqi_bias_db=_draw(fb.get("cqi_bias_db", 0.0), rng),
                    cqi_quant_db=float(fb.get("cqi_quant_db", 0.0)),
                    window=int(cfg["episode"].get("feature_window", 8)),
                )
                if fbc.cqi_delay < 1 or fbc.harq_delay < 1:
                    raise ValueError("cqi_delay and harq_delay must be >= 1 slot (causality)")
                ue = fcfg["ue"]
                v_kmh = _draw(fcfg["speed_kmh"], rng)
                rcfg = fcfg.get("route", {})
                L = _draw(rcfg.get("length_m", 0.0), rng)
                ep = cfg["episode"]
                slot_s = 1e-3 / (float(cfg["radio"].get("subcarrier_spacing_hz", 30e3)) / 15e3)
                if ep.get("step_ms") is not None:      # FIXED opportunity interval (main design)
                    k = max(1, int(round(float(ep["step_ms"]) * 1e-3 / slot_s)))
                    L = v_kmh / 3.6 * k * slot_s * (int(ep["num_slots"]) - 1)
                else:                                  # legacy: interval from route length (couples v and time)
                    k = step_slots_for(L, v_kmh, int(ep["num_slots"]), slot_s, float(ep.get("max_step_ms", 0.5))) if L > 0 else 1
                specs.append(EpisodeSpec(
                    episode_id=f"{scene}_{fam}_{split}_{i:05d}", family=fam, split=split, index=i,
                    seed=seed, site_index=int(sites[seq[i]]),   # stratified over serving cells
                    speed_kmh=v_kmh, step_slots=k, route_len_m=L,
                    min_dist_m=float(ue["min_dist_m"]), max_dist_m=float(ue["max_dist_m"]),
                    pg_min_db=float(ue["pg_min_db"]), pg_max_db=float(ue["pg_max_db"]),
                    feedback=fbc, interference=dict(fcfg.get("interference", {"enabled": False})),
                ))
    return specs


def interference_activity(spec: EpisodeSpec, num_slots: int, num_int: int,
                          rng: np.random.Generator) -> np.ndarray:
    """On/off activity (load) of each interfering BS per slot: independent
    two-state Markov chains with P(off->on)=p_on, P(on->off)=p_off
    (duty cycle p_on/(p_on+p_off), mean burst 1/p_off slots). [N, K] bool."""
    icfg = spec.interference or {}
    act = np.zeros((num_slots, num_int), bool)
    if num_int == 0 or not icfg.get("enabled", True):
        return act
    p_on, p_off = float(icfg.get("p_on", 0.02)), float(icfg.get("p_off", 0.1))
    on = rng.random(num_int) < p_on / (p_on + p_off)
    u = rng.random((num_slots, num_int))
    for t in range(num_slots):
        act[t] = on
        on = np.where(on, u[t] >= p_off, u[t] < p_on)
    return act
