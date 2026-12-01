"""Counterfactual oracle labels over the full MCS action grid.

For every slot t and every candidate MCS m, the official Sionna SYS
``PHYAbstraction`` (EESM + NR BLER tables + TB segmentation) gives

    sinr_eff[t, m]  effective SINR (EESM, MCS-dependent beta)
    bler[t, m]      first-transmission TBLER (expected, not sampled)
    se[t, m]        expected goodput SE = (1 - bler) * tb_size / num_re  [bit/RE]
    loss[t, m]      stage-one loss, Eq. (13):  -se + lambda_bler * [bler - beta]_+

Because the grids depend only on the channel of slot t (not on past actions),
any policy can later be replayed in closed loop on the same episode.
"""
from __future__ import annotations

import json
import os

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class LabelConfig:
    mcs_table_index: int = 2          # NR PDSCH Table 5.1.3.1-2 (256QAM)
    mcs_category: int = 1             # 1 = PDSCH (downlink)
    mcs_min: int = 2                  # Table 2/cat 1 BLER curves exist for MCS 2..27
    mcs_max: int = 27
    bler_target: float = 0.1          # beta
    lambda_bler: float = 10.0         # lambda_BLER in Eq. (13)
    margin: float = 0.0               # m in Eq. (14)
    sinr_floor_db: float = -40.0      # keeps REs "allocated" when |h| -> 0
    max_elems_per_chunk: int = 150_000_000
    eesm_beta_table: str | None = None  # None = Sionna default; else JSON from scripts/calibrate_eesm.py
    bler_table: str | None = None       # extra BLER table JSON (scripts/build_bler_tables.py), merged over defaults
    snr_db_min: float = -10.0           # SINR range of the BLER/SNR interpolation grid and EESM clamp
    snr_db_max: float = 30.0            # Sionna default 30; use 40 with the extended table
    snr_interp_delta_db: float = 0.1    # runtime SNR interpolation step of the BLER tables (Sionna default 0.1)
    cbs_interp_delta: int = 100         # runtime CBS interpolation step (Sionna default 100)
    exact_tbler_table: str | None = None  # exact-CBS TBLER curves (build_exact_tables.py) for the oracle grids
    # link-to-system mapping of the oracle grids (src/labels/l2s.py): tb_eesm = Sionna EESM per TB (default);
    # cb_miesm / cb_eesm / tb_miesm need l2s_params (scripts/eesm_analyze.py params.json) and the exact table
    l2s_model: str = "tb_eesm"
    l2s_params: str | None = None
    l2s_mi_table: str = "data/processed/bicm_mi_gray_qam.npz"

    @property
    def mcs_values(self) -> np.ndarray:
        return np.arange(self.mcs_min, self.mcs_max + 1, dtype=np.int32)


class OracleLabeler:
    def __init__(self, cfg: LabelConfig, phy_abs=None, device: str | None = None):
        from sionna.sys import PHYAbstraction

        self.cfg = cfg
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        # every configured label file must exist: a missing BLER table only makes Sionna warn and fall back to its
        # shipped tables, silently changing OLLA/ILLA (M2 log 18)
        req = [cfg.eesm_beta_table, cfg.bler_table, cfg.exact_tbler_table, cfg.l2s_params]
        if "miesm" in cfg.l2s_model:
            req.append(cfg.l2s_mi_table)
        missing = [p for p in req if p and not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"configured label files missing: {missing}")
        if phy_abs is None:
            import sionna.sys as ssys
            from sionna.sys import EESM

            eesm = EESM(load_beta_table_from=cfg.eesm_beta_table or "default",
                        sinr_eff_min_db=cfg.snr_db_min, sinr_eff_max_db=cfg.snr_db_max, device=self.device)
            kw = {"sinr_effective_fun": eesm,
                  "snr_db_interp_min_max_delta": (cfg.snr_db_min, cfg.snr_db_max + 0.01, cfg.snr_interp_delta_db),
                  "cbs_interp_min_max_delta": (24, 8448, int(cfg.cbs_interp_delta))}
            if cfg.bler_table:
                base = os.path.join(os.path.dirname(ssys.__file__), "bler_tables")
                kw["load_bler_tables_from"] = [os.path.join(base, f) for f in (
                    "PUSCH_table1.json", "PUSCH_table2.json", "PDSCH_table1.json", "PDSCH_table2.json",
                    "PDSCH_table3.json", "PDSCH_table4.json")] + [cfg.bler_table]
            phy_abs = PHYAbstraction(device=self.device, **kw)
        self.phy_abs = phy_abs
        self.mcs = torch.as_tensor(cfg.mcs_values, dtype=torch.int32, device=self.device)
        self._tb_cache: dict[int, torch.Tensor] = {}
        self._exact = None
        if cfg.exact_tbler_table:
            import json
            ex = json.load(open(cfg.exact_tbler_table))
            self._exact_num_re = int(ex["num_re"])
            self._exact = []
            for m in cfg.mcs_values:
                r = ex["MCS"][str(int(m))]
                x = np.asarray(r["snr_db"], np.float64)
                y = np.log10(np.clip(np.asarray(r["tbler"], np.float64), 1e-7, 1.0))
                y = np.minimum.accumulate(y)                     # enforce monotone non-increasing
                slope = (y[-1] - y[-2]) / (x[-1] - x[-2]) if len(x) > 1 and y[-1] < y[-2] else -5.0
                self._exact.append((x, y, min(slope, -1.0)))
        self.l2s = None
        if cfg.l2s_model != "tb_eesm":
            if self._exact is None:
                raise ValueError("l2s_model != tb_eesm needs labels.exact_tbler_table (CB-level AWGN curves)")
            from .l2s import L2S
            import sionna.sys as _ssys
            bpath = cfg.eesm_beta_table or os.path.join(os.path.dirname(_ssys.__file__), "esm_params", "eesm_beta_table.json")
            cqi_beta = json.load(open(bpath))["index"][str(cfg.mcs_table_index)]
            self.l2s = L2S(cfg.l2s_model, cfg.l2s_params, ex, cfg.mcs_values, self.device, cfg.l2s_mi_table,
                           cfg.mcs_table_index, cqi_beta=cqi_beta)

    def exact_tbler(self, sinr_eff_db: np.ndarray) -> np.ndarray:
        """[M, K] TBLER from the exact-CBS curves (log-domain linear interpolation,
        1 below the curve, log-linear extrapolation above it, floor 1e-7)."""
        out = np.empty_like(sinr_eff_db, dtype=np.float64)
        for k, (x, y, sl) in enumerate(self._exact):
            v = sinr_eff_db[:, k].astype(np.float64)
            ly = np.interp(v, x, y, left=0.0, right=np.nan)
            hi = v > x[-1]
            ly[hi] = y[-1] + sl * (v[hi] - x[-1])
            out[:, k] = 10 ** np.clip(ly, -7, 0)
        return out

    # -------------------------------------------------------------- helpers
    def tb_size(self, num_re: int) -> torch.Tensor:
        """Transport-block info bits per MCS for a given number of REs."""
        if num_re not in self._tb_cache:
            K = self.mcs.numel()
            table = torch.full((K,), self.cfg.mcs_table_index, dtype=torch.int32, device=self.device)
            cat = torch.full((K,), self.cfg.mcs_category, dtype=torch.int32, device=self.device)
            qm, rate = self.phy_abs._mcs_decoder_fun(self.mcs, table, cat, check_index_validity=True)
            ncb = qm * num_re
            tb, _, _ = self.phy_abs._transport_block_info(qm, rate, ncb)
            self._tb_cache[num_re] = tb.to(torch.float32)
        return self._tb_cache[num_re]

    def spectral_efficiency_nominal(self, num_re: int) -> np.ndarray:
        return (self.tb_size(num_re) / num_re).cpu().numpy()

    # --------------------------------------------------------------- labels
    @torch.no_grad()
    def grids(self, sinr: torch.Tensor) -> dict[str, np.ndarray]:
        """sinr: [M, T, F] linear per-RE SINR for M slots.
        Returns dict of [M, K] arrays (K = number of candidate MCS)."""
        cfg = self.cfg
        sinr = sinr.to(self.device, torch.float32).clamp_min(10 ** (cfg.sinr_floor_db / 10))
        M, T, F = sinr.shape
        K = self.mcs.numel()
        num_re = T * F
        tb = self.tb_size(num_re)
        if self.l2s is not None:
            if num_re != self._exact_num_re:
                raise ValueError(f"exact TBLER table is for {self._exact_num_re} RE, got {num_re}")
            return self.grids_from_flat(sinr.reshape(M, num_re), num_re)
        chunk = max(1, cfg.max_elems_per_chunk // (T * F * K))
        out_eff, out_bler = [], []
        for s in range(0, M, chunk):
            x = sinr[s:s + chunk]
            mc = x.shape[0]
            # [mc, T, F, K(num_ut), 1(stream)]
            x = x[:, :, :, None, None].expand(mc, T, F, K, 1)
            mcs = self.mcs[None, :].expand(mc, K)
            _, _, sinr_eff, tbler, _ = self.phy_abs(mcs, sinr=x, mcs_table_index=cfg.mcs_table_index,
                                                   mcs_category=cfg.mcs_category)
            out_eff.append(sinr_eff)
            out_bler.append(tbler)
        sinr_eff = torch.cat(out_eff, 0)
        bler = torch.cat(out_bler, 0)
        if torch.isinf(bler).any() or (bler < 0).any():
            raise RuntimeError("PHYAbstraction returned missing/unscheduled BLER entries for the MCS grid")
        bler = bler.clamp(0.0, 1.0)
        if self._exact is not None:
            if num_re != self._exact_num_re:
                raise ValueError(f"exact TBLER table is for {self._exact_num_re} RE, got {num_re}")
            eff_db = (10 * torch.log10(sinr_eff.clamp_min(1e-12))).cpu().numpy()
            bler = torch.as_tensor(self.exact_tbler(eff_db), dtype=torch.float32, device=self.device)
        se = (1.0 - bler) * tb[None, :] / num_re
        loss = stage_one_loss(se, bler, cfg.bler_target, cfg.lambda_bler)
        return {
            "sinr_eff_db": (10 * torch.log10(sinr_eff.clamp_min(1e-12))).cpu().numpy().astype(np.float32),
            "bler": bler.cpu().numpy().astype(np.float32),
            "se": se.cpu().numpy().astype(np.float32),
            "loss": loss.cpu().numpy().astype(np.float32),
            "se_nominal": (tb / num_re).cpu().numpy().astype(np.float32),
        }

    @torch.no_grad()
    def grids_from_flat(self, sinr_flat: torch.Tensor, num_re: int) -> dict[str, np.ndarray]:
        """L2S path (l2s_model != tb_eesm): sinr_flat [M, n] linear per-RE (or per-subband) SINR in
        resource-grid order; num_re = REs of the transport block (13,312) for TB size / SE."""
        cfg = self.cfg
        tb = self.tb_size(num_re)
        chunk = max(1, cfg.max_elems_per_chunk // (sinr_flat.shape[1] * 4))
        parts = [self.l2s.grids(sinr_flat[s:s + chunk]) for s in range(0, sinr_flat.shape[0], chunk)]
        bler = np.concatenate([p[0] for p in parts]).astype(np.float32)
        eff_db = np.concatenate([p[1] for p in parts]).astype(np.float32)
        tbn = tb.cpu().numpy().astype(np.float32)
        se = (1.0 - bler) * tbn[None, :] / num_re
        loss = stage_one_loss(se, bler, cfg.bler_target, cfg.lambda_bler)
        return {"sinr_eff_db": eff_db, "bler": bler, "se": se.astype(np.float32),
                "loss": np.asarray(loss, np.float32), "se_nominal": (tbn / num_re).astype(np.float32)}

    def mcs_to_col(self, mcs: np.ndarray) -> np.ndarray:
        return np.asarray(mcs, dtype=np.int64) - self.cfg.mcs_min


def stage_one_loss(se, bler, beta: float, lam: float):
    """Eq. (13): L_t(u) = -SE_t(u) + lambda_BLER [BLER_t(u) - beta]_+ ."""
    if isinstance(se, torch.Tensor):
        return -se + lam * torch.clamp(bler - beta, min=0.0)
    return -se + lam * np.maximum(bler - beta, 0.0)


def action_labels(grids: dict, u_ai: np.ndarray, u_safe: np.ndarray, cfg: LabelConfig) -> dict:
    """Per-slot labels of Table 5 for a proposer/safe pair (Eqs. 13-17)."""
    t = np.arange(len(u_ai))
    ca, cs = u_ai - cfg.mcs_min, u_safe - cfg.mcs_min
    bler_ai, bler_safe = grids["bler"][t, ca], grids["bler"][t, cs]
    se_ai, se_safe = grids["se"][t, ca], grids["se"][t, cs]
    loss_ai, loss_safe = grids["loss"][t, ca], grids["loss"][t, cs]
    return {
        "bler_ai": bler_ai, "bler_safe": bler_safe,
        "se_ai": se_ai, "se_safe": se_safe,
        "loss_ai": loss_ai, "loss_safe": loss_safe,
        # Eq. (14): d*_t = 1{L(u_ai) <= L(u_safe) - m}   (1 = trusting AI is at least as good)
        "defer_label": (loss_ai <= loss_safe - cfg.margin),
        # Eq. (15): reliability-only label 1{BLER(u_ai) <= beta}
        "safe_label": (bler_ai <= cfg.bler_target),
        # Eq. (16) target: violation indicator 1{BLER(u_ai) > beta}
        "viol_ai": (bler_ai > cfg.bler_target),
        # Eq. (17) target
        "gain": (se_ai - se_safe).astype(np.float32),
        "oracle_action": (np.argmin(grids["loss"], axis=1) + cfg.mcs_min).astype(np.int32),
    }
