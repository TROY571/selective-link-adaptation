"""Safe baselines (Sionna SYS OLLA / ILLA) and the M2 placeholder AI proposer.

All policies are vectorised over B independent episodes (Sionna's ``num_ut``
dimension is used as the episode axis; each entry has its own OLLA state).
"""
from __future__ import annotations

import numpy as np
import torch


def _lin(x_db):
    return torch.pow(10.0, torch.as_tensor(x_db, dtype=torch.float32) / 10.0)


class OLLABaseline:
    """Thin wrapper around ``sionna.sys.OuterLoopLinkAdaptation``."""

    name = "olla"

    def __init__(self, phy_abs, num_episodes: int, bler_target: float, mcs_table_index: int,
                 mcs_category: int, delta_up: float = 1.0, offset_min: float = -20.0,
                 offset_max: float = 20.0, device: str = "cpu"):
        from sionna.sys import OuterLoopLinkAdaptation

        self.olla = OuterLoopLinkAdaptation(phy_abs, num_ut=num_episodes, bler_target=bler_target,
                                            delta_up=delta_up, offset_min=offset_min,
                                            offset_max=offset_max, device=device)
        self.table, self.cat, self.device = mcs_table_index, mcs_category, device

    def __call__(self, num_re: torch.Tensor, harq: np.ndarray, report_db: np.ndarray) -> np.ndarray:
        """harq: [B] in {-1,0,1} newly *arrived* feedback; report_db: [B] newly arrived
        CQI (dB) or NaN when no new report."""
        sinr_eff = torch.where(torch.isnan(torch.as_tensor(report_db)), torch.tensor(0.0),
                               _lin(np.nan_to_num(report_db, nan=0.0))).to(self.device)
        mcs = self.olla(num_re, harq_feedback=torch.as_tensor(harq, dtype=torch.int32, device=self.device),
                        sinr_eff=sinr_eff, mcs_table_index=self.table, mcs_category=self.cat)
        return mcs.cpu().numpy().astype(np.int32)

    @property
    def offset_db(self) -> np.ndarray:
        return self.olla.offset.detach().cpu().numpy().astype(np.float32)


class ILLAOnReport:
    """``sionna.sys.InnerLoopLinkAdaptation`` applied to an SINR estimate (dB)."""

    def __init__(self, phy_abs, bler_target: float, mcs_table_index: int, mcs_category: int,
                 device: str = "cpu"):
        from sionna.sys import InnerLoopLinkAdaptation

        self.illa = InnerLoopLinkAdaptation(phy_abs, bler_target=bler_target, device=device)
        self.table, self.cat, self.device = mcs_table_index, mcs_category, device

    def __call__(self, num_re: torch.Tensor, est_db: np.ndarray) -> np.ndarray:
        mcs = self.illa(sinr_eff=_lin(est_db).to(self.device), num_allocated_re=num_re,
                        mcs_table_index=self.table, mcs_category=self.cat)
        return mcs.cpu().numpy().astype(np.int32)


class TrendILLAProposer:
    """M2 placeholder "AI" proposer (to be replaced by the M3 learned proposer).

    Extrapolates the delayed CQI reports linearly over the feedback delay, adds a
    fixed optimism, ignores HARQ, and maps the estimate through ILLA.  It is
    useful in slowly varying channels (no OLLA back-off) and over-aggressive in
    fast fading / optimistic-CQI regimes, i.e. a proposer with non-trivial
    good *and* bad proposals so the gate labels are informative.
    """

    name = "trend_illa_placeholder_v1"

    def __init__(self, illa: ILLAOnReport, window: int = 8, optimism_db: float = 0.0,
                 max_extrapolation_db: float = 3.0):
        self.illa, self.window = illa, window
        self.optimism_db, self.max_ex = optimism_db, max_extrapolation_db

    def __call__(self, num_re, reports: np.ndarray, report_slots: np.ndarray, t: int,
                 n_avail: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """reports/report_slots: [B, W] most recent available reports (NaN padded,
        oldest first). Returns (mcs [B], estimate_db [B])."""
        last = reports[:, -1]
        x = report_slots.astype(np.float64)
        y = reports.astype(np.float64)
        ok = ~np.isnan(y)
        cnt = ok.sum(1)
        xm = np.where(ok, x, 0).sum(1) / np.maximum(cnt, 1)
        ym = np.where(ok, y, 0).sum(1) / np.maximum(cnt, 1)
        cov = np.where(ok, (x - xm[:, None]) * (y - ym[:, None]), 0).sum(1)
        var = np.where(ok, (x - xm[:, None]) ** 2, 0).sum(1)
        slope = np.where((cnt >= 3) & (var > 0), cov / np.maximum(var, 1e-9), 0.0)
        lead = t - report_slots[:, -1]
        extra = np.clip(slope * lead, -self.max_ex, self.max_ex)
        est = np.where(np.isnan(last), 0.0, last + extra) + self.optimism_db
        return self.illa(num_re, est.astype(np.float32)), est.astype(np.float32)
