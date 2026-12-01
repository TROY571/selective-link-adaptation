"""Link-to-system (L2S) mapping for the oracle labels: per-RE SINR -> TBLER per candidate MCS.

Models (selected by LabelConfig.l2s_model, parameters per MCS from LabelConfig.l2s_params):
  tb_eesm   one EESM effective SINR per transport block (Sionna PHYAbstraction behaviour; the
            labeler's default path, kept in OracleLabeler.grids)
  cb_eesm   EESM per code block (beta per MCS), CB BLER from the exact-CBS AWGN CB curve,
            TBLER = 1 - prod_c (1 - BLER_c)
  cb_miesm  MIESM per code block: eff_c = a + I^-1( mean_{RE in c} I(SINR_RE - a) ) [dB], with
            I the BICM mutual information per bit of the Gray QAM of the MCS (data/processed/
            bicm_mi_gray_qam.npz, Gauss-Hermite) and one scale a [dB] per MCS, then as cb_eesm.
  tb_miesm  MIESM per transport block.
Code blocks occupy contiguous RE ranges in resource-grid order (frequency first, then OFDM
symbol; NR TBEncoder -> Mapper -> ResourceGridMapper), so CB c of C covers REs
[round(c n / C), round((c+1) n / C)) of the flattened [T, F] grid. The same holds for the stored
8-subcarrier subband record [T, F/8] (relabel.py --from-subbands).

Validated by scripts/eesm_diag.py + scripts/eesm_analyze.py (research log §10): on ray-traced
Munich channels the per-CB MIESM reproduces link-level TBLER with an effective-SINR RMSE of
about 0.03 dB, versus 0.06 dB (and bin errors up to 0.2-0.4 at >= 8 code blocks) for the TB-level
single-beta EESM that Sionna uses.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

QM_OF_MCS_TABLE2 = {2: 2, 3: 2, 4: 2, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4, 10: 4, 11: 6, 12: 6, 13: 6, 14: 6, 15: 6, 16: 6,
                    17: 6, 18: 6, 19: 6, 20: 8, 21: 8, 22: 8, 23: 8, 24: 8, 25: 8, 26: 8, 27: 8}


def gray_qam(m: int) -> np.ndarray:
    """Gray-labelled square 2^m-QAM, unit average energy, points ordered by label."""
    k = m // 2
    n = 2 ** k
    pam = np.arange(n) * 2 - (n - 1)
    gray = np.arange(n) ^ (np.arange(n) >> 1)
    pam_by_label = np.zeros(n)
    pam_by_label[gray] = pam
    pts = np.array([pam_by_label[lab >> k] + 1j * pam_by_label[lab & (n - 1)] for lab in range(2 ** m)])
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def bicm_mi(m: int, snr_db: np.ndarray, gh: int = 16) -> np.ndarray:
    """BICM mutual information per bit (in [0, 1]) of Gray 2^m-QAM over AWGN (Gauss-Hermite)."""
    x = gray_qam(m)
    M = len(x)
    t, w = np.polynomial.hermite.hermgauss(gh)
    T1, T2 = np.meshgrid(t, t, indexing="ij")
    W = (w[:, None] * w[None, :]).ravel() / np.pi
    nodes = (T1 + 1j * T2).ravel()
    labels = np.arange(M)
    out = np.zeros(len(snr_db))
    for s, g in enumerate(snr_db):
        n0 = 10 ** (-g / 10)
        sig = np.sqrt(n0 / 2)
        tot = 0.0
        for i in range(M):
            y = x[i] + np.sqrt(2) * sig * nodes
            le = -np.abs(y[:, None] - x[None, :]) ** 2 / n0
            lmax = le.max(1, keepdims=True)
            lse_all = lmax[:, 0] + np.log(np.exp(le - lmax).sum(1))
            for k in range(m):
                b = (labels[i] >> (m - 1 - k)) & 1
                sel = ((labels >> (m - 1 - k)) & 1) == b
                lse_b = lmax[:, 0] + np.log(np.exp(le[:, sel] - lmax).sum(1))
                tot += np.sum(W * (lse_all - lse_b)) / np.log(2)
        out[s] = max(0.0, m - tot / M) / m
    return out


def mi_table(path: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{Qm: (snr_db grid, MI per bit)}; computed once and cached at `path`."""
    if os.path.exists(path):
        z = np.load(path)
        return {int(k[2:]): (z["snr_db"], z[k]) for k in z.files if k.startswith("mi")}
    snr = np.arange(-20, 50.01, 0.5)
    tab = {m: bicm_mi(m, snr) for m in (2, 4, 6, 8)}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, snr_db=snr, **{f"mi{m}": v for m, v in tab.items()})
    return {m: (snr, v) for m, v in tab.items()}


def _interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """np.interp for torch (xp increasing); clamps at both ends."""
    i = torch.searchsorted(xp, x.contiguous()).clamp(1, len(xp) - 1)
    x0, x1 = xp[i - 1], xp[i]
    y0, y1 = fp[i - 1], fp[i]
    w = ((x - x0) / (x1 - x0)).clamp(0, 1)
    return y0 + w * (y1 - y0)


class L2S:
    """Per-MCS mapping of per-RE SINR to TBLER on the exact-CBS AWGN curves."""

    def __init__(self, model: str, params_path: str | None, exact_table: dict, mcs_values, device: str,
                 mi_path: str = "data/processed/bicm_mi_gray_qam.npz", mcs_table_index: int = 2,
                 cqi_beta: list | None = None):
        """cqi_beta: EESM beta per MCS (Sionna format list indexed by MCS) for the reported effective
        SINR (CQI measurement model); None = the mapping's own effective SINR (tb models only)."""
        if model not in ("tb_eesm", "cb_eesm", "tb_miesm", "cb_miesm"):
            raise ValueError(model)
        self.model, self.device = model, device
        self.mcs = [int(m) for m in mcs_values]
        prm = json.load(open(params_path)) if params_path else {}
        self.params = {m: prm.get(str(m), {}).get(model) for m in self.mcs}
        self.cqi_beta = {m: float(cqi_beta[m]) for m in self.mcs} if cqi_beta is not None else None
        if model != "tb_eesm" and any(p is None for p in self.params.values()):
            raise ValueError(f"l2s_params lacks '{model}' parameters for some MCS: {params_path}")
        if mcs_table_index != 2:
            raise ValueError("L2S: only MCS table 2 modulation orders are tabulated")
        if "miesm" in model:
            tab = mi_table(mi_path)
            self.mi = {qm: (torch.tensor(s, dtype=torch.float32, device=device),
                            torch.tensor(v, dtype=torch.float32, device=device)) for qm, (s, v) in tab.items()}
        # AWGN curves at the exact operating point (log domain, monotone, log-linear extrapolation)
        self.curves = {}
        for m in self.mcs:
            r = exact_table["MCS"][str(m)]
            x = np.asarray(r["snr_db"], np.float64)
            cu = {}
            for key in ("tbler", "cb_bler"):
                y = np.minimum.accumulate(np.log10(np.clip(np.asarray(r[key], np.float64), 1e-7, 1.0)))
                slope = (y[-1] - y[-2]) / (x[-1] - x[-2]) if len(x) > 1 and y[-1] < y[-2] else -5.0
                cu[key] = (torch.tensor(x, dtype=torch.float32, device=device),
                           torch.tensor(y, dtype=torch.float32, device=device), float(min(slope, -1.0)))
            self.curves[m] = cu
            self.curves[m]["ncb"] = int(r["ncb"])

    # ------------------------------------------------------------------ curves
    def _bler(self, eff_db: torch.Tensor, m: int, key: str) -> torch.Tensor:
        x, y, sl = self.curves[m][key]
        ly = _interp(eff_db, x, y)
        ly = torch.where(eff_db < x[0], torch.zeros_like(ly), ly)                    # 1 below the curve
        hi = eff_db > x[-1]
        ly = torch.where(hi, y[-1] + sl * (eff_db - x[-1]), ly)
        return 10 ** ly.clamp(-7.0, 0.0)

    def _inv_tb(self, tbler: torch.Tensor, m: int) -> torch.Tensor:
        """AWGN-equivalent SNR [dB] of a TBLER on the TB curve (decreasing)."""
        x, y, sl = self.curves[m]["tbler"]
        ly = torch.log10(tbler.clamp(1e-7, 1.0))
        # interp on the decreasing curve: flip to increasing
        out = _interp(-ly, -y.flip(0), x.flip(0))
        lo = ly > y[0]                   # above the first point: at/below the curve start
        out = torch.where(lo, x[0].expand_as(out), out)
        hi = ly < y[-1]
        out = torch.where(hi, x[-1] + (ly - y[-1]) / sl, out)
        return out

    # ------------------------------------------------------------------ effective SINR
    def _eff_eesm(self, sinr_lin: torch.Tensor, beta: float) -> torch.Tensor:
        x = sinr_lin / beta
        mn = x.min(-1, keepdim=True).values
        v = beta * (mn[..., 0] - torch.log(torch.exp(-(x - mn)).mean(-1)))
        return 10 * torch.log10(v.clamp_min(1e-12))

    def _eff_miesm(self, sinr_db: torch.Tensor, a: float, qm: int) -> torch.Tensor:
        s, I = self.mi[qm]
        y = _interp(sinr_db - a, s, I).mean(-1)
        return _interp(y, I, s) + a         # I is increasing in s

    def _chunks(self, n: int, C: int) -> list[tuple[int, int]]:
        b = np.round(np.arange(C + 1) * n / C).astype(int)
        return [(int(b[c]), int(b[c + 1])) for c in range(C)]

    @torch.no_grad()
    def grids(self, sinr_lin: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """sinr_lin [M, n] linear per-RE (or per-subband) SINR in resource-grid order.
        Returns (tbler [M, K], sinr_eff_db [M, K]); sinr_eff_db = TB-level EESM effective SINR with
        cqi_beta (the CQI measurement model), tbler from the configured per-CB / per-TB mapping."""
        sinr_lin = sinr_lin.to(self.device, torch.float32)
        sinr_db = 10 * torch.log10(sinr_lin.clamp_min(1e-12))
        M, n = sinr_lin.shape
        tb_out, eff_out = [], []
        for m in self.mcs:
            p = self.params[m]
            C = self.curves[m]["ncb"] if self.model.startswith("cb_") else 1
            effs = []
            for lo, hi in self._chunks(n, C):
                if "eesm" in self.model:
                    effs.append(self._eff_eesm(sinr_lin[:, lo:hi], float(p["beta"])))
                else:
                    effs.append(self._eff_miesm(sinr_db[:, lo:hi], float(p["a"]), QM_OF_MCS_TABLE2[m]))
            eff = torch.stack(effs, -1)                                             # [M, C]
            if C == 1:
                tbler = self._bler(eff[:, 0], m, "tbler")
            else:
                cb = self._bler(eff, m, "cb_bler")
                tbler = 1 - torch.prod(1 - cb, -1)
            # Reported effective SINR (feeds the CQI report of the executed MCS, replay_env): the
            # standard TB-level EESM with the configured beta table, i.e. the same CQI measurement
            # model as run 1 and as the OLLA/ILLA internal PHY abstraction. It must be unsaturated:
            # the AWGN-equivalent SNR of the TBLER saturates ~1 dB above the MCS waterfall (run-2
            # preflight: OLLA SE 1.86 vs 3.57) and MIESM saturates once all REs reach MI = 1
            # (QPSK at >= 15 dB). EESM equals the SINR on a flat channel for every MCS.
            if self.cqi_beta is not None:
                eff_db = self._eff_eesm(sinr_lin, self.cqi_beta[m])
            elif C == 1:
                eff_db = eff[:, 0]
            else:
                raise ValueError("per-CB L2S models need cqi_beta for the reported effective SINR")
            tb_out.append(tbler)
            eff_out.append(eff_db)
        return (torch.stack(tb_out, 1).clamp(0, 1).cpu().numpy().astype(np.float32),
                torch.stack(eff_out, 1).cpu().numpy().astype(np.float32))
