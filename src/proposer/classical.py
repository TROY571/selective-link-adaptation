"""Proposer-free classical link-adaptation policies (plan amendment A1.5; V4 log 2.9).

Two rows of every V4 table that use neither the AI proposer nor a gate: they run in the replay loop like always-AI
(the policy's MCS is executed at every step) and report SE, violation rate and BLER. Parameters are the papers'
published defaults, fixed here before the first run; nothing is tuned on any data.

SALADPolicy  Wiesmayr, Maggi, Cammerer, Aoudia, Hoydis, Keller, "Self-Adaptive Link Adaptation" (2025), Algorithm 2 in
             its CQI-agnostic form; defaults of Table III: eps = 1, rho = 0.25, T = 15, p_probe = 0.15,
             tau_probe = 0.999, k_E = 0.01; long-term target tau = the data set's BLER target; BLER values clipped to
             (0.01, 0.99) and the sigmoid scale s to (0.5, 10) dB (Section III-D). BLER(u, gamma) is the exact-CBS AWGN
             TBLER table of the labels (the same curves the OLLA / ILLA baseline and the oracle use); the sigmoid centre
             c(u) and scale s(u) are fitted to it (Eq. 10: 1 - BLER ~ sigmoid((gamma - c) / s)).
LTSPolicy    Saxena, Tullberg, Jaldén, "Reinforcement Learning for Efficient and Tuning-Free Link Adaptation",
             IEEE TWC 2022, Algorithm 1 with the fading extension (Section V-F): a discrete SINR PMF (1 dB bins,
             Table I), pessimistic inverse-transform sample (Eq. 10), throughput-maximising MCS (Eq. 6), Bayesian
             ACK/NACK update (Eq. 12-14) and Gaussian relaxation (Eq. 22). The relaxation std is the paper's value scaled
             to this scenario: sigma = 0.3 dB at 3 km/h, 2 GHz and 1 ms intervals (their Section VI-B: 0.3 at 3 km/h,
             3.0 at 30 km/h, i.e. linear in the Doppler), with the variance linear in the step length (Gaussian
             innovation of an autoregressive model, Eq. 22): sigma = 0.3 * (v / 3 km/h) * (f_c / 2 GHz) * sqrt(T / 1 ms).
             The speed is the episode's (the paper assumes a known normalised Doppler, Section VI-A).

Both policies are vectorised over the B episodes of a roll-out: act(ctx) -> (mcs [B], estimate_db [B]). The HARQ
feedback of step s = t - harq_delay arrives at step t (ctx["harq_known"], ctx["harq_hist"], ctx["u_exec_hist"]);
with the always-trust gate the executed MCS is the policy's own.
"""
from __future__ import annotations

import numpy as np


class BlerTable:
    """TBLER(u, gamma_db) of every candidate MCS on a fine SINR grid from the labels' exact-CBS AWGN curves."""

    def __init__(self, labeler, num_re: int, lo_db: float = -15.0, hi_db: float = 45.0, step_db: float = 0.05):
        if getattr(labeler, "_exact", None) is None:
            raise ValueError("the classical policies need labels.exact_tbler_table (the exact-CBS AWGN TBLER curves)")
        self.g0, self.dg = float(lo_db), float(step_db)
        self.grid = np.arange(lo_db, hi_db + 1e-9, step_db)
        K = len(labeler.cfg.mcs_values)
        self.table = labeler.exact_tbler(np.repeat(self.grid[:, None], K, 1)).astype(np.float64)   # [G, K]
        self.se_nominal = np.asarray(labeler.spectral_efficiency_nominal(num_re), np.float64)      # [K] bit/RE
        self.mcs_min, self.K = int(labeler.cfg.mcs_values[0]), K

    def index(self, gamma_db):
        return np.clip(np.rint((np.asarray(gamma_db, np.float64) - self.g0) / self.dg).astype(np.int64), 0, len(self.grid) - 1)

    def bler_all(self, gamma_db):
        """[B, K] TBLER of every MCS column at the per-episode SINR."""
        return self.table[self.index(gamma_db)]

    def bler(self, col, gamma_db):
        """[B] TBLER of the MCS column col[b] at gamma_db[b]."""
        return self.table[self.index(gamma_db), np.asarray(col, np.int64)]

    def sigmoid_fit(self, s_clip=(0.5, 10.0)):
        """(c [K], s [K]): 1 - BLER ~ sigmoid((gamma - c) / s). c = the 50 % point, s from the slope there (a logistic
        has slope 1 / (4 s) at its centre); s clipped as SALAD recommends (Section III-D)."""
        c, s = np.empty(self.K), np.empty(self.K)
        for k in range(self.K):
            p = 1.0 - self.table[:, k]
            i = int(np.argmax(p >= 0.5)) if (p >= 0.5).any() else len(p) - 1
            i = min(max(i, 1), len(p) - 2)
            c[k] = self.grid[i]
            slope = (p[i + 1] - p[i - 1]) / (2 * self.dg)
            s[k] = 1.0 / (4.0 * max(slope, 1e-6))
        return c, np.clip(s, *s_clip)

    def illa(self, gamma_db, target):
        """The largest MCS column whose TBLER at gamma_db is <= target (per episode), the lowest column otherwise."""
        ok = self.bler_all(gamma_db) <= np.asarray(target, np.float64)[:, None]
        anyok = ok.any(1)
        return np.where(anyok, self.K - 1 - np.argmax(ok[:, ::-1], 1), 0)


def _feedback(ctx):
    """(mask [B], ack [B], executed MCS column [B]) of the HARQ feedback arriving at this step (None before any)."""
    s = np.asarray(ctx["harq_known"])
    if (s < 0).all():
        return None
    B = len(s)
    si = np.clip(s, 0, None)
    hh, uh = ctx["harq_hist"], ctx["u_exec_hist"]
    ok = (s >= 0) & (si < hh.shape[1])
    ack = np.where(ok, hh[np.arange(B), np.clip(si, 0, max(hh.shape[1] - 1, 0))], 0).astype(np.int64) if hh.shape[1] else np.zeros(B, np.int64)
    u = np.where(ok, uh[np.arange(B), np.clip(si, 0, max(uh.shape[1] - 1, 0))], 0).astype(np.int64) if uh.shape[1] else np.zeros(B, np.int64)
    return ok, ack, u


class SALADPolicy:
    """cqi_offset=False: the CQI-agnostic form (the paper's primary). cqi_offset=True: the paper's remark (Section
    III-A): gamma is an offset added to the most recent CQI report (dB); the same update moves the offset."""
    PARAMS = dict(eps=1.0, rho=0.25, T=15, p_probe=0.15, tau_probe=0.999, k_e=0.01, bler_clip=(0.01, 0.99), s_clip=(0.5, 10.0))

    def __init__(self, table: BlerTable, tau: float, seed: int = 7, cqi_offset: bool = False, **params):
        self.tb, self.tau, self.seed, self.cqi = table, float(tau), int(seed), bool(cqi_offset)
        self.name = "salad_cqi" if cqi_offset else "salad"
        self.p = {**self.PARAMS, **params}
        self.c, self.s = table.sigmoid_fit(self.p["s_clip"])
        # gamma_0: "initialised arbitrarily" (Section III-A); the data-free conservative choice is the SINR at which
        # the lowest MCS meets the long-term target
        k0 = int(np.argmax(table.table[:, 0] <= tau))
        self.gamma0 = float(table.grid[k0])

    def reset(self, B):
        self.B = B
        self.gamma = np.full(B, 0.0 if self.cqi else self.gamma0)        # cqi form: offset 0 dB, like OLLA
        self.E = np.zeros(B)
        self.report = np.full(B, np.nan)
        T = self.p["T"]
        self.h_bler, self.h_nack, self.h_n, self.h_i = np.zeros((B, T)), np.zeros((B, T)), np.zeros(B, np.int64), 0
        self.rng = np.random.default_rng(self.seed)
        self.probes = 0

    def estimate(self):
        """The SINR estimate used for the BLER evaluation and the MCS: gamma, or the latest CQI report + gamma."""
        if not self.cqi:
            return self.gamma
        return np.where(np.isnan(self.report), self.gamma0, self.report) + self.gamma

    def act(self, ctx):
        p, tb = self.p, self.tb
        if self.cqi:
            rep = np.asarray(ctx["reports"])[:, -1]
            self.report = np.where(np.isnan(rep), self.report, rep)
        fb = _feedback(ctx)
        if fb is not None:                                                        # Algorithm 2 lines 4-10
            ok, ack, u = fb
            nack = 1.0 - ack
            col = u - tb.mcs_min
            bl = np.clip(tb.bler(col, self.estimate()), *p["bler_clip"])
            self.E = np.where(ok, self.E + self.tau - nack, self.E)               # line 6
            step = p["eps"] / self.s[col] * (bl - nack)                           # line 8 (Eq. 12)
            self.gamma = np.where(ok, self.gamma + step, self.gamma)
            j = self.h_i % p["T"]                                                 # ring buffer of the last T events
            self.h_bler[ok, j], self.h_nack[ok, j] = bl[ok], nack[ok]
            self.h_n = self.h_n + ok
            self.h_i += 1
        # lines 12-17: bias score S_t (Eq. 14) and its null variance (Eq. 17) over the last T feedback events
        tau_t = np.full(self.B, self.tau)
        full = self.h_n >= p["T"]
        if full.any():
            S = (self.h_bler - self.h_nack).mean(1)
            var = (self.h_bler * (1.0 - self.h_bler)).sum(1) / p["T"] ** 2
            under = full & (S / np.sqrt(np.maximum(var, 1e-12)) > p["rho"]) & (self.rng.random(self.B) < p["p_probe"])
            tau_t = np.where(under, p["tau_probe"], tau_t)
            self.probes += int(under.sum())
        tau_t = np.clip(tau_t + p["k_e"] * self.E, 0.0, 1.0)                      # line 18 (Eq. 19)
        est = self.estimate()
        col = tb.illa(est, tau_t)                                                 # line 19 (Eq. 13)
        return (col + tb.mcs_min).astype(np.int32), est.astype(np.float32)


class LTSPolicy:
    """scale_step=True ("lts"): the relaxation variance grows with the step length (Gaussian innovation per interval,
    Eq. 22). scale_step=False ("lts_v"): the paper's per-interval sigma taken as is, scaled by Doppler only — the
    second reading of the paper's rule, kept as its own row."""
    PARAMS = dict(bin_db=1.0, lo_db=-10.0, hi_db=40.0, sigma_ref_db=0.3, v_ref_kmh=3.0, fc_ref_hz=2e9, t_ref_s=1e-3)

    def __init__(self, table: BlerTable, carrier_hz: float, step_s: float, seed: int = 7, scale_step: bool = True, **params):
        self.tb, self.seed = table, int(seed)
        self.name = "lts" if scale_step else "lts_v"
        self.p = {**self.PARAMS, **params}
        self.theta = np.arange(self.p["lo_db"], self.p["hi_db"] + 1e-9, self.p["bin_db"])          # bin centres [G]
        self.mu = 1.0 - table.bler_all(self.theta)                                                  # ACK probability [G, K]
        self.r = table.se_nominal                                                                   # data rate per MCS [K]
        self.sigma_per_kmh = self.p["sigma_ref_db"] / self.p["v_ref_kmh"] * (carrier_hz / self.p["fc_ref_hz"])
        if scale_step:
            self.sigma_per_kmh *= np.sqrt(step_s / self.p["t_ref_s"])

    def reset(self, B):
        self.B, G = B, len(self.theta)
        self.pmf = np.full((B, G), 1.0 / G)                                       # uniform prior (no CQI, Section V-A)
        self.rng = np.random.default_rng(self.seed)
        self.sigma = None

    def _relax(self, speed_kmh):
        """Eq. 22: convolution with a discretised zero-mean Gaussian of std sigma(v), truncated at 4 sigma, renormalised."""
        if self.sigma is None:
            self.sigma = np.maximum(self.sigma_per_kmh * np.asarray(speed_kmh, np.float64), 1e-3)
            self.kern = {}
            for sg in np.unique(np.round(self.sigma, 3)):
                h = int(np.ceil(4 * sg / self.p["bin_db"]))
                x = np.arange(-h, h + 1) * self.p["bin_db"]
                k = np.exp(-0.5 * (x / sg) ** 2)
                self.kern[sg] = k / k.sum()
            self.sig_key = np.round(self.sigma, 3)
        out = np.empty_like(self.pmf)
        for sg, k in self.kern.items():
            rows = np.flatnonzero(self.sig_key == sg)
            if len(rows) == 0:
                continue
            h = (len(k) - 1) // 2
            padded = np.pad(self.pmf[rows], ((0, 0), (h, h)))
            out[rows] = np.stack([np.convolve(padded[i], k, mode="valid") for i in range(len(rows))]) if h > 0 else self.pmf[rows]
        self.pmf = out / np.maximum(out.sum(1, keepdims=True), 1e-300)

    def act(self, ctx):
        fb = _feedback(ctx)
        if fb is not None:                                                        # Algorithm 1 line 8: posterior (Eq. 14)
            ok, ack, u = fb
            col = u - self.tb.mcs_min
            lik = np.where(ack[:, None] == 1, self.mu[:, col].T, 1.0 - self.mu[:, col].T)       # [B, G]
            post = self.pmf * np.where(ok[:, None], lik, 1.0)
            self.pmf = post / np.maximum(post.sum(1, keepdims=True), 1e-300)
        self._relax(ctx["speed_kmh"])                                              # Eq. 22, every step
        cdf = np.cumsum(self.pmf, 1)
        u01 = self.rng.random(self.B)
        samp = self.theta[np.minimum((cdf < u01[:, None]).sum(1), len(self.theta) - 1)]          # ITS (Eq. 9)
        mean = (self.pmf * self.theta[None, :]).sum(1)
        est = np.minimum(samp, mean)                                              # pessimistic estimate (Eq. 10)
        gi = np.clip(np.rint((est - self.theta[0]) / self.p["bin_db"]).astype(np.int64), 0, len(self.theta) - 1)
        col = np.argmax(self.r[None, :] * self.mu[gi], 1)                         # Eq. 6: expected throughput
        return (col + self.tb.mcs_min).astype(np.int32), est.astype(np.float32)


def make_policy(name: str, labeler, num_re: int, carrier_hz: float = 3.5e9, step_s: float = 5e-3, seed: int = 7):
    """name in {salad, salad_cqi, lts, lts_v}; labeler = the OracleLabeler of the data set (src.sim.episode_io.make_safe)."""
    tb = BlerTable(labeler, num_re)
    if name in ("salad", "salad_cqi"):
        return SALADPolicy(tb, labeler.cfg.bler_target, seed=seed, cqi_offset=(name == "salad_cqi"))
    if name in ("lts", "lts_v"):
        return LTSPolicy(tb, carrier_hz, step_s, seed=seed, scale_step=(name == "lts"))
    raise ValueError(f"unknown classical policy {name!r} (salad, salad_cqi, lts, lts_v)")
