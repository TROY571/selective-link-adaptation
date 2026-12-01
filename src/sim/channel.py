"""Ray-traced per-slot channels and post-equalisation SINR (Sionna RT 2.2).

Follows the official Sionna SYS ``LinkAdaptation`` / ``SYS_Meets_RT`` tutorials:
one ``Receiver`` per future UE position (one per slot), a single ``PathSolver``
call for all of them, then ``Paths.cfr`` with
``sampling_frequency = 1/ofdm_symbol_duration`` and
``num_time_steps = num_ofdm_symbols`` so that intra-slot Doppler (receiver
velocity) is included.  Slot-to-slot evolution comes from re-traced geometry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .scenes import init_mitsuba, load_builtin_scene, ground_mask, rooftop_site, site_position


@dataclass
class RadioConfig:
    carrier_frequency_hz: float = 3.5e9
    subcarrier_spacing_hz: float = 30e3
    num_subcarriers: int = 1024
    num_ofdm_symbols: int = 13          # data symbols carried per slot (as in the tutorial)
    symbols_per_slot: int = 14          # NR numerology: 14 symbols per slot
    bs_power_dbm: float = 30.0
    noise_figure_db: float = 7.0
    temperature_k: float = 294.0
    num_bs_ant_rows: int = 1
    num_bs_ant_cols: int = 1
    num_ut_ant: int = 1
    bs_pattern: str = "tr38901"
    ut_pattern: str = "dipole"

    @property
    def slot_duration_s(self) -> float:
        return 1e-3 * 15e3 / self.subcarrier_spacing_hz

    @property
    def ofdm_symbol_duration_s(self) -> float:
        # includes the normal cyclic prefix on average
        return self.slot_duration_s / self.symbols_per_slot

    @property
    def noise_per_re_w(self) -> float:
        k_b = 1.380649e-23
        return k_b * self.temperature_k * self.subcarrier_spacing_hz * 10 ** (self.noise_figure_db / 10)

    @property
    def power_per_re_w(self) -> float:
        return 10 ** ((self.bs_power_dbm - 30) / 10) / self.num_subcarriers


@dataclass
class RTConfig:
    max_depth: int = 5
    samples_per_src: int = 1_000_000
    max_num_paths_per_src: int = 1_000_000
    los: bool = True
    specular_reflection: bool = True
    diffuse_reflection: bool = False
    refraction: bool = False
    diffraction: bool = False
    edge_diffraction: bool = False
    diffraction_lit_region: bool = True
    seed: int = 42
    max_rx_per_trace: int = 1024
    deterministic: bool = False  # True segfaults on the LLVM backend for large sample counts


class RTChannelSimulator:
    """Wraps a built-in Sionna RT scene with one BS and many receivers."""

    def __init__(self, scene_name: str, radio: RadioConfig, rt_cfg: RTConfig,
                 ground_ids=None, mask_cell_m: float = 2.0, device: str | None = None):
        init_mitsuba()
        from sionna.rt import PlanarArray, PathSolver

        self.radio, self.rt = radio, rt_cfg
        self.scene_name = scene_name
        self.scene = load_builtin_scene(scene_name, merge_shapes=True)
        self.scene.frequency = radio.carrier_frequency_hz
        self.scene.bandwidth = radio.num_subcarriers * radio.subcarrier_spacing_hz
        self.scene.tx_array = PlanarArray(num_rows=radio.num_bs_ant_rows, num_cols=radio.num_bs_ant_cols,
                                          pattern=radio.bs_pattern, polarization="V")
        self.scene.rx_array = PlanarArray(num_rows=1, num_cols=radio.num_ut_ant,
                                          pattern=radio.ut_pattern, polarization="V")
        self.grid = ground_mask(self.scene, cell=mask_cell_m, ground_ids=ground_ids)
        self.solver = PathSolver(deterministic=rt_cfg.deterministic)
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._bs_name = None
        from sionna.rt import subcarrier_frequencies
        self.frequencies = subcarrier_frequencies(radio.num_subcarriers, radio.subcarrier_spacing_hz)

    # ------------------------------------------------------------------ BS
    def set_sites(self, serving: dict, interferers: list[dict] | None = None):
        """One serving BS ("bs", tx index 0) + co-channel interfering BSs
        ("int0", "int1", ... tx indices 1..K). Each site: {xy, mast_height_m,
        look_at?, power_dbm?}. Serving BS power defaults to radio.bs_power_dbm."""
        from sionna.rt import Transmitter

        names = list(self.scene.transmitters.keys())
        if names:
            self.scene.remove(names)
        txs, pos_all, p_all = [], [], []
        for k, site in enumerate([serving] + list(interferers or [])):
            pos = site_position(self.scene, site)
            pw = float(site.get("power_dbm", self.radio.bs_power_dbm))
            kw = {"look_at": list(map(float, site["look_at"]))} if site.get("look_at") is not None else {}
            txs.append(Transmitter("bs" if k == 0 else f"int{k - 1}", position=pos.tolist(), power_dbm=pw, **kw))
            pos_all.append(pos)
            p_all.append(pw)
        self.scene.add(txs)  # insertion order == tx axis order of Paths
        assert list(self.scene.transmitters.keys())[0] == "bs"
        self.bs_pos = pos_all[0]
        self.int_pos = np.array(pos_all[1:], np.float32).reshape(-1, 3)
        self.tx_power_dbm = np.array(p_all, np.float32)
        return pos_all

    def set_bs(self, site_xy, mast_height_m: float = 3.0, look_at=None):
        return self.set_sites({"xy": site_xy, "mast_height_m": mast_height_m, "look_at": look_at})[0]

    # ------------------------------------------------------------------ RX
    def _set_receivers(self, positions: np.ndarray, velocities: np.ndarray | None):
        import drjit as dr
        import mitsuba as mi
        from sionna.rt import Receiver

        def opaque(t, x):
            # Receiver coordinates as opaque Dr.Jit variables (M2 log 18.8): as Python floats they become literals in
            # the kernel that assembles the endpoint arrays, so every call compiled new kernels (~4 of ~6 per call,
            # ~7 s per episode). Same float32 values, so the traced channels are unchanged.
            a = t(*(float(c) for c in x))
            dr.make_opaque(a)
            return a

        names = list(self.scene.receivers.keys())
        if names:
            self.scene.remove(names)
        rxs = []
        for i, p in enumerate(positions):
            v = None if velocities is None else opaque(mi.Vector3f, velocities[i])
            rxs.append(Receiver(f"ue{i}", position=opaque(mi.Point3f, p), velocity=v))
        self.scene.add(rxs)

    def _trace(self):
        r = self.rt
        return self.solver(self.scene, max_depth=r.max_depth, max_num_paths_per_src=r.max_num_paths_per_src,
                           samples_per_src=r.samples_per_src, los=r.los,
                           specular_reflection=r.specular_reflection,
                           diffuse_reflection=r.diffuse_reflection, refraction=r.refraction,
                           diffraction=r.diffraction, edge_diffraction=r.edge_diffraction,
                           diffraction_lit_region=r.diffraction_lit_region, seed=r.seed)

    def cfr(self, positions: np.ndarray, velocities: np.ndarray | None = None,
            num_time_steps: int | None = None, frequencies=None, int_weight: np.ndarray | None = None):
        """Channel frequency response for every position.

        Returns (h [M, num_ut_ant, num_bs_ant, T, F] complex64 torch on self.device
                 for the serving BS, aux dict with num_paths [M], los [M] bool and
                 int_gain [M, K, T, F] float32 torch = per-RE channel power gain of
                 each interfering BS summed over antennas / num_ut_ant (K may be 0)).
        If ``int_weight`` [M, K] (= activity x per-RE power of each interferer) is
        given, the interference is combined chunk-wise and aux holds instead
        int_re [M, T, F] (W per RE) and int_pg_db [M, K] -> memory O(M*T*F).
        """
        T = self.radio.num_ofdm_symbols if num_time_steps is None else num_time_steps
        freqs = self.frequencies if frequencies is None else frequencies
        hs, gi, npaths, los = [], [], [], []
        step = self.rt.max_rx_per_trace
        for s in range(0, len(positions), step):
            pos = positions[s:s + step]
            vel = None if velocities is None else velocities[s:s + step]
            self._set_receivers(pos, vel)
            paths = self._trace()
            h = self._cfr_chunked(paths, freqs, T)  # [rx, rx_ant, tx, tx_ant, T, F]
            hs.append(h[:, :, 0].clone())
            g = (h[:, :, 1:].abs() ** 2).sum(dim=(1, 3)) / h.shape[1]  # [rx, K, T, F]
            del h
            if int_weight is None:
                gi.append(g)
            else:
                w = torch.as_tensor(int_weight[s:s + step], dtype=torch.float32, device=self.device)  # [rx, K]
                gi.append(((w[:, :, None, None] * g).sum(1),
                           10 * torch.log10(g.mean(dim=(2, 3)).clamp_min(1e-30))))
            del g
            valid = np.array(paths.valid.numpy() if hasattr(paths.valid, "numpy") else paths.valid)
            valid = valid[:, :, 0].reshape(valid.shape[0], -1, valid.shape[-1]).any(1) if valid.ndim > 3 else valid[:, 0]  # serving tx
            npaths.append(valid.sum(-1))
            try:
                inter = np.array(paths.interactions.numpy())  # [D, rx, tx, P] (synthetic array)
                inter = inter.reshape(inter.shape[0], inter.shape[1], -1, inter.shape[-1])[:, :, 0]
                is_los = (inter == 0).all(0) & valid
                los.append(is_los.any(-1))
            except Exception:  # noqa: BLE001
                los.append(np.zeros(len(pos), dtype=bool))
            del paths
        h = torch.cat(hs, 0)
        aux = {"num_paths": np.concatenate(npaths).astype(np.int32), "los": np.concatenate(los).astype(bool)}
        if int_weight is None:
            aux["int_gain"] = torch.cat(gi, 0)
        else:
            aux["int_re"] = torch.cat([x[0] for x in gi], 0)
            aux["int_pg_db"] = torch.cat([x[1] for x in gi], 0).cpu().numpy()
        return h, aux

    def _cfr_chunked(self, paths, freqs, T):
        """Paths -> CFR without exceeding Dr.Jit's 2^32-entry limit.

        Equivalent to ``paths.cfr(frequencies, sampling_frequency=1/T_sym,
        num_time_steps=T, normalize_delays=True)`` but evaluated in PyTorch from
        ``paths.cir`` in receiver chunks:  H[f,t] = sum_p a_p(t) exp(-j 2 pi f tau_p).
        """
        a, tau = paths.cir(sampling_frequency=1.0 / self.radio.ofdm_symbol_duration_s, num_time_steps=T,
                           normalize_delays=True, out_type="torch")
        # a: [rx, rx_ant, tx, tx_ant, P, T] complex; tau: [rx, tx, P] or [rx, rx_ant, tx, tx_ant, P]
        a = a.to(self.device, torch.complex64)
        tau = tau.to(self.device, torch.float32)
        if tau.ndim == 3:
            tau = tau[:, None, :, None, :]
        tau = torch.where(tau < 0, torch.zeros_like(tau), tau)  # invalid paths have a = 0 anyway
        f = torch.as_tensor(np.array(freqs), dtype=torch.float32, device=self.device)
        R, RA, TX, TA, P, _ = a.shape
        F = f.numel()
        budget = int(8e7)  # complex elements per chunk of the phase tensor
        step = max(1, budget // max(1, RA * TX * TA * max(P, 1) * F))
        out = []
        for s0 in range(0, R, step):
            ph = torch.exp(-2j * np.pi * tau[s0:s0 + step, ..., None] * f)          # [r,ra|1,tx,ta|1,P,F]
            ph = ph.expand(-1, RA, -1, TA, -1, -1)
            out.append(torch.einsum("rbctpT,rbctpF->rbctTF", a[s0:s0 + step], ph))
        return torch.cat(out, 0) if out else torch.zeros((0, RA, TX, TA, T, F), dtype=torch.complex64, device=self.device)

    def radio_map_db(self, cell_size_m: float = 2.0, samples_per_tx: int = 10_000_000,
                     height_m: float = 1.5):
        """Official ``RadioMapSolver`` map (whole scene, horizontal plane at
        ``height_m``). Returns (cell_centers [ny,nx,3], pg_db [num_tx,ny,nx]) with
        tx 0 = serving BS, 1..K = interferers."""
        import mitsuba as mi
        from sionna.rt import RadioMapSolver

        names = list(self.scene.receivers.keys())
        if names:
            self.scene.remove(names)
        bb = self.scene.mi_scene.bbox()
        cx, cy = (bb.min[0] + bb.max[0]) / 2, (bb.min[1] + bb.max[1]) / 2
        r = self.rt
        rm = RadioMapSolver()(self.scene, center=mi.Point3f(cx, cy, height_m),
                              orientation=mi.Point3f(0, 0, 0),
                              size=mi.Point2f(bb.max[0] - bb.min[0], bb.max[1] - bb.min[1]),
                              cell_size=mi.Point2f(cell_size_m, cell_size_m), samples_per_tx=int(samples_per_tx),
                              max_depth=r.max_depth, los=r.los, specular_reflection=r.specular_reflection,
                              diffuse_reflection=r.diffuse_reflection, refraction=r.refraction,
                              diffraction=r.diffraction, edge_diffraction=r.edge_diffraction,
                              diffraction_lit_region=r.diffraction_lit_region, seed=r.seed)
        pg = np.array(rm.path_gain.numpy())
        centers = np.array(rm.cell_centers.numpy())
        with np.errstate(divide="ignore"):
            return centers, (10 * np.log10(pg)).astype(np.float32)

    def path_gain_db(self, positions: np.ndarray, num_freq: int = 64, per_tx: bool = False):
        """Wideband path gain (dB) at static positions (for start/route checks).
        per_tx=True -> (serving PG [M], interferer PG [M, K], num_paths [M])."""
        from sionna.rt import subcarrier_frequencies

        f = subcarrier_frequencies(num_freq, self.radio.num_subcarriers * self.radio.subcarrier_spacing_hz / num_freq)
        h, aux = self.cfr(positions, None, num_time_steps=1, frequencies=f)
        g = (h.abs() ** 2).mean(dim=(1, 2, 3, 4)).clamp_min(1e-30)
        pg = (10 * torch.log10(g)).cpu().numpy()
        if not per_tx:
            return pg
        gi = aux["int_gain"].mean(dim=(2, 3)).clamp_min(1e-30)
        return pg, (10 * torch.log10(gi)).cpu().numpy(), aux["num_paths"]


def post_eq_sinr(h: torch.Tensor, power_per_re_w: float, noise_per_re_w: torch.Tensor | float) -> torch.Tensor:
    """Per-RE post-equalisation SINR for single-stream downlink.

    h: [M, num_ut_ant, num_bs_ant, T, F]. For one stream the optimal
    (eigen-beamforming + MRC) gain is the largest squared singular value of the
    per-RE channel matrix; for SISO this is |h|^2 and coincides with the
    tutorial's RZFPrecodedChannel + LMMSEPostEqualizationSINR chain (see tests).
    noise_per_re_w: scalar, [M] or [M,T,F]/[M,1,1] (noise + interference per RE).
    Returns sinr [M, T, F] float32 (linear).
    """
    M, R, Tx = h.shape[:3]
    if R == 1 and Tx == 1:
        gain = h[:, 0, 0].abs() ** 2
    elif R == 1 or Tx == 1:
        gain = (h.abs() ** 2).sum(dim=(1, 2))
    else:
        hm = h.permute(0, 3, 4, 1, 2)  # [M,T,F,R,Tx]
        gain = torch.linalg.svdvals(hm)[..., 0] ** 2
    no = torch.as_tensor(noise_per_re_w, dtype=torch.float32, device=h.device)
    if no.ndim == 1:
        no = no[:, None, None]      # per slot; ndim 3 = per slot and RE (noise + interference)
    return (power_per_re_w * gain / no).to(torch.float32)
