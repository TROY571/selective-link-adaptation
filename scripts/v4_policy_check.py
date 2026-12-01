#!/usr/bin/env python
"""V4 validation of the proposer-free classical rows before use (docs/V4_classical_policies.md section 4; V4 log 2.12).

  1. --data <root>: 50 ID-train episodes (read-only): long-term BLER, SE and violation rate of OLLA, SALAD, SALAD-CQI
     and LTS over the post-warm-up steps; SALAD rows must sit within +-0.02 of the BLER target (exit 1 otherwise).
  2. the synthetic step test on the real BLER table (or the unit-test curves with --fake): SINR 5 -> 15 dB at step 300,
     no CQI, HARQ delay 1; steps to the oracle MCS for SALAD and a textbook OLLA (Delta_NACK = 1 dB, fixed report).
     SALAD must be faster (exit 1 otherwise).

  python scripts/v4_policy_check.py --data data/raw/m2_munich_v3s_final --out runs/v4/tests/policy_check
  python scripts/v4_policy_check.py --fake --out /tmp/pc           (local, no Sionna: step test only)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.proposer.classical import BlerTable, LTSPolicy, SALADPolicy, make_policy  # noqa: E402


class FakeLabeler:
    def __init__(self):
        self.cfg = types.SimpleNamespace(mcs_values=np.arange(2, 28), bler_target=0.1)
        self.c = np.linspace(-4.0, 26.0, 26)
        self._exact = True

    def exact_tbler(self, sinr_eff_db):
        return 1.0 / (1.0 + np.exp((np.asarray(sinr_eff_db, np.float64) - self.c[None, :]) / 0.3))

    def spectral_efficiency_nominal(self, num_re):
        return np.linspace(0.3, 7.4, 26)


class TextbookOLLA:
    """OLLA of SALAD's Algorithm 1 with a fixed SINR report: offset +Delta_ACK on ACK, -Delta_NACK on NACK, ILLA at tau."""

    name = "olla_textbook"

    def __init__(self, table, tau, report_db, d_nack=1.0):
        self.tb, self.tau, self.rep, self.dn = table, tau, report_db, d_nack
        self.da = tau / (1 - tau) * d_nack

    def reset(self, B):
        self.off = np.zeros(B)
        self.B = B

    def act(self, ctx):
        s = np.asarray(ctx["harq_known"])
        if (s >= 0).any():
            ack = ctx["harq_hist"][np.arange(self.B), np.clip(s, 0, None)]
            self.off = np.where(s >= 0, np.where(ack == 1, self.off + self.da, self.off - self.dn), self.off)
        est = self.rep + self.off
        col = self.tb.illa(est, np.full(self.B, self.tau))
        return (col + self.tb.mcs_min).astype(np.int32), est


def step_test(table, tau, seeds=20, steps=700, jump=300, lo=5.0, hi=15.0, delay=1):
    """Steps after the jump until the executed MCS equals the oracle MCS at the new SINR (mean over seeds)."""
    out = {}
    oracle = int(table.illa(np.array([hi]), np.array([tau]))[0]) + table.mcs_min
    for name, mk in (("salad", lambda: SALADPolicy(table, tau)), ("olla_textbook", lambda: TextbookOLLA(table, tau, lo))):
        first = []
        for sd in range(seeds):
            pol = mk()
            B = 1
            pol.reset(B)
            rng = np.random.default_rng(sd)
            u, ack = np.zeros((B, steps), np.int64), np.zeros((B, steps), np.int64)
            hit = None
            for t in range(steps):
                ctx = {"t": t, "harq_known": np.full(B, t - delay), "harq_hist": ack[:, :t], "u_exec_hist": u[:, :t],
                       "speed_kmh": np.zeros(B)}
                m, _ = pol.act(ctx)
                g = lo if t < jump else hi
                u[:, t] = m
                ack[:, t] = rng.random(B) >= table.bler(m - table.mcs_min, np.array([g]))
                if t >= jump and hit is None and int(m[0]) >= oracle:
                    hit = t - jump
            first.append(hit if hit is not None else steps)
        out[name] = {"steps_to_oracle_mean": float(np.mean(first)), "steps_to_oracle_max": float(np.max(first)), "oracle_mcs": oracle}
    return out


def data_test(root, n, device, out):
    import torch
    from src.eval.batched import subset_batch
    from src.eval.closed_loop import aggregate, episode_metrics, load_set, run
    from src.gate.gates import AlwaysGate
    from src.sim.episode_io import make_safe
    batch, info, grp = load_set(root, ["id"], ["train"])
    mask = np.zeros(batch.bler.shape[0], bool)
    mask[:n] = True
    batch, info = subset_batch(batch, info, mask)
    _, ol, lab = make_safe(info["labels_cfg"], info["baseline_cfg"], 1, device)
    rows = {}
    t0 = time.time()
    pol0 = make_policy("salad", ol, int(batch.num_re))
    r, lab = run(batch, info, pol0, AlwaysGate(False), 0.0, device)              # OLLA (the safe baseline executed)
    rows["olla"] = aggregate(episode_metrics(batch, info, r, lab, 128), np.ones(n, bool))
    for name in ("salad", "salad_cqi", "lts", "lts_v"):
        pol = make_policy(name, ol, int(batch.num_re))
        r, _ = run(batch, info, pol, AlwaysGate(True), 0.0, device)
        rows[name] = aggregate(episode_metrics(batch, info, r, lab, 128), np.ones(n, bool))
        rows[name]["mean_est_db"] = float(np.nanmean(r["ai_est_db"][:, 128:]))
        if name == "salad":
            rows[name]["probes"] = int(pol.probes)
    print(f"[v4pc] {n} ID-train episodes, {time.time() - t0:.0f}s")
    keys = ("se", "bler", "viol_exec", "trust_rate")
    print(f"{'policy':12s} " + " ".join(f"{k:>10s}" for k in keys))
    for g, m in rows.items():
        print(f"{g:12s} " + " ".join(f"{m[k]:10.4f}" for k in keys))
    tau = float(lab.bler_target)
    ok = all(abs(rows[g]["bler"] - tau) <= 0.02 for g in ("salad", "salad_cqi"))
    print(f"[v4pc] SALAD long-term BLER within +-0.02 of {tau}: {'ok' if ok else 'FAIL'}; LTS BLER {rows['lts']['bler']:.3f} (reported)")
    return rows, ol, int(batch.num_re), ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--fake", action="store_true", help="unit-test curves instead of the real BLER table (no Sionna)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res, ok = {}, True
    if args.fake:
        table, tau = BlerTable(FakeLabeler(), 13312), 0.1
    else:
        device = "cpu"
        rows, ol, num_re, ok = data_test(args.data, args.n, device, args.out)
        res["data"] = rows
        table, tau = BlerTable(ol, num_re), float(ol.cfg.bler_target)
    c, s = table.sigmoid_fit()
    res["sigmoid_fit"] = {"centre_db": c.round(3).tolist(), "scale_db": s.round(3).tolist()}
    st = step_test(table, tau)
    res["step_test"] = st
    faster = st["salad"]["steps_to_oracle_mean"] < st["olla_textbook"]["steps_to_oracle_mean"]
    print(f"[v4pc] step test 5 -> 15 dB: SALAD {st['salad']['steps_to_oracle_mean']:.1f} steps to the oracle MCS, "
          f"textbook OLLA {st['olla_textbook']['steps_to_oracle_mean']:.1f}: {'ok' if faster else 'FAIL'}")
    lts, lts_v = LTSPolicy(table, 3.5e9, 5e-3), LTSPolicy(table, 3.5e9, 5e-3, scale_step=False)
    res["lts_sigma_per_kmh"], res["lts_v_sigma_per_kmh"] = lts.sigma_per_kmh, lts_v.sigma_per_kmh
    print(f"[v4pc] LTS sigma per km/h: {lts.sigma_per_kmh:.3f} dB (lts), {lts_v.sigma_per_kmh:.3f} dB (lts_v); sigmoid scales clipped at 0.5 dB: {int((s <= 0.5).sum())} of {len(s)} MCS")
    json.dump(res, open(os.path.join(args.out, "policy_check.json"), "w", newline="\n"), indent=1, default=float)
    sys.exit(0 if ok and faster else 1)


if __name__ == "__main__":
    main()
