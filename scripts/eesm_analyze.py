#!/usr/bin/env python
"""Offline analysis of the EESM diagnostic (scripts/eesm_diag.py): fit and compare link-to-system
mappings on the recorded per-code-block link-level outcomes, without new link simulation.

Models (effective SINR -> decoder AWGN curve -> TBLER):
  tb_eesm      one EESM effective SINR per transport block (Sionna PHYAbstraction), beta per MCS
  cb_eesm      EESM per code block over the REs of that code block (NR frequency-first mapping),
               CB BLER from the decoder's AWGN CB curve, TBLER = 1 - prod(1 - BLER_c)
  tb_miesm     MIESM per TB: eff = a * I^-1( mean I(sinr/a) ), BICM mutual information of the
               modulation (Gray QAM, Gauss-Hermite), one scale parameter a per MCS
  cb_miesm     MIESM per code block
  tb_eesm_disp tb_eesm with the residual mapping dispersion folded in: TBLER = E[awgn(eff + e)],
               e ~ N(mu, sigma^2) dB (calibrated expectation, (beta, mu, sigma) per MCS)
Fit criterion: mean squared TBLER error over informative points (as calibrate_eesm --fit-tbler).
Reported per model and MCS: calibration error per predicted-TBLER bin (gate 0.05), bias, RMSE,
and the error in dB (AWGN-equivalent SNR of the prediction minus that of the measurement).

  python scripts/eesm_analyze.py runs/eesm_diag_s11 --out runs/eesm_fit_v3            # fit
  python scripts/eesm_analyze.py runs/eesm_diag_s7 --params runs/eesm_fit_v3/params.json --out runs/eesm_verify_v3
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

MODELS = ["tb_eesm", "cb_eesm", "tb_miesm", "cb_miesm", "tb_eesm_disp"]


# ----------------------------------------------------------------------------- BICM MI tables
def gray_qam(m: int) -> np.ndarray:
    """Gray-labelled square QAM with 2^m points, unit average energy. Returns points [M] ordered by
    their label (label bits = index bits). m in {2, 4, 6, 8}."""
    k = m // 2
    n = 2 ** k
    pam = np.arange(n) * 2 - (n - 1)                     # -n+1 .. n-1
    gray = np.arange(n) ^ (np.arange(n) >> 1)            # natural index -> gray code
    pam_by_label = np.zeros(n)
    pam_by_label[gray] = pam                             # label g -> amplitude of index with gray(index)=g
    pts = np.zeros(2 ** m, complex)
    for lab in range(2 ** m):
        li, lq = lab >> k, lab & (n - 1)
        pts[lab] = pam_by_label[li] + 1j * pam_by_label[lq]
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def bicm_mi(m: int, snr_db: np.ndarray, gh: int = 16) -> np.ndarray:
    """BICM (bit-interleaved, parallel bit channels) mutual information per bit, in [0, 1],
    of Gray 2^m-QAM over AWGN at the given SNRs; Gauss-Hermite quadrature (gh x gh nodes)."""
    x = gray_qam(m)
    M = len(x)
    t, w = np.polynomial.hermite.hermgauss(gh)
    T1, T2 = np.meshgrid(t, t, indexing="ij")
    W = (w[:, None] * w[None, :]).ravel() / np.pi
    nodes = (T1 + 1j * T2).ravel()                       # [Q]
    labels = np.arange(M)
    out = np.zeros(len(snr_db))
    for s, g in enumerate(snr_db):
        n0 = 10 ** (-g / 10)
        sig = np.sqrt(n0 / 2)
        tot = 0.0
        for i in range(M):
            y = x[i] + np.sqrt(2) * sig * nodes          # [Q]
            d2 = np.abs(y[:, None] - x[None, :]) ** 2    # [Q, M]
            le = -d2 / n0
            lmax = le.max(1, keepdims=True)
            lse_all = lmax[:, 0] + np.log(np.exp(le - lmax).sum(1))
            for k in range(m):
                b = (labels[i] >> (m - 1 - k)) & 1
                sel = ((labels >> (m - 1 - k)) & 1) == b
                lse_b = lmax[:, 0] + np.log(np.exp(le[:, sel] - lmax).sum(1))
                tot += np.sum(W * (lse_all - lse_b)) / np.log(2)
        out[s] = max(0.0, m - tot / M) / m
    return out


def mi_table(cache: str) -> dict:
    if os.path.exists(cache):
        z = np.load(cache)
        return {int(k[2:]): (z["snr_db"], z[k]) for k in z.files if k.startswith("mi")}
    snr = np.arange(-20, 50.01, 0.5)   # smooth curve; 0.5 dB + linear interpolation is ample
    tab = {m: bicm_mi(m, snr) for m in (2, 4, 6, 8)}
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    np.savez(cache, snr_db=snr, **{f"mi{m}": v for m, v in tab.items()})
    return {m: (snr, v) for m, v in tab.items()}


# ----------------------------------------------------------------------------- mappings
def eesm_db(sinr_lin, beta):
    x = -sinr_lin / beta
    mx = x.max(-1, keepdims=True)
    return 10 * np.log10(np.maximum(-beta * (mx[..., 0] + np.log(np.exp(x - mx).mean(-1))), 1e-12))


def miesm_db(sinr_db, a, mi):
    """sinr_db [..., n] -> effective SINR dB; a = scale parameter (dB offset applied inside and outside)."""
    snr, I = mi
    y = np.interp(sinr_db - a, snr, I)                   # MI per RE at sinr/a
    ym = y.mean(-1)
    # invert the monotone MI curve
    return np.interp(ym, I, snr) + a


def per_cb(fn, sinr, bounds, *args):
    return np.stack([fn(sinr[..., bounds[c]:bounds[c + 1]], *args) for c in range(len(bounds) - 1)], -1)


def tb_from_cb(bler_cb):
    return 1 - np.prod(1 - bler_cb, -1)


class Curves:
    def __init__(self, z):
        self.g = z["awgn_snr_db"]
        self.tb = z["awgn_tb"]
        self.cb = z["awgn_cb"]

    def tbler(self, eff_db):
        return np.interp(eff_db, self.g, self.tb, left=1.0, right=0.0)

    def cbler(self, eff_db):
        return np.interp(eff_db, self.g, self.cb, left=1.0, right=0.0)

    def inv_tb(self, p):
        """AWGN-equivalent SNR of a TBLER value (curve decreasing)."""
        return np.interp(-np.asarray(p), -self.tb, self.g)


def predict(model, params, sinr_db, bounds, cur: Curves, mi):
    sinr_lin = 10 ** (sinr_db / 10)
    if model == "tb_eesm":
        return cur.tbler(eesm_db(sinr_lin, params["beta"]))
    if model == "cb_eesm":
        return tb_from_cb(cur.cbler(per_cb(eesm_db, sinr_lin, bounds, params["beta"])))
    if model == "tb_miesm":
        return cur.tbler(miesm_db(sinr_db, params["a"], mi))
    if model == "cb_miesm":
        return tb_from_cb(cur.cbler(per_cb(miesm_db, sinr_db, bounds, params["a"], mi)))
    if model == "tb_eesm_disp":
        eff = eesm_db(sinr_lin, params["beta"])
        t, w = np.polynomial.hermite.hermgauss(21)
        out = np.zeros_like(eff)
        for ti, wi in zip(t, w):
            out += wi / np.sqrt(np.pi) * cur.tbler(eff + params["mu"] + np.sqrt(2) * params["sigma"] * ti)
        return out
    raise ValueError(model)


# ----------------------------------------------------------------------------- statistics
def informative(pred, emp):
    return ((pred > 0.01) & (pred < 0.99)) | ((emp > 0.01) & (emp < 0.99))


def stats(pred, emp, cur: Curves):
    m = informative(pred, emp)
    d = (emp - pred)[m]
    bins = np.linspace(0, 1, 11)
    bi = np.clip(np.digitize(pred[m], bins) - 1, 0, 9)
    berr = [float(emp[m][bi == k].mean() - pred[m][bi == k].mean()) for k in range(10) if (bi == k).sum() >= 5]
    # dB domain: AWGN-equivalent SNR of prediction and measurement, where both are invertible
    mm = (pred > 0.02) & (pred < 0.98) & (emp > 0.02) & (emp < 0.98)
    e_db = cur.inv_tb(pred[mm]) - cur.inv_tb(emp[mm])
    return {"points": int(m.sum()), "max_bin_err": float(np.max(np.abs(berr))) if berr else np.nan,
            "n_bins": len(berr), "bias": float(d.mean()), "rmse": float(np.sqrt(np.mean(d ** 2))),
            "p95_abs_err": float(np.percentile(np.abs(d), 95)),
            "db_points": int(mm.sum()), "db_bias": float(e_db.mean()) if mm.sum() else np.nan,
            "db_rmse": float(np.sqrt(np.mean(e_db ** 2))) if mm.sum() else np.nan,
            "db_std": float(e_db.std()) if mm.sum() else np.nan,
            "db_p95": float(np.percentile(np.abs(e_db), 95)) if mm.sum() else np.nan}


def mse(pred, emp):
    m = informative(pred, emp)
    return float(np.mean((emp - pred)[m] ** 2))


def fit(model, z, cur, mi, beta0):
    sinr_db, emp, bounds = z["sinr_re_db"].astype(np.float32), z["err_tb"], z["cb_bounds"]
    if model in ("tb_eesm", "cb_eesm"):
        grid = beta0 * np.exp(np.linspace(np.log(0.25), np.log(4.0), 97))
        errs = [mse(predict(model, {"beta": b}, sinr_db, bounds, cur, mi), emp) for b in grid]
        return {"beta": float(grid[int(np.argmin(errs))])}
    if model in ("tb_miesm", "cb_miesm"):
        grid = np.linspace(-6, 6, 97)                   # scale a in dB
        errs = [mse(predict(model, {"a": a}, sinr_db, bounds, cur, mi), emp) for a in grid]
        return {"a": float(grid[int(np.argmin(errs))])}
    if model == "tb_eesm_disp":
        beta = fit("tb_eesm", z, cur, mi, beta0)["beta"]
        best = None
        for sg in np.arange(0.0, 1.21, 0.05):
            for mu in np.arange(-0.6, 0.61, 0.05):
                e = mse(predict(model, {"beta": beta, "mu": mu, "sigma": sg}, sinr_db, bounds, cur, mi), emp)
                if best is None or e < best[0]:
                    best = (e, mu, sg)
        return {"beta": beta, "mu": float(best[1]), "sigma": float(best[2])}
    raise ValueError(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("diag_dir")
    ap.add_argument("--params", default=None, help="fitted params.json (verification mode)")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mi-cache", default="data/processed/bicm_mi_gray_qam.npz")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    models = args.models.split(",")
    mi_tab = mi_table(args.mi_cache)
    params = json.load(open(args.params)) if args.params else {}
    rows, fitted = [], {}
    files = sorted(glob.glob(os.path.join(args.diag_dir, "diag_mcs*.npz")), key=lambda p: int(p.split("mcs")[-1][:-4]))
    for f in files:
        z = np.load(f)
        mcs = int(z["mcs"])
        cur = Curves(z)
        qm = {2: 2, 3: 2, 4: 2, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4, 10: 4, 11: 6, 12: 6, 13: 6, 14: 6, 15: 6, 16: 6, 17: 6,
              18: 6, 19: 6, 20: 8, 21: 8, 22: 8, 23: 8, 24: 8, 25: 8, 26: 8, 27: 8}[mcs]
        mi = mi_tab[qm]
        sinr_db, emp, bounds = z["sinr_re_db"].astype(np.float32), z["err_tb"], z["cb_bounds"]
        ncb = len(bounds) - 1
        # spread of the per-CB effective SINR inside a TB (does per-CB mapping matter at all?)
        eff_c = per_cb(eesm_db, 10 ** (sinr_db / 10), bounds, float(z["beta_cfg"]))
        cb_spread = float(np.mean(eff_c.max(-1) - eff_c.min(-1))) if ncb > 1 else 0.0
        for model in models:
            if args.params:
                p = params[str(mcs)][model]
            else:
                p = fit(model, z, cur, mi, float(z["beta_cfg"]))
                fitted.setdefault(str(mcs), {})[model] = p
            pred = predict(model, p, sinr_db, bounds, cur, mi)
            st = stats(pred, emp, cur)
            row = {"mcs": mcs, "model": model, "ncb": ncb, "qm": qm, "cb_eff_spread_db": round(cb_spread, 3),
                   **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}, **st}
            if model.startswith("cb_"):   # CB-level calibration (ncb x more points)
                fn, prm = (eesm_db, (p["beta"],)) if "eesm" in model else (miesm_db, (p["a"], mi))
                x = 10 ** (sinr_db / 10) if "eesm" in model else sinr_db
                pcb = cur.cbler(per_cb(fn, x, bounds, *prm))
                row["cb_level_max_bin_err"] = stats(pcb.reshape(-1), z["err_cb"].reshape(-1), cur)["max_bin_err"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "report.csv"), index=False)
    if not args.params:
        json.dump(fitted, open(os.path.join(args.out, "params.json"), "w"), indent=1)
    piv = df.pivot(index="mcs", columns="model", values="max_bin_err").round(3)
    piv_db = df.pivot(index="mcs", columns="model", values="db_rmse").round(3)
    print("\nmax |bin error| (gate 0.05):\n", piv.to_string())
    print("\nRMSE of the effective SINR [dB]:\n", piv_db.to_string())
    print("\nmean max bin err per model:", df.groupby("model").max_bin_err.mean().round(3).to_dict())
    print("worst max bin err per model:", df.groupby("model").max_bin_err.max().round(3).to_dict())
    print("mean dB RMSE per model:", df.groupby("model").db_rmse.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
