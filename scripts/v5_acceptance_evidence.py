#!/usr/bin/env python
"""Evidence on the late completion of A2.1's replay check (V5 log 66).
A2.1: "a bit-exact replay of 30 episodes per family" and "A family is used only if ... the replay check passes". The
data stage replayed 30 episodes per validation pass in total; the registered 30 per family ran after the analysis
(V5 log 60). This script shows whether that order could have affected the data the study used. It only reads the data.

Part 1, checksums. Every selected episode of record D1 (runs/v5/data/episodes.csv, committed 2026-10-17 18:44 CEST,
before the first proposer training) is found in the final data folder under its family and split, and its size and
sha256 are compared with D1's, and it must be D1's generated file itself (the final folder holds hard links into the
generation folder; same inode). Each file's last-write time is recorded: D1's checksums were computed after the data
stage, so a last write before the first use extends the equality back to every earlier read. The final folder must
hold exactly these files (else exit 1).

Part 2, exact replay. The episodes of the committed per-family replay (runs/v5/data/replay_per_family/replay.csv, in
its order; the first --per-family of each family) are replayed with the set-up of scripts/validate_traces.py
replay_check, copied line for line (OLLA and the trend-ILLA placeholder re-run on the stored per-MCS grids, kappa = 0,
on cuda:0). Every stored roll-out field the replay recomputes is compared with the stored one bit for bit, after
casting the replay's value to the stored dtype (what storing did): u_safe, u_ai, u_executed, kappa, harq, se_realized,
cqi_report_db, olla_offset_db and features. For each field: the elements whose bytes differ, the elements whose values
differ (NaN equal to NaN) and the largest absolute difference. replay_check's own verdict (u_safe and HARQ equal,
features within np.allclose(atol=1e-4)) is recomputed for continuity. With all families and 30 per family the list
must equal the registered selection of scripts/v5_replay_per_family.py (else exit 1).

A measured difference is a result, never an error: exit 1 only if a part cannot run as specified.
Writes <out>/checksums.csv, <out>/replay_exact.csv, <out>/features_by_column.csv and <out>/summary.json, and prints
"ACCEPTANCE EVIDENCE DONE". Refuses an existing <out>.
  python scripts/v5_acceptance_evidence.py --out runs/v5/data/acceptance_evidence [--per-family 30] [--families id,mild]
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import v5_paths  # noqa: E402
from v5_replay_per_family import select  # noqa: E402  (the registered selection, unchanged)

D1 = ROOT / "runs" / "v5" / "data" / "episodes.csv"
REPLAYED = ROOT / "runs" / "v5" / "data" / "replay_per_family" / "replay.csv"
FIELDS = [("u_safe", "/baseline/u_safe"), ("u_ai", "/proposer/u_ai"), ("u_executed", "/rollout/u_executed"),
          ("kappa", "/rollout/kappa"), ("harq", "/rollout/harq"), ("se_realized", "/rollout/se_realized"),
          ("cqi_report_db", "/rollout/cqi_report_db"), ("olla_offset_db", "/baseline/olla_offset_db"),
          ("features", "/obs/features")]
REPLAY_PATHS = ["src/sim", "src/labels", "src/proposer", "src/phy", "src/io", "scripts/validate_traces.py"]


def sha256(path):
    """As scripts/v5_episode_manifest.py, which wrote D1's checksums."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def replay_one(f, device):
    """scripts/validate_traces.py replay_check's set-up for one episode, line for line; returns (replay, file)."""
    from src.io.hdf5_schema import read_episode
    from src.labels.oracle import OracleLabeler, LabelConfig
    from src.proposer.safe_wrappers import OLLABaseline, ILLAOnReport, TrendILLAProposer
    from src.sim.replay_env import EpisodeBatch, FeedbackConfig, ReplayRollout

    d = read_episode(f)
    a = d["attrs"]
    if "labels_cfg" in a:  # full label/PHY-abstraction config (BLER table, EESM beta, SNR grid)
        lab = LabelConfig(**json.loads(a["labels_cfg"]))
    else:
        lab = LabelConfig(mcs_table_index=int(a["mcs_table_index"]), mcs_category=int(a["mcs_category"]),
                          mcs_min=int(d["/oracle/grid/mcs"].min()), mcs_max=int(d["/oracle/grid/mcs"].max()),
                          bler_target=float(a["bler_target"]), lambda_bler=float(a["lambda_bler"]))
    ol = OracleLabeler(lab, device=device)
    fb = FeedbackConfig(**ast.literal_eval(d["/meta/feedback"]))
    b = EpisodeBatch(bler=d["/oracle/grid/bler"][None], sinr_eff_db=d["/oracle/grid/sinr_eff_db"][None],
                     se_nominal=d["/oracle/grid/se_nominal"], uniform=d["/env/uniform"][None],
                     cqi_noise_db=d["/env/cqi_noise_db"][None], num_re=int(a["num_re"]), mcs_min=lab.mcs_min,
                     speed_kmh=np.array([d["/meta/speed_kmh"]], np.float32),
                     family_id=np.array([d["/obs/features"][0, -1]], np.float32), fb=[fb])
    bc = json.loads(a.get("baseline_cfg", "{}"))
    pc = json.loads(a.get("proposer_cfg", "{}"))
    safe = OLLABaseline(ol.phy_abs, 1, lab.bler_target, lab.mcs_table_index, lab.mcs_category,
                        delta_up=float(bc.get("delta_up", 1.0)), offset_min=float(bc.get("offset_min", -20.0)),
                        offset_max=float(bc.get("offset_max", 20.0)), device=device)
    prop = TrendILLAProposer(ILLAOnReport(ol.phy_abs, lab.bler_target, lab.mcs_table_index, lab.mcs_category,
                                          device=device), window=fb.window,
                             optimism_db=float(pc.get("optimism_db", 0.0)),
                             max_extrapolation_db=float(pc.get("max_extrapolation_db", 3.0)))
    r = ReplayRollout(b, safe, prop, kappa_prob=0.0, device=device).run()
    return r, d


def compare(rv, sv):
    """The replay's value against the stored one, elementwise: bytes (after casting to the stored dtype) and values."""
    sv, rv = np.asarray(sv), np.asarray(rv)
    if rv.shape != sv.shape:
        return {"shape_ok": 0, "n": int(sv.size), "n_bytes_diff": -1, "n_value_diff": -1, "max_abs": float("nan")}, None
    rc = np.ascontiguousarray(rv.astype(sv.dtype))
    sc = np.ascontiguousarray(sv)
    w = sc.dtype.itemsize
    byte_diff = (rc.view(np.uint8).reshape(-1, w) != sc.view(np.uint8).reshape(-1, w)).any(1).reshape(sc.shape)
    if sc.dtype.kind == "f":
        value_diff = ~((rc == sc) | (np.isnan(rc) & np.isnan(sc)))
    else:
        value_diff = rc != sc
    a64, b64 = rv.astype(np.float64), sv.astype(np.float64)          # uncast values: a cast cannot hide a difference
    with np.errstate(invalid="ignore"):
        ad = np.abs(a64 - b64)
    ad[np.isnan(a64) & np.isnan(b64)] = 0.0                            # NaN against NaN: equal
    ad[np.isnan(a64) ^ np.isnan(b64)] = np.inf                         # NaN against a number: a difference
    ad[np.isinf(a64) & np.isinf(b64) & (a64 == b64)] = 0.0             # the same infinity: equal
    ad[np.isnan(ad)] = np.inf                                          # anything still undefined is a difference
    return {"shape_ok": 1, "n": int(sc.size), "n_bytes_diff": int(byte_diff.sum()), "n_value_diff": int(value_diff.sum()),
            "max_abs": float(ad.max()) if ad.size else 0.0}, (byte_diff, ad)


def identical(c):
    """Bit-identical: same shape, same bytes after the cast, same values, and no difference before the cast."""
    return c["shape_ok"] == 1 and c["n_bytes_diff"] == 0 and c["n_value_diff"] == 0 and c["max_abs"] == 0.0


def checksums(root, fams, threads):
    e = pd.read_csv(D1)
    sel = e[e.selected.astype(bool) & e.family.isin(fams)]
    paths = [os.path.join(root, r.family, r.split, os.path.basename(r.file)) for r in sel.itertuples()]
    on_disk = set()
    for fam in fams:
        on_disk |= set(glob.glob(os.path.join(root, fam, "*", "*.h5")))
    missing, extra = sorted(set(paths) - on_disk), sorted(on_disk - set(paths))
    if missing or extra:
        print(f"checksums: {len(missing)} D1 files missing, {len(extra)} files not in D1 under {root} -> refused "
              f"(first: {(missing or extra)[0]})")
        return None
    with ThreadPoolExecutor(threads) as ex:
        hashes = list(ex.map(sha256, paths))
    # the final folder holds hard links into the generation folder: the final file must be D1's generated file itself
    link = [int(os.path.exists(r.file) and os.stat(p).st_ino == os.stat(r.file).st_ino) for r, p in zip(sel.itertuples(), paths)]
    mtime = [time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.stat(p).st_mtime)) for p in paths]   # last write
    rows = [{"family": r.family, "split": r.split, "episode_id": r.episode_id, "same_inode_as_d1_file": k,
             "bytes_ok": int(os.path.getsize(p) == int(r.bytes)), "sha256_ok": int(h == r.sha256), "mtime": t}
            for r, p, h, k, t in zip(sel.itertuples(), paths, hashes, link, mtime)]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=30)
    ap.add_argument("--families", default="", help="comma-separated subset (the trial); default: every family")
    ap.add_argument("--threads", type=int, default=8, help="sha256 workers")
    args = ap.parse_args(argv)
    from src.utils.proc import set_title                     # the process name
    set_title("v5accept")
    m = v5_paths.load()
    root = m["data"]["root"]
    allf = list(m["data"]["families"])
    fams = [f for f in args.families.split(",") if f] or allf
    unknown = [f for f in fams if f not in allf]
    if unknown:
        print(f"unknown families {unknown}")
        return 1
    if os.path.exists(args.out):
        print(f"{args.out} exists -> refused (move it to the archive first)")
        return 1
    if not 1 <= args.per_family <= 30:
        print("--per-family must lie in 1..30 (the committed replay has 30 per family)")
        return 1

    reg = pd.read_csv(REPLAYED)                              # the registered replay, in its order
    picks = []
    for fam in fams:
        files = reg[reg.family == fam].file.tolist()
        if len(files) != 30:
            print(f"{fam}: {len(files)} episodes in {REPLAYED}, expected 30 -> refused")
            return 1
        picks += [(fam, os.path.join(root, x)) for x in files[:args.per_family]]
    if fams == allf and args.per_family == 30:               # the registered selection, recomputed
        again = []
        for fam in fams:
            pick, _ = select(sorted(glob.glob(os.path.join(root, fam, "*", "*.h5"))), 30)
            again += [(fam, p) for p in pick]
        if again != picks:
            print("the registered selection recomputed differs from the committed replay.csv -> refused")
            return 1

    import torch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"  # replay_check's own choice, recorded
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    try:
        import sionna
        sionna_v = getattr(sionna, "__version__", "")
    except Exception:  # noqa: BLE001
        sionna_v = ""
    # the check that would have run at acceptance is this one: the replay path is the generation commits' (record D1)
    gen_commits = sorted(pd.read_csv(D1).git_commit.astype(str).unique())
    code_same = {c: subprocess.run(["git", "diff", "--quiet", c, "HEAD", "--", *REPLAY_PATHS], cwd=ROOT).returncode == 0
                 for c in gen_commits}
    d1_commit = subprocess.run(["git", "log", "-1", "--format=%H %ci", "--", str(D1.relative_to(ROOT))],
                               capture_output=True, text=True, cwd=ROOT).stdout.strip()
    start = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"acceptance evidence: families {fams}, {args.per_family} replays per family, root {root}, device {device} "
          f"{gpu}, commit {commit}, start {start}", flush=True)
    print(f"CODE: the replay path ({' '.join(REPLAY_PATHS)}) unchanged since the generation commits: "
          f"{', '.join(f'{c[:7]} {code_same[c]}' for c in gen_commits)}; record D1 last committed {d1_commit}", flush=True)

    t0 = time.time()                                          # part 1
    rows = checksums(root, fams, args.threads)
    if rows is None:
        return 1
    t_sum = time.time() - t0
    os.makedirs(args.out)                                     # after every refusal, so a refusal leaves no folder
    with open(os.path.join(args.out, "checksums.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(r["bytes_ok"] and r["sha256_ok"] for r in rows)
    n_link = sum(r["same_inode_as_d1_file"] for r in rows)
    print(f"CHECKSUMS: {n_ok} of {len(rows)} files equal to D1 (size and sha256); {n_link} of {len(rows)} the same "
          f"file as D1's path (hard link); last written {max(r['mtime'] for r in rows)} {time.strftime('%Z')}; "
          f"{t_sum:.0f} s", flush=True)

    t1 = time.time()                                          # part 2
    out, ok_tol, fcol = [], 0, None
    for i, (fam, f) in enumerate(picks):
        r, d = replay_one(f, device)
        tol = bool(np.array_equal(r["u_safe"][0], d["/baseline/u_safe"]) and np.array_equal(r["harq"][0], d["/rollout/harq"])
                   and np.allclose(r["features"][0], d["/obs/features"], atol=1e-4))
        ok_tol += tol
        row = {"family": fam, "split": Path(f).parent.name, "file": os.path.relpath(f, root), "replay_check_verdict": int(tol)}
        for key, path in FIELDS:
            c, det = compare(r[key][0], d[path])
            row.update({f"{key}_{k}": v for k, v in c.items()})
            if key == "features" and det is not None:
                names = [x.decode() if isinstance(x, bytes) else str(x) for x in d["/obs/feature_names"]]
                if fcol is None:
                    fcol = {n: {"n": 0, "n_bytes_diff": 0, "max_abs": 0.0} for n in names}
                for j, n in enumerate(names):
                    fcol[n]["n"] += int(det[0].shape[0])
                    fcol[n]["n_bytes_diff"] += int(det[0][:, j].sum())
                    fcol[n]["max_abs"] = max(fcol[n]["max_abs"], float(det[1][:, j].max()))
        row["bit_identical"] = int(all(identical({x: row[f"{k}_{x}"] for x in ("shape_ok", "n_bytes_diff", "n_value_diff", "max_abs")})
                                       for k, _ in FIELDS))
        out.append(row)
        print(f"  {row['file']}: bit-identical {row['bit_identical']}, replay_check verdict {int(tol)}, "
              f"features: {row['features_n_bytes_diff']} elements differ, max |d| {row['features_max_abs']:.3g}", flush=True)
    t_rep = time.time() - t1
    with open(os.path.join(args.out, "replay_exact.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(args.out, "features_by_column.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["feature", "n", "n_bytes_diff", "max_abs"])
        for n, v in (fcol or {}).items():
            w.writerow([n, v["n"], v["n_bytes_diff"], repr(v["max_abs"])])
    n_bit = sum(r["bit_identical"] for r in out)
    per_field = {k: {"episodes_bit_identical": sum(identical({x: r[f"{k}_{x}"] for x in ("shape_ok", "n_bytes_diff", "n_value_diff", "max_abs")})
                                                   for r in out),
                     "elements_bytes_diff": sum(max(r[f"{k}_n_bytes_diff"], 0) for r in out),
                     "elements_value_diff": sum(max(r[f"{k}_n_value_diff"], 0) for r in out),
                     "max_abs": max(r[f"{k}_max_abs"] for r in out)} for k, _ in FIELDS}
    summary = {"purpose": "V5 log 66: could the late completion of A2.1's replay check have affected the data used?",
               "d1": str(D1.relative_to(ROOT)), "root": root, "families": fams, "per_family": args.per_family,
               "checksums": {"files": len(rows), "equal_to_d1": n_ok, "same_inode_as_d1_file": n_link,
                             "mtime_first": min(r["mtime"] for r in rows), "mtime_last": max(r["mtime"] for r in rows),
                             "timezone": time.strftime("%Z"), "seconds": round(t_sum, 1)},
               "replay": {"episodes": len(out), "bit_identical_all_fields": n_bit, "replay_check_verdict_true": ok_tol,
                          "fields": [k for k, _ in FIELDS], "per_field": per_field, "seconds": round(t_rep, 1),
                          "comparison": "replay value cast to the stored dtype, bytes compared; values with NaN equal NaN; "
                                        "and the uncast values equal (max_abs 0)"},
               "replay_code_paths": REPLAY_PATHS, "replay_code_unchanged_since_generation_commit": code_same,
               "d1_last_commit": d1_commit,
               "device": device, "gpu": gpu, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
               "torch": torch.__version__, "sionna": sionna_v, "numpy": np.__version__, "python": platform.python_version(),
               "host": platform.node(), "commit": commit, "start": start, "end": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
        fh.write("\n")
    print(f"EXACT REPLAY: {n_bit} of {len(out)} episodes bit-identical in all {len(FIELDS)} fields; replay_check verdict "
          f"true in {ok_tol} of {len(out)}; {t_rep:.0f} s")
    for k, v in per_field.items():
        print(f"  {k}: {v['episodes_bit_identical']} of {len(out)} episodes bit-identical, {v['elements_bytes_diff']} "
              f"elements differ, max |d| {v['max_abs']:.3g}")
    print("ACCEPTANCE EVIDENCE DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
