#!/usr/bin/env python
"""The proposer table on the test sets of the confirmatory study (plan amendment A2.2: "All 15 proposers per level are
rolled out on the test sets. This is descriptive: the selection uses validation data only."; V5 log 44-45). Nothing here chooses anything (plan 10.5), and no new random number is drawn: the intervals use record D3's
registered tile draws.

--mode rollout --level L<k>   (lab245, GPU, deterministic kernels) every M3 candidate of the level through the
    evaluation's own reference roll-out (scripts/v5_eval.py --mode shared): the same batch (every family's val and test
    episodes in load_set order), the same three lanes (always-safe, always-AI, oracle gate) in ONE run_lanes call (the
    same GEMM shapes, which makes check 4 exact), the same warm-up (128) and counts (COUNT_KEYS and loss_sum). Stored per
    candidate: the always-AI and always-safe counts -> <out>/<L>/<candidate>.npz. The oracle-gate lane is compared in
    check 4 and not stored (not a registered output).
    Checks; each stops the run with exit 1, and ROLLOUT_DONE is written only after all of them:
      1. every checkpoint's sha256 equals record D2 (runs/v5/m3/<L>/checkpoints.csv) (E11); the shared evaluation file
         and its meta.json equal their frozen sha256 (runs/v5/eval/SHA256_EVAL.csv); that meta.json names the selected
         candidate's sha256 and deterministic kernels;
      2. the episode ids, families and splits equal the shared evaluation file's, in its order;
      3. for every candidate, the always-safe lane equals the shared file's always_safe|op counts exactly, on every key
         that does not depend on the proposer. Excluded: fn, the count of steps at which the candidate's own proposal
         would have beaten OLLA (closed_loop.step_labels 'defer' uses the proposal even when nothing is trusted);
      4. for the selected candidate (rolled out first), the always-AI and oracle-gate lanes equal the shared file's
         always_ai|op and oracle_gate|op counts exactly, on every key (the registered roll-out reproduced bit for bit).
--mode table   (lab245, in the analysis's environment: the same venv and OMP/MKL/OPENBLAS/NUMEXPR threads 8, as
    runs/v5_analysis.sh) from the candidate files, record D3's tile draws (runs/v5/eval/<L>/records/draws.npz) and the
    analysis's own functions (scripts/v5_analysis.py: Ctx, bundle, ci): per candidate and test family the always-AI SE,
    Viol_trust, BLER, violation rate of the executed actions and trust rate, each with its two-sided 95 % tile-bootstrap
    interval, and the gain over OLLA computed inside each resample (A2.9); next to them the candidate's ID-val values of
    the selection (runs/v5/m3/<L>/sweep_summary.csv). Rows in record D2's order (lambda 10 ... 0.1, seeds 0-2).
    Checks; each stops the run with exit 1, and TABLE_DONE is written only after all of them:
      5. the selected candidates' rows equal the analysis's always_ai rows of main.csv exactly, and OLLA's rows its
         always_safe rows (SE, Viol_trust, BLER, violation rate, trust rate: point and interval);
      6. the candidates in meta.json equal record D2 (names, lambda, seeds, sha256; all 15 per level unless --partial),
         the selected one equals the selection record, and every candidate file equals the sha256 in meta.json;
      7. the test episodes equal record D3's draws (membership and order), D3's draws name the shared file's frozen
         sha256 among their inputs, and every test episode's tile equals record D1's.
Outputs (the manifest's proposer_table folder): <L>/<candidate>.npz, <L>/meta.json, <L>/ROLLOUT_DONE, proposers_test.csv,
TABLE_DONE.
  python scripts/v5_proposer_table.py --mode rollout --level L2
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 python scripts/v5_proposer_table.py --mode table
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COUNT_KEYS = ("n", "se_sum", "ack_sum", "trust", "viol_trust", "viol_exec", "tp", "fp", "fn", "se_oracle_sum")
OP_KEYS = COUNT_KEYS + ("loss_sum",)
SAFE_KEYS = tuple(k for k in OP_KEYS if k != "fn")          # check 3: the proposer-independent counts of the always-safe lane
WARM = 128
LEVELS = ("L2", "L1")
TABLE_METRICS = ("se", "viol_trust", "bler", "viol_exec", "trust_rate")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def stop(msg):
    print(f"[v5proptab] STOP: {msg}", flush=True)
    raise SystemExit(1)


def read_csv_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def candidates(level):
    """The M3 candidates of a level from record D2, in its row order: name, lam, seed, path, sha256."""
    rows = read_csv_rows(ROOT / f"runs/v5/m3/{level}/checkpoints.csv")
    if len(rows) != 15:
        stop(f"{level}: record D2 lists {len(rows)} proposers, A2.2 registers 15")
    return rows


def frozen_sha(path):
    for r in read_csv_rows(ROOT / "runs/v5/eval/SHA256_EVAL.csv"):
        if r["path"] == path:
            return r["sha256"]
    stop(f"{path} is not in runs/v5/eval/SHA256_EVAL.csv")


def manifest():
    import v5_paths
    return v5_paths, v5_paths.load(v5_paths.MANIFEST)


def rollout(args):
    if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"            # before the first CUDA call (deterministic cuBLAS)
    import torch
    import eval_shift as es
    from src.eval.batched import FixedLane, run_lanes
    from src.eval.closed_loop import episode_metrics, load_proposer, load_set
    from src.gate.gates import AlwaysGate
    from src.gate.oracle import OracleGate
    from src.sim.episode_io import make_safe
    from src.utils.proc import set_title
    torch.use_deterministic_algorithms(True)                        # as the evaluation (runs/v5_eval.sh passes --deterministic)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False

    L = args.level
    v5_paths, m = manifest()
    lv = m["levels"][L]
    root, fams = m["data"]["root"], list(m["data"]["families"])
    out = os.path.join(args.out or m["proposer_table"], L)
    if os.path.exists(os.path.join(out, "ROLLOUT_DONE")):
        stop(f"{out}/ROLLOUT_DONE exists: nothing is overwritten")
    os.makedirs(out, exist_ok=True)
    set_title(f"v5proptab-{L}")
    if not torch.cuda.is_available() and not args.allow_cpu:
        stop("no GPU: the reproduction of the evaluation (check 4) needs the evaluation's device")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    t0 = time.time()
    log = lambda s: print(f"[v5proptab {L}] {s} ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731

    # check 1: checkpoints, the frozen shared evaluation file and its meta.json
    cands = candidates(L)
    want = [c for c in args.candidates.split(",") if c] if args.candidates else [c["name"] for c in cands]
    by_name = {c["name"]: c for c in cands}
    if any(w not in by_name for w in want):
        stop(f"unknown candidates {[w for w in want if w not in by_name]}")
    for w in want:
        got = sha256(ROOT / by_name[w]["path"])
        if got != by_name[w]["sha256"]:
            stop(f"{w}: sha256 {got} differs from record D2 {by_name[w]['sha256']} (E11)")
    selected = os.path.basename(os.path.dirname(v5_paths.proposer(m, L)))
    if selected not in by_name:
        stop(f"the selected proposer {selected} is not in record D2")
    shp = os.path.join(lv["eval_dir"], "shared", "episodes.npz")
    shm = os.path.join(lv["eval_dir"], "shared", "meta.json")
    for p in (shp, shm):
        if sha256(p) != frozen_sha(p):
            stop(f"{p} differs from its frozen sha256")
    meta_sh = json.load(open(shm, encoding="utf-8"))
    if meta_sh.get("proposer_sha256") != by_name[selected]["sha256"] or meta_sh.get("deterministic") is not True:
        stop(f"{shm}: proposer_sha256 {meta_sh.get('proposer_sha256')} / deterministic {meta_sh.get('deterministic')} do not "
             f"match the selected candidate {selected} with deterministic kernels")
    if selected in want:                                             # check 4 first: a mismatch stops the run early
        want = [selected] + [w for w in want if w != selected]
    sh = np.load(shp)
    log(f"check 1 passed: {len(want)} checkpoints equal record D2; the shared file and its meta.json equal their frozen "
        f"sha256; selected {selected}")

    # check 2: the evaluation's batch, in its order
    batch, info, grp = load_set(root, fams, ("val", "test"))
    ids = np.array(info["episode_ids"])
    fam = np.array([g[0] for g in grp])
    split = np.array([g[1] for g in grp])
    if not (np.array_equal(ids, sh["episode_id"]) and np.array_equal(fam, sh["family"]) and np.array_equal(split, sh["split"])):
        stop("the loaded episodes differ from the shared evaluation file's (ids, families, splits or order)")
    _, _, lab0 = make_safe(info["labels_cfg"], info["baseline_cfg"], 1, device)
    log(f"check 2 passed: {len(ids)} episodes in the shared file's order; device {device}")

    gpu = {}
    if device.startswith("cuda"):
        gpu = {"gpu": torch.cuda.get_device_name(0), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "torch_cuda": torch.version.cuda}
    meta = {"level": L, "mode": "rollout", "manifest": v5_paths.MANIFEST, "root": root, "families": fams, "warm": WARM,
            "lanes": ["always_safe", "always_ai", "oracle_gate (compared in check 4, not stored)"], "deterministic": True,
            "device": device, **gpu, "torch": torch.__version__, "numpy": np.__version__,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "code_version": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "shared_file": shp, "shared_sha256": frozen_sha(shp), "shared_meta_sha256": frozen_sha(shm), "selected": selected,
            "check3_keys": list(SAFE_KEYS), "check3_excluded": {"fn": "depends on the candidate's proposal (step_labels 'defer')"},
            "candidates": [], "checks": {}}
    for w in want:
        c = by_name[w]
        prop = load_proposer(str(ROOT / c["path"]), int(info["labels_cfg"]["mcs_min"]), device)
        lanes = [FixedLane(AlwaysGate(False), "always_safe"), FixedLane(AlwaysGate(True), "always_ai"),
                 FixedLane(OracleGate(info["grids"]["loss"], lab0.mcs_min, lab0.margin), "oracle_gate")]
        res, lab_r = run_lanes(batch, info, prop, lanes, device)
        got = {}
        for ln, rr in zip(lanes, res):
            mm = episode_metrics(batch, info, rr[0], lab_r, WARM)
            for k in COUNT_KEYS:
                got[f"{ln.name}|{k}"] = np.asarray(mm[k], np.float64)
            got[f"{ln.name}|loss_sum"] = np.asarray(es.loss_sum(info, batch, rr[0], lab_r, WARM), np.float64)
        # check 3: OLLA's executed roll-out is the shared file's, for every candidate
        bad = [k for k in SAFE_KEYS if not np.array_equal(got[f"always_safe|{k}"], np.asarray(sh[f"always_safe|op|{k}"], np.float64))]
        if bad:
            stop(f"{w}: the always-safe lane differs from the shared file in {bad}")
        # check 4: the selected candidate reproduces the registered always-AI and oracle-gate roll-outs
        if w == selected:
            for g in ("always_ai", "oracle_gate"):
                diff = [k for k in OP_KEYS if not np.array_equal(got[f"{g}|{k}"], np.asarray(sh[f"{g}|op|{k}"], np.float64))]
                if diff:
                    n_ep = int(np.any(np.stack([got[f"{g}|{k}"] != np.asarray(sh[f"{g}|op|{k}"], np.float64) for k in OP_KEYS]), 0).sum())
                    stop(f"{w}: the {g} lane differs from the registered evaluation in {diff} ({n_ep} episodes)")
            meta["checks"]["4_selected_reproduces_evaluation"] = True
        store = {"episode_id": ids, "family": fam, "split": split,
                 **{k: v for k, v in got.items() if k.startswith(("always_ai|", "always_safe|"))}}
        np.savez_compressed(os.path.join(out, f"{w}.npz"), **store)
        meta["candidates"].append({"name": w, "lam": float(c["lam"]), "seed": int(c["seed"]), "sha256": c["sha256"],
                                   "selected": w == selected, "file": f"{w}.npz", "file_sha256": sha256(os.path.join(out, f"{w}.npz"))})
        log(f"{w} done (always-safe equals the shared file{'; always-AI and oracle gate reproduce the evaluation' if w == selected else ''})")
    meta["checks"].update({"1_checkpoints_shared_file_and_meta": True, "2_episode_order": True, "3_always_safe_every_candidate": True})
    if selected in want and "4_selected_reproduces_evaluation" not in meta["checks"]:
        stop("check 4 did not run")
    if device.startswith("cuda"):
        meta["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    meta["elapsed_s"] = round(time.time() - t0)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out, "ROLLOUT_DONE"), "w", encoding="utf-8").write(
        f"{len(want)} candidates; checks 1-4 passed; {meta['elapsed_s']} s\n")
    log(f"ROLLOUT DONE: {len(want)} candidates, checks 1-4 passed")
    return 0


def same(a, b):
    """Exact equality of two floats, NaN equal to NaN (an undefined value)."""
    a, b = float(a), float(b)
    return (np.isnan(a) and np.isnan(b)) or a == b


def table(args):
    import v5_analysis as va
    from src.eval import v5_stats as st
    v5_paths, m = manifest()
    out = args.out or m["proposer_table"]
    if os.path.exists(os.path.join(out, "TABLE_DONE")):
        stop(f"{out}/TABLE_DONE exists: nothing is overwritten")
    levels = [lv for lv in LEVELS if os.path.exists(os.path.join(out, lv, "ROLLOUT_DONE"))]
    if not levels or (not args.partial and levels != list(LEVELS)):
        stop(f"ROLLOUT_DONE missing for {[lv for lv in LEVELS if lv not in levels]} (--partial is for trials only)")
    d1 = pd.read_csv(ROOT / m["out"] / "data" / "episodes.csv")
    d1 = d1[d1.selected.astype(str).str.lower() == "true"].set_index("episode_id")
    rows, failures = [], []
    for L in levels:
        meta = json.load(open(os.path.join(out, L, "meta.json"), encoding="utf-8"))
        # check 6: the candidates are record D2's, the selected one the selection record's, the files unchanged
        d2 = {c["name"]: c for c in candidates(L)}
        names = [c["name"] for c in meta["candidates"]]
        if not args.partial and sorted(names) != sorted(d2):
            stop(f"{L}: meta.json lists {len(names)} candidates, record D2 15")
        selected = os.path.basename(os.path.dirname(v5_paths.proposer(m, L)))
        z = {}
        for c in meta["candidates"]:
            r = d2.get(c["name"])
            if r is None or float(r["lam"]) != c["lam"] or int(r["seed"]) != c["seed"] or r["sha256"] != c["sha256"]:
                stop(f"{L} {c['name']}: meta.json does not match record D2")
            if c["selected"] != (c["name"] == selected):
                stop(f"{L} {c['name']}: the selected flag does not match the selection record ({selected})")
            p = os.path.join(out, L, c["file"])
            if sha256(p) != c["file_sha256"]:
                stop(f"{p} differs from the sha256 in its meta.json")
            z[c["name"]] = (c, np.load(p))
        order = [n for n in d2 if n in z]                            # record D2's order: lambda 10 ... 0.1, seeds 0-2
        any_z = z[order[0]][1]
        ids, fam, split = any_z["episode_id"], any_z["family"], any_z["split"]
        for n in order:
            zz = z[n][1]
            if not (np.array_equal(zz["episode_id"], ids) and np.array_equal(zz["family"], fam) and np.array_equal(zz["split"], split)):
                stop(f"{L} {n}: episode order differs between candidate files")
        # check 7: record D3's draws, their inputs, record D1's tiles
        draws = np.load(ROOT / f"runs/v5/eval/{L}/records/draws.npz")
        boot = json.load(open(ROOT / f"runs/v5/eval/{L}/records/bootstrap.json", encoding="utf-8"))
        R = int(boot["resamples"])
        if boot["inputs_sha256"].get(meta["shared_file"]) != frozen_sha(meta["shared_file"]):
            stop(f"{L}: record D3's inputs do not name the frozen sha256 of {meta['shared_file']}")
        main = pd.read_csv(ROOT / m["out"] / "analysis" / L / "main.csv", float_precision="round_trip")
        sweep = pd.read_csv(ROOT / f"runs/v5/m3/{L}/sweep_summary.csv").query("family == 'id' and split == 'val'").set_index("name")
        safe_arr = {k: np.asarray(any_z[f"always_safe|{k}"], np.float64)[None, :] for k in OP_KEYS}
        C1 = np.ones((R + 1, 1))
        for f in boot["families"]:
            base = np.flatnonzero((fam == f) & (split == "test"))
            if not np.array_equal(ids[base].astype(str), draws[f"tile|{f}|episodes"]):
                stop(f"{L} {f}: the test episodes differ from record D3's draws (order or membership)")
            units = draws[f"tile|{f}|units"][draws[f"tile|{f}|unit_of_episode"]]
            unknown = [e for e in ids[base] if e not in d1.index]
            if unknown:
                stop(f"{L} {f}: {len(unknown)} test episodes are not selected episodes of record D1, e.g. {unknown[:3]}")
            want_units = np.array([f"{int(d1.loc[e, 'tile_x'])}_{int(d1.loc[e, 'tile_y'])}" for e in ids[base]])
            if not np.array_equal(units.astype(str), want_units):
                stop(f"{L} {f}: record D3's tile of a test episode differs from record D1's")
            ctx = va.Ctx(base, draws[f"tile|{f}|unit_of_episode"], draws[f"tile|{f}|counts"], draws[f"tile|{f}|units"])
            if ctx.W.shape[0] != R + 1:
                stop(f"{L} {f}: {ctx.W.shape[0] - 1} resamples in record D3, bootstrap.json says {R}")
            safe, _, _ = va.bundle(safe_arr, ctx, C1)
            ms = main[(main.family == f) & (main.gate == "always_safe")].iloc[0]
            for k in TABLE_METRICS:                                  # check 5b: OLLA equals the analysis's always_safe row
                lo, hi = va.ci(safe[k])
                if not (same(safe[k][0], ms[k]) and same(lo, ms[k + "_lo"]) and same(hi, ms[k + "_hi"])):
                    failures.append(f"{L} {f} always_safe {k}: {float(safe[k][0])!r} [{lo!r}, {hi!r}] vs main.csv "
                                    f"{ms[k]!r} [{ms[k + '_lo']!r}, {ms[k + '_hi']!r}]")
            for n in order:
                c, zz = z[n]
                arr = {k: np.asarray(zz[f"always_ai|{k}"], np.float64)[None, :] for k in OP_KEYS}
                vals, _, _ = va.bundle(arr, ctx, C1)
                r = {"level": L, "candidate": n, "lambda": c["lam"], "seed": c["seed"], "selected": c["selected"], "family": f}
                for k in TABLE_METRICS:
                    r[k] = float(vals[k][0])
                    r[k + "_lo"], r[k + "_hi"] = va.ci(vals[k])
                gain = st.ratio(vals["se"], safe["se"]) - 1.0        # inside each resample (A2.9)
                r["gain"] = float(gain[0])
                r["gain_lo"], r["gain_hi"] = va.ci(gain)
                sv = sweep.loc[n]
                r.update({"idval_se_ai": float(sv.se_ai), "idval_viol_ai": float(sv.viol_ai_exec), "idval_se_olla": float(sv.se_safe),
                          "idval_viol_olla": float(sv.viol_safe), "idval_viol_ratio": float(sv.viol_ai_exec / sv.viol_safe)})
                rows.append(r)
                if c["selected"]:                                     # check 5a: the registered always_ai row
                    ma = main[(main.family == f) & (main.gate == "always_ai")].iloc[0]
                    for k in TABLE_METRICS:
                        if not (same(r[k], ma[k]) and same(r[k + "_lo"], ma[k + "_lo"]) and same(r[k + "_hi"], ma[k + "_hi"])):
                            failures.append(f"{L} {f} {n} {k}: {r[k]!r} [{r[k + '_lo']!r}, {r[k + '_hi']!r}] vs main.csv "
                                            f"always_ai {ma[k]!r} [{ma[k + '_lo']!r}, {ma[k + '_hi']!r}]")
    if failures:
        for x in failures:
            print(f"[v5proptab] check 5 FAILED: {x}", flush=True)
        stop(f"check 5 failed ({len(failures)} values); no table written")
    df = pd.DataFrame(rows)
    df["_l"] = df.level.map({lv: i for i, lv in enumerate(LEVELS)})
    df["_f"] = df.family.map({f: i for i, f in enumerate(m["data"]["families"])})
    df = df.sort_values(["_l", "_f", "lambda", "seed"], ascending=[True, True, False, True], kind="stable").drop(columns=["_l", "_f"])
    df.to_csv(os.path.join(out, "proposers_test.csv"), index=False, lineterminator="\n")
    open(os.path.join(out, "TABLE_DONE"), "w", encoding="utf-8").write(
        f"levels {levels}; {len(rows)} rows; checks 5-7 passed; threads {os.environ.get('OMP_NUM_THREADS')}\n")
    print(f"[v5proptab] PROPOSER TABLE PASSED: levels {levels}; {len(rows)} rows; checks 5-7 passed (the selected candidates "
          "equal main.csv's always_ai rows, OLLA its always_safe rows; D1, D2 and D3 match)", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rollout", "table"], required=True)
    ap.add_argument("--level", choices=list(LEVELS), default=None, help="rollout: the proposer level")
    ap.add_argument("--candidates", default="", help="rollout, trials only: a comma list of candidates (default: all 15)")
    ap.add_argument("--out", default=None, help="trials and tests only (default: the manifest's proposer_table folder)")
    ap.add_argument("--partial", action="store_true", help="table, trials only: accept a missing level or candidates")
    ap.add_argument("--allow-cpu", action="store_true", help="tests only: run the roll-out without a GPU")
    args = ap.parse_args()
    if args.mode == "rollout":
        if args.level is None:
            stop("--level is required for the roll-out")
        return rollout(args)
    return table(args)


if __name__ == "__main__":
    sys.exit(main())
