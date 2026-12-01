#!/usr/bin/env python
"""Execution identity of the evaluation (V5 log 72; presence of the checkpoints is not
execution verification). Re-evaluates one seed tag of the learned gates
(group h1) of one level from the stored checkpoints, with the registered settings, into a NEW folder, and compares the
result with the frozen evaluation files bit for bit. Read-only on everything the study wrote.

Steps (exit 1 if a step cannot be run as specified; a measured difference is a result, reported, exit 0):
  1. code: the evaluation code (scripts/v5_eval.py, eval_shift.py, eval_gates.py, src/) and the data configuration it
     reads (configs/data, data/processed) unchanged since the frozen tag's code_version (git diff --quiet); recorded as
     information only: the diff of v5_paths.py and configs/v5/study.yaml since then, the package versions and the GPU
     (the frozen meta.json records neither);
  2. checkpoints: every gate of the frozen tag (meta.json "gates": path and sha256) has that sha256 now, and the same as
     record D2 (runs/v5/gates/<L>/checkpoints.csv); the proposer's sha256 equals meta.json's;
  3. the stored behaviour roll-out: <out-root>/<L>/shared is a symlink to the frozen <eval_dir>/shared (v5_eval.py reads
     <dirname(out)>/shared when --out is given);
  4. scripts/v5_eval.py --level L --mode tag --group h1 --tag s<k> --max-copies <frozen> [--deterministic as frozen]
     --out <out-root>/<L>/s<k>, with the registered thread caps (2) and the caller's CUDA_VISIBLE_DEVICES;
  5. comparison with <eval_dir>/s<k>: episodes.npz (the same keys; every array the same dtype, shape and bytes),
     operating.csv and sweep.csv byte for byte, meta.json fields that do not depend on time or commit.
There is no shortened mode: v5_eval.py refuses an h1 tag that does not cover every episode of the shared roll-outs, so
the trial is a full tag as well. Writes <out-root>/<L>/identity_s<k>.json and prints "IDENTITY CHECK PASSED" or
"IDENTITY CHECK FAILED".
  python scripts/v5_identity_check.py --level L2 --tag s0 --out-root runs/v5/tests/identity
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import v5_paths  # noqa: E402

META_KEYS = ("level", "mode", "tag", "group", "alpha", "proposer", "proposer_sha256", "gates", "quantiles", "candidates",
             "brackets", "refine_rounds", "warmup", "bins", "behaviour", "max_copies", "deterministic", "root", "families",
             "episodes")
CODE_PATHS = ["scripts/v5_eval.py", "scripts/eval_shift.py", "scripts/eval_gates.py", "src", "configs/data", "data/processed"]
INFO_PATHS = ["scripts/v5_paths.py", "configs/v5/study.yaml"]


def environment():
    """Package versions and the GPU of this run, as information (the frozen meta.json records neither)."""
    import torch
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__, "pandas": pd.__version__}
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader",
                        "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True)
    env["gpu"] = q.stdout.strip() if q.returncode == 0 else f"nvidia-smi exit {q.returncode}"
    return env


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def same_array(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind in "OU":
        return bool(np.array_equal(a, b))
    return np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True)
    ap.add_argument("--tag", default="s0")
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args(argv)
    from src.utils.proc import set_title
    set_title(f"v5ident-{args.level}")
    m = v5_paths.load()
    ev = Path(m["levels"][args.level]["eval_dir"])
    frozen = ev / args.tag
    out = Path(args.out_root) / args.level / args.tag
    res = {"level": args.level, "tag": args.tag, "frozen": str(frozen), "out": str(out),
           "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    if out.exists():
        print(f"{out} exists -> refused (move it to the archive first)")
        return 1
    fm = json.load(open(frozen / "meta.json"))

    # 1. code
    cv = fm["code_version"]
    same_code = subprocess.run(["git", "diff", "--quiet", cv, "HEAD", "--", *CODE_PATHS], cwd=ROOT).returncode == 0
    res["code_version_frozen"], res["code_unchanged"] = cv, same_code
    res["head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if not same_code:
        print(f"the evaluation code changed since {cv} -> refused")
        return 1
    res["info_diff_stat"] = subprocess.run(["git", "diff", "--stat", cv, "HEAD", "--", *INFO_PATHS], cwd=ROOT,
                                           capture_output=True, text=True).stdout.strip()
    res["environment"] = environment()

    # 2. checkpoints: the frozen meta's sha256, now and in record D2
    d2 = pd.read_csv(ROOT / "runs" / "v5" / "gates" / args.level / "checkpoints.csv")
    d2 = dict(zip(d2.path, d2.sha256))
    bad = []
    for g, spec in fm["gates"].items():
        now = sha256(ROOT / spec["path"])
        if now != spec["sha256"] or d2.get(spec["path"]) != spec["sha256"]:
            bad.append(g)
    prop_now = sha256(ROOT / fm["proposer"])
    res["checkpoints"] = {"gates": len(fm["gates"]), "differ": bad, "proposer_sha256_equal": prop_now == fm["proposer_sha256"]}
    if bad or prop_now != fm["proposer_sha256"]:
        print(f"checkpoints differ from the frozen record: {bad}, proposer equal {prop_now == fm['proposer_sha256']} -> refused")
        return 1

    # 3. the stored behaviour roll-out, linked read-only
    shared = out.parent / "shared"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not os.path.lexists(shared):
        os.symlink(os.path.relpath(ev / "shared", out.parent), shared)
    if Path(os.path.realpath(shared)) != Path(os.path.realpath(ev / "shared")):
        print(f"{shared} does not point to the frozen shared folder -> refused")
        return 1

    # 4. the re-evaluation, with the registered settings
    cmd = [sys.executable, "scripts/v5_eval.py", "--level", args.level, "--mode", "tag", "--group", "h1", "--tag", args.tag,
           "--max-copies", str(fm["max_copies"]), "--out", str(out)] + (["--deterministic"] if fm["deterministic"] else [])
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
    res["command"] = " ".join(cmd)
    print(f"[identity {args.level} {args.tag}] code unchanged since {cv[:7]}; {len(fm['gates'])} checkpoints and the proposer "
          f"equal to the frozen record and D2; running: {res['command']}", flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    res["eval_exit"], res["eval_seconds"] = rc, round(time.time() - t0, 1)
    if rc != 0:
        print(f"the re-evaluation exited {rc} -> stop")
        json.dump(res, open(out.parent / f"identity_{args.tag}.json", "w"), indent=1)
        return 1

    # 5. comparison
    a, b = np.load(frozen / "episodes.npz"), np.load(out / "episodes.npz")
    ka, kb = set(a.files), set(b.files)
    diff_keys = sorted(k for k in ka & kb if not same_array(a[k], b[k]))
    files = {}
    for name in ("operating.csv", "sweep.csv"):
        files[name] = (frozen / name).read_bytes() == (out / name).read_bytes()
    om = json.load(open(out / "meta.json"))
    meta_diff = [k for k in META_KEYS if fm.get(k) != om.get(k)]
    res["comparison"] = {"arrays": len(ka), "arrays_new": len(kb), "missing": sorted(ka - kb)[:10], "extra": sorted(kb - ka)[:10],
                         "arrays_differ": diff_keys[:50], "n_arrays_differ": len(diff_keys), "files_equal": files,
                         "meta_fields_differ": meta_diff}
    ok = not (ka ^ kb) and not diff_keys and all(files.values()) and not meta_diff
    res["identical"], res["end"] = ok, time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(res, open(out.parent / f"identity_{args.tag}.json", "w"), indent=1)
    print(f"[identity {args.level} {args.tag}] {len(ka)} arrays compared, {len(diff_keys)} differ; operating.csv "
          f"{files['operating.csv']}, sweep.csv {files['sweep.csv']}; meta fields differing {meta_diff}")
    print(f"IDENTITY CHECK {'PASSED' if ok else 'FAILED'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
