#!/usr/bin/env python
"""Run a job list on the GPUs of lab245 with a shared queue (V5 log section 11: efficiency of the v5 stages).

Every free slot takes the next unfinished job, so no GPU idles while jobs remain (the fixed per-GPU queues of the
development chains left GPUs idle at the end of a stage, V5 log section 10). A GPU runs at most --per-gpu jobs at
once, and a job starts only if the declared VRAM of the jobs already running there plus its own stays within
--budget-gb and the memory the GPU actually reports leaves room for it (other users' processes count). The peak memory
of every GPU is sampled and reported, as the server rule asks (peak VRAM below 32 GB per GPU).

Job file: one job per line, "<done file><TAB><bash command>". A job whose done file exists is skipped (resume-safe);
the command itself writes its done file (its final output), so an interrupted job simply runs again. Blank lines and
lines starting with # are ignored. The command runs from the repository root with CUDA_VISIBLE_DEVICES set to its GPU.

  python scripts/v5_jobs.py JOBS.txt --gpus 0,1,2 --per-gpu 5 --vram-gb 6 --log runs/v5/m3/jobs_log.csv
Exit 0: every job's done file exists at the end. Exit 1: some job failed or left no done file (listed).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jobs(path):
    jobs = []
    for ln in open(path, encoding="utf-8"):
        ln = ln.rstrip("\n")
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        done, cmd = ln.split("\t", 1)
        jobs.append((done.strip(), cmd))
    return jobs


def gpu_used_gb():
    """{gpu index: used GB} from nvidia-smi; {} if it cannot be read (then only the declared VRAM is used)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return {int(a): float(b) / 1024.0 for a, b in (x.split(",") for x in out.strip().splitlines() if x.strip())}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--per-gpu", type=int, required=True, help="at most this many jobs at once on one GPU")
    ap.add_argument("--vram-gb", type=float, required=True, help="declared peak VRAM of one job (measured, with a margin)")
    ap.add_argument("--budget-gb", type=float, default=30.0, help="never plan more than this per GPU (card: 32 GB)")
    ap.add_argument("--stagger-s", type=float, default=20.0, help="seconds between two starts on the same GPU")
    ap.add_argument("--log", required=True, help="CSV: one row per job (gpu, start, end, seconds, exit code, done file)")
    ap.add_argument("--poll-s", type=float, default=2.0)
    args = ap.parse_args()
    gpus = [int(g) for g in args.gpus.split(",") if g != ""]
    jobs = read_jobs(args.jobs)
    todo = [j for j in jobs if not os.path.exists(j[0])]
    print(f"[jobs] {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run on GPUs {gpus}, "
          f"<= {args.per_gpu} per GPU, {args.vram_gb} GB each, budget {args.budget_gb} GB", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    new_log = not os.path.exists(args.log)
    logf = open(args.log, "a", newline="", encoding="utf-8")
    w = csv.writer(logf)
    if new_log:
        w.writerow(["gpu", "start", "end", "seconds", "exit", "done_file", "command"])
    peak, stop = {g: 0.0 for g in gpus}, threading.Event()

    def sampler():
        while not stop.is_set():
            for g, u in gpu_used_gb().items():
                if g in peak:
                    peak[g] = max(peak[g], u)
            stop.wait(10)

    threading.Thread(target=sampler, daemon=True).start()
    running = {g: [] for g in gpus}          # gpu -> list of (Popen, done, cmd, t0)
    last_start = {g: 0.0 for g in gpus}
    failed, queue = [], list(todo)
    while queue or any(running.values()):
        for g in gpus:                        # reap finished jobs
            keep = []
            for p, done, cmd, t0 in running[g]:
                rc = p.poll()
                if rc is None:
                    keep.append((p, done, cmd, t0))
                    continue
                t1 = time.time()
                w.writerow([g, time.strftime("%F %T", time.localtime(t0)), time.strftime("%F %T", time.localtime(t1)),
                            round(t1 - t0), rc, done, cmd])
                logf.flush()
                if rc != 0 or not os.path.exists(done):
                    failed.append((done, rc))
                    print(f"[jobs] FAILED (exit {rc}, done file {'present' if os.path.exists(done) else 'missing'}): {done}", flush=True)
            running[g] = keep
        used = gpu_used_gb() if queue else {}
        for g in gpus:                        # start jobs where they fit
            if not queue:
                break
            n = len(running[g])
            if n >= args.per_gpu or (n + 1) * args.vram_gb > args.budget_gb:
                continue
            if time.time() - last_start[g] < args.stagger_s:
                continue
            if g in used and used[g] + args.vram_gb > args.budget_gb:
                continue                      # the card is fuller than planned (allocations still ramping, or other users)
            done, cmd = queue.pop(0)
            if os.path.exists(done):
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            p = subprocess.Popen(["bash", "-c", cmd], cwd=str(ROOT), env=env)
            running[g].append((p, done, cmd, time.time()))
            last_start[g] = time.time()
        time.sleep(args.poll_s)
    stop.set()
    logf.close()
    missing = [d for d, _ in jobs if not os.path.exists(d)]
    print(f"[jobs] finished: {len(jobs) - len(missing)} of {len(jobs)} done; {len(failed)} failed; peak VRAM per GPU (GB) "
          + ", ".join(f"{g}: {peak[g]:.1f}" for g in gpus), flush=True)
    for d in missing:
        print(f"[jobs] MISSING {d}", flush=True)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
