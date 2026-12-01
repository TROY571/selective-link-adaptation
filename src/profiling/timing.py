"""Wall-clock latency and memory measurement (plan 8.3 "src/profiling timing.py"; M7 log 3.2-3.3).

Per-call times, not block means, because plan 10.2 asks for the median, 95th and 99th percentile of the forward
pass. On a CUDA device a call is timed with a pair of CUDA events recorded on the current stream (one synchronise
after the whole loop), and separately with the host clock around the call plus a synchronise per call (what a
caller waits for). On the CPU only the host clock applies. Warm-up calls come first (CUDA context, lazy
initialisation, allocator), as the PyTorch benchmark documentation and NVIDIA's profiling guidance require.
"""
from __future__ import annotations

import os
import time

try:
    import resource                     # Unix only (the server); absent on Windows
except ImportError:                     # pragma: no cover
    resource = None

import numpy as np
import torch


def quantiles(times_ms) -> dict:
    """median, p95, p99 and mean of per-call times [ms] (linear interpolation, numpy default)."""
    t = np.asarray(times_ms, np.float64)
    return {"median": float(np.percentile(t, 50)), "p95": float(np.percentile(t, 95)), "p99": float(np.percentile(t, 99)),
            "mean": float(t.mean()), "min": float(t.min()), "max": float(t.max()), "n": int(t.size)}


def time_calls(fn, n: int, device: str, warmup: int = 200) -> dict:
    """Times n calls of fn() after warmup untimed calls. Returns {'event': [ms] (CUDA only), 'wall': [ms]}.

    CUDA: loop 1 records one event pair per call and synchronises once at the end (GPU execution time of each call,
    no host sync inside the loop); loop 2 takes the host clock around each call with a synchronise after it (the
    time a caller waits, which includes launch overhead and the sync itself). CPU: loop 2 only."""
    cuda = str(device).startswith("cuda")
    for _ in range(warmup):
        fn()
    out = {}
    if cuda:
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
        for i in range(n):
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        out["event"] = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    wall = np.empty(n, np.float64)
    for i in range(n):
        t0 = time.perf_counter_ns()
        fn()
        if cuda:
            torch.cuda.synchronize()
        wall[i] = (time.perf_counter_ns() - t0) / 1e6
    out["wall"] = wall.tolist()
    return out


def param_count(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def state_dict_bytes(model: torch.nn.Module) -> int:
    """Bytes of the state dict (parameters and buffers). A tensor is counted once even when two keys share it (tied
    weights: same data pointer and shape). Distinct views of one storage, as cuDNN's flattened RNN weights on a CUDA
    device, are distinct tensors and all count, so the number is the same on the CPU and on the GPU."""
    seen, total = set(), 0
    for t in model.state_dict().values():
        key = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)
        if key in seen:
            continue
        seen.add(key)
        total += t.numel() * t.element_size()
    return int(total)


def rss_bytes() -> int:
    """Resident set size of this process (Linux /proc)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return -1


def peak_rss_bytes() -> int:
    """Maximum resident set size of this process so far (Linux: ru_maxrss in kB); -1 where unavailable."""
    if resource is None:
        return -1
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


class CudaPeak:
    """Peak tensor memory of a code block on a CUDA device (torch allocator; excludes the CUDA context)."""

    def __init__(self, device):
        self.device = device
        self.enabled = str(device).startswith("cuda") and torch.cuda.is_available()

    def __enter__(self):
        if self.enabled:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(self.device)
            self.baseline = int(torch.cuda.memory_allocated(self.device))
        else:
            self.baseline = 0
        return self

    def __exit__(self, *exc):
        if self.enabled:
            torch.cuda.synchronize()
            self.peak = int(torch.cuda.max_memory_allocated(self.device))
            self.reserved = int(torch.cuda.max_memory_reserved(self.device))
        else:
            self.peak = self.reserved = 0
        self.overhead = self.peak - self.baseline


def versions() -> dict:
    v = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
         "threads": torch.get_num_threads(), "pid": os.getpid()}
    if torch.cuda.is_available():
        v["gpu"] = torch.cuda.get_device_name(0)
        try:
            import subprocess
            v["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                         capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        except Exception:  # noqa: BLE001
            v["driver"] = "?"
    return v
