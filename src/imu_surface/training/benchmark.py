"""In-process timing with explicit scope and hardware metadata."""

import os
import platform
import resource
import subprocess
from collections.abc import Callable, Sequence
from math import ceil
from pathlib import Path
from time import perf_counter_ns

from imu_surface.training.config import Benchmark

PROTOCOL = "in-process-v1"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def peak_rss_bytes() -> int:
    """Return the process lifetime RSS high-water mark on Linux and macOS."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == "Darwin" else peak * 1024


def cpu_model() -> str:
    if platform.system() == "Darwin":
        report = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        return report.stdout.strip() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def machine_profile() -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_model(),
        "logical_cpu_count": os.cpu_count(),
        "thread_environment": {key: os.environ.get(key) for key in THREAD_VARIABLES},
        "clock": "perf_counter_ns",
        "protocol": PROTOCOL,
        "fit_scope": "adapter.fit including fitted preprocessing and estimator",
        "inference_scope": "canonicalize indexed samples, predict probabilities and align classes",
        "feature_scope": "extract features from canonical windows without classifier prediction",
        "size_scope": "serialized adapter payload plus bundle.json",
        "rss_scope": "process lifetime through evaluation, before run artifact publication",
    }


def latency_statistics(samples_ns: Sequence[int], batch_size: int) -> dict:
    ordered = sorted(samples_ns)
    return {f"p{p}_ms": ordered[ceil(len(ordered) * p / 100) - 1] / 1e6 for p in (50, 95, 99)} | {
        "mean_ms_per_window": sum(ordered) / len(ordered) / batch_size / 1e6
    }


def measure_inference(call: Callable[[], object], config: Benchmark, samples: list[int]) -> None:
    for _ in range(config.warmup):
        call()
    for _ in range(config.repeats):
        start = perf_counter_ns()
        call()
        samples.append(perf_counter_ns() - start)
