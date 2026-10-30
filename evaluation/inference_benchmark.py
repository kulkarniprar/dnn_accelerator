"""
evaluation/inference_benchmark.py
===================================
Software-timing inference benchmark for the FP32 baseline CNN.

Measures
--------
* Batch latency (ms) with warm-up and CUDA synchronization.
* Throughput (images/s).
* Single-image latency (derived from batch latency / batch_size).

IMPORTANT: These are *software-timing* measurements on the host CPU or
CUDA device. They are NOT FPGA resource usage, FINN-compiled latency,
or any hardware performance metric. They serve only as a reference for
the floating-point software runtime.

The function uses torch.cuda.synchronize() when a CUDA device is
active, which is required for accurate GPU timing. CPU timing relies
on time.perf_counter() only.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)


def run_benchmark(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    warmup_iterations: int = 20,
    benchmark_iterations: int = 100,
) -> Dict[str, Any]:
    """Measure inference throughput and latency.

    Parameters
    ----------
    model:
        The model to benchmark.  Will be set to eval mode.
    loader:
        DataLoader used for benchmark images.
    device:
        Compute device. CUDA synchronization is applied when CUDA.
    warmup_iterations:
        Number of forward passes before timing begins.
    benchmark_iterations:
        Number of timed forward passes.

    Returns
    -------
    dict with timing statistics.
    """
    model.eval()
    is_cuda = device.type == "cuda"

    def _sync():
        if is_cuda:
            torch.cuda.synchronize(device)

    # Grab a fixed batch for all iterations
    batch_images, _ = next(iter(loader))
    batch_images = batch_images.to(device)
    batch_size = batch_images.size(0)

    # ---- Warm-up ----
    log.info("Warm-up: %d iterations …", warmup_iterations)
    with torch.inference_mode():
        for _ in range(warmup_iterations):
            _ = model(batch_images)
            _sync()

    # ---- Timed runs ----
    log.info("Benchmark: %d iterations …", benchmark_iterations)
    latencies_ms: list = []
    with torch.inference_mode():
        for _ in range(benchmark_iterations):
            _sync()
            t0 = time.perf_counter()
            _ = model(batch_images)
            _sync()
            latencies_ms.append((time.perf_counter() - t0) * 1e3)

    import numpy as np

    latencies = torch.tensor(latencies_ms)
    mean_ms = float(latencies.mean().item())
    std_ms = float(latencies.std().item())
    p50_ms = float(latencies.quantile(0.50).item())
    p95_ms = float(latencies.quantile(0.95).item())
    p99_ms = float(latencies.quantile(0.99).item())

    throughput_imgs_per_s = batch_size / (mean_ms / 1e3)
    single_img_ms = mean_ms / batch_size

    results = {
        "device": str(device),
        "batch_size": batch_size,
        "warmup_iterations": warmup_iterations,
        "benchmark_iterations": benchmark_iterations,
        "batch_latency_mean_ms": round(mean_ms, 3),
        "batch_latency_std_ms": round(std_ms, 3),
        "batch_latency_p50_ms": round(p50_ms, 3),
        "batch_latency_p95_ms": round(p95_ms, 3),
        "batch_latency_p99_ms": round(p99_ms, 3),
        "single_image_latency_ms": round(single_img_ms, 4),
        "throughput_images_per_s": round(throughput_imgs_per_s, 1),
        "timing_method": "time.perf_counter + torch.cuda.synchronize" if is_cuda else "time.perf_counter",
        "note": (
            "Software timing only. Not FPGA latency, FINN latency, "
            "or any hardware performance metric."
        ),
    }

    log.info(
        "Benchmark results: mean=%.2fms  std=%.2fms  "
        "throughput=%.1f imgs/s  single_img=%.3fms",
        mean_ms, std_ms, throughput_imgs_per_s, single_img_ms,
    )
    return results


def save_benchmark(results: Dict[str, Any], path: str | Path) -> None:
    """Save benchmark results to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info("Inference benchmark saved -> %s", path)
