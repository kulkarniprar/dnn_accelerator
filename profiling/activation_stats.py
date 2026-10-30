"""
profiling/activation_stats.py
==============================
Collect per-layer activation statistics from the trained FP32 model
using forward hooks.

Measurement point convention
-----------------------------
Activations are measured at the OUTPUT of each Conv2d or Linear module,
which is AFTER the linear transformation but BEFORE the subsequent ReLU
(since ReLU is a separate nn.Module in SimpleCNN).

This convention is documented explicitly because:
  1. Activation quantizers in Brevitas may be inserted before or after
     non-linearities depending on QONNX graph structure.
  2. Ranges measured here in FP32 will NOT necessarily match ranges
     after quantization — they are baseline statistics only.

All hooks are removed after profiling; model weights are not modified.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

log = logging.getLogger(__name__)

_TARGET_TYPES = (nn.Conv2d, nn.Linear)


# ---------------------------------------------------------------------------
# Hook-based activation collector
# ---------------------------------------------------------------------------

class _ActivationCollector:
    """Attach forward hooks to target layers and accumulate output statistics."""

    def __init__(self, model: nn.Module, n_bins: int = 64):
        self._model = model
        self._n_bins = n_bins
        self._hooks: List[Any] = []
        self._buffers: Dict[str, List[np.ndarray]] = {}
        self._shapes: Dict[str, Optional[tuple]] = {}

    def _make_hook(self, name: str) -> Callable:
        def hook(module, input, output):
            arr = output.detach().cpu().float().numpy()
            self._buffers.setdefault(name, []).append(arr)
            self._shapes[name] = tuple(arr.shape[1:])  # exclude batch dim
        return hook

    def attach(self) -> None:
        """Register forward hooks on all target layers."""
        for name, module in self._model.named_modules():
            if isinstance(module, _TARGET_TYPES) and name:
                h = module.register_forward_hook(self._make_hook(name))
                self._hooks.append(h)
                self._buffers[name] = []
                self._shapes[name] = None
                log.debug("Hook attached: %s", name)

    def detach(self) -> None:
        """Remove all hooks (call after profiling is complete)."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        log.debug("All activation hooks removed.")

    def compute_stats(
        self,
        calibration_set_id: str = "unknown",
        n_samples: int = 0,
    ) -> List[Dict[str, Any]]:
        """Aggregate collected activations into per-layer statistics."""
        results = []
        for name, arrays in self._buffers.items():
            if not arrays:
                continue
            all_acts = np.concatenate([a.ravel() for a in arrays])
            abs_acts = np.abs(all_acts)
            hist_counts, hist_edges = np.histogram(all_acts, bins=self._n_bins)

            stats: Dict[str, Any] = {
                "layer_name": name,
                "measurement_point": "post_linear_pre_relu",
                "activation_shape_excl_batch": list(self._shapes.get(name) or []),
                "n_observed_samples": n_samples,
                "calibration_set_id": calibration_set_id,
                "min": float(all_acts.min()),
                "max": float(all_acts.max()),
                "mean": float(all_acts.mean()),
                "std": float(all_acts.std()),
                "abs_p50": float(np.percentile(abs_acts, 50)),
                "abs_p90": float(np.percentile(abs_acts, 90)),
                "abs_p99": float(np.percentile(abs_acts, 99)),
                "abs_p99_9": float(np.percentile(abs_acts, 99.9)),
                "frac_zero": float(np.mean(all_acts == 0.0)),
                "hist_counts": hist_counts.tolist(),
                "hist_edges": hist_edges.tolist(),
            }
            results.append(stats)
        return results


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def collect_activation_stats(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 1000,
    n_bins: int = 64,
    calibration_set_id: str = "train_subset",
) -> List[Dict[str, Any]]:
    """Run the FP32 model in eval mode over a calibration subset and collect
    per-layer activation statistics.

    Parameters
    ----------
    model:
        Trained FP32 model. Must NOT be modified (eval mode is enforced).
    loader:
        DataLoader yielding (images, labels) pairs.
    device:
        Compute device.
    max_samples:
        Maximum number of images to process. Stops after this limit.
    n_bins:
        Number of histogram bins.
    calibration_set_id:
        An identifier string recorded in the output to document which
        images were used for calibration.

    Returns
    -------
    List of per-layer statistics dicts.

    Notes
    -----
    * Model is set to eval mode; weights are not modified.
    * All hooks are removed on function exit (even if an exception occurs).
    * Activation ranges here are FP32 baseline values. They will change
      after quantization and should not be used directly as quantization ranges.
    """
    model.eval()
    collector = _ActivationCollector(model, n_bins=n_bins)
    collector.attach()

    samples_seen = 0
    try:
        with torch.inference_mode():
            for images, _ in tqdm(loader, desc="Calibration", leave=False):
                if samples_seen >= max_samples:
                    break
                images = images.to(device, non_blocking=True)
                _ = model(images)
                samples_seen += images.size(0)
    finally:
        collector.detach()

    log.info("Activation stats collected over %d images.", samples_seen)
    return collector.compute_stats(
        calibration_set_id=calibration_set_id,
        n_samples=samples_seen,
    )


# ---------------------------------------------------------------------------
# Artifact writers
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    "layer_name", "measurement_point", "activation_shape_excl_batch",
    "n_observed_samples", "calibration_set_id",
    "min", "max", "mean", "std",
    "abs_p50", "abs_p90", "abs_p99", "abs_p99_9",
    "frac_zero",
]


def save_activation_stats_csv(stats_list: List[Dict[str, Any]], path: str | Path) -> None:
    """Write activation statistics to CSV (histogram data excluded)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in stats_list:
            row_out = dict(row)
            row_out["activation_shape_excl_batch"] = str(row["activation_shape_excl_batch"])
            writer.writerow(row_out)
    log.info("Activation statistics CSV saved -> %s", path)


def save_activation_stats_json(stats_list: List[Dict[str, Any]], path: str | Path) -> None:
    """Write full activation statistics (including histograms) to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats_list, f, indent=2)
    log.info("Activation statistics JSON saved -> %s", path)
