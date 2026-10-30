"""
profiling/weight_stats.py
=========================
Collect per-layer weight statistics from a trained FP32 model.

For each named convolutional or linear layer, reports:
  * Shape and total parameter count
  * Min, max, mean, std of the weight tensor
  * Absolute-value percentiles: 50, 90, 99, 99.9
  * Fraction of exactly-zero weights
  * Histogram data (bin edges and counts)

This module operates on model.state_dict() without modifying weights
or running any forward pass.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)

_TARGET_TYPES = (nn.Conv2d, nn.Linear)


# ---------------------------------------------------------------------------
# Per-layer statistics
# ---------------------------------------------------------------------------

def _layer_weight_stats(name: str, layer: nn.Module, n_bins: int = 64) -> Dict[str, Any]:
    """Compute weight statistics for a single layer."""
    w = layer.weight.detach().cpu().float().numpy().ravel()
    abs_w = np.abs(w)

    hist_counts, hist_edges = np.histogram(w, bins=n_bins)

    stats: Dict[str, Any] = {
        "layer_name": name,
        "layer_type": type(layer).__name__,
        "weight_shape": list(layer.weight.shape),
        "num_params": int(w.size),
        "min": float(w.min()),
        "max": float(w.max()),
        "mean": float(w.mean()),
        "std": float(w.std()),
        "abs_p50": float(np.percentile(abs_w, 50)),
        "abs_p90": float(np.percentile(abs_w, 90)),
        "abs_p99": float(np.percentile(abs_w, 99)),
        "abs_p99_9": float(np.percentile(abs_w, 99.9)),
        "frac_zero": float(np.mean(w == 0.0)),
        "hist_counts": hist_counts.tolist(),
        "hist_edges": hist_edges.tolist(),
    }

    # Bias (optional)
    if layer.bias is not None:
        b = layer.bias.detach().cpu().float().numpy().ravel()
        stats["bias_mean"] = float(b.mean())
        stats["bias_std"] = float(b.std())

    return stats


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def collect_weight_stats(
    model: nn.Module,
    n_bins: int = 64,
) -> List[Dict[str, Any]]:
    """Return a list of per-layer weight statistics dicts.

    Only Conv2d and Linear layers are profiled.
    Model weights are NOT modified.

    Parameters
    ----------
    model:
        The trained FP32 model.
    n_bins:
        Number of histogram bins.
    """
    results = []
    for name, module in model.named_modules():
        if isinstance(module, _TARGET_TYPES) and name:
            stats = _layer_weight_stats(name, module, n_bins=n_bins)
            results.append(stats)
            log.debug(
                "%s  shape=%s  min=%.4f  max=%.4f  std=%.4f  zeros=%.4f",
                name, stats["weight_shape"], stats["min"], stats["max"],
                stats["std"], stats["frac_zero"],
            )
    return results


# ---------------------------------------------------------------------------
# Artifact writers
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    "layer_name", "layer_type", "weight_shape", "num_params",
    "min", "max", "mean", "std",
    "abs_p50", "abs_p90", "abs_p99", "abs_p99_9",
    "frac_zero", "bias_mean", "bias_std",
]


def save_weight_stats_csv(stats_list: List[Dict[str, Any]], path: str | Path) -> None:
    """Write weight statistics to CSV (histogram data excluded for readability)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in stats_list:
            # Stringify shape for CSV
            row_out = dict(row)
            row_out["weight_shape"] = str(row["weight_shape"])
            writer.writerow(row_out)
    log.info("Weight statistics CSV saved -> %s", path)


def save_weight_stats_json(stats_list: List[Dict[str, Any]], path: str | Path) -> None:
    """Write full weight statistics (including histograms) to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats_list, f, indent=2)
    log.info("Weight statistics JSON saved -> %s", path)
