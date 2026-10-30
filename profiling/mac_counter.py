"""
profiling/mac_counter.py
========================
Analytical MAC (multiply-accumulate) count estimator for CNN layers.

IMPORTANT: These are ANALYTICAL ESTIMATES derived from tensor dimensions.
They are NOT measured latency, throughput, FPGA resource usage, or
total end-to-end runtime.  Do not interpret them as performance predictions.

MAC formulas
------------
Conv2d (assuming output spatial dims H_out, W_out):
    MACs = C_out x C_in x K_h x K_w x H_out x W_out
    (where K_h, K_w = kernel height/width, bias excluded)

Linear:
    MACs = out_features x in_features
    (bias excluded)

For CIFAR-10 SimpleCNN at input [1, 3, 32, 32]:
    Conv1 (3->32, k=3, in=32x32, out=32x32):   32x3x3x3x32x32 = 884,736
    Conv2 (32->64, k=3, in=16x16, out=16x16):  64x32x3x3x16x16 = 4,718,592
    Conv3 (64->128, k=3, in=8x8, out=8x8):     128x64x3x3x8x8  = 4,718,592
    Conv4 (128->128, k=1, in=8x8, out=8x8):    128x128x1x1x8x8 = 1,048,576
    FC    (128->10):                            10x128           = 1,280
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MAC computation
# ---------------------------------------------------------------------------

def _conv2d_macs(module: nn.Conv2d, output_spatial: tuple) -> int:
    """Return estimated MACs for one Conv2d layer at the given output spatial dims."""
    C_out, C_in_group = module.weight.shape[0], module.weight.shape[1]
    K_h, K_w = module.weight.shape[2], module.weight.shape[3]
    H_out, W_out = output_spatial
    C_in = C_in_group * module.groups
    # MACs = C_out x (C_in/groups) x K_h x K_w x H_out x W_out
    # which equals C_out x C_in x K_h x K_w x H_out x W_out / groups
    # (standard definition, bias excluded)
    return int(C_out * C_in_group * K_h * K_w * H_out * W_out)


def _linear_macs(module: nn.Linear) -> int:
    """Return estimated MACs for a Linear layer (bias excluded)."""
    return int(module.out_features * module.in_features)


# ---------------------------------------------------------------------------
# Shape tracing (single image forward pass)
# ---------------------------------------------------------------------------

def _trace_output_shapes(
    model: nn.Module,
    device: torch.device,
    in_channels: int = 3,
    img_size: int = 32,
) -> Dict[str, tuple]:
    """Run a dummy image through the model and record output shapes per layer."""
    shapes: Dict[str, tuple] = {}
    hooks = []

    def _make_hook(name: str):
        def hook(module, input, output):
            shapes[name] = tuple(output.shape[1:])  # exclude batch dim
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)) and name:
            hooks.append(module.register_forward_hook(_make_hook(name)))

    dummy = torch.zeros(1, in_channels, img_size, img_size, device=device)
    model.eval()
    with torch.inference_mode():
        model(dummy)

    for h in hooks:
        h.remove()
    return shapes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def count_macs(
    model: nn.Module,
    device: torch.device,
    in_channels: int = 3,
    img_size: int = 32,
) -> List[Dict[str, Any]]:
    """Compute per-layer analytical MAC estimates.

    A single dummy forward pass is used only to determine output spatial
    dimensions; no training data is required.

    Returns
    -------
    list of dicts, one per Conv2d / Linear layer, with keys:
        layer_name, layer_type, weight_shape, num_params,
        output_shape, macs_per_image, is_analytical_estimate
    """
    output_shapes = _trace_output_shapes(model, device, in_channels, img_size)

    results: List[Dict[str, Any]] = []
    for name, module in model.named_modules():
        if not name:
            continue
        if isinstance(module, nn.Conv2d):
            out_shape = output_shapes.get(name)
            if out_shape is None:
                log.warning("No output shape found for %s; skipping MAC count.", name)
                continue
            H_out, W_out = out_shape[-2], out_shape[-1]
            macs = _conv2d_macs(module, (H_out, W_out))
            results.append({
                "layer_name": name,
                "layer_type": "Conv2d",
                "weight_shape": list(module.weight.shape),
                "num_params": int(module.weight.numel()),
                "output_shape": list(out_shape),
                "macs_per_image": macs,
                "is_analytical_estimate": True,
            })
        elif isinstance(module, nn.Linear):
            macs = _linear_macs(module)
            out_shape = output_shapes.get(name, ())
            results.append({
                "layer_name": name,
                "layer_type": "Linear",
                "weight_shape": list(module.weight.shape),
                "num_params": int(module.weight.numel()),
                "output_shape": list(out_shape),
                "macs_per_image": macs,
                "is_analytical_estimate": True,
            })

    total_macs = sum(r["macs_per_image"] for r in results)
    log.info("Total analytical MACs per image: %d", total_macs)
    for r in results:
        log.info(
            "  %s  MACs=%d  params=%d",
            r["layer_name"], r["macs_per_image"], r["num_params"],
        )
    return results


# ---------------------------------------------------------------------------
# Artifact writers
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    "layer_name", "layer_type", "weight_shape", "num_params",
    "output_shape", "macs_per_image", "is_analytical_estimate",
]


def save_mac_csv(mac_data: List[Dict[str, Any]], path: str | Path) -> None:
    """Write MAC estimates to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in mac_data:
            row_out = dict(row)
            row_out["weight_shape"] = str(row["weight_shape"])
            row_out["output_shape"] = str(row["output_shape"])
            writer.writerow(row_out)
    log.info("MAC estimates CSV saved -> %s", path)
