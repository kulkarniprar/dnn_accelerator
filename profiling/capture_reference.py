"""
profiling/capture_reference.py
================================
Capture floating-point reference outputs for each named layer from a
fixed, small batch of validation images.

Purpose
-------
These reference tensors allow later quantized-model candidates to be
compared against the FP32 baseline on a per-layer basis.  This module
only *captures* and *stores* the reference; it does not perform any
quantization or comparison.

Reference format
----------------
Each layer's output is saved as a PyTorch tensor file:
    reference_outputs/<layer_name>.pt

A manifest JSON file records:
    reference_outputs/manifest.json
    {
      "num_images": int,
      "image_indices": list[int],   # indices into the val dataset used
      "layers": {
          "<layer_name>": {
              "output_shape": [...],   # [N, C, H, W] or [N, F]
              "file": "<layer_name>.pt",
              "measurement_point": "post_linear_pre_relu"
          }
      }
    }

Comparison utilities (MSE, NMSE, MAE, MaxAE, cosine similarity) are
implemented at the bottom of this module and are reusable in later
quantization stages.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)

_TARGET_TYPES = (nn.Conv2d, nn.Linear)


# ---------------------------------------------------------------------------
# Hook-based reference capture
# ---------------------------------------------------------------------------

def capture_reference_outputs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: str | Path,
    max_images: int = 256,
) -> Dict[str, Any]:
    """Run the FP32 model on up to *max_images* validation images and save
    per-layer output tensors to *output_dir*.

    Parameters
    ----------
    model:
        Trained FP32 model.  Weights are NOT modified.
    loader:
        Validation DataLoader.
    device:
        Compute device.
    output_dir:
        Directory where ``.pt`` files and ``manifest.json`` are written.
    max_images:
        Maximum number of images to capture.

    Returns
    -------
    manifest dict (also written to ``manifest.json``).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()

    # Collect outputs in lists keyed by layer name
    captured: Dict[str, List[torch.Tensor]] = {}
    hooks = []

    def _make_hook(name: str) -> Callable:
        def hook(module, input, output):
            captured.setdefault(name, []).append(output.detach().cpu())
        return hook

    for name, module in model.named_modules():
        if isinstance(module, _TARGET_TYPES) and name:
            h = module.register_forward_hook(_make_hook(name))
            hooks.append(h)

    images_seen = 0
    image_indices: List[int] = []

    try:
        with torch.inference_mode():
            for batch_idx, (images, _) in enumerate(loader):
                remaining = max_images - images_seen
                if remaining <= 0:
                    break
                images = images[:remaining].to(device, non_blocking=True)
                _ = model(images)
                n = images.size(0)
                images_seen += n
                # Record dataset indices (approximate: by batch position)
                _bs = getattr(loader, "batch_size", None) or 1
                start = batch_idx * _bs
                image_indices.extend(range(start, start + n))
    finally:
        for h in hooks:
            h.remove()

    log.info("Reference outputs captured for %d images.", images_seen)

    # Concatenate and save
    manifest_layers: Dict[str, Any] = {}
    for name, tensors in captured.items():
        cat = torch.cat(tensors, dim=0)          # [N, ...]
        save_path = output_dir / f"{name.replace('.', '_')}.pt"
        torch.save(cat, save_path)
        manifest_layers[name] = {
            "output_shape": list(cat.shape),
            "file": save_path.name,
            "measurement_point": "post_linear_pre_relu",
        }
        log.debug("  %s -> %s  shape=%s", name, save_path.name, list(cat.shape))

    manifest = {
        "num_images": images_seen,
        "image_indices": image_indices[:images_seen],
        "layers": manifest_layers,
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log.info("Reference manifest saved -> %s", output_dir / "manifest.json")
    return manifest


# ---------------------------------------------------------------------------
# Comparison utilities (reusable in later quantization stages)
# ---------------------------------------------------------------------------

def load_reference(output_dir: str | Path, layer_name: str) -> torch.Tensor:
    """Load the saved reference tensor for a given layer."""
    output_dir = Path(output_dir)
    fname = layer_name.replace(".", "_") + ".pt"
    path = output_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"Reference not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def compare_outputs(
    reference: torch.Tensor,
    candidate: torch.Tensor,
) -> Dict[str, float]:
    """Compute error metrics between reference (FP32) and candidate outputs.

    Both tensors must have the same shape.

    Returns
    -------
    dict with keys:
        mse, nmse, mae, max_ae, cosine_similarity

    Definitions
    -----------
    * MSE  = mean((ref - cand)^2)
    * NMSE = MSE / mean(ref^2)  (normalized; undefined if ref is all-zero)
    * MAE  = mean(|ref - cand|)
    * MaxAE = max(|ref - cand|)
    * cosine_similarity = dot(ref, cand) / (||ref|| * ||cand||)
              averaged over the batch dimension.
    """
    if reference.shape != candidate.shape:
        raise ValueError(
            f"Shape mismatch: reference={reference.shape}, candidate={candidate.shape}"
        )
    ref = reference.float()
    cand = candidate.float()
    diff = ref - cand

    mse = float(diff.pow(2).mean().item())
    ref_power = float(ref.pow(2).mean().item())
    nmse = mse / ref_power if ref_power > 1e-12 else float("nan")
    mae = float(diff.abs().mean().item())
    max_ae = float(diff.abs().max().item())

    # Cosine similarity per sample, then average
    ref_flat = ref.flatten(1)   # [N, D]
    cand_flat = cand.flatten(1)
    dot = (ref_flat * cand_flat).sum(dim=1)           # [N]
    norm_ref = ref_flat.norm(dim=1).clamp(min=1e-12)
    norm_cand = cand_flat.norm(dim=1).clamp(min=1e-12)
    cos_sim = float((dot / (norm_ref * norm_cand)).mean().item())

    return {
        "mse": mse,
        "nmse": nmse,
        "mae": mae,
        "max_ae": max_ae,
        "cosine_similarity": cos_sim,
    }
