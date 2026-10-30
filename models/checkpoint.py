"""
models/checkpoint.py
====================
Checkpoint save/load utilities for the FP32 baseline training pipeline.

Checkpoint schema
-----------------
{
  "epoch":       int,               # completed epoch index (0-based)
  "model_state": OrderedDict,       # model.state_dict()
  "optim_state": dict,              # optimizer.state_dict()
  "sched_state": dict | None,       # scheduler.state_dict() if present
  "best_val_loss": float,           # best validation loss seen so far
  "config":      dict,              # resolved experiment configuration
  "rng_state":   {                  # RNG states for full reproducibility
      "cpu":   ByteTensor,
      "cuda":  list | None,
      "numpy": dict,
      "python": tuple,
  },
  "metrics": {                      # optional snapshot of last epoch metrics
      "train_loss": float,
      "val_loss":   float,
      "train_acc":  float,
      "val_acc":    float,
  },
}
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RNG state capture / restore
# ---------------------------------------------------------------------------

def _capture_rng_state() -> Dict[str, Any]:
    """Capture all relevant RNG states for later restoration."""
    state = {
        "cpu": torch.get_rng_state(),
        "numpy": np.random.get_state(),   # full 5-element tuple
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    else:
        state["cuda"] = None
    return state


def _restore_rng_state(state: Dict[str, Any]) -> None:
    """Restore RNG states from a previously captured snapshot."""
    torch.set_rng_state(state["cpu"])
    np.random.set_state(state["numpy"])   # accepts the full 5-element tuple
    random.setstate(state["python"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# ---------------------------------------------------------------------------
# SHA-256 hash of a checkpoint file
# ---------------------------------------------------------------------------

def checkpoint_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 digest of a saved checkpoint file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_checkpoint(
    *,
    path: str | Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None,
    best_val_loss: float = float("inf"),
    config: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, float]] = None,
    capture_rng: bool = True,
) -> str:
    """Serialize the full training state to *path*.

    Returns
    -------
    str
        Hex SHA-256 digest of the written file (for experiment metadata).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ckpt: Dict[str, Any] = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "sched_state": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": best_val_loss,
        "config": config or {},
        "metrics": metrics or {},
    }
    if capture_rng:
        ckpt["rng_state"] = _capture_rng_state()

    torch.save(ckpt, path)
    digest = checkpoint_sha256(path)
    log.info("Checkpoint saved -> %s  (sha256=%s)", path, digest[:12])
    return digest


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None,
    restore_rng: bool = False,
) -> Tuple[int, float, Dict[str, Any]]:
    """Load a checkpoint and restore model (and optionally optimizer/scheduler) states.

    Parameters
    ----------
    path:
        Path to the ``.pt`` checkpoint file.
    model:
        The model whose ``state_dict`` will be overwritten.
    optimizer:
        If provided, its state is restored from the checkpoint.
    scheduler:
        If provided, its state is restored from the checkpoint.
    device:
        Target device for loading tensors (uses current device if None).
    restore_rng:
        If True, also restore all RNG states.

    Returns
    -------
    (epoch, best_val_loss, metrics)
        The epoch that was completed, the best validation loss at that
        point, and the last-epoch metrics dictionary.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    map_loc = device if device is not None else "cpu"
    ckpt = torch.load(path, map_location=map_loc, weights_only=False)

    # Model weights
    model.load_state_dict(ckpt["model_state"])

    # Optimizer
    if optimizer is not None and "optim_state" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state"])
        # Move optimizer tensors to the correct device
        if device is not None:
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)

    # Scheduler
    if scheduler is not None and ckpt.get("sched_state") is not None:
        scheduler.load_state_dict(ckpt["sched_state"])

    # RNG states
    if restore_rng and "rng_state" in ckpt:
        _restore_rng_state(ckpt["rng_state"])

    epoch = ckpt.get("epoch", 0)
    best_val_loss = ckpt.get("best_val_loss", float("inf"))
    metrics = ckpt.get("metrics", {})

    log.info("Checkpoint loaded <- %s  (epoch=%d, best_val_loss=%.6f)", path, epoch, best_val_loss)
    return epoch, best_val_loss, metrics


# ---------------------------------------------------------------------------
# Convenience: load weights only (for evaluation / profiling)
# ---------------------------------------------------------------------------

def load_weights_only(
    path: str | Path,
    model: nn.Module,
    device: Optional[torch.device] = None,
) -> None:
    """Load only the model weights from a checkpoint.

    Leaves optimizer, scheduler, and RNG states untouched.
    Useful for evaluation and profiling passes that must not alter
    the training state.
    """
    path = Path(path)
    map_loc = device if device is not None else "cpu"
    ckpt = torch.load(path, map_location=map_loc, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    log.info("Weights loaded <- %s", path)
