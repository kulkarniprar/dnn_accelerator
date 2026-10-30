"""
training/engine.py
==================
Core per-epoch train and evaluate functions.

Design notes
------------
* ``train_one_epoch`` calls model.train() once at entry and does NOT
  call model.eval(). The caller is responsible for mode switching.
* ``evaluate`` calls model.eval() and wraps all inference in
  torch.inference_mode() so gradients are never computed.
* Loss is accumulated as a weighted sum across batches
  (∑ loss_i * n_i / N_total) to handle the last partial batch correctly.
* Accuracy is accumulated as a simple integer correct-count.
* No test data is ever passed through ``train_one_epoch``.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    grad_clip_norm: Optional[float] = None,
    show_progress: bool = True,
) -> Dict[str, float]:
    """Run one full training epoch.

    Parameters
    ----------
    model:
        The model to train.  *Must already be in train mode.*
    loader:
        DataLoader for the training split.
    criterion:
        Loss function (CrossEntropyLoss).
    optimizer:
        Parameter optimizer.
    device:
        Compute device.
    epoch:
        Current epoch index (0-based, for display).
    grad_clip_norm:
        If set, clips parameter gradients to this L2 norm.
    show_progress:
        Whether to display a tqdm progress bar.

    Returns
    -------
    dict with keys ``loss`` and ``accuracy``.
    """
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    t0 = time.perf_counter()

    pbar = tqdm(
        loader,
        desc=f"Train epoch {epoch}",
        leave=False,
        dynamic_ncols=True,
        disable=not show_progress,
    )

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        n = images.size(0)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()

        # Accumulate statistics
        total_loss += loss.item() * n
        preds = logits.argmax(dim=1)
        total_correct += preds.eq(labels).sum().item()
        total_samples += n

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    elapsed = time.perf_counter() - t0
    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    log.debug(
        "Train epoch %d — loss=%.5f  acc=%.4f  time=%.1fs",
        epoch, avg_loss, accuracy, elapsed,
    )
    return {"loss": avg_loss, "accuracy": accuracy, "duration_s": elapsed}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    desc: str = "Eval",
    show_progress: bool = True,
) -> Dict[str, float]:
    """Evaluate the model on *loader* without updating weights.

    Uses ``model.eval()`` and ``torch.inference_mode()`` to ensure no
    gradient is computed and batch-norm/dropout use inference statistics.

    Returns
    -------
    dict with keys ``loss`` and ``accuracy``.
    """
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(
        loader,
        desc=desc,
        leave=False,
        dynamic_ncols=True,
        disable=not show_progress,
    )

    with torch.inference_mode():
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            n = images.size(0)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * n
            preds = logits.argmax(dim=1)
            total_correct += preds.eq(labels).sum().item()
            total_samples += n

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return {"loss": avg_loss, "accuracy": accuracy}
