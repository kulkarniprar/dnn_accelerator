"""
training/scheduler.py
=====================
Learning-rate scheduler factory for the FP32 baseline pipeline.

Supported schedulers
--------------------
cosine_annealing  — torch.optim.lr_scheduler.CosineAnnealingLR
    Steps once per *epoch* (not per batch).
    T_max defaults to cfg["training"]["epochs"].
    eta_min is configurable; defaults to 0.

step_lr           — torch.optim.lr_scheduler.StepLR
    Steps once per epoch.  step_size and gamma are configurable.

none / null       — no scheduler; constant learning rate throughout.

Scheduler step timing
---------------------
All schedulers built here are stepped at the END of each epoch, after
the validation pass, in the training loop (training/train.py).
Never step inside a batch loop.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched

log = logging.getLogger(__name__)


def build_scheduler(
    optimizer: optim.Optimizer,
    cfg: Dict[str, Any],
) -> Optional[lr_sched.LRScheduler]:
    """Return a configured LR scheduler, or None if disabled.

    Parameters
    ----------
    optimizer:
        The optimizer whose learning rate will be controlled.
    cfg:
        Full experiment configuration dict (top-level keys expected).

    Returns
    -------
    An ``lr_scheduler.LRScheduler`` instance, or ``None``.
    """
    train_cfg = cfg.get("training", {})
    sched_name: str = str(train_cfg.get("scheduler", "cosine_annealing")).lower().strip()

    if sched_name in ("none", "null", ""):
        log.info("No LR scheduler configured.")
        return None

    epochs: int = int(train_cfg.get("epochs", 50))

    if sched_name == "cosine_annealing":
        t_max = int(train_cfg.get("t_max", epochs))
        eta_min = float(train_cfg.get("eta_min", 0.0))
        scheduler = lr_sched.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
        log.info(
            "CosineAnnealingLR  T_max=%d  eta_min=%g  (stepped once per epoch, after validation)",
            t_max, eta_min,
        )
        return scheduler

    if sched_name == "step_lr":
        step_size = int(train_cfg.get("step_size", 10))
        gamma = float(train_cfg.get("gamma", 0.5))
        scheduler = lr_sched.StepLR(optimizer, step_size=step_size, gamma=gamma)
        log.info("StepLR  step_size=%d  gamma=%g", step_size, gamma)
        return scheduler

    raise ValueError(
        f"Unknown scheduler '{sched_name}'. "
        "Supported values: 'cosine_annealing', 'step_lr', 'none'."
    )
