"""
training/train.py
=================
Full training pipeline for the FP32 baseline CNN.

Responsibilities
----------------
* Parse config, set seeds, select device.
* Build datasets (with stratified train/val split), dataloaders.
* Build model, optimizer, scheduler.
* Run training loop with optional early stopping.
* Save best and last checkpoints.
* Write training_history.csv.
* Support resuming from last_model.pt.

Usage (from project root)
--------------------------
    python -m training.train --config configs/baseline.yaml [--resume] [--smoke-test]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

# Ensure project root is on the path when called directly
_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from models.cnn import build_model
from models.checkpoint import save_checkpoint, load_checkpoint
from training.engine import train_one_epoch, evaluate
from training.scheduler import build_scheduler


# ---------------------------------------------------------------------------
# Module-level dataset wrapper (must be top-level for Windows multiprocessing)
# ---------------------------------------------------------------------------

class TransformSubset(torch.utils.data.Dataset):
    """Apply a transform to a subset of a dataset, identified by index list.

    Defined at module level so it is picklable by Windows spawn-based
    multiprocessing (local / nested class definitions cannot be pickled).
    """

    def __init__(self, base_dataset, indices, transform):
        self.base = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, label = self.base[self.indices[i]]
        if self.transform:
            img = self.transform(img)
        return img, label

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def set_global_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Encourage deterministic algorithms where available
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(cfg: Dict[str, Any]) -> torch.device:
    """Return the compute device based on config."""
    pref = str(cfg.get("training", {}).get("device", "auto")).lower()
    if pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif pref == "cuda":
        if not torch.cuda.is_available():
            log.warning("CUDA requested but not available; falling back to CPU.")
            device = torch.device("cpu")
        else:
            device = torch.device("cuda")
    else:
        device = torch.device(pref)
    log.info("Using device: %s", device)
    return device


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_paths(cfg: Dict[str, Any], base: Path) -> None:
    """Resolve relative paths in cfg["paths"] against *base* (in-place)."""
    for key, val in cfg.get("paths", {}).items():
        if isinstance(val, str) and not Path(val).is_absolute():
            cfg["paths"][key] = str((base / val).resolve())


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def build_datasets(
    cfg: Dict[str, Any],
    include_test: bool = True,
    split_manifest: Optional[Dict[str, Any]] = None,
):
    """Return (train_dataset, val_dataset, test_dataset, split_indices).

    The training/validation split is stratified and deterministic.
    The official CIFAR-10 test split is returned as-is.
    Augmentation is applied only to the training dataset.
    """
    import torchvision
    import torchvision.transforms as T

    norm_cfg = cfg["normalization"]
    mean = norm_cfg["mean"]
    std = norm_cfg["std"]

    aug_cfg = cfg.get("augmentation", {})

    # Transforms -------------------------------------------------------
    train_transforms_list = [T.ToTensor(), T.Normalize(mean, std)]
    if aug_cfg.get("random_horizontal_flip", True):
        train_transforms_list.insert(0, T.RandomHorizontalFlip())
    if aug_cfg.get("random_crop", {}).get("enabled", True):
        crop_cfg = aug_cfg["random_crop"]
        train_transforms_list.insert(0, T.RandomCrop(crop_cfg["size"], padding=crop_cfg["padding"]))
    train_transform = T.Compose(train_transforms_list)

    eval_transform = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    # Load the raw CIFAR-10 training images (no transform yet) ---------
    data_root = cfg["dataset"]["root"]
    seed = int(cfg["dataset"]["split_seed"])
    val_size = int(cfg["dataset"]["val_size"])
    train_size = int(cfg["dataset"]["train_size"])
    do_download = bool(cfg["dataset"].get("download", True))

    # Full train set (for splitting), without augment
    full_train_base = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=do_download, transform=None
    )
    targets = np.array(full_train_base.targets)
    all_idx = np.arange(len(targets))

    # Use the frozen manifest directly for evaluation stages. The standard
    # training path still computes the deterministic stratified split.
    if split_manifest is None:
        from sklearn.model_selection import train_test_split
        train_idx, val_idx = train_test_split(
            all_idx,
            test_size=val_size,
            random_state=seed,
            stratify=targets,
        )
    else:
        if int(split_manifest.get("split_seed", seed)) != seed:
            raise ValueError("Split manifest seed differs from the resolved configuration")
        train_idx = np.asarray(split_manifest["train_indices"], dtype=np.int64)
        val_idx = np.asarray(split_manifest["val_indices"], dtype=np.int64)
        if len(np.unique(train_idx)) != len(train_idx) or len(np.unique(val_idx)) != len(val_idx):
            raise ValueError("Split manifest contains duplicate indices")
        if np.intersect1d(train_idx, val_idx).size:
            raise ValueError("Split manifest train and validation indices overlap")
        if len(train_idx) != train_size or len(val_idx) != val_size:
            raise ValueError("Split manifest sizes do not match the resolved configuration")
        if len(train_idx) + len(val_idx) != len(all_idx) or not np.array_equal(
            np.sort(np.concatenate([train_idx, val_idx])), all_idx
        ):
            raise ValueError("Split manifest does not partition the training split exactly")
    assert len(train_idx) == train_size, (
        f"Expected {train_size} train samples, got {len(train_idx)}"
    )

    # Rebuild base dataset (PIL images, no transform) for the subsets
    full_train_pil = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=False, transform=None
    )

    train_dataset = TransformSubset(full_train_pil, train_idx, train_transform)
    val_dataset = TransformSubset(full_train_pil, val_idx, eval_transform)

    test_dataset = (
        torchvision.datasets.CIFAR10(
            root=data_root, train=False, download=do_download, transform=eval_transform
        ) if include_test else None
    )

    split_info = {
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "split_seed": seed,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": len(test_dataset) if test_dataset is not None else int(cfg["dataset"].get("test_size", 0)),
    }

    return train_dataset, val_dataset, test_dataset, split_info


def build_dataloaders(cfg: Dict[str, Any], train_ds, val_ds, test_ds):
    """Construct DataLoaders for train, val, test splits.

    On Windows, PyTorch uses 'spawn' for multiprocessing which requires all
    objects to be picklable. num_workers is forced to 0 on Windows to avoid
    potential issues; set training.num_workers: 0 in config to make explicit.
    """
    import platform
    from torch.utils.data import DataLoader
    t_cfg = cfg["training"]
    batch = int(t_cfg["batch_size"])
    cfg_workers = int(t_cfg.get("num_workers", 4))
    workers = 0 if platform.system() == "Windows" else cfg_workers
    if workers != cfg_workers:
        log.info(
            "Windows detected: num_workers set to 0 (config=%d). "
            "Set training.num_workers: 0 to suppress this message.",
            cfg_workers,
        )
    pin = bool(t_cfg.get("pin_memory", True)) and torch.cuda.is_available()

    # train_ds may be None when called from evaluation/profiling stages
    train_loader = (
        DataLoader(
            train_ds, batch_size=batch, shuffle=True,
            num_workers=workers, pin_memory=pin, drop_last=False,
        )
        if train_ds is not None
        else None
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch, shuffle=False,
        num_workers=workers, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch, shuffle=False,
        num_workers=workers, pin_memory=pin,
    )
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# History CSV
# ---------------------------------------------------------------------------

_HISTORY_FIELDS = [
    "epoch", "train_loss", "val_loss", "train_acc", "val_acc",
    "lr", "epoch_duration_s",
]


def _write_history_row(path: Path, row: Dict[str, Any], first: bool) -> None:
    mode = "w" if first else "a"
    with open(path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_HISTORY_FIELDS)
        if first:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in _HISTORY_FIELDS})


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when validation loss fails to improve."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.counter = 0
        self.triggered = False

    def step(self, val_loss: float) -> bool:
        """Return True if training should stop."""
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    cfg: Dict[str, Any],
    resume: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Run the full training pipeline.

    Parameters
    ----------
    cfg:    Resolved configuration dictionary.
    resume: If True, load last_model.pt and continue training.
    smoke_test: If True, run only 1 epoch with 2 batches (quick sanity check).

    Returns
    -------
    dict containing training history and final metrics.
    """
    # ---- Setup -----------------------------------------------------------
    seed = int(cfg["training"]["seed"])
    set_global_seed(seed)
    device = select_device(cfg)

    paths_cfg = cfg["paths"]
    art_dir = Path(paths_cfg["artifacts_dir"])
    ckpt_dir = Path(paths_cfg["checkpoint_dir"])
    art_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ---- Datasets --------------------------------------------------------
    log.info("Building datasets …")
    train_ds, val_ds, test_ds, split_info = build_datasets(cfg)
    train_loader, val_loader, test_loader = build_dataloaders(cfg, train_ds, val_ds, test_ds)

    if smoke_test:
        log.info("Smoke-test mode: 1 epoch, max 2 batches each.")
        from torch.utils.data import DataLoader, Subset
        n_train = min(2 * int(cfg["training"]["batch_size"]), len(train_ds))
        n_val = min(2 * int(cfg["training"]["batch_size"]), len(val_ds))

        class _LimitedLoader:
            def __init__(self, loader, max_batches):
                self._loader = loader
                self._max = max_batches
            def __iter__(self):
                for i, batch in enumerate(self._loader):
                    if i >= self._max:
                        break
                    yield batch
            def __len__(self):
                return min(self._max, len(self._loader))

        train_loader = _LimitedLoader(train_loader, 2)
        val_loader = _LimitedLoader(val_loader, 2)

    # Save split manifest
    manifest_path = Path(cfg["dataset"]["split_manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)
    log.info("Split manifest saved -> %s", manifest_path)

    # ---- Model -----------------------------------------------------------
    model = build_model(cfg).to(device)
    log.info(
        "Model: %d total params, %d trainable",
        model.count_parameters(False),
        model.count_parameters(True),
    )

    # ---- Loss, optimizer, scheduler --------------------------------------
    criterion = nn.CrossEntropyLoss()

    t_cfg = cfg["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )
    scheduler = build_scheduler(optimizer, cfg)

    # ---- Gradient clipping -----------------------------------------------
    gc_cfg = t_cfg.get("grad_clip", {})
    grad_clip_norm = float(gc_cfg["max_norm"]) if gc_cfg.get("enabled", False) else None

    # ---- Early stopping --------------------------------------------------
    es_cfg = t_cfg.get("early_stopping", {})
    early_stopper: Optional[EarlyStopping] = None
    if es_cfg.get("enabled", True):
        early_stopper = EarlyStopping(
            patience=int(es_cfg.get("patience", 10)),
            min_delta=float(es_cfg.get("min_delta", 1e-4)),
        )

    # ---- Resume ----------------------------------------------------------
    start_epoch = 0
    best_val_loss = float("inf")
    last_ckpt = Path(paths_cfg["last_model"])

    if resume and last_ckpt.exists():
        log.info("Resuming from %s", last_ckpt)
        start_epoch, best_val_loss, _ = load_checkpoint(
            last_ckpt, model, optimizer, scheduler, device=device, restore_rng=True
        )
        start_epoch += 1  # Continue from the next epoch

    # ---- Training loop ---------------------------------------------------
    max_epochs = 1 if smoke_test else int(t_cfg["epochs"])
    history: List[Dict[str, Any]] = []
    history_csv = Path(paths_cfg["training_history"])
    total_t0 = time.perf_counter()

    for epoch in range(start_epoch, max_epochs):
        ep_t0 = time.perf_counter()

        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch=epoch, grad_clip_norm=grad_clip_norm,
        )
        val_metrics = evaluate(model, val_loader, criterion, device, desc=f"Val   epoch {epoch}")

        # Get current LR (after optimizer step, before scheduler step)
        current_lr = optimizer.param_groups[0]["lr"]

        # Step scheduler AFTER validation (once per epoch)
        if scheduler is not None:
            scheduler.step()

        ep_duration = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 6),
            "val_loss": round(val_metrics["loss"], 6),
            "train_acc": round(train_metrics["accuracy"], 6),
            "val_acc": round(val_metrics["accuracy"], 6),
            "lr": current_lr,
            "epoch_duration_s": round(ep_duration, 2),
        }
        history.append(row)
        _write_history_row(history_csv, row, first=(epoch == start_epoch))

        log.info(
            "Epoch %3d | train_loss=%.5f  val_loss=%.5f | "
            "train_acc=%.4f  val_acc=%.4f | lr=%.6f | %.1fs",
            epoch, row["train_loss"], row["val_loss"],
            row["train_acc"], row["val_acc"], current_lr, ep_duration,
        )

        # Save best checkpoint
        val_loss = val_metrics["loss"]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                path=paths_cfg["best_model"],
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_val_loss=best_val_loss,
                config=cfg,
                metrics=row,
            )

        # Save last checkpoint (always)
        save_checkpoint(
            path=paths_cfg["last_model"],
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_loss=best_val_loss,
            config=cfg,
            metrics=row,
        )

        # Early stopping (validation loss only — never test)
        if early_stopper is not None and early_stopper.step(val_loss):
            log.info(
                "Early stopping triggered at epoch %d "
                "(no improvement for %d epochs).",
                epoch, early_stopper.patience,
            )
            break

    total_duration = time.perf_counter() - total_t0
    log.info("Training complete. Total time: %.1fs", total_duration)

    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "total_duration_s": total_duration,
        "split_info": split_info,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FP32 baseline CNN trainer")
    p.add_argument("--config", default="configs/baseline.yaml", help="Path to YAML config")
    p.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    p.add_argument("--smoke-test", action="store_true", help="1 epoch, 2 batches (CI check)")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _parse_args()
    cfg = load_yaml(args.config)
    resolve_paths(cfg, Path(args.config).resolve().parent.parent)
    train(cfg, resume=args.resume, smoke_test=args.smoke_test)
