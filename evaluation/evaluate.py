"""
evaluation/evaluate.py
======================
Reusable evaluation pipeline.

Runs a trained model on any DataLoader and produces:
* Full metrics dict (accuracy, loss, confusion matrix, P/R/F1, per-class)
* Optional plot artifacts (confusion matrix, training curves)
* CSV exports of per-class metrics

The official test set is evaluated once after checkpoint selection.
This function must not be called during training or hyperparameter
selection; use the validation set for those purposes.

Usage
-----
    python -m evaluation.evaluate \\
        --config configs/baseline.yaml \\
        --checkpoint artifacts/checkpoints/best_model.pt \\
        [--split test|val]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from evaluation.metrics import (
    compute_all_metrics,
    CIFAR10_CLASSES,
)
from evaluation.confusion_matrix import plot_confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int = 10,
    class_names: Optional[List[str]] = None,
    desc: str = "Evaluating",
) -> Dict[str, Any]:
    """Evaluate *model* on *loader* without modifying weights.

    Returns full metrics dict (see ``metrics.compute_all_metrics``).
    """
    model.eval()

    all_labels: List[int] = []
    all_preds: List[int] = []
    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():
        for images, labels in tqdm(loader, desc=desc, dynamic_ncols=True, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            n = images.size(0)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * n
            preds = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            total_samples += n

    avg_loss = total_loss / total_samples
    metrics = compute_all_metrics(
        all_labels, all_preds, avg_loss,
        num_classes=num_classes,
        class_names=class_names,
    )
    return metrics


# ---------------------------------------------------------------------------
# Artifact writers
# ---------------------------------------------------------------------------

def save_per_class_csv(
    per_class_acc: Dict[str, float],
    path: str | Path,
    precision_recall_f1: Optional[Dict[str, Any]] = None,
) -> None:
    """Write per-class accuracy (and optionally P/R/F1) to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "accuracy"])
        for cls, acc in per_class_acc.items():
            writer.writerow([cls, f"{acc:.6f}"])
    log.info("Per-class metrics saved -> %s", path)


def save_confusion_matrix_csv(cm: np.ndarray, path: str | Path, class_names: Optional[List[str]] = None) -> None:
    """Save confusion matrix to CSV with row/column headers."""
    if class_names is None:
        class_names = CIFAR10_CLASSES if cm.shape[0] == 10 else [str(i) for i in range(cm.shape[0])]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + class_names)
        for i, row in enumerate(cm):
            writer.writerow([class_names[i]] + list(row))
    log.info("Confusion matrix CSV saved -> %s", path)


def plot_training_curves(history_csv: str | Path, save_path: str | Path) -> None:
    """Plot train/val loss, accuracy, and learning rate from history CSV."""
    import csv as _csv
    rows = []
    with open(history_csv, newline="") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})

    epochs = [r["epoch"] for r in rows]
    train_loss = [r["train_loss"] for r in rows]
    val_loss = [r["val_loss"] for r in rows]
    train_acc = [r["train_acc"] for r in rows]
    val_acc = [r["val_acc"] for r in rows]
    lr = [r["lr"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Loss
    axes[0].plot(epochs, train_loss, label="Train loss", linewidth=1.5)
    axes[0].plot(epochs, val_loss, label="Val loss", linewidth=1.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Loss curves")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, train_acc, label="Train acc", linewidth=1.5)
    axes[1].plot(epochs, val_acc, label="Val acc", linewidth=1.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy curves")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Learning rate
    axes[2].plot(epochs, lr, color="tab:orange", linewidth=1.5)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning rate")
    axes[2].set_title("LR schedule")
    axes[2].grid(alpha=0.3)

    fig.suptitle("FP32 Baseline — Training History", fontsize=13, y=1.02)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Training curves saved -> %s", save_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FP32 baseline CNN evaluator")
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--checkpoint", default=None, help="Path to .pt checkpoint (default: best_model)")
    p.add_argument("--split", choices=["val", "test"], default="test",
                   help="Which split to evaluate. Use 'test' only for final reporting.")
    return p.parse_args()


if __name__ == "__main__":
    import yaml
    from models.cnn import build_model
    from models.checkpoint import load_weights_only
    from training.train import build_datasets, build_dataloaders, resolve_paths, load_yaml

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _parse_args()
    cfg = load_yaml(args.config)
    resolve_paths(cfg, Path(args.config).resolve().parent.parent)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)

    ckpt_path = args.checkpoint or cfg["paths"]["best_model"]
    load_weights_only(ckpt_path, model, device=device)

    _, val_ds, test_ds, _ = build_datasets(cfg)
    _, val_loader, test_loader = build_dataloaders(cfg, None, val_ds, test_ds)

    criterion = nn.CrossEntropyLoss()
    loader = test_loader if args.split == "test" else val_loader
    desc = "Test eval" if args.split == "test" else "Val eval"

    metrics = run_evaluation(model, loader, criterion, device, desc=desc)

    log.info(
        "[%s] acc=%.4f  loss=%.5f  macro_f1=%.4f",
        args.split.upper(), metrics["accuracy"], metrics["loss"], metrics["macro_f1"],
    )

    # Save artifacts
    paths_cfg = cfg["paths"]
    save_per_class_csv(metrics["per_class_accuracy"], paths_cfg["per_class_metrics"])
    save_confusion_matrix_csv(metrics["confusion_matrix"], paths_cfg["confusion_matrix_csv"])
    plot_confusion_matrix(metrics["confusion_matrix"], save_path=paths_cfg["confusion_matrix_png"])

    print(json.dumps(
        {k: (v.tolist() if hasattr(v, "tolist") else v)
         for k, v in metrics.items() if k != "confusion_matrix"},
        indent=2
    ))
