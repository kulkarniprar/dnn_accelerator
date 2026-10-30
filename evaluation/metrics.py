"""
evaluation/metrics.py
=====================
Reusable evaluation metric functions for the FP32 baseline pipeline.

All functions operate on numpy arrays or Python lists to remain
framework-agnostic and easy to unit-test without a GPU.

Loss accumulation
-----------------
Cross-entropy loss is accumulated as a *batch-size-weighted average*:

    total_loss = Σ(loss_i × n_i)
    avg_loss   = total_loss / Σ n_i

This correctly handles the final partial batch, unlike a simple mean
over batch-average losses.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Basic scalar metrics
# ---------------------------------------------------------------------------

def top1_accuracy(labels: Sequence[int], predictions: Sequence[int]) -> float:
    """Return fraction of samples where prediction matches label."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if len(labels) == 0:
        return 0.0
    return float(np.mean(labels == predictions))


def weighted_average_loss(
    batch_losses: Sequence[float],
    batch_sizes: Sequence[int],
) -> float:
    """Compute the batch-size-weighted average cross-entropy loss.

    Parameters
    ----------
    batch_losses : per-batch mean loss values.
    batch_sizes  : number of samples in each batch.
    """
    batch_losses = np.asarray(batch_losses, dtype=np.float64)
    batch_sizes = np.asarray(batch_sizes, dtype=np.float64)
    total = float(np.dot(batch_losses, batch_sizes))
    n = float(batch_sizes.sum())
    return total / n if n > 0 else 0.0


# ---------------------------------------------------------------------------
# Per-class accuracy
# ---------------------------------------------------------------------------

def per_class_accuracy(
    labels: Sequence[int],
    predictions: Sequence[int],
    num_classes: int,
    class_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Return per-class accuracy as a dict keyed by class name or index.

    Parameters
    ----------
    class_names : optional list of human-readable class names.
                  If None, integer indices are used as keys.
    """
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    result: Dict[str, float] = {}
    for c in range(num_classes):
        mask = labels == c
        n = int(mask.sum())
        correct = int((predictions[mask] == c).sum()) if n > 0 else 0
        result[class_names[c]] = correct / n if n > 0 else 0.0
    return result


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def confusion_matrix(
    labels: Sequence[int],
    predictions: Sequence[int],
    num_classes: int,
) -> np.ndarray:
    """Return a (num_classes × num_classes) confusion matrix.

    Entry [i, j] = number of samples with true label i predicted as j.
    """
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(labels, predictions):
        mat[t, p] += 1
    return mat


# ---------------------------------------------------------------------------
# Macro-averaged precision, recall, F1
# ---------------------------------------------------------------------------

def macro_precision_recall_f1(
    labels: Sequence[int],
    predictions: Sequence[int],
    num_classes: int,
) -> Tuple[float, float, float]:
    """Return (macro_precision, macro_recall, macro_f1).

    Classes with zero samples contribute 0 to the macro average
    (avoids division-by-zero while being conservative).
    """
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    precisions, recalls, f1s = [], [], []

    for c in range(num_classes):
        tp = int(((labels == c) & (predictions == c)).sum())
        fp = int(((labels != c) & (predictions == c)).sum())
        fn = int(((labels == c) & (predictions != c)).sum())

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    return (
        float(np.mean(precisions)),
        float(np.mean(recalls)),
        float(np.mean(f1s)),
    )


# ---------------------------------------------------------------------------
# Full metric bundle
# ---------------------------------------------------------------------------

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def compute_all_metrics(
    labels: Sequence[int],
    predictions: Sequence[int],
    loss: float,
    num_classes: int = 10,
    class_names: Optional[List[str]] = None,
) -> Dict:
    """Compute and return all evaluation metrics in a single call.

    Returns
    -------
    dict with keys:
        accuracy, loss, per_class_accuracy,
        confusion_matrix (ndarray),
        macro_precision, macro_recall, macro_f1
    """
    if class_names is None:
        class_names = CIFAR10_CLASSES if num_classes == 10 else None

    acc = top1_accuracy(labels, predictions)
    pca = per_class_accuracy(labels, predictions, num_classes, class_names)
    cm  = confusion_matrix(labels, predictions, num_classes)
    prec, rec, f1 = macro_precision_recall_f1(labels, predictions, num_classes)

    return {
        "accuracy": acc,
        "loss": loss,
        "per_class_accuracy": pca,
        "confusion_matrix": cm,
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": f1,
    }
