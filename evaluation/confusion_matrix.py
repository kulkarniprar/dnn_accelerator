"""
evaluation/confusion_matrix.py
================================
Confusion matrix plotting utilities.

Produces a styled matplotlib figure saved as a PNG artifact.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str | Path] = None,
    normalize: bool = True,
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
    figsize: tuple = (9, 7),
) -> plt.Figure:
    """Plot and optionally save a confusion matrix as a PNG.

    Parameters
    ----------
    cm : (N, N) integer confusion matrix from ``metrics.confusion_matrix``.
    class_names : list of class label strings.
    save_path : if given, figure is saved (PNG, 150 dpi).
    normalize : if True, each row is divided by its sum to show fractions.
    title : figure title.
    cmap : matplotlib colormap name.
    figsize : figure size in inches.

    Returns
    -------
    matplotlib Figure object.
    """
    if class_names is None:
        class_names = CIFAR10_CLASSES if cm.shape[0] == 10 else [str(i) for i in range(cm.shape[0])]

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        display_cm = np.where(row_sums > 0, cm.astype(float) / row_sums, 0.0)
        fmt = ".2f"
    else:
        display_cm = cm.astype(float)
        fmt = "d"

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(display_cm, interpolation="nearest", cmap=cmap, vmin=0, vmax=1 if normalize else None)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction" if normalize else "Count", rotation=270, labelpad=15)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = display_cm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = display_cm[i, j]
            text = format(val, fmt) if fmt == ".2f" else format(int(val), fmt)
            ax.text(
                j, i, text,
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
