"""
tests/test_metrics.py
======================
Unit tests for evaluation/metrics.py.

Tests
-----
* top1_accuracy: all-correct, all-wrong, partial, empty.
* weighted_average_loss: proper batch-size weighting including partial batch.
* confusion_matrix: values and shape.
* per_class_accuracy: per-class fractions.
* macro_precision_recall_f1: perfect, zero, mixed cases.
* compute_all_metrics: integration smoke test.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.metrics import (
    top1_accuracy,
    weighted_average_loss,
    per_class_accuracy,
    confusion_matrix,
    macro_precision_recall_f1,
    compute_all_metrics,
)


# ---------------------------------------------------------------------------
# top1_accuracy
# ---------------------------------------------------------------------------

class TestTop1Accuracy:
    def test_all_correct(self):
        assert top1_accuracy([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)

    def test_all_wrong(self):
        assert top1_accuracy([0, 1, 2], [1, 2, 0]) == pytest.approx(0.0)

    def test_half_correct(self):
        assert top1_accuracy([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.5)

    def test_empty(self):
        assert top1_accuracy([], []) == pytest.approx(0.0)

    def test_single(self):
        assert top1_accuracy([3], [3]) == pytest.approx(1.0)
        assert top1_accuracy([3], [0]) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# weighted_average_loss
# ---------------------------------------------------------------------------

class TestWeightedAverageLoss:
    def test_equal_batches(self):
        # Same as simple mean when batch sizes are equal
        losses = [0.5, 1.5]
        sizes = [4, 4]
        assert weighted_average_loss(losses, sizes) == pytest.approx(1.0)

    def test_different_batch_sizes(self):
        # Large batch with small loss should dominate
        losses = [0.1, 1.0]
        sizes = [100, 1]
        expected = (0.1 * 100 + 1.0 * 1) / 101
        assert weighted_average_loss(losses, sizes) == pytest.approx(expected, rel=1e-6)

    def test_single_batch(self):
        assert weighted_average_loss([2.5], [10]) == pytest.approx(2.5)

    def test_zero_size(self):
        assert weighted_average_loss([], []) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# confusion_matrix
# ---------------------------------------------------------------------------

class TestConfusionMatrix:
    def test_shape(self):
        cm = confusion_matrix([0, 1, 2], [0, 1, 2], num_classes=3)
        assert cm.shape == (3, 3)

    def test_perfect_predictions(self):
        cm = confusion_matrix([0, 1, 2], [0, 1, 2], num_classes=3)
        expected = np.eye(3, dtype=np.int64)
        np.testing.assert_array_equal(cm, expected)

    def test_all_predicted_as_zero(self):
        cm = confusion_matrix([0, 1, 2], [0, 0, 0], num_classes=3)
        # Row 0: true=0, pred=0 -> cm[0,0]=1
        assert cm[0, 0] == 1
        assert cm[1, 0] == 1  # true=1, pred=0
        assert cm[2, 0] == 1

    def test_sums_to_n(self):
        labels = [0, 1, 2, 0, 1]
        preds  = [0, 0, 1, 1, 1]
        cm = confusion_matrix(labels, preds, num_classes=3)
        assert cm.sum() == 5


# ---------------------------------------------------------------------------
# per_class_accuracy
# ---------------------------------------------------------------------------

class TestPerClassAccuracy:
    def test_all_correct(self):
        pca = per_class_accuracy([0, 1, 2], [0, 1, 2], num_classes=3)
        for v in pca.values():
            assert v == pytest.approx(1.0)

    def test_class_with_no_samples(self):
        pca = per_class_accuracy([0, 0], [0, 0], num_classes=3, class_names=["a", "b", "c"])
        assert pca["a"] == pytest.approx(1.0)
        assert pca["b"] == pytest.approx(0.0)  # 0 samples -> 0.0
        assert pca["c"] == pytest.approx(0.0)

    def test_partial_accuracy(self):
        pca = per_class_accuracy([0, 0, 1, 1], [0, 1, 0, 1], num_classes=2)
        assert pca["0"] == pytest.approx(0.5)
        assert pca["1"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# macro_precision_recall_f1
# ---------------------------------------------------------------------------

class TestMacroPRF1:
    def test_perfect(self):
        labels = [0, 1, 2, 0, 1, 2]
        preds  = [0, 1, 2, 0, 1, 2]
        p, r, f1 = macro_precision_recall_f1(labels, preds, num_classes=3)
        assert p  == pytest.approx(1.0)
        assert r  == pytest.approx(1.0)
        assert f1 == pytest.approx(1.0)

    def test_all_wrong_to_class0(self):
        # All samples true=1, predicted=0
        labels = [1, 1, 1]
        preds  = [0, 0, 0]
        p, r, f1 = macro_precision_recall_f1(labels, preds, num_classes=2)
        # Class 0: tp=0, fp=3, fn=0 -> p=0, r=1 (no true class-0 examples), f1=0
        # Class 1: tp=0, fp=0, fn=3 -> p=1 (0/(0+0)->0), r=0, f1=0
        assert f1 == pytest.approx(0.0)

    def test_f1_range(self):
        labels = list(range(10)) * 10
        preds  = [l if i % 3 != 0 else (l + 1) % 10 for i, l in enumerate(labels)]
        p, r, f1 = macro_precision_recall_f1(labels, preds, num_classes=10)
        assert 0.0 <= f1 <= 1.0


# ---------------------------------------------------------------------------
# compute_all_metrics (integration)
# ---------------------------------------------------------------------------

class TestComputeAllMetrics:
    def test_keys_present(self):
        labels = list(range(10)) * 5
        preds  = labels[:]
        result = compute_all_metrics(labels, preds, loss=0.1, num_classes=10)
        for key in ("accuracy", "loss", "per_class_accuracy", "confusion_matrix",
                    "macro_precision", "macro_recall", "macro_f1"):
            assert key in result, f"Missing key: {key}"

    def test_perfect_accuracy(self):
        labels = list(range(10)) * 5
        preds  = labels[:]
        result = compute_all_metrics(labels, preds, loss=0.0, num_classes=10)
        assert result["accuracy"] == pytest.approx(1.0)
        assert result["macro_f1"] == pytest.approx(1.0)
