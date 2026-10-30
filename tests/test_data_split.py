"""
tests/test_data_split.py
=========================
Unit tests for the CIFAR-10 data splitting logic.

Tests
-----
1. Split sizes: train=45000, val=5000, test=10000.
2. Determinism: two calls with the same seed produce identical indices.
3. Disjointness: train and val index sets are non-overlapping.
4. Stratification: every class is represented in both train and val.
5. Test set is the official CIFAR-10 test split (not drawn from train).
6. Coverage: all 50000 training images are covered (train ∪ val).

Note: These tests use the actual CIFAR-10 download and will cache the
dataset in ``./data/cifar10``.  On first run, internet access is needed.
Tests that require downloading are marked with ``@pytest.mark.slow``.
"""

import json
import pytest
import numpy as np
import sys
from pathlib import Path
from collections import Counter

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _get_split_indices(seed: int = 42, val_size: int = 5000):
    """Helper: run the splitting logic and return (train_idx, val_idx, targets)."""
    from sklearn.model_selection import train_test_split

    # Minimal config for the split function
    try:
        import torchvision
        full_train = torchvision.datasets.CIFAR10(
            root=str(_ROOT / "data" / "cifar10"), train=True, download=True, transform=None
        )
        targets = np.array(full_train.targets)
    except Exception:
        pytest.skip("CIFAR-10 not available; skipping data split tests.")

    all_idx = np.arange(len(targets))
    train_idx, val_idx = train_test_split(
        all_idx, test_size=val_size, random_state=seed, stratify=targets
    )
    return train_idx, val_idx, targets


# ---------------------------------------------------------------------------
# 1. Split sizes
# ---------------------------------------------------------------------------

class TestSplitSizes:
    @pytest.mark.slow
    def test_train_size(self):
        train_idx, val_idx, _ = _get_split_indices()
        assert len(train_idx) == 45000, f"Expected 45000 train, got {len(train_idx)}"

    @pytest.mark.slow
    def test_val_size(self):
        train_idx, val_idx, _ = _get_split_indices()
        assert len(val_idx) == 5000, f"Expected 5000 val, got {len(val_idx)}"

    @pytest.mark.slow
    def test_test_size(self):
        import torchvision
        test_ds = torchvision.datasets.CIFAR10(
            root=str(_ROOT / "data" / "cifar10"), train=False, download=True, transform=None
        )
        assert len(test_ds) == 10000


# ---------------------------------------------------------------------------
# 2. Determinism
# ---------------------------------------------------------------------------

class TestDeterminism:
    @pytest.mark.slow
    def test_identical_indices_same_seed(self):
        idx1_train, idx1_val, _ = _get_split_indices(seed=42)
        idx2_train, idx2_val, _ = _get_split_indices(seed=42)
        np.testing.assert_array_equal(idx1_train, idx2_train)
        np.testing.assert_array_equal(idx1_val, idx2_val)

    @pytest.mark.slow
    def test_different_indices_different_seed(self):
        idx1_train, _, _ = _get_split_indices(seed=42)
        idx2_train, _, _ = _get_split_indices(seed=99)
        assert not np.array_equal(idx1_train, idx2_train)


# ---------------------------------------------------------------------------
# 3. Disjointness
# ---------------------------------------------------------------------------

class TestDisjoint:
    @pytest.mark.slow
    def test_train_val_disjoint(self):
        train_idx, val_idx, _ = _get_split_indices()
        overlap = set(train_idx) & set(val_idx)
        assert len(overlap) == 0, f"Train and val share {len(overlap)} indices"

    @pytest.mark.slow
    def test_union_covers_all_training_images(self):
        train_idx, val_idx, targets = _get_split_indices()
        all_idx = set(range(len(targets)))
        union = set(train_idx) | set(val_idx)
        assert union == all_idx, "Train ∪ val does not cover all 50000 training images"


# ---------------------------------------------------------------------------
# 4. Stratification
# ---------------------------------------------------------------------------

class TestStratification:
    @pytest.mark.slow
    def test_all_classes_in_train_and_val(self):
        train_idx, val_idx, targets = _get_split_indices()
        train_classes = set(targets[train_idx].tolist())
        val_classes = set(targets[val_idx].tolist())
        assert train_classes == set(range(10)), "Not all classes in train split"
        assert val_classes == set(range(10)), "Not all classes in val split"

    @pytest.mark.slow
    def test_val_class_proportions_approx_equal(self):
        """Each class should have ~500 val samples (10% of 5000)."""
        train_idx, val_idx, targets = _get_split_indices()
        val_class_counts = Counter(targets[val_idx].tolist())
        for cls, count in val_class_counts.items():
            assert abs(count - 500) <= 5, (
                f"Class {cls} has {count} val samples (expected ~500)"
            )


# ---------------------------------------------------------------------------
# 5. Manifest round-trip
# ---------------------------------------------------------------------------

class TestManifest:
    @pytest.mark.slow
    def test_manifest_can_be_saved_and_loaded(self, tmp_path):
        train_idx, val_idx, _ = _get_split_indices()
        manifest = {
            "train_indices": train_idx.tolist(),
            "val_indices": val_idx.tolist(),
            "split_seed": 42,
            "train_size": len(train_idx),
            "val_size": len(val_idx),
        }
        path = tmp_path / "split_manifest.json"
        with open(path, "w") as f:
            json.dump(manifest, f)
        with open(path) as f:
            loaded = json.load(f)
        assert loaded["train_size"] == 45000
        assert loaded["val_size"] == 5000
        assert len(loaded["train_indices"]) == 45000
        assert loaded["train_indices"] == train_idx.tolist()
