"""
tests/test_model.py
====================
Unit tests for models/cnn.py.

Tests
-----
1. Output shape matches the specified architecture.
2. Total parameter count is as expected.
3. Trainable parameter count matches total (no frozen layers by default).
4. Forward pass produces finite outputs (no NaN / Inf).
5. Logits have shape [B, 10]; no softmax applied.
6. Layer names are exactly the stable names required for later mapping.
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Allow running from project root
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models.cnn import SimpleCNN, build_model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def model() -> SimpleCNN:
    return SimpleCNN()


# ---------------------------------------------------------------------------
# 1. Output shapes
# ---------------------------------------------------------------------------

class TestOutputShapes:
    """Verify tensor shapes at each stage of the forward pass."""

    def test_final_output_shape_batch1(self, model):
        x = torch.zeros(1, 3, 32, 32)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 10), f"Expected (1, 10), got {out.shape}"

    def test_final_output_shape_batch8(self, model):
        x = torch.zeros(8, 3, 32, 32)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (8, 10), f"Expected (8, 10), got {out.shape}"

    def test_intermediate_shapes(self, model):
        """Check each stage's output dimensions using layer_shapes helper."""
        shapes = model.layer_shapes()
        assert shapes["pool1_out"] == (1, 32, 16, 16), shapes["pool1_out"]
        assert shapes["pool2_out"] == (1, 64, 8, 8),   shapes["pool2_out"]
        assert shapes["conv3_out"] == (1, 128, 8, 8),  shapes["conv3_out"]
        assert shapes["conv4_out"] == (1, 128, 8, 8),  shapes["conv4_out"]
        assert shapes["gap_out"]   == (1, 128),         shapes["gap_out"]
        assert shapes["fc_out"]    == (1, 10),           shapes["fc_out"]


# ---------------------------------------------------------------------------
# 2 & 3. Parameter counts
# ---------------------------------------------------------------------------

class TestParameterCounts:
    """Verify expected parameter counts for the default architecture."""

    # Analytical:
    # Conv1: 32*3*3*3    = 864
    # Conv2: 64*32*3*3   = 18,432
    # Conv3: 128*64*3*3  = 73,728
    # Conv4: 128*128*1*1 = 16,384
    # FC:    10*128+10   = 1,290  (with bias)
    # Total (no biases in conv): 864+18432+73728+16384+1290 = 110,698
    EXPECTED_PARAMS = 864 + 18_432 + 73_728 + 16_384 + (10 * 128 + 10)

    def test_total_param_count(self, model):
        actual = model.count_parameters(trainable_only=False)
        assert actual == self.EXPECTED_PARAMS, (
            f"Expected {self.EXPECTED_PARAMS} params, got {actual}"
        )

    def test_trainable_equals_total(self, model):
        total = model.count_parameters(trainable_only=False)
        trainable = model.count_parameters(trainable_only=True)
        assert trainable == total, "Trainable != total (are some layers frozen?)"


# ---------------------------------------------------------------------------
# 4. Forward-pass finiteness
# ---------------------------------------------------------------------------

class TestForwardPassFiniteness:
    """Ensure no NaN or Inf appears in any output."""

    def test_random_input_finite(self, model):
        torch.manual_seed(0)
        x = torch.randn(4, 3, 32, 32)
        with torch.no_grad():
            out = model(x)
        assert torch.isfinite(out).all(), "Non-finite values in model output"

    def test_zeros_input_finite(self, model):
        x = torch.zeros(2, 3, 32, 32)
        with torch.no_grad():
            out = model(x)
        assert torch.isfinite(out).all()

    def test_large_input_finite(self, model):
        x = torch.ones(2, 3, 32, 32) * 1e3
        with torch.no_grad():
            out = model(x)
        assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 5. No softmax in output
# ---------------------------------------------------------------------------

class TestNoSoftmax:
    """Raw logits: outputs must not sum to 1 (i.e. no softmax applied)."""

    def test_logits_not_softmax(self, model):
        torch.manual_seed(1)
        x = torch.randn(4, 3, 32, 32)
        with torch.no_grad():
            out = model(x)
        row_sums = out.sum(dim=1)
        # If softmax were applied, each row sum would be ~1.0
        assert not torch.allclose(row_sums, torch.ones(4), atol=1e-4), (
            "Output appears to have softmax applied (row sums ≈ 1)"
        )


# ---------------------------------------------------------------------------
# 6. Stable layer names
# ---------------------------------------------------------------------------

class TestLayerNames:
    """Named modules must include the stable layer identifiers."""

    REQUIRED_NAMES = {"conv1", "conv2", "conv3", "conv4", "fc"}

    def test_required_layer_names_present(self, model):
        actual_names = {name for name, _ in model.named_modules() if name}
        missing = self.REQUIRED_NAMES - actual_names
        assert not missing, f"Missing stable layer names: {missing}"

    def test_conv1_is_conv2d(self, model):
        assert isinstance(model.conv1, nn.Conv2d)

    def test_conv4_is_1x1(self, model):
        assert model.conv4.kernel_size == (1, 1)

    def test_fc_is_linear(self, model):
        assert isinstance(model.fc, nn.Linear)
        assert model.fc.out_features == 10
        assert model.fc.in_features == 128


# ---------------------------------------------------------------------------
# 7. build_model factory
# ---------------------------------------------------------------------------

class TestBuildModel:
    def test_build_from_dict(self):
        cfg = {
            "model": {
                "num_classes": 10,
                "in_channels": 3,
                "conv1_out": 32,
                "conv2_out": 64,
                "conv3_out": 128,
                "conv4_out": 128,
            }
        }
        m = build_model(cfg)
        assert isinstance(m, SimpleCNN)
        x = torch.zeros(1, 3, 32, 32)
        with torch.no_grad():
            out = m(x)
        assert out.shape == (1, 10)
