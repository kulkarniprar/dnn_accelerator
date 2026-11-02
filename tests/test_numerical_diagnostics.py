"""Contract tests for Stage 3D numerical-diagnostics helpers.

These tests use toy tensors/models only; they never load CIFAR-10 or touch
Stage 3 artifacts. The production diagnostics module is intentionally tested
through a small public helper API so the investigation can be implemented
without embedding diagnostic logic in the test suite.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn


@pytest.fixture(scope="module")
def diagnostics():
    try:
        return importlib.import_module("experiments.numerical_diagnostics")
    except ImportError as exc:
        pytest.fail(
            "Stage 3D helper module experiments.numerical_diagnostics is not "
            f"implemented yet: {exc}",
            pytrace=False,
        )


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 2, kernel_size=1, bias=False)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.pool1(x).flatten(1)
        return self.fc(x)


def test_batch_output_extraction_is_aligned_and_repeatable(diagnostics):
    torch.manual_seed(7)
    model = TinyNet().eval()
    inputs = torch.arange(5, dtype=torch.float32).reshape(5, 1, 1, 1) / 5
    outputs = diagnostics.compare_batch_outputs(model, inputs, batch_sizes=(1, 2, 4))

    assert set(outputs) == {1, 2, 4}
    for batch_size, logits in outputs.items():
        assert logits.shape == (len(inputs), 2), f"batch size {batch_size} lost/reordered examples"
        assert torch.isfinite(logits).all()
    repeated = diagnostics.compare_batch_outputs(model, inputs, batch_sizes=(1, 2, 4))
    for batch_size in outputs:
        torch.testing.assert_close(outputs[batch_size], repeated[batch_size], rtol=0, atol=0)


def test_intermediate_capture_uses_semantic_module_identifiers(diagnostics):
    model = TinyNet().eval()
    captured = diagnostics.capture_intermediates(
        model,
        torch.ones(2, 1, 3, 3),
        layer_names=("conv1", "relu1", "pool1", "fc"),
    )
    assert set(captured) == {"conv1", "relu1", "pool1", "fc"}
    assert captured["conv1"].shape == (2, 2, 3, 3)
    assert captured["pool1"].shape == (2, 2, 1, 1)
    assert captured["fc"].shape == (2, 2)
    assert all(torch.isfinite(value).all() for value in captured.values())


def test_tensor_metrics_match_known_values(diagnostics):
    reference = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    candidate = np.array([[0.0, 2.0], [0.0, 3.0]], dtype=np.float64)
    metrics = diagnostics.tensor_error_metrics(reference, candidate)
    assert metrics["mae"] == pytest.approx(0.75)
    assert metrics["mse"] == pytest.approx(1.25)
    assert metrics["max_abs_error"] == pytest.approx(2.0)
    assert 0.0 <= metrics["cosine_similarity"] <= 1.0
    assert metrics["exact_match_percent"] == pytest.approx(50.0)
    assert metrics["differing_percent"] == pytest.approx(50.0)


def test_relative_error_handles_zero_reference_values(diagnostics):
    relative = diagnostics.relative_error(
        np.array([0.0, 2.0, 0.0]), np.array([0.0, 3.0, 1.0])
    )
    assert np.isfinite(relative).all()
    assert relative[0] == 0.0
    assert relative[1] == pytest.approx(0.5)
    assert relative[2] == pytest.approx(1.0)


def test_integer_comparison_is_not_inferred_from_float_similarity(diagnostics):
    result = diagnostics.compare_integer_values(
        np.array([-2, 0, 3]), np.array([-2, 1, 3]), scale=0.25, zero_point=0
    )
    assert result["value_count"] == 3
    assert result["exact_match_count"] == 2
    assert result["differing_value_count"] == 1
    assert result["exact_match_percent"] == pytest.approx(200 / 3)
    assert result["maximum_integer_difference"] == 1
    assert result["scale"] == pytest.approx(0.25)
    assert result["zero_point"] == 0


def test_quantizer_metadata_reports_integer_semantics(diagnostics):
    class ExampleQuantizer:
        bit_width = 4
        signed = True
        scale = torch.tensor([0.5, 0.25])
        zero_point = torch.tensor([0, 0])
        narrow_range = False
        granularity = "per-channel"
        rounding_mode = "ROUND"

    metadata = diagnostics.inspect_quantizer(ExampleQuantizer())
    assert metadata["bit_width"] == 4
    assert metadata["signed"] is True
    assert metadata["integer_range"] == [-8, 7]
    assert metadata["scale"] == pytest.approx([0.5, 0.25])
    assert metadata["zero_point"] == [0, 0]
    assert metadata["granularity"] == "per-channel"
    assert metadata["rounding_mode"] == "ROUND"


def test_hash_check_utility_detects_mutation_without_writing(diagnostics, tmp_path):
    artifact = tmp_path / "immutable.bin"
    artifact.write_bytes(b"frozen-checkpoint")
    before = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert diagnostics.sha256(artifact) == before
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == before
