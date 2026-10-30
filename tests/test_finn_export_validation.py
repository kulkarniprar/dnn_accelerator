"""Lightweight unit tests for Stage 3 phases A-D (no FINN/runtime build)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_finn_export_validation import (  # noqa: E402
    MODELS,
    metric_summary,
    precision_assignment,
    quantizer_metadata,
    reconstruct_model,
    sha256,
)


def test_model_configurations_are_exact_and_mixed_changes_only_conv4():
    assert MODELS == ("int8_reference", "mixed_conv4_int4")
    int8 = precision_assignment("int8_reference")
    mixed = precision_assignment("mixed_conv4_int4")
    assert all(p == {"weight_bits": 8, "activation_bits": 8} for p in int8.values())
    for layer in ("conv1", "conv2", "conv3", "fc"):
        assert mixed[layer] == int8[layer]
    assert mixed["conv4"] == {"weight_bits": 4, "activation_bits": 4}


def test_metric_summary_identical_and_known_logits():
    logits = np.zeros((2, 10), dtype=np.float32)
    logits[0, 3] = 1.0
    logits[1, 7] = 2.0
    same = metric_summary(logits, logits.copy())
    assert same["logit_mae"] == 0.0
    assert same["logit_mse"] == 0.0
    assert same["prediction_disagreement_count"] == 0
    changed = logits.copy()
    changed[0, 3] = -1.0
    metrics = metric_summary(logits, changed)
    assert metrics["prediction_disagreement_count"] == 1
    assert metrics["prediction_disagreement_rate"] == pytest.approx(0.5)
    assert metrics["logit_max_absolute_error"] == pytest.approx(2.0)


def test_reconstruction_loads_brevitas_state_and_expected_precision():
    resolved = __import__("yaml").safe_load((ROOT / "artifacts/quantization/quantization_config_resolved.yaml").read_text())
    baseline = resolved["baseline"]
    ckpt = torch.load(ROOT / "artifacts/checkpoints/best_model.pt", map_location="cpu", weights_only=False)
    for name in MODELS:
        model, assignment = reconstruct_model(name, baseline, ckpt, torch.device("cpu"))
        assert model.training is False
        with torch.inference_mode():
            result = model(torch.zeros(1, 3, 32, 32))
        assert result.shape == (1, 10) and torch.isfinite(result).all()
        assert assignment == precision_assignment(name)
        details = quantizer_metadata(model)
        assert details["conv4"]["weight"]["bit_width"] == assignment["conv4"]["weight_bits"]
        assert details["conv4"]["activation"]["bit_width"] == assignment["conv4"]["activation_bits"]


def test_checkpoint_hash_is_unchanged():
    path = ROOT / "artifacts/checkpoints/best_model.pt"
    if path.exists():
        assert sha256(path) == "f81888eb3e08a657f57fc5c1c4e3a0f72d96f796163eeb330ddd3725b921783c"


def test_qonnx_export_dependencies_reported_independently():
    import importlib.util
    from experiments.run_finn_export_validation import inspect_environment

    env = inspect_environment()
    assert env["packages"]["brevitas"]["available"]
    assert env["packages"]["torch"]["available"]
    # Availability is discovered, not assumed, so this test remains portable.
    assert env["packages"]["onnx"]["available"] == (importlib.util.find_spec("onnx") is not None)
    assert env["packages"]["qonnx"]["available"] == (importlib.util.find_spec("qonnx") is not None)
