import torch
from torch import nn
import yaml

from experiments.layerwise_diagnostics import (
    CAPTURE_NAMES,
    capture_layerwise_batches,
    identify_first_divergence,
    layerwise_metrics,
)
from experiments.run_batch_consistency import _quantization_state
from experiments.run_finn_export_validation import reconstruct_model


class TinyQuantStyleCNN(nn.Module):
    """Small pointwise model exposing the SimpleCNN semantic module paths."""

    def __init__(self):
        super().__init__()
        self.fp = nn.Module()
        self.conv1 = nn.Conv2d(3, 3, 1, bias=False)
        self.fp.relu1 = nn.ReLU(inplace=True)
        self.fp.pool1 = nn.Identity()
        self.quant_pool1 = nn.Identity()
        self.conv2 = nn.Conv2d(3, 3, 1, bias=False)
        self.fp.relu2 = nn.ReLU(inplace=True)
        self.fp.pool2 = nn.Identity()
        self.quant_pool2 = nn.Identity()
        self.conv3 = nn.Conv2d(3, 3, 1, bias=False)
        self.fp.relu3 = nn.ReLU(inplace=True)
        self.quant_conv3 = nn.Identity()
        self.conv4 = nn.Conv2d(3, 3, 1, bias=False)
        self.fp.relu4 = nn.ReLU(inplace=True)
        self.quant_conv4 = nn.Identity()
        self.fp.gap = nn.AdaptiveAvgPool2d(1)
        self.quant_gap = nn.Identity()
        self.fc = nn.Linear(3, 10)
        self.register_buffer("diagnostic_buffer", torch.tensor([1.0]))

    def forward(self, x):
        x = self.quant_pool1(self.fp.pool1(self.fp.relu1(self.conv1(x))))
        x = self.quant_pool2(self.fp.pool2(self.fp.relu2(self.conv2(x))))
        x = self.quant_conv3(self.fp.relu3(self.conv3(x)))
        x = self.quant_conv4(self.fp.relu4(self.conv4(x)))
        x = self.quant_gap(self.fp.gap(x)).flatten(1)
        return self.fc(x)


def test_capture_covers_semantic_stages_and_shapes():
    model = TinyQuantStyleCNN().eval()
    inputs = torch.rand(3, 3, 4, 4)
    captured, metadata = capture_layerwise_batches(model, inputs, batch_size=2)
    assert tuple(captured) == CAPTURE_NAMES
    assert captured["input"].shape == (3, 3, 4, 4)
    assert captured["conv1_output"].shape == (3, 3, 4, 4)
    assert captured["pool2_output"].shape == (3, 3, 4, 4)
    assert captured["gap_output"].shape == (3, 3, 1, 1)
    assert captured["flatten_output"].shape == (3, 3)
    assert captured["fc_logits"].shape == (3, 10)
    assert metadata["activation_quant_conv4_post"]["quantized_or_floating_point"] == "fake_quantized_dequantized_float"
    assert metadata["fc_logits"]["data_type"] == "torch.float32"


def test_capture_preserves_sample_alignment_with_incomplete_batch():
    model = TinyQuantStyleCNN().eval()
    inputs = torch.arange(5 * 3 * 2 * 2, dtype=torch.float32).reshape(5, 3, 2, 2)
    selected = [4, 1]
    captures, _ = capture_layerwise_batches(model, inputs, batch_size=2, selected_rows=selected)
    full, _ = capture_layerwise_batches(model, inputs, batch_size=2)
    for point in CAPTURE_NAMES:
        torch.testing.assert_close(captures[point], full[point][selected], rtol=0, atol=0)


def test_capture_repeats_exactly_and_restores_model_state():
    model = TinyQuantStyleCNN().train()
    inputs = torch.rand(3, 3, 3, 3)
    params_before = {name: value.detach().clone() for name, value in model.named_parameters()}
    buffers_before = {name: value.detach().clone() for name, value in model.named_buffers()}
    first, _ = capture_layerwise_batches(model, inputs, batch_size=2)
    second, _ = capture_layerwise_batches(model, inputs, batch_size=2)
    assert model.training
    for name, module in model.named_modules():
        assert module.training, name
    for point in CAPTURE_NAMES:
        torch.testing.assert_close(first[point], second[point], rtol=0, atol=0)
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, params_before[name], rtol=0, atol=0)
    for name, value in model.named_buffers():
        torch.testing.assert_close(value, buffers_before[name], rtol=0, atol=0)
    # Hooks are removed after capture.
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())


def test_layerwise_metrics_and_first_divergence():
    reference = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    candidate = torch.tensor([[0.0, 2.0], [0.0, 3.0]])
    metrics = layerwise_metrics(reference, candidate)
    assert metrics["mae"] == 0.75
    assert metrics["mse"] == 1.25
    assert metrics["rmse"] == 1.25**0.5
    assert metrics["max_abs_error"] == 2.0
    assert metrics["exact_match_percent"] == 50.0
    assert metrics["differing_element_count"] == 2
    assert torch.isfinite(torch.tensor(metrics["maximum_relative_error"]))
    order = ("input", "conv1_output", "quant_post", "fc_logits")
    by_point = {
        "input": {"differing_element_count": 0},
        "conv1_output": {"differing_element_count": 0},
        "quant_post": {"differing_element_count": 1},
        "fc_logits": {"differing_element_count": 3},
    }
    assert identify_first_divergence(order, by_point) == "quant_post"


def test_brevitas_capture_preserves_quantizer_parameters_and_state():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    resolved = yaml.safe_load(
        (root / "artifacts/quantization/quantization_config_resolved.yaml").read_text()
    )
    checkpoint = torch.load(
        root / "artifacts/checkpoints/best_model.pt",
        map_location="cpu",
        weights_only=False,
    )
    model, _assignment = reconstruct_model(
        "int8_reference", resolved["baseline"], checkpoint, torch.device("cpu")
    )
    quantizers_before = _quantization_state(model)
    parameters_before = {name: value.detach().clone() for name, value in model.named_parameters()}
    captures, _ = capture_layerwise_batches(
        model, torch.zeros(2, 3, 32, 32), batch_size=2
    )
    assert captures["fc_logits"].shape == (2, 10)
    assert _quantization_state(model) == quantizers_before
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, parameters_before[name], rtol=0, atol=0)
