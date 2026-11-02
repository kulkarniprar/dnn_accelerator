"""Intermediate activation capture helpers for Stage 3D.2."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from experiments.numerical_diagnostics import relative_error, tensor_error_metrics


# name, module path, hook kind, semantic meaning
CAPTURE_POINTS = (
    ("input", None, "input", "Normalized model input"),
    ("conv1_output", "conv1", "forward", "Conv1 output before ReLU1"),
    ("relu1_output", "fp.relu1", "forward", "Post-ReLU1"),
    ("pool1_output", "fp.pool1", "forward", "Post-MaxPool1"),
    ("activation_quant_conv1_pre", "quant_pool1", "pre", "Input to Conv1 activation quantizer"),
    ("activation_quant_conv1_post", "quant_pool1", "forward", "Output of Conv1 activation quantizer"),
    ("conv2_output", "conv2", "forward", "Conv2 output before ReLU2"),
    ("relu2_output", "fp.relu2", "forward", "Post-ReLU2"),
    ("pool2_output", "fp.pool2", "forward", "Post-MaxPool2"),
    ("activation_quant_conv2_pre", "quant_pool2", "pre", "Input to Conv2 activation quantizer"),
    ("activation_quant_conv2_post", "quant_pool2", "forward", "Output of Conv2 activation quantizer"),
    ("conv3_output", "conv3", "forward", "Conv3 output before ReLU3"),
    ("relu3_output", "fp.relu3", "forward", "Post-ReLU3"),
    ("activation_quant_conv3_pre", "quant_conv3", "pre", "Input to Conv3 activation quantizer"),
    ("activation_quant_conv3_post", "quant_conv3", "forward", "Output of Conv3 activation quantizer"),
    ("conv4_output", "conv4", "forward", "Conv4 output before ReLU4"),
    ("relu4_output", "fp.relu4", "forward", "Post-ReLU4"),
    ("activation_quant_conv4_pre", "quant_conv4", "pre", "Input to Conv4 activation quantizer"),
    ("activation_quant_conv4_post", "quant_conv4", "forward", "Output of Conv4 activation quantizer"),
    ("gap_output", "fp.gap", "forward", "Global average pooling output"),
    ("activation_quant_fc_pre", "quant_gap", "pre", "Input to final activation quantizer"),
    ("activation_quant_fc_post", "quant_gap", "forward", "Output of final activation quantizer"),
    ("flatten_output", "fc", "pre", "Flattened feature vector passed to FC"),
    ("fc_logits", "fc", "forward", "Final logits"),
)
CAPTURE_NAMES = tuple(point[0] for point in CAPTURE_POINTS)


def _value_tensor(value: Any, name: str) -> tuple[Tensor, dict[str, Any]]:
    object_type = type(value).__name__
    extra: dict[str, Any] = {}
    if torch.is_tensor(value):
        tensor = value
    elif hasattr(value, "value") and torch.is_tensor(value.value):
        # Brevitas QuantTensor.value is its real-valued/dequantized view.
        tensor = value.value
        for field in ("scale", "zero_point", "bit_width", "signed"):
            if hasattr(value, field):
                v = getattr(value, field)
                extra[field] = v.detach().cpu().tolist() if torch.is_tensor(v) else v
    else:
        raise TypeError(f"{name} returned unsupported {object_type}; expected Tensor or QuantTensor")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values")
    return tensor, {"captured_object_type": object_type, "quant_tensor_fields": extra}


def capture_layerwise_batches(
    model: nn.Module,
    inputs: Tensor,
    batch_size: int,
    selected_rows: list[int] | None = None,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Capture semantic outputs, preserving selected row order and model state.

    Input may contain multiple execution batches. Only selected output rows
    are retained, allowing full-batch validation context without storing every
    context activation. The incomplete final batch is run without padding.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be torch.nn.Module")
    if not torch.is_tensor(inputs) or inputs.ndim < 2 or inputs.shape[0] == 0:
        raise ValueError("inputs must be a non-empty batched tensor")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if selected_rows is None:
        selected_rows = list(range(len(inputs)))
    if not selected_rows or len(set(selected_rows)) != len(selected_rows):
        raise ValueError("selected_rows must be non-empty and unique")
    if any(not isinstance(i, int) or i < 0 or i >= len(inputs) for i in selected_rows):
        raise IndexError("selected_rows contains an invalid input row")

    modules = dict(model.named_modules())
    required = sorted({path for _, path, _, _ in CAPTURE_POINTS if path is not None})
    missing = [path for path in required if path not in modules]
    if missing:
        raise KeyError(f"Missing semantic capture modules: {missing}")

    rows: dict[str, list[Tensor | None]] = {name: [None] * len(selected_rows) for name in CAPTURE_NAMES}
    metadata: dict[str, dict[str, Any]] = {}
    shapes: dict[str, list[list[int]]] = {name: [] for name in CAPTURE_NAMES}
    lookup = {input_row: output_row for output_row, input_row in enumerate(selected_rows)}
    active: list[tuple[int, int]] = []
    device = next(model.parameters(), torch.empty(0)).device
    modes = [(module, module.training) for module in model.modules()]
    buffers = [(buf, buf.detach().clone()) for buf in model.buffers()]
    handles = []

    def save(name: str, raw: Any, batch_count: int) -> None:
        tensor, detail = _value_tensor(raw, name)
        if tensor.shape[0] != batch_count:
            raise ValueError(f"{name} output batch dimension does not match its input")
        shape = list(tensor.shape)
        if shape not in shapes[name]:
            shapes[name].append(shape)
        if name not in metadata:
            spec = next(point for point in CAPTURE_POINTS if point[0] == name)
            is_post = name.startswith("activation_quant_") and name.endswith("_post")
            is_pre = name.startswith("activation_quant_") and name.endswith("_pre")
            metadata[name] = {
                "semantic_layer_name": name,
                "module_path": spec[1],
                "hook_position": spec[2],
                "semantic_meaning": spec[3],
                "numeric_representation": (
                    "Brevitas fake-quantized activation returned as dequantized floating-point Tensor" if is_post
                    else "floating-point value immediately before activation fake quantization" if is_pre
                    else "floating-point Tensor"
                ),
                "quantized_or_floating_point": "fake_quantized_dequantized_float" if is_post else "floating_point",
                "captured_object_type": detail["captured_object_type"],
                "quant_tensor_fields": detail["quant_tensor_fields"],
                "batch_tensor_shape": shape,
                "sample_tensor_shape": list(tensor.shape[1:]),
                "data_type": str(tensor.dtype),
                "device": str(tensor.device),
                "tensor_stride": list(tensor.stride()),
                "contiguous": bool(tensor.is_contiguous()),
            }
        for output_row, local_row in active:
            rows[name][output_row] = tensor[local_row].detach().cpu().clone()

    def output_hook(name: str):
        def hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            batch_count = int(args[0].shape[0]) if args and torch.is_tensor(args[0]) else int(_value_tensor(output, name)[0].shape[0])
            save(name, output, batch_count)
        return hook

    def input_hook(name: str):
        def hook(_module: nn.Module, args: tuple[Any, ...]) -> None:
            if not args:
                raise ValueError(f"{name} pre-hook received no input")
            save(name, args[0], int(args[0].shape[0]))
        return hook

    for name, path, kind, _meaning in CAPTURE_POINTS:
        if path is None or kind == "input":
            continue
        handle = modules[path].register_forward_pre_hook(input_hook(name)) if kind == "pre" else modules[path].register_forward_hook(output_hook(name))
        handles.append(handle)

    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(inputs), batch_size):
                stop = min(start + batch_size, len(inputs))
                batch = inputs[start:stop].to(device)
                active = [(lookup[row], row - start) for row in selected_rows if start <= row < stop]
                save("input", batch, len(batch))
                logits, _ = _value_tensor(model(batch), "model output")
                if logits.ndim != 2 or logits.shape[1] != 10:
                    raise ValueError(f"Expected [N, 10] logits, got {tuple(logits.shape)}")
    finally:
        for handle in handles:
            handle.remove()
        with torch.no_grad():
            for target, original in buffers:
                target.copy_(original)
        for module, training in modes:
            module.training = training

    missing_rows = [name for name, values in rows.items() if any(value is None for value in values)]
    if missing_rows:
        raise RuntimeError(f"Capture points missing selected sample outputs: {missing_rows}")
    captured = {name: torch.stack([value for value in values if value is not None]) for name, values in rows.items()}
    for name in CAPTURE_NAMES:
        metadata[name]["observed_batch_shapes"] = shapes[name]
        metadata[name]["selected_sample_count"] = len(selected_rows)
        metadata[name]["sample_order_preserved"] = True
    return captured, metadata


def layerwise_metrics(reference: Tensor | np.ndarray, candidate: Tensor | np.ndarray) -> dict[str, float | int]:
    """Compare dequantized real-valued activations, with finite zero-safe relative error."""
    metrics = tensor_error_metrics(reference, candidate)
    rel = relative_error(reference, candidate)
    return {
        **metrics,
        "rmse": math.sqrt(float(metrics["mse"])),
        "maximum_relative_error": float(np.max(rel, initial=0.0)),
    }


def identify_first_divergence(order: tuple[str, ...], metrics_by_point: dict[str, dict[str, Any]]) -> str | None:
    """Return the earliest capture with at least one unequal element."""
    return next((point for point in order if metrics_by_point[point]["differing_element_count"] > 0), None)
