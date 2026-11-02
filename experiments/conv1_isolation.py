"""Small controlled helpers for Conv1 batch/backend isolation."""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


def capture_conv1_execution(model: nn.Module, inputs: Tensor) -> tuple[Tensor, Tensor]:
    """Return Conv1 input and full-model Conv1 output for one batch."""
    if not hasattr(model, "conv1") or not isinstance(model.conv1, nn.Module):
        raise TypeError("Model must expose Conv1 as model.conv1")
    captured: dict[str, Tensor] = {}

    def pre_hook(_module, args):
        captured["input"] = args[0].detach().clone()

    def forward_hook(_module, _args, output):
        if not torch.is_tensor(output):
            raise TypeError(f"Conv1 returned {type(output).__name__}, expected Tensor")
        captured["output"] = output.detach().clone()

    pre = model.conv1.register_forward_pre_hook(pre_hook)
    post = model.conv1.register_forward_hook(forward_hook)
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            logits = model(inputs)
    finally:
        pre.remove()
        post.remove()
        for module, training in modes:
            module.training = training
    if set(captured) != {"input", "output"}:
        raise RuntimeError("Conv1 hooks did not capture both input and output")
    if not torch.is_tensor(logits):
        raise TypeError(f"Full model returned {type(logits).__name__}, expected Tensor")
    captured["logits"] = logits.detach().clone()
    return captured["input"], captured["output"], captured["logits"]


def run_isolated_conv1(module: nn.Module, inputs: Tensor) -> Tensor:
    """Run the existing Conv1 module directly, without replacing it."""
    if not isinstance(module, nn.Module):
        raise TypeError("module must be the model's existing Conv1 module")
    with torch.inference_mode():
        output = module(inputs)
    if not torch.is_tensor(output) or output.shape[0] != inputs.shape[0]:
        raise ValueError("Independent Conv1 output has an invalid type or batch dimension")
    if not torch.isfinite(output).all():
        raise ValueError("Independent Conv1 output is non-finite")
    return output.detach().clone()


def execute_full_batch_context(
    model: nn.Module,
    conv1: nn.Module,
    context: Tensor,
    batch_size: int,
    selected_rows: list[int],
) -> tuple[dict[str, Tensor], list[dict[str, Any]]]:
    """Capture selected Conv1 outputs from complete context batches.

    Returns per selected sample model input, full-model Conv1, isolated Conv1,
    and full-model logits. An incomplete terminal batch is processed as-is.
    Selected rows are emitted in the given order.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if len(set(selected_rows)) != len(selected_rows) or any(i < 0 or i >= len(context) for i in selected_rows):
        raise ValueError("selected_rows must be unique valid context row indices")
    selected_lookup = {row: i for i, row in enumerate(selected_rows)}
    per_name: dict[str, list[Tensor | None]] = {
        "model_input": [None] * len(selected_rows),
        "full_model_conv1": [None] * len(selected_rows),
        "isolated_conv1": [None] * len(selected_rows),
        "full_model_logits": [None] * len(selected_rows),
    }
    executions = []
    device = next(model.parameters(), torch.empty(0)).device
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(context), batch_size):
                stop = min(start + batch_size, len(context))
                batch = context[start:stop].to(device)
                inputs, full_output, logits = capture_conv1_execution(model, batch)
                isolated = run_isolated_conv1(conv1, inputs)
                if not torch.is_tensor(logits) or logits.ndim != 2 or logits.shape[1] != 10:
                    raise ValueError("Full model must return [N, 10] logits")
                local_selected = [(selected_lookup[row], row - start) for row in selected_rows if start <= row < stop]
                for output_index, local_index in local_selected:
                    per_name["model_input"][output_index] = inputs[local_index].detach().cpu().clone()
                    per_name["full_model_conv1"][output_index] = full_output[local_index].detach().cpu().clone()
                    per_name["isolated_conv1"][output_index] = isolated[local_index].detach().cpu().clone()
                    per_name["full_model_logits"][output_index] = logits[local_index].detach().cpu().clone()
                executions.append({
                    "context_start": start,
                    "context_stop": stop,
                    "actual_batch_size": int(batch.shape[0]),
                    "input_shape": list(inputs.shape),
                    "input_stride": list(inputs.stride()),
                    "input_dtype": str(inputs.dtype),
                    "weight_shape": list(conv1.weight.shape),
                    "weight_stride": list(conv1.weight.stride()),
                    "weight_dtype": str(conv1.weight.dtype),
                    "input_contiguous": bool(inputs.is_contiguous()),
                    "weight_contiguous": bool(conv1.weight.is_contiguous()),
                    "full_vs_isolated_exact": bool(torch.equal(full_output, isolated)),
                    "full_vs_isolated_max_abs": float((full_output - isolated).abs().max().item()),
                })
    finally:
        for module, training in modes:
            module.training = training
    if any(any(value is None for value in values) for values in per_name.values()):
        raise RuntimeError("Selected Conv1 outputs were not collected for every sample")
    result = {name: torch.stack([x for x in values if x is not None]) for name, values in per_name.items()}
    return result, executions
