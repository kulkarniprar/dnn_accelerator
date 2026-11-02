"""Small, side-effect-conscious utilities for Stage 3D diagnostics.

The helpers operate on already supplied models/tensors. They do not load
CIFAR-10 data, alter quantization configuration, or write artifacts.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn


def _module_modes(model: nn.Module) -> list[tuple[nn.Module, bool]]:
    return [(module, module.training) for module in model.modules()]


def _restore_modes(modes: Sequence[tuple[nn.Module, bool]]) -> None:
    # Assign directly: Module.train() recursively changes child modes, while
    # this snapshot may intentionally contain a mixed train/eval hierarchy.
    for module, was_training in modes:
        module.training = was_training


def _buffer_snapshot(model: nn.Module) -> list[tuple[Tensor, Tensor]]:
    return [(buf, buf.detach().clone()) for buf in model.buffers()]


def _restore_buffers(buffers: Sequence[tuple[Tensor, Tensor]]) -> None:
    with torch.no_grad():
        for target, original in buffers:
            target.copy_(original)


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters(), torch.empty(0)).device


def _model_logits(model: nn.Module, batch: Tensor) -> Tensor:
    result = model(batch)
    if not isinstance(result, Tensor):
        raise TypeError(f"Expected model to return a Tensor, got {type(result).__name__}")
    if result.ndim == 0 or result.shape[0] != batch.shape[0]:
        raise ValueError(
            f"Model output must preserve batch dimension {batch.shape[0]}, got {tuple(result.shape)}"
        )
    if not torch.isfinite(result).all():
        raise ValueError("Model output contains NaN or infinity")
    return result


def compare_batch_outputs(
    model: nn.Module,
    inputs: Tensor,
    batch_sizes: Iterable[int] = (1, 2, 4),
) -> dict[int, Tensor]:
    """Run identical inputs in several batch sizes and return ordered CPU outputs.

    The input row order is preserved and the last partial batch is processed
    without padding. Each result is indexed by the requested batch size and
    contains one output per input row. The model's per-module train/eval flags
    and buffers are restored even if inference raises.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(inputs, Tensor) or inputs.ndim == 0:
        raise TypeError("inputs must be a batched torch.Tensor")
    if inputs.shape[0] == 0:
        raise ValueError("inputs must contain at least one example")
    sizes = tuple(batch_sizes)
    if not sizes or any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in sizes):
        raise ValueError("batch_sizes must contain positive integers")
    if len(set(sizes)) != len(sizes):
        raise ValueError("batch_sizes must not contain duplicates")

    modes = _module_modes(model)
    buffers = _buffer_snapshot(model)
    device = _model_device(model)
    outputs: dict[int, Tensor] = {}
    try:
        model.eval()
        with torch.inference_mode():
            for size in sizes:
                parts = []
                for start in range(0, inputs.shape[0], size):
                    batch = inputs[start : start + size].to(device)
                    parts.append(_model_logits(model, batch).detach().cpu().clone())
                outputs[size] = torch.cat(parts, dim=0)
    finally:
        _restore_buffers(buffers)
        _restore_modes(modes)
    return outputs


def capture_intermediates(
    model: nn.Module,
    inputs: Tensor,
    layer_names: Iterable[str],
) -> dict[str, Tensor]:
    """Capture detached CPU outputs from named semantic modules using hooks.

    Names are resolved from ``model.named_modules()`` (for example ``conv1``
    or ``fc``). If a module is invoked more than once, the last invocation is
    retained under that semantic name. Hooks are always removed and model
    modes/buffers are restored.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(inputs, Tensor) or inputs.ndim == 0 or inputs.shape[0] == 0:
        raise ValueError("inputs must be a non-empty batched torch.Tensor")
    requested = tuple(layer_names)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("layer_names must be non-empty and unique")
    modules = dict(model.named_modules())
    missing = [name for name in requested if name not in modules or not name]
    if missing:
        raise KeyError(f"Requested semantic module(s) not found: {missing}")

    captured: dict[str, Tensor] = {}
    handles = []
    modes = _module_modes(model)
    buffers = _buffer_snapshot(model)

    def make_hook(name: str):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            if not isinstance(output, Tensor):
                raise TypeError(f"Module {name!r} returned {type(output).__name__}, expected Tensor")
            captured[name] = output.detach().cpu().clone()
        return hook

    try:
        for name in requested:
            handles.append(modules[name].register_forward_hook(make_hook(name)))
        model.eval()
        with torch.inference_mode():
            _model_logits(model, inputs.to(_model_device(model)))
    finally:
        for handle in handles:
            handle.remove()
        _restore_buffers(buffers)
        _restore_modes(modes)
    not_called = [name for name in requested if name not in captured]
    if not_called:
        raise RuntimeError(f"Requested module(s) did not execute during forward: {not_called}")
    return captured


def _as_float64_pair(reference: Any, candidate: Any) -> tuple[np.ndarray, np.ndarray]:
    def array(value: Any) -> np.ndarray:
        if isinstance(value, Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float64)

    ref, cand = array(reference), array(candidate)
    if ref.shape != cand.shape:
        raise ValueError(f"Tensor shapes must match exactly, got {ref.shape} and {cand.shape}")
    if ref.size == 0:
        raise ValueError("Cannot compare empty tensors")
    if not np.isfinite(ref).all() or not np.isfinite(cand).all():
        raise ValueError("Comparison tensors must contain only finite values")
    return ref, cand


def tensor_error_metrics(reference: Any, candidate: Any) -> dict[str, float | int]:
    """Compare same-shaped real-valued tensors after conversion to float64."""
    ref, cand = _as_float64_pair(reference, candidate)
    delta = cand - ref
    ref_flat, cand_flat = ref.reshape(-1), cand.reshape(-1)
    ref_norm, cand_norm = np.linalg.norm(ref_flat), np.linalg.norm(cand_flat)
    denominator = ref_norm * cand_norm
    if denominator == 0.0:
        cosine = 1.0 if np.array_equal(ref_flat, cand_flat) else 0.0
    else:
        cosine = float(np.dot(ref_flat, cand_flat) / denominator)
        cosine = float(np.clip(cosine, -1.0, 1.0))
    equal_count = int(np.count_nonzero(ref == cand))
    count = int(ref.size)
    return {
        "mae": float(np.mean(np.abs(delta), dtype=np.float64)),
        "mse": float(np.mean(np.square(delta), dtype=np.float64)),
        "max_abs_error": float(np.max(np.abs(delta), initial=0.0)),
        "cosine_similarity": cosine,
        "exact_match_count": equal_count,
        "exact_match_percent": 100.0 * equal_count / count,
        "differing_element_count": count - equal_count,
        "differing_percent": 100.0 * (count - equal_count) / count,
        "element_count": count,
    }


def relative_error(reference: Any, candidate: Any) -> np.ndarray:
    """Return elementwise relative error with a finite zero-reference convention.

    For a nonzero reference, error is ``abs(candidate-reference)/abs(reference)``.
    When the reference is zero, the absolute difference is used as the relative
    error (equivalent to a unit denominator); equal zeros therefore yield 0.
    """
    ref, cand = _as_float64_pair(reference, candidate)
    difference = np.abs(cand - ref)
    denominator = np.abs(ref)
    denominator = np.where(denominator == 0.0, 1.0, denominator)
    return difference / denominator


def _integer_array(value: Any, name: str) -> np.ndarray:
    if isinstance(value, Tensor):
        if value.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError(f"{name} must use an integer dtype, got {value.dtype}")
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if result.dtype.kind not in "iu":
        raise TypeError(f"{name} must use an integer dtype, got {result.dtype}")
    if result.size == 0:
        raise ValueError(f"{name} must not be empty")
    return result


def compare_integer_values(
    reference: Any,
    candidate: Any,
    scale: float | Sequence[float] | np.ndarray,
    zero_point: int | Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Compare integer representations directly, retaining supplied qparams."""
    ref = _integer_array(reference, "reference")
    cand = _integer_array(candidate, "candidate")
    if ref.shape != cand.shape:
        raise ValueError(f"Integer tensor shapes must match, got {ref.shape} and {cand.shape}")
    scales = np.asarray(scale, dtype=np.float64)
    if scales.size == 0 or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("scale must contain finite positive value(s)")
    zeros = np.asarray(zero_point)
    if zeros.dtype.kind not in "iu" or zeros.size == 0:
        raise TypeError("zero_point must contain integer value(s)")
    difference = np.abs(ref.astype(np.int64) - cand.astype(np.int64))
    equal = ref == cand
    count = int(ref.size)
    return {
        "value_count": count,
        "exact_match_count": int(np.count_nonzero(equal)),
        "exact_match_percent": float(100.0 * np.count_nonzero(equal) / count),
        "differing_value_count": int(np.count_nonzero(~equal)),
        "maximum_integer_difference": int(difference.max(initial=0)),
        "scale": float(scales) if scales.size == 1 else scales.tolist(),
        "zero_point": int(zeros) if zeros.size == 1 else zeros.tolist(),
    }


def _read_property(obj: Any, names: Sequence[str]) -> Any:
    for name in names:
        if not hasattr(obj, name):
            continue
        value = getattr(obj, name)
        try:
            value = value() if callable(value) else value
        except (TypeError, RuntimeError, AttributeError):
            continue
        if value is not None:
            return value
    return None


def _plain_value(value: Any) -> Any:
    if isinstance(value, Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    name = getattr(value, "name", None)
    return str(name if name is not None else value)


def inspect_quantizer(quantizer: Any) -> dict[str, Any]:
    """Extract only quantizer metadata exposed by a Brevitas-like object.

    Missing metadata is returned as ``None`` rather than inferred from a
    class name or an unrelated floating-point output.
    """
    bits_value = _read_property(quantizer, ("bit_width", "bit_width_impl"))
    try:
        bits_array = np.asarray(_plain_value(bits_value)) if bits_value is not None else None
        bits = int(bits_array.reshape(-1)[0]) if bits_array is not None and bits_array.size else None
    except (TypeError, ValueError):
        bits = None

    signed_value = _read_property(quantizer, ("signed", "is_signed", "signedness"))
    if isinstance(signed_value, Tensor):
        signed_value = bool(signed_value.detach().cpu().reshape(-1)[0].item())
    if isinstance(signed_value, np.ndarray):
        signed_value = bool(signed_value.reshape(-1)[0]) if signed_value.size else None
    signed = bool(signed_value) if isinstance(signed_value, (bool, np.bool_)) else None

    # Brevitas 0.13.4 exposes this on QuantProxyBase as ``is_narrow_range``.
    narrow = _read_property(quantizer, ("narrow_range", "narrow", "is_narrow_range"))
    if isinstance(narrow, Tensor):
        narrow = bool(narrow.detach().cpu().reshape(-1)[0].item())
    if not isinstance(narrow, (bool, np.bool_)):
        narrow = None

    integer_range = None
    if bits is not None and bits > 0 and signed is not None:
        qmin = -(1 << (bits - 1)) if signed else 0
        qmax = (1 << (bits - (1 if signed else 0))) - 1
        if narrow:
            qmin += 1
        integer_range = [qmin, qmax]

    scale = _read_property(quantizer, ("scale", "scale_value"))
    zero = _read_property(quantizer, ("zero_point", "zero_point_value"))
    granularity = _read_property(quantizer, ("granularity", "quantization_granularity"))
    per_channel = _read_property(quantizer, ("is_per_channel", "scaling_per_output_channel"))
    if granularity is None and per_channel is not None:
        if isinstance(per_channel, Tensor):
            per_channel = bool(per_channel.detach().cpu().reshape(-1)[0].item())
        granularity = "per-channel" if bool(per_channel) else "per-tensor"
    if granularity is None:
        scaling_impl = getattr(quantizer, "scaling_impl", None)
        if scaling_impl is not None:
            channel_flag = _read_property(scaling_impl, ("is_per_channel", "scaling_per_output_channel"))
            if channel_flag is not None:
                if isinstance(channel_flag, Tensor):
                    channel_flag = bool(channel_flag.detach().cpu().reshape(-1)[0].item())
                granularity = "per-channel" if bool(channel_flag) else "per-tensor"
    if granularity is None and scale is not None:
        # Brevitas' per-channel proxies expose one scale per channel (often
        # shaped [C, 1, ...]); this is observable metadata, unlike guessing
        # from the quantizer class name.
        scale_array = np.asarray(_plain_value(scale))
        if scale_array.size > 1:
            granularity = "per-channel"
        elif scale_array.size == 1:
            granularity = "per-tensor"

    rounding = _read_property(quantizer, ("rounding_mode", "rounding"))
    if rounding is None:
        rounding_impl = getattr(quantizer, "rounding_impl", None)
        if rounding_impl is None:
            tensor_quant = getattr(quantizer, "tensor_quant", None)
            rounding_impl = getattr(tensor_quant, "rounding_impl", None) if tensor_quant is not None else None
        if rounding_impl is not None:
            rounding = type(rounding_impl).__name__

    return {
        "bit_width": bits,
        "signed": signed,
        "integer_range": integer_range,
        "scale": _plain_value(scale),
        "zero_point": _plain_value(zero),
        "granularity": _plain_value(granularity),
        "rounding_mode": _plain_value(rounding),
        "narrow_range": bool(narrow) if narrow is not None else None,
    }


def sha256(path: str | Path) -> str:
    """Return a file's SHA-256 hex digest without writing or altering it."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {source}")
    digest = hashlib.sha256()
    try:
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise OSError(f"Unable to read file for SHA-256 hashing: {source}: {exc}") from exc
    return digest.hexdigest()
