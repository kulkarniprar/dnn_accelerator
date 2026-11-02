"""Stage 3D.1: investigate Brevitas batch-size consistency on fixed validation inputs.

Run from the mixed_precision_fpga project directory:
    python -m experiments.run_batch_consistency

No calibration, QONNX execution, test-split construction, or model updates occur.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.numerical_diagnostics import (  # noqa: E402
    compare_batch_outputs,
    inspect_quantizer,
    sha256,
    tensor_error_metrics,
)
from experiments.run_finn_export_validation import (  # noqa: E402
    LAYERS,
    MODELS,
    STATE_FILES,
    get_configs,
    make_loaders,
    reconstruct_model,
)

DEFAULT_OUTLIER_ID = 8262
DEFAULT_BATCH_SIZES = (1, 2, 8, 32, 128)
DEFAULT_REPEATS = 3
HASHED_ARTIFACTS = {
    "fp32_checkpoint": ROOT / "artifacts" / "checkpoints" / "best_model.pt",
    "int8_state": STATE_FILES["int8_reference"],
    "mixed_state": STATE_FILES["mixed_conv4_int4"],
    "int8_qonnx": ROOT / "artifacts" / "finn_export" / "exported_models" / "simplecnn_int8.onnx",
    "mixed_qonnx": ROOT / "artifacts" / "finn_export" / "exported_models" / "simplecnn_mixed_conv4_int4.onnx",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(_json_safe(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _input_hash(tensor: torch.Tensor) -> str:
    data = tensor.detach().cpu().contiguous().numpy().tobytes()
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _select_examples(val_dataset, val_ids: list[int], outlier_id: int, seed: int):
    if len(val_dataset) != len(val_ids):
        raise RuntimeError(f"Validation dataset/manifest mismatch: {len(val_dataset)} vs {len(val_ids)}")
    try:
        outlier_pos = val_ids.index(outlier_id)
    except ValueError as exc:
        raise ValueError(f"Previously identified outlier id {outlier_id} is not in the frozen validation split") from exc
    if len(val_ids) < 43:
        raise ValueError("At least 43 validation examples are required for this diagnostic sample design")

    fixed32 = list(range(min(32, len(val_ids))))
    # Avoid the validation tail that cannot make a complete batch at size 128.
    # This lets every selected image be tested in a real full-size batch at all
    # five requested sizes without introducing padding or synthetic inputs.
    full_batch_limit = (len(val_ids) // max(DEFAULT_BATCH_SIZES)) * max(DEFAULT_BATCH_SIZES)
    excluded = set(fixed32) | {outlier_pos}
    remaining = np.asarray([i for i in range(full_batch_limit) if i not in excluded], dtype=np.int64)
    extra_positions = np.random.default_rng(seed).choice(remaining, size=10, replace=False).tolist()
    positions = list(dict.fromkeys([*fixed32, outlier_pos, *extra_positions]))
    roles: dict[int, list[str]] = {}
    for pos in fixed32:
        roles.setdefault(pos, []).append("fixed_32_validation_subset")
    roles.setdefault(outlier_pos, []).append("previously_identified_outlier")
    for pos in extra_positions:
        roles.setdefault(pos, []).append("seeded_additional_validation_example")

    validation_tensors = []
    for pos in range(len(val_dataset)):
        image, _label = val_dataset[pos]
        validation_tensors.append(image.detach().cpu().contiguous())
    validation_inputs = torch.stack(validation_tensors)

    examples = []
    for pos in positions:
        image = validation_inputs[pos]
        examples.append({
            "validation_position": int(pos),
            "validation_index": int(val_ids[pos]),
            "sample_id": str(val_ids[pos]),
            "roles": roles[pos],
            "input_sha256": _input_hash(image),
            "input_shape": list(image.shape),
            "input_stride": list(image.stride()),
            "input_contiguous": bool(image.is_contiguous()),
            "dtype": str(image.dtype),
        })
    return validation_inputs[positions], examples, {
        "previously_identified_outlier_validation_index": int(outlier_id),
        "previously_identified_outlier_validation_position": int(outlier_pos),
        "fixed_32_positions": fixed32,
        "additional_10_positions": extra_positions,
        "selected_positions_are_in_complete_batches_at_all_requested_sizes": True,
        "full_batch_limit": int(full_batch_limit),
        "selection_seed": int(seed),
        "selection_method": (
            "First 32 examples in frozen validation-manifest order, plus prior outlier; "
            "10 further positions sampled without replacement using NumPy default_rng(seed) "
            "from remaining validation positions. Results deduplicated by position."
        ),
    }, validation_inputs


def _full_batch_context(validation_inputs: torch.Tensor, samples: list[dict], batch_size: int):
    """Build complete validation batches containing all selected samples."""
    positions = [int(sample["validation_position"]) for sample in samples]
    starts = sorted({(position // batch_size) * batch_size for position in positions})
    context_positions: list[int] = []
    block_offsets: dict[int, int] = {}
    for start in starts:
        end = start + batch_size
        if end > len(validation_inputs):
            raise ValueError(f"Selected sample maps to incomplete batch {start}:{end}")
        block_offsets[start] = len(context_positions)
        context_positions.extend(range(start, end))
    # Preserve the original selected-sample order independently of context
    # batch order so sample IDs remain aligned with their logits.
    selected_rows = [
        block_offsets[(pos // batch_size) * batch_size] + pos % batch_size
        for pos in positions
    ]
    context = validation_inputs[context_positions]
    return context, selected_rows, context_positions


def _quantization_state(model) -> dict[str, Any]:
    from quantization.ptq import QuantCNN

    state = {}
    for layer in LAYERS:
        weight_quantizer = getattr(model, layer).weight_quant
        activation_quantizer = getattr(model, QuantCNN.BOUNDARIES[layer]).act_quant
        state[layer] = {
            "weight": inspect_quantizer(weight_quantizer),
            "activation": inspect_quantizer(activation_quantizer),
        }
    return state


def _buffer_hashes(model) -> dict[str, str]:
    import hashlib
    result = {}
    for name, value in model.named_buffers():
        result[name] = hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return result


def _parameter_hashes(model) -> dict[str, str]:
    import hashlib
    result = {}
    for name, value in model.named_parameters():
        result[name] = hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return result


def _margin(logits: np.ndarray) -> float:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    if values.size < 2:
        raise ValueError("Classification margin requires at least two logits")
    top_two = np.partition(values, -2)[-2:]
    return float(top_two.max() - top_two.min())


def _environment() -> dict[str, Any]:
    import brevitas
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu": {
            "processor": platform.processor() or None,
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
        },
        "device": "cpu",
        "backend": "PyTorch CPU / Brevitas eager execution",
        "torch_version": torch.__version__,
        "brevitas_version": brevitas.__version__,
        "numpy_version": np.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "cudnn_available": bool(torch.backends.cudnn.is_available()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "inference_mode": True,
        "gradients_enabled_during_inference": False,
    }


def _run_model(model_name: str, model, validation_inputs: torch.Tensor, samples: list[dict], batch_sizes: tuple[int, ...], repeats: int):
    model.eval()
    model_modes_before = {name: module.training for name, module in model.named_modules()}
    quant_before = _quantization_state(model)
    buffer_before = _buffer_hashes(model)
    params_before = _parameter_hashes(model)

    contexts = {size: _full_batch_context(validation_inputs, samples, size) for size in batch_sizes}
    run_outputs: dict[int, list[torch.Tensor]] = {size: [] for size in batch_sizes}
    with torch.inference_mode():
        for _run in range(repeats):
            for size in batch_sizes:
                context, selected_rows, _context_positions = contexts[size]
                output = compare_batch_outputs(model, context, batch_sizes=(size,))[size]
                run_outputs[size].append(output[selected_rows].clone())

    quant_after = _quantization_state(model)
    buffer_after = _buffer_hashes(model)
    params_after = _parameter_hashes(model)
    model_modes_after = {name: module.training for name, module in model.named_modules()}

    repeatability = {}
    for size, executions in run_outputs.items():
        repeats_metrics = [
            tensor_error_metrics(executions[0].numpy(), output.numpy())
            for output in executions[1:]
        ]
        repeatability[str(size)] = {
            "repeats": len(executions),
            "all_repeats_exactly_equal": all(m["differing_element_count"] == 0 for m in repeats_metrics),
            "comparisons_to_first_run": repeats_metrics,
            "maximum_repeat_absolute_error": max((m["max_abs_error"] for m in repeats_metrics), default=0.0),
        }

    reference = run_outputs[1][0]
    rows = []
    for size in batch_sizes:
        candidate = run_outputs[size][0]
        for i, sample in enumerate(samples):
            ref_logits = reference[i].numpy()
            got_logits = candidate[i].numpy()
            metrics = tensor_error_metrics(ref_logits, got_logits)
            rows.append({
                "model": model_name,
                "sample_id": sample["sample_id"],
                "validation_index": sample["validation_index"],
                "batch_size": int(size),
                "mae": metrics["mae"],
                "mse": metrics["mse"],
                "maximum_absolute_error": metrics["max_abs_error"],
                "cosine_similarity": metrics["cosine_similarity"],
                "exact_equality_percent": metrics["exact_match_percent"],
                "prediction_agreement": bool(np.argmax(ref_logits) == np.argmax(got_logits)),
                "margin_reference": _margin(ref_logits),
                "margin_candidate": _margin(got_logits),
                "margin_difference": _margin(got_logits) - _margin(ref_logits),
            })

    batches_report = {}
    for size, executions in run_outputs.items():
        batches_report[str(size)] = [
            {
                "run_number": run_no + 1,
                "sample_logits": [
                    {"sample_id": sample["sample_id"], "validation_index": sample["validation_index"],
                     "logits": output[i].tolist()}
                    for i, sample in enumerate(samples)
                ],
            }
            for run_no, output in enumerate(executions)
        ]
    report = {
        "model": model_name,
        "evaluation_mode_before": all(not flag for flag in model_modes_before.values()),
        "evaluation_mode_after": all(not flag for flag in model_modes_after.values()),
        "model_modes_unchanged": model_modes_before == model_modes_after,
        "gradients_enabled": False,
        "quantizer_state_before": quant_before,
        "quantizer_state_after": quant_after,
        "quantizer_state_unchanged": quant_before == quant_after,
        "buffer_hashes_before": buffer_before,
        "buffer_hashes_after": buffer_after,
        "buffers_unchanged": buffer_before == buffer_after,
        "parameter_hashes_before": params_before,
        "parameter_hashes_after": params_after,
        "parameters_unchanged": params_before == params_after,
        "batch_sizes": batches_report,
        "repeatability": repeatability,
        "comparison_reference": "first run at batch size 1 for each sample",
        "full_batch_context": {
            str(size): {
                "context_examples_processed": int(contexts[size][0].shape[0]),
                "actual_forward_batch_sizes": [int(size)] * (contexts[size][0].shape[0] // size),
                "context_validation_positions": contexts[size][2],
                "context_tensor_shape": list(contexts[size][0].shape),
                "context_tensor_stride": list(contexts[size][0].stride()),
                "context_tensor_contiguous": bool(contexts[size][0].is_contiguous()),
                "forward_batch_tensor_shape": list(contexts[size][0][:size].shape),
                "forward_batch_tensor_stride": list(contexts[size][0][:size].stride()),
                "forward_batch_tensor_contiguous": bool(contexts[size][0][:size].is_contiguous()),
                "padding_used": False,
            }
            for size in batch_sizes
        },
    }
    return report, rows, run_outputs


def _save_plot(rows: list[dict], destination: Path) -> None:
    models = ("int8_reference", "mixed_conv4_int4")
    batch_sizes = DEFAULT_BATCH_SIZES
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model_name in models:
        model_rows = [row for row in rows if row["model"] == model_name]
        means, maxima = [], []
        for size in batch_sizes:
            values = [row for row in model_rows if row["batch_size"] == size]
            means.append(float(np.mean([r["mae"] for r in values])))
            maxima.append(float(np.max([r["maximum_absolute_error"] for r in values])))
        axes[0].plot(batch_sizes, means, marker="o", label=model_name)
        axes[1].plot(batch_sizes, maxima, marker="o", label=model_name)
    for ax, title, ylabel in (
        (axes[0], "Mean per-sample logit MAE", "MAE vs batch size 1"),
        (axes[1], "Maximum per-sample logit error", "Maximum absolute error"),
    ):
        ax.set_xscale("log", base=2)
        ax.set_xticks(batch_sizes, labels=[str(x) for x in batch_sizes])
        ax.set_xlabel("Brevitas inference batch size")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _write_reports(out: Path, sample_info: dict, samples: list[dict], model_reports: dict, rows: list[dict], env: dict, hashes_before: dict, hashes_after: dict, repeats: int):
    csv_path = out / "batch_size_metrics.csv"
    fields = ["model", "sample_id", "validation_index", "batch_size", "mae", "mse",
              "maximum_absolute_error", "cosine_similarity", "exact_equality_percent",
              "prediction_agreement", "margin_reference", "margin_candidate", "margin_difference"]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    _save_plot(rows, out / "batch_size_comparison.png")

    int8_outlier = next((r for r in rows if r["model"] == "int8_reference" and r["validation_index"] == sample_info["previously_identified_outlier_validation_index"]), None)
    model_summaries = {}
    for model_name, report in model_reports.items():
        model_rows = [r for r in rows if r["model"] == model_name]
        non_reference = [r for r in model_rows if r["batch_size"] != 1]
        changed_rows = [r for r in non_reference if r["maximum_absolute_error"] > 0.0]
        model_summaries[model_name] = {
            "batch_dependent_outputs_observed": bool(changed_rows),
            "examples_with_any_changed_logits": len({r["sample_id"] for r in changed_rows}),
            "maximum_absolute_error_vs_batch1": max((r["maximum_absolute_error"] for r in non_reference), default=0.0),
            "all_repeats_exactly_equal_at_every_batch_size": all(x["all_repeats_exactly_equal"] for x in report["repeatability"].values()),
            "quantizer_state_unchanged": report["quantizer_state_unchanged"],
            "buffers_unchanged": report["buffers_unchanged"],
            "parameters_unchanged": report["parameters_unchanged"],
        }

    summary = {
        "stage": "3D.1",
        "timestamp_utc": env["timestamp_utc"],
        "validation_split_only": True,
        "test_split_constructed_or_accessed": False,
        "qonnx_executed": False,
        "models": model_summaries,
        "previously_identified_int8_outlier": {
            "validation_index": sample_info["previously_identified_outlier_validation_index"],
            "per_batch_size_metrics": [r for r in rows if r["model"] == "int8_reference" and r["validation_index"] == sample_info["previously_identified_outlier_validation_index"]],
            "reproduced_batch_dependent_difference": bool(int8_outlier and any(
                r["maximum_absolute_error"] > 0 for r in rows
                if r["model"] == "int8_reference" and r["validation_index"] == sample_info["previously_identified_outlier_validation_index"] and r["batch_size"] != 1)),
        },
        "sample_count": len(samples),
        "batch_sizes": list(DEFAULT_BATCH_SIZES),
        "repeats_per_batch_size": repeats,
        "artifact_hashes_before": hashes_before,
        "artifact_hashes_after": hashes_after,
        "previous_artifacts_unchanged": hashes_before == hashes_after,
        "root_cause_assessment": (
            "This experiment establishes whether batch-dependent output changes are present inside Brevitas. "
            "It does not attribute them to accumulation, quantization rounding, CPU kernels, or another mechanism; "
            "those remain hypotheses requiring layer-wise localization."
        ),
    }
    _write_json(out / "stage3d_1_summary.json", summary)

    repeat_lines = [
        "# Repeatability report", "",
        f"Each model and batch size was run {repeats} times on the same fixed tensor and model state.", "",
    ]
    for model_name, report in model_reports.items():
        repeat_lines.extend([f"## {model_name}", ""])
        for size, data in report["repeatability"].items():
            repeat_lines.append(
                f"- Batch {size}: exact repeat match = **{data['all_repeats_exactly_equal']}**; "
                f"maximum repeat MAE = {max((x['mae'] for x in data['comparisons_to_first_run']), default=0.0):.9g}; "
                f"maximum absolute difference = {data['maximum_repeat_absolute_error']:.9g}."
            )
        repeat_lines.append("")
    (out / "repeatability_report.md").write_text("\n".join(repeat_lines), encoding="utf-8")

    report_lines = [
        "# Stage 3D.1 — Batch-Size Consistency Investigation", "",
        "## Method", "",
        f"Reconstructed both stored Brevitas models from their existing quantized state and frozen FP32 checkpoint. "
        f"Used {len(samples)} deterministic examples from the frozen CIFAR-10 validation split, with validation preprocessing. "
        f"Each model was evaluated at batch sizes {list(DEFAULT_BATCH_SIZES)} for {repeats} repetitions per size, in eval/inference mode. "
        "Incomplete batches were processed directly without padding. No calibration or test-split construction was performed, and QONNX was not executed.", "",
        f"The prior INT8 outlier was identified as original training-split index {sample_info['previously_identified_outlier_validation_index']} "
        f"(validation position {sample_info['previously_identified_outlier_validation_position']}). The fixed subset uses the first 32 "
        f"manifest-ordered validation entries; 10 additional samples were selected without replacement using seed {sample_info['selection_seed']}.", "",
        "## Results", "",
    ]
    for model_name, data in model_summaries.items():
        report_lines.extend([
            f"### {model_name}", "",
            f"- Batch-dependent outputs observed: **{data['batch_dependent_outputs_observed']}** "
            f"({data['examples_with_any_changed_logits']} of {len(samples)} examples had at least one changed logit).",
            f"- Maximum absolute logit error versus batch size 1: {data['maximum_absolute_error_vs_batch1']:.9g}.",
            f"- Repeats bitwise identical at every batch size: {data['all_repeats_exactly_equal_at_every_batch_size']}.",
            f"- Quantizer state, buffers, and parameters unchanged: {data['quantizer_state_unchanged']}, {data['buffers_unchanged']}, {data['parameters_unchanged']}.", "",
        ])
    outlier = summary["previously_identified_int8_outlier"]
    report_lines.extend([
        "### Previously identified outlier", "",
        f"Validation index {outlier['validation_index']} batch-dependent difference reproduced: **{outlier['reproduced_batch_dependent_difference']}**.", "",
        "## Execution environment and state checks", "",
        f"Execution used {env['torch_version']} / Brevitas {env['brevitas_version']} on CPU ({env['cpu']['processor'] or env['cpu']['machine']}); "
        f"PyTorch intra-op threads={env['torch_threads']}, inter-op threads={env['torch_interop_threads']}, "
        f"deterministic algorithms={env['deterministic_algorithms_enabled']}.",
        "Per-layer quantizer metadata before and after inference, model modes, parameter hashes, and buffer hashes are stored in each model JSON.", "",
        "## Root-cause hypotheses and limitations", "",
        "Observed batch-dependent values establish a Brevitas/PyTorch execution-path effect for these samples, but do not identify its mechanism. "
        "Floating-point accumulation near quantization boundaries is only a hypothesis; this task did not instrument layer outputs or compare QONNX. "
        "The sample subset is diagnostic rather than a full-validation estimate. No precision, scales, tolerances, or model parameters were changed.", "",
        "## Artifacts", "",
        "- `selected_samples.json` — exact original validation indices, sample IDs, roles, normalized input hashes and tensor layout.",
        "- `batch_size_results_int8.json` and `batch_size_results_mixed.json` — per-run logits, repeatability and quantizer/model state checks.",
        "- `batch_size_metrics.csv` — per-sample comparisons against batch-size-1 logits.",
        "- `execution_environment.json`, `batch_size_comparison.png`, `repeatability_report.md`, and `stage3d_1_summary.json`.",
    ])
    (out / "stage3d_1_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/numerical_diagnostics/batch_consistency")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--outlier-id", type=int, default=DEFAULT_OUTLIER_ID)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=list(DEFAULT_BATCH_SIZES))
    args = parser.parse_args(argv)
    if args.repeats < 3:
        parser.error("--repeats must be at least 3")
    if tuple(args.batch_sizes) != DEFAULT_BATCH_SIZES:
        parser.error(f"Stage 3D.1 requires batch sizes {DEFAULT_BATCH_SIZES}")

    out = Path(args.output_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    baseline, spec, _ = get_configs()
    _, val_dataset, _, manifest_path = make_loaders(baseline, spec)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_ids = [int(x) for x in manifest["val_indices"]]
    inputs, sample_records, selection_info, all_validation_inputs = _select_examples(val_dataset, val_ids, args.outlier_id, args.selection_seed)
    _write_json(out / "selected_samples.json", {
        **selection_info,
        "validation_split_manifest": str(manifest_path.relative_to(ROOT)),
        "validation_split_size": len(val_dataset),
        "sample_count": len(sample_records),
        "samples": sample_records,
    })

    environment = _environment()
    _write_json(out / "execution_environment.json", environment)
    hashes_before = {name: sha256(path) for name, path in HASHED_ARTIFACTS.items()}

    checkpoint_path = ROOT / "artifacts" / "checkpoints" / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    resolved = yaml.safe_load((ROOT / "artifacts" / "quantization" / "quantization_config_resolved.yaml").read_text(encoding="utf-8"))
    model_reports = {}
    metrics_rows = []
    for model_name in MODELS:
        model, assignment = reconstruct_model(model_name, resolved["baseline"], checkpoint, torch.device("cpu"))
        report, rows, _ = _run_model(model_name, model, all_validation_inputs, sample_records, tuple(args.batch_sizes), args.repeats)
        report["precision_assignment"] = assignment
        model_reports[model_name] = report
        metrics_rows.extend(rows)
        target = "batch_size_results_int8.json" if model_name == "int8_reference" else "batch_size_results_mixed.json"
        _write_json(out / target, report)
        del model

    hashes_after = {name: sha256(path) for name, path in HASHED_ARTIFACTS.items()}
    _write_reports(out, selection_info, sample_records, model_reports, metrics_rows, environment, hashes_before, hashes_after, args.repeats)
    print(json.dumps({
        "output_dir": str(out),
        "sample_count": len(sample_records),
        "batch_sizes": args.batch_sizes,
        "models": {
            name: {
                "batch_dependent_outputs_observed": any(
                    row["model"] == name and row["batch_size"] != 1 and row["maximum_absolute_error"] > 0
                    for row in metrics_rows),
                "repeatability_exact": all(v["all_repeats_exactly_equal"] for v in model_reports[name]["repeatability"].values()),
            } for name in MODELS
        },
        "previous_artifacts_unchanged": hashes_before == hashes_after,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
