"""Stage 3D.2: localize batch-size differences in intermediate Brevitas outputs."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch, yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.layerwise_diagnostics import CAPTURE_NAMES, CAPTURE_POINTS, capture_layerwise_batches, identify_first_divergence, layerwise_metrics
from experiments.numerical_diagnostics import inspect_quantizer, sha256
from experiments.run_batch_consistency import DEFAULT_BATCH_SIZES, HASHED_ARTIFACTS, _buffer_hashes, _full_batch_context, _parameter_hashes, _quantization_state
from experiments.run_finn_export_validation import LAYERS, MODELS, get_configs, make_loaders, reconstruct_model

SAMPLE_PATH = ROOT / "artifacts/numerical_diagnostics/batch_consistency/selected_samples.json"
DEFAULT_OUTPUT = ROOT / "artifacts/numerical_diagnostics/layerwise"
BOUNDARIES = {
    "conv1": ("activation_quant_conv1_pre", "activation_quant_conv1_post"),
    "conv2": ("activation_quant_conv2_pre", "activation_quant_conv2_post"),
    "conv3": ("activation_quant_conv3_pre", "activation_quant_conv3_post"),
    "conv4": ("activation_quant_conv4_pre", "activation_quant_conv4_post"),
    "fc": ("activation_quant_fc_pre", "activation_quant_fc_post"),
}


def _safe(value: Any):
    if isinstance(value, dict): return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_safe(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, np.floating): return float(value)
    if isinstance(value, torch.Tensor): return value.detach().cpu().tolist()
    if isinstance(value, Path): return str(value)
    return value


def _json(path: Path, value: Any):
    path.write_text(json.dumps(_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _state_hash(model) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        if torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.numpy().tobytes())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


def _act_quantizers(model):
    from quantization.ptq import QuantCNN
    return {layer: inspect_quantizer(getattr(model, QuantCNN.BOUNDARIES[layer]).act_quant) for layer in LAYERS}


def _load_inputs():
    baseline, spec, _ = get_configs()
    _train, val, validation_loader, manifest_path = make_loaders(baseline, spec)
    if validation_loader is None:
        raise RuntimeError("Frozen validation loader was not constructed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selection = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    val_ids = [int(x) for x in manifest["val_indices"]]
    if len(val) != selection["validation_split_size"] or len(val_ids) != len(val):
        raise RuntimeError("Validation split differs from Stage 3D.1")
    images = []
    for i in range(len(val)):
        image, _label = val[i]
        images.append(image.detach().cpu().contiguous())
    all_inputs = torch.stack(images)
    samples = selection["samples"]
    selected_inputs = []
    for sample in samples:
        pos = int(sample["validation_position"])
        image = all_inputs[pos]
        if val_ids[pos] != int(sample["validation_index"]):
            raise RuntimeError(f"Validation ID mismatch at position {pos}")
        if hashlib.sha256(image.numpy().tobytes()).hexdigest() != sample["input_sha256"]:
            raise RuntimeError(f"Input hash changed for sample {sample['sample_id']}")
        selected_inputs.append(image)
    return baseline, samples, all_inputs, torch.stack(selected_inputs)


def _metrics(ref, got):
    result = layerwise_metrics(ref, got)
    if ref.ndim >= 2:
        result["affected_samples"] = int((ref != got).reshape(ref.shape[0], -1).any(dim=1).sum())
        result["sample_count"] = int(ref.shape[0])
    return result


def _compare(model_name, batch_size, reference, candidate, samples):
    aggregate, rows = {}, []
    for point in CAPTURE_NAMES:
        ref, got = reference[point], candidate[point]
        aggregate[point] = _metrics(ref, got)
        for i, sample in enumerate(samples):
            rows.append({
                "model": model_name, "batch_size": batch_size,
                "sample_id": sample["sample_id"], "validation_index": sample["validation_index"],
                "capture_point": point, "tensor_shape": json.dumps(list(ref[i].shape)),
                **layerwise_metrics(ref[i], got[i]),
            })
    return aggregate, rows


def _repeatability(runs):
    result = {}
    for point in CAPTURE_NAMES:
        comparisons = [_metrics(runs[0][point], x[point]) for x in runs[1:]]
        result[point] = {
            "all_repeats_exactly_equal": all(x["differing_element_count"] == 0 for x in comparisons),
            "comparisons_to_run_1": comparisons,
            "maximum_absolute_error": max((x["max_abs_error"] for x in comparisons), default=0.0),
        }
    return result


def _first_divergence(model, batch_size, aggregate):
    first = identify_first_divergence(CAPTURE_NAMES, aggregate)
    if first is None:
        return {"model": model, "batch_size": batch_size, "first_divergent_layer": None,
                "status": "no_differences_observed", "affected_samples": 0,
                "differing_element_count": 0, "maximum_absolute_error": 0.0, "mae": 0.0,
                "first_divergence_at_quantization_boundary": False,
                "divergence_already_present_at_pre_quantization_capture": False,
                "boundary_diagnostics": {}, "subsequent_error_trajectory": []}
    idx = CAPTURE_NAMES.index(first)
    boundary = next(((layer, before, after) for layer, (before, after) in BOUNDARIES.items() if after == first), None)
    pre = boundary[1] if boundary else None
    introduced = bool(boundary and aggregate[pre]["differing_element_count"] == 0
                      and all(aggregate[n]["differing_element_count"] == 0 for n in CAPTURE_NAMES[:idx]))
    boundaries = {
        layer: {
            "pre_capture": before, "post_capture": after,
            "pre_differing_elements": aggregate[before]["differing_element_count"],
            "post_differing_elements": aggregate[after]["differing_element_count"],
            "difference_absent_before_and_present_after": bool(
                aggregate[before]["differing_element_count"] == 0
                and aggregate[after]["differing_element_count"] > 0
                and all(aggregate[n]["differing_element_count"] == 0
                        for n in CAPTURE_NAMES[:CAPTURE_NAMES.index(after)])
            ),
        } for layer, (before, after) in BOUNDARIES.items()
    }
    trajectory, previous_mae = [], float(aggregate[first]["mae"])
    for name in CAPTURE_NAMES[idx + 1:]:
        mae = float(aggregate[name]["mae"])
        trajectory.append({
            "capture_point": name, "mae": mae,
            "mae_change_from_previous_capture": mae - previous_mae,
            "absolute_mae_increased": mae > previous_mae,
            "interpretation_limit": "Descriptive only; tensor dimensions and activation scales vary by layer.",
        })
        previous_mae = mae
    preceding = CAPTURE_NAMES[idx - 1] if idx else None
    item = aggregate[first]
    return {
        "model": model, "batch_size": batch_size, "first_divergent_layer": first,
        "status": "divergence_observed", "capture_order_index": idx,
        "preceding_capture_point": preceding,
        "preceding_capture_identical": bool(preceding and aggregate[preceding]["differing_element_count"] == 0),
        "affected_samples": item["affected_samples"], "differing_element_count": item["differing_element_count"],
        "total_element_count": item["element_count"], "maximum_absolute_error": item["max_abs_error"],
        "mae": item["mae"],
        "divergence_already_present_at_pre_quantization_capture": bool(
            first.endswith("_pre") or (pre and aggregate[pre]["differing_element_count"] > 0)),
        "associated_quantization_boundary": boundary[0] if boundary else None,
        "pre_quantization_capture": pre,
        "first_divergence_at_quantization_boundary": introduced,
        "boundary_diagnostics": boundaries, "subsequent_error_trajectory": trajectory,
    }


def _run_model(name, model, all_inputs, samples):
    modes_before = {k: v.training for k, v in model.named_modules()}
    quant_before, act_before = _quantization_state(model), _act_quantizers(model)
    params_before, buffers_before, state_before = _parameter_hashes(model), _buffer_hashes(model), _state_hash(model)
    output = {"aggregate_metrics": [], "per_sample_metrics": [], "repeatability": [],
              "first_divergence": [], "aggregate_by_size": {}, "capture_metadata": {}}
    reference = None
    for size in DEFAULT_BATCH_SIZES:
        context, selected_rows, context_positions = _full_batch_context(all_inputs, samples, size)
        runs, metadata = [], None
        for _ in range(3):
            captured, metadata = capture_layerwise_batches(model, context, size, selected_rows)
            runs.append(captured)
        if size == 1:
            reference = runs[0]
        if reference is None:
            raise RuntimeError("Batch-size-1 reference was not captured")
        agg, rows = _compare(name, size, reference, runs[0], samples)
        output["aggregate_by_size"][size] = agg
        output["aggregate_metrics"].extend({"model": name, "batch_size": size, "capture_point": p, **agg[p]} for p in CAPTURE_NAMES)
        output["per_sample_metrics"].extend(rows)
        output["repeatability"].append({"batch_size": size, "capture_points": _repeatability(runs)})
        output["first_divergence"].append(_first_divergence(name, size, agg))
        output["capture_metadata"][str(size)] = {
            "context_examples": len(context),
            "actual_forward_batch_sizes": [size] * (len(context) // size) + ([len(context) % size] if len(context) % size else []),
            "context_shape": list(context.shape), "context_stride": list(context.stride()),
            "context_contiguous": bool(context.is_contiguous()), "context_validation_positions": context_positions,
            "padding_used": False, "capture_points": metadata,
        }
    modes_after = {k: v.training for k, v in model.named_modules()}
    quant_after, act_after = _quantization_state(model), _act_quantizers(model)
    params_after, buffers_after, state_after = _parameter_hashes(model), _buffer_hashes(model), _state_hash(model)
    output["capture_metadata"] = {
        "model": name, "capture_point_order": list(CAPTURE_NAMES),
        "precision_assignment": getattr(model, "weight_bits_by_layer", {}),
        "activation_precision_assignment": getattr(model, "activation_bits_by_layer", {}),
        "batch_sizes": output["capture_metadata"],
        "quantizer_metadata_before": quant_before, "quantizer_metadata_after": quant_after,
        "activation_quantizer_metadata_before": act_before, "activation_quantizer_metadata_after": act_after,
        "parameter_hashes_before": params_before, "parameter_hashes_after": params_after,
        "parameters_unchanged": params_before == params_after,
        "buffer_hashes_before": buffers_before, "buffer_hashes_after": buffers_after,
        "buffers_unchanged": buffers_before == buffers_after,
        "model_state_hash_before": state_before, "model_state_hash_after": state_after,
        "model_state_unchanged": state_before == state_after,
        "module_modes_before": modes_before, "module_modes_after": modes_after,
        "model_modes_unchanged": modes_before == modes_after,
        "evaluation_mode": all(not x for x in modes_before.values()),
        "inference_mode": True, "gradients_enabled": False,
    }
    output["integrity"] = {
        "parameters_unchanged": params_before == params_after, "buffers_unchanged": buffers_before == buffers_after,
        "model_state_unchanged": state_before == state_after, "quantizer_metadata_unchanged": quant_before == quant_after,
        "activation_quantizer_metadata_unchanged": act_before == act_after, "module_modes_unchanged": modes_before == modes_after,
    }
    return output


def _environment():
    import brevitas
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "platform": platform.platform(),
        "cpu": {"processor": platform.processor() or None, "machine": platform.machine(), "logical_cpu_count": os.cpu_count()},
        "device": "cpu", "backend": "PyTorch CPU / Brevitas eager",
        "torch_version": torch.__version__, "brevitas_version": brevitas.__version__, "numpy_version": np.__version__,
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "gradients_enabled": False,
    }


def _csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plots(out, results):
    fig, axes = plt.subplots(2, 1, figsize=(18, 12), sharex=True)
    for ax, name in zip(axes, MODELS):
        for size in DEFAULT_BATCH_SIZES:
            values = [results[name]["aggregate_by_size"][size][p]["mae"] for p in CAPTURE_NAMES]
            ax.plot(range(len(CAPTURE_NAMES)), np.maximum(values, 1e-12), marker=".", label=f"batch {size}")
        ax.set_yscale("log"); ax.set_ylabel("MAE vs batch 1 (log scale)")
        ax.set_title(name); ax.grid(True, which="both", alpha=.25); ax.legend(ncol=5)
    axes[-1].set_xticks(range(len(CAPTURE_NAMES)), labels=CAPTURE_NAMES, rotation=65, ha="right")
    axes[-1].set_xlabel("Semantic capture point in execution order")
    fig.tight_layout(); fig.savefig(out / "layerwise_error_comparison.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, name in zip(axes, MODELS):
        for row in results[name]["first_divergence"]:
            first = row["first_divergent_layer"]
            if first is not None:
                y = CAPTURE_NAMES.index(first)
                ax.scatter(row["batch_size"], y, s=60)
                ax.annotate(first, (row["batch_size"], y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set_xscale("log", base=2); ax.set_xticks(DEFAULT_BATCH_SIZES, labels=[str(x) for x in DEFAULT_BATCH_SIZES])
        ax.set_xlabel("Batch size"); ax.set_title(name); ax.grid(True, alpha=.25)
    axes[0].set_yticks(range(len(CAPTURE_NAMES)), labels=CAPTURE_NAMES); axes[0].invert_yaxis()
    axes[0].set_ylabel("Earliest differing capture")
    fig.tight_layout(); fig.savefig(out / "first_divergence_visualization.png", dpi=160); plt.close(fig)


def _report(path, results, summary, env, n_samples):
    lines = [
        "# Stage 3D.2 — Layer-Wise Intermediate Activation Comparison", "", "## Method", "",
        f"Reused all {n_samples} Stage 3D.1 validation samples in stored order, including ID 8262; preprocessed input hashes were verified. "
        "Both existing Brevitas models were reconstructed from the frozen checkpoint and stored quantized states. Each was evaluated at "
        "batch sizes 1, 2, 8, 32, and 128, three times per size. Full validation batches supplied context as in Stage 3D.1; only selected "
        "sample activations were retained. No padding, recalibration, QONNX execution, or test-split construction occurred.", "",
        "Hooks returned ordinary PyTorch tensors in the installed Brevitas 0.13.4 model. The QuantIdentity boundaries return fake-quantized "
        "values dequantized to floating-point tensors; configured scale and bit-width are recorded separately. Convolution and FC outputs "
        "are floating-point operator results, not integer accumulators. Quantizer pre- and post-boundary captures are distinct.", "",
        "## First divergence", "",
    ]
    for name in MODELS:
        lines.extend([f"### {name}", ""])
        for row in results[name]["first_divergence"]:
            if row["first_divergent_layer"] is None:
                lines.append(f"- Batch {row['batch_size']}: no differences observed.")
            else:
                lines.append(
                    f"- Batch {row['batch_size']}: first at **{row['first_divergent_layer']}**; "
                    f"{row['affected_samples']} affected samples, {row['differing_element_count']} differing values, "
                    f"maximum error {row['maximum_absolute_error']:.9g}, MAE {row['mae']:.9g}; "
                    f"first introduced at a quantization boundary: {row['first_divergence_at_quantization_boundary']}."
                )
        lines.append("")
    lines.extend(["## Repeatability and integrity", ""])
    for name in MODELS:
        rpt = results[name]["repeatability"]
        exact = all(layer["all_repeats_exactly_equal"] for by_size in rpt for layer in by_size["capture_points"].values())
        lines.append(f"- {name}: all captured points repeated exactly: {exact}; integrity checks: {results[name]['integrity']}.")
    lines.extend([
        "", f"PyTorch {env['torch_version']}; Brevitas {env['brevitas_version']}; CPU {env['cpu']['processor'] or env['cpu']['machine']}; "
        f"threads intra/inter-op {env['torch_threads']}/{env['torch_interop_threads']}; deterministic algorithms "
        f"{env['deterministic_algorithms_enabled']}.", "", "## Interpretation and limitations", "",
        "A post-quantizer first divergence is attributed to that boundary only if the corresponding pre-quantizer tensor and all earlier "
        "captures are identical. Later MAE trends are descriptive because layers have different tensor dimensions and scales. This study "
        "localizes real-valued activation differences; it does not establish integer equivalence, compare QONNX, or prove a hardware cause. "
        "The selected 43 examples are diagnostic, not a full-validation estimate.", "",
        f"Previous-stage artifacts unchanged: {summary['previous_artifacts_unchanged']}. "
        f"Test split constructed/accessed: {summary['test_split_constructed_or_accessed']}.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    baseline, samples, all_inputs, _selected_inputs = _load_inputs()
    env = _environment()
    hashes_before = {k: sha256(v) for k, v in HASHED_ARTIFACTS.items()}
    checkpoint = torch.load(ROOT / "artifacts/checkpoints/best_model.pt", map_location="cpu", weights_only=False)
    resolved = yaml.safe_load((ROOT / "artifacts/quantization/quantization_config_resolved.yaml").read_text(encoding="utf-8"))
    results = {}
    for name in MODELS:
        model, assignment = reconstruct_model(name, resolved["baseline"], checkpoint, torch.device("cpu"))
        result = _run_model(name, model, all_inputs, samples)
        result["precision_assignment"] = assignment
        results[name] = result
        suffix = "int8" if name == "int8_reference" else "mixed"
        _json(out / f"layer_capture_metadata_{suffix}.json", result["capture_metadata"])
        _csv(out / f"layerwise_metrics_{suffix}.csv", result["aggregate_metrics"])
        _csv(out / f"per_sample_layerwise_metrics_{suffix}.csv", result["per_sample_metrics"])
        _json(out / f"first_divergence_{suffix}.json", {"model": name, "capture_order": list(CAPTURE_NAMES), "batch_sizes": result["first_divergence"]})
        del model
    hashes_after = {k: sha256(v) for k, v in HASHED_ARTIFACTS.items()}
    _json(out / "repeatability_report.json", {"repetitions": 3, "models": {name: result["repeatability"] for name, result in results.items()}})
    _plots(out, results)
    summary = {
        "stage": "3D.2", "timestamp_utc": env["timestamp_utc"],
        "models": {
            name: {
                "first_divergence_by_batch_size": {str(x["batch_size"]): x["first_divergent_layer"] for x in r["first_divergence"]},
                "repeatability_exact_at_all_points": all(x["all_repeats_exactly_equal"] for size in r["repeatability"] for x in size["capture_points"].values()),
                "integrity": r["integrity"],
            } for name, r in results.items()
        },
        "sample_count": len(samples), "sample_ids": [x["sample_id"] for x in samples],
        "input_hashes_verified": True, "batch_sizes": list(DEFAULT_BATCH_SIZES), "repetitions": 3,
        "test_split_constructed_or_accessed": False, "qonnx_executed": False,
        "artifact_hashes_before": hashes_before, "artifact_hashes_after": hashes_after,
        "previous_artifacts_unchanged": hashes_before == hashes_after,
        "capture_order": list(CAPTURE_NAMES), "execution_environment": env,
    }
    _json(out / "stage3d_2_summary.json", summary)
    _report(out / "stage3d_2_report.md", results, summary, env, len(samples))
    print(json.dumps({"output_dir": str(out), "first_divergence": summary["models"],
                      "previous_artifacts_unchanged": summary["previous_artifacts_unchanged"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
