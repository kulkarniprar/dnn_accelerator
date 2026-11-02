"""Stage 3D.3: compare saved QONNX exports with Brevitas across batch shapes.

Run from ``mixed_precision_fpga`` with:
    python -B -m experiments.run_qonnx_execution_consistency

The original static-batch exports are opened read-only. Batch-128 wrappers are
diagnostic copies held in memory and saved separately for auditability.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "numerical_diagnostics" / "qonnx_execution"
EXPORTS = {
    "int8_reference": ROOT / "artifacts/finn_export/exported_models/simplecnn_int8.onnx",
    "mixed_conv4_int4": ROOT / "artifacts/finn_export/exported_models/simplecnn_mixed_conv4_int4.onnx",
}
STATES = {
    "int8_reference": ROOT / "artifacts/quantization/w8a8.pt",
    "mixed_conv4_int4": ROOT / "artifacts/mixed_precision/candidate_configurations/int4_conv4_quantized_state.pt",
}
SAMPLES = ROOT / "artifacts/numerical_diagnostics/batch_consistency/selected_samples.json"
STAGE3_PACKAGES = Path(os.environ.get("LOCALAPPDATA", "")) / "Temp/accelerator_stage3_packages"
if STAGE3_PACKAGES.is_dir() and str(STAGE3_PACKAGES) not in sys.path:
    sys.path.insert(0, str(STAGE3_PACKAGES))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _margin(logits: np.ndarray) -> np.ndarray:
    ordered = np.sort(np.asarray(logits, dtype=np.float64), axis=1)
    return ordered[:, -1] - ordered[:, -2]


def compare_logits(reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Numerical and classification metrics in common real-valued logit space."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 10:
        raise ValueError(f"Expected matching [N,10] logits, got {a.shape}, {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Logits contain non-finite values")
    err = np.abs(a - b)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.ones(len(a), dtype=np.float64)
    valid = denom > np.finfo(np.float64).tiny
    cosine[valid] = (a[valid] * b[valid]).sum(axis=1) / denom[valid]
    same = a.argmax(1) == b.argmax(1)
    margin_a, margin_b = _margin(a), _margin(b)
    return {
        "examples": int(len(a)), "logit_mae": float(err.mean()),
        "logit_mse": float(np.square(a - b).mean()),
        "logit_max_absolute_error": float(err.max(initial=0.0)),
        "logit_p95_absolute_error": float(np.percentile(err, 95)),
        "logit_p99_absolute_error": float(np.percentile(err, 99)),
        "mean_per_example_cosine_similarity": float(cosine.mean()),
        "exact_equality_percent": float(np.equal(a, b).mean() * 100.0),
        "prediction_agreement_percent": float(same.mean() * 100.0),
        "prediction_disagreement_count": int((~same).sum()),
        "classification_margin_mae": float(np.abs(margin_a - margin_b).mean()),
        "classification_margin_max_abs_error": float(np.abs(margin_a - margin_b).max(initial=0.0)),
        "existing_tolerance_atol": 1.0e-5,
        "existing_tolerance_rtol": 1.0e-5,
        "within_existing_tolerance": bool(np.allclose(a, b, atol=1.0e-5, rtol=1.0e-5)),
    }


def compare_tensors(reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Elementwise diagnostics for arbitrary matching intermediate tensors."""
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Expected non-empty matching tensors, got {a.shape}, {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Intermediate tensor contains non-finite values")
    delta = b - a
    aa, bb = a.reshape(-1), b.reshape(-1)
    denom = np.linalg.norm(aa) * np.linalg.norm(bb)
    cosine = 1.0 if denom == 0 else float(np.dot(aa, bb) / denom)
    absolute = np.abs(delta)
    return {
        "logit_mae": float(absolute.mean()), "logit_mse": float(np.square(delta).mean()),
        "logit_max_absolute_error": float(absolute.max(initial=0.0)),
        "logit_p95_absolute_error": float(np.percentile(absolute, 95)),
        "logit_p99_absolute_error": float(np.percentile(absolute, 99)),
        "mean_per_example_cosine_similarity": cosine,
        "exact_equality_percent": float(np.equal(a, b).mean() * 100.0),
        "existing_tolerance_atol": 1.0e-5,
        "existing_tolerance_rtol": 1.0e-5,
        "within_existing_tolerance": bool(np.allclose(a, b, atol=1.0e-5, rtol=1.0e-5)),
    }


def graph_fingerprint(wrapper) -> dict:
    """Properties that must stay invariant in the batch diagnostic transform."""
    model = wrapper.model
    nodes = [(n.name, n.domain, n.op_type, tuple(n.input), tuple(n.output)) for n in model.graph.node]
    quant_nodes = [entry for entry in nodes if entry[2] in {"Quant", "IntQuant", "BipolarQuant", "Trunc"}]
    initializers = {}
    for tensor in model.graph.initializer:
        raw = tensor.raw_data or b""
        initializers[tensor.name] = hashlib.sha256(raw).hexdigest()
    return {"nodes": nodes, "quantization_nodes": quant_nodes, "initializer_sha256": initializers}


def make_batch_wrapper(wrapper, batch_size: int):
    """Fix only I/O batch dimensions on a graph copy, then infer shapes."""
    from qonnx.transformation.infer_shapes import InferShapes

    result = copy.deepcopy(wrapper)
    input_names = [x.name for x in result.graph.input]
    output_names = [x.name for x in result.graph.output]
    if len(input_names) != 1 or len(output_names) != 1:
        raise RuntimeError(f"Expected one graph input/output, found {input_names}/{output_names}")
    del result.graph.value_info[:]
    result.set_tensor_shape(input_names[0], [batch_size, 3, 32, 32])
    result.set_tensor_shape(output_names[0], [batch_size, 10])
    result = result.transform(InferShapes())
    return result


def semantic_tensor_mapping(wrapper) -> dict[str, list[str]]:
    """Map graph tensor names to Stage 3D.2 semantic capture identifiers."""
    nodes = list(wrapper.graph.node)
    mapping: dict[str, list[str]] = {}
    def add(tensor_name: str, semantic: str) -> None:
        mapping.setdefault(tensor_name, []).append(semantic)
    convs = [n for n in nodes if n.op_type == "Conv"]
    relus = [n for n in nodes if n.op_type == "Relu"]
    pools = [n for n in nodes if n.op_type == "MaxPool"]
    gaps = [n for n in nodes if n.op_type == "GlobalAveragePool"]
    flattens = [n for n in nodes if n.op_type == "Flatten"]
    linears = [n for n in nodes if n.op_type in ("Gemm", "MatMul")]
    for layer, node in zip(("conv1", "conv2", "conv3", "conv4"), convs):
        if node.output:
            add(node.output[0], f"{layer}_output")
    for i, node in enumerate(relus[:4], 1):
        if node.output:
            add(node.output[0], f"relu{i}_output")
    for i, node in enumerate(pools[:2], 1):
        if node.output:
            add(node.output[0], f"pool{i}_output")
    if gaps and gaps[0].output:
        add(gaps[0].output[0], "gap_output")
    if flattens and flattens[0].output:
        add(flattens[0].output[0], "flatten_output")
    if linears and linears[-1].output:
        add(linears[-1].output[0], "fc_logits")

    weight_inputs = {n.input[1] for n in convs + linears if len(n.input) > 1}
    producers = {out: n for n in nodes for out in n.output}
    act_quant = [n for n in nodes if n.op_type in ("Quant", "IntQuant") and n.output
                 and n.output[0] not in weight_inputs]
    # Weight Quant nodes may not be direct consumers, so remove nodes whose
    # output is an actual weight operand before assigning activation boundaries.
    act_quant = [n for n in act_quant if not any(n.output[0] in node.input[1:2] for node in convs + linears)]
    # Graph order matches the five activation boundaries in the exported SimpleCNN.
    semantic = ("activation_quant_conv1_post", "activation_quant_conv2_post",
                "activation_quant_conv3_post", "activation_quant_conv4_post",
                "activation_quant_fc_post")
    for node, name in zip(act_quant, semantic):
        if node.output:
            add(node.output[0], name)
        if node.input:
            add(node.input[0], name.replace("_post", "_pre"))
    return mapping


def _qonnx_execute(wrapper, input_name: str, inputs: np.ndarray, return_context: bool = True):
    from qonnx.core.onnx_exec import execute_onnx
    return execute_onnx(wrapper, {input_name: np.asarray(inputs, dtype=np.float32)},
                        return_full_exec_context=return_context)


def _load_reference_data():
    from experiments.run_finn_export_validation import get_configs, make_loaders
    baseline, spec, _ = get_configs()
    _train, val, _loader, _manifest = make_loaders(baseline, spec)
    selected = json.loads(SAMPLES.read_text(encoding="utf-8"))
    positions = [int(x["validation_position"]) for x in selected["samples"]]
    inputs = torch.stack([val[i][0] for i in range(len(val))])
    ids = [str(selected["samples"][i]["sample_id"]) for i in range(len(positions))]
    return baseline, inputs, positions, ids


def _capture_brevitas(model_name, baseline, inputs, positions):
    from experiments.run_finn_export_validation import reconstruct_model, STATE_FILES
    from experiments.layerwise_diagnostics import capture_layerwise_batches

    checkpoint_path = ROOT / "artifacts/checkpoints/best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model, _ = reconstruct_model(model_name, baseline, checkpoint, torch.device("cpu"))
    selected: dict[str, dict[str, np.ndarray]] = {}
    for batch_size in (1, 128):
        captures, _ = capture_layerwise_batches(model, inputs, batch_size, positions)
        selected[str(batch_size)] = {k: v.numpy() for k, v in captures.items()}
    return selected


def _qonnx_capture(path: Path, inputs: torch.Tensor, positions: list[int]):
    import onnx
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.transformation.infer_shapes import InferShapes

    original = ModelWrapper(onnx.load(str(path))).transform(InferShapes())
    original_fp = graph_fingerprint(original)
    original_io = {"input": original.graph.input[0].name, "output": original.graph.output[0].name,
                   "input_shape": original.get_tensor_shape(original.graph.input[0].name),
                   "output_shape": original.get_tensor_shape(original.graph.output[0].name)}
    transformed = make_batch_wrapper(original, 128)
    transformed_fp = graph_fingerprint(transformed)
    graph_same = (original_fp["nodes"] == transformed_fp["nodes"]
                  and original_fp["quantization_nodes"] == transformed_fp["quantization_nodes"]
                  and original_fp["initializer_sha256"] == transformed_fp["initializer_sha256"])
    try:
        onnx.checker.check_model(transformed.model, full_check=False)
        checker = {"status": "passed", "message": None}
    except Exception as exc:  # QONNX custom schemas can produce checker limitations.
        checker = {"status": "failed", "message": f"{type(exc).__name__}: {exc}"}
    if not graph_same:
        raise RuntimeError("Batch diagnostic transform changed node operators, quantization nodes, or initializers")

    semantic_map = semantic_tensor_mapping(original)
    needed_positions = sorted(set(positions))
    outputs: dict[str, dict[str, np.ndarray]] = {"1": {}, "128": {}}
    # Static batch-1 execution on the saved graph: one selected input per call.
    for pos in needed_positions:
        x = inputs[pos:pos + 1].numpy()
        ctx = _qonnx_execute(original, original_io["input"], x)
        for tensor_name, semantics in semantic_map.items():
            if tensor_name in ctx:
                for semantic in semantics:
                    outputs["1"].setdefault(semantic, {})[pos] = np.asarray(ctx[tensor_name])[0]
        outputs["1"].setdefault("__logits__", {})[pos] = np.asarray(ctx[original_io["output"]])[0]

    # Fixed static 128 batches from the exact frozen validation order. The
    # final data batch is padded by repeating its last input and discarded.
    groups = sorted({pos // 128 for pos in needed_positions})
    for group in groups:
        start = group * 128
        stop = min(start + 128, len(inputs))
        batch = inputs[start:stop].numpy()
        actual = len(batch)
        if actual < 128:
            batch = np.concatenate((batch, np.repeat(batch[-1:], 128 - actual, axis=0)), axis=0)
        ctx = _qonnx_execute(transformed, original_io["input"], batch)
        for pos in needed_positions:
            if pos // 128 != group:
                continue
            row = pos - start
            for tensor_name, semantics in semantic_map.items():
                if tensor_name in ctx:
                    for semantic in semantics:
                        outputs["128"].setdefault(semantic, {})[pos] = np.asarray(ctx[tensor_name])[row]
            outputs["128"].setdefault("__logits__", {})[pos] = np.asarray(ctx[original_io["output"]])[row]
    # Preserve stable sample order and ensure each graph tensor was available.
    normalized = {bs: {name: np.stack([vals[p] for p in positions]) for name, vals in sem.items()}
                  for bs, sem in outputs.items()}
    transform = {
        "original_graph_sha256": sha256(path), "original_graph_path": str(path.relative_to(ROOT)),
        "original_io": original_io,
        "diagnostic_batch_size": 128,
        "transformations": [
            "Deep-copy ModelWrapper; original ONNX file is never modified.",
            "Clear value_info on diagnostic copy to avoid stale static batch-1 annotations.",
            "Set input shape to [128,3,32,32] and output shape to [128,10].",
            "Run QONNX InferShapes on the diagnostic copy.",
            "Execute complete validation-order batches; final partial data batch is padded by repeating its final input and padded outputs are discarded.",
        ],
        "diagnostic_io": {"input_shape": transformed.get_tensor_shape(original_io["input"]),
                          "output_shape": transformed.get_tensor_shape(original_io["output"])},
        "checker": checker, "node_sequence_identical": original_fp["nodes"] == transformed_fp["nodes"],
        "quantization_nodes_identical": original_fp["quantization_nodes"] == transformed_fp["quantization_nodes"],
        "initializers_identical": original_fp["initializer_sha256"] == transformed_fp["initializer_sha256"],
        "semantic_tensor_mapping": semantic_map,
    }
    return normalized, transform, original, transformed


def _try_onnxruntime(path: Path) -> dict:
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return {"status": "supported", "version": ort.__version__, "providers": session.get_providers(),
                "inputs": [x.name for x in session.get_inputs()], "outputs": [x.name for x in session.get_outputs()]}
    except Exception as exc:
        return {"status": "unsupported", "version": getattr(__import__("onnxruntime"), "__version__", None),
                "providers_requested": ["CPUExecutionProvider"],
                "error": f"{type(exc).__name__}: {exc}"}


def _metric_rows(model, ids, brevitas, qonnx):
    rows = []
    for bs in ("1", "128"):
        logits = brevitas[bs]["fc_logits"]
        qlogits = qonnx[bs]["__logits__"]
        rows.append({"model": model, "comparison": f"brevitas_batch{bs}_vs_qonnx_batch{bs}", **compare_logits(logits, qlogits)})
    rows.append({"model": model, "comparison": "brevitas_batch1_vs_batch128",
                 **compare_logits(brevitas["1"]["fc_logits"], brevitas["128"]["fc_logits"])})
    rows.append({"model": model, "comparison": "qonnx_batch1_vs_batch128",
                 **compare_logits(qonnx["1"]["__logits__"], qonnx["128"]["__logits__"])})
    return rows


def run_model(model_name, baseline, inputs, positions, sample_ids, out):
    path = EXPORTS[model_name]
    original_hash = sha256(path)
    brevitas = _capture_brevitas(model_name, baseline, inputs, positions)
    qonnx, transform, _wrapper1, wrapper128 = _qonnx_capture(path, inputs, positions)
    graph_dir = out / "diagnostic_graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    wrapper128.save(str(graph_dir / f"{model_name}_batch128_diagnostic.onnx"))
    names = ["__logits__"]
    rows = []
    for bs in ("1", "128"):
        common = sorted((set(brevitas[bs]) - {"input"}) & set(qonnx[bs]))
        for semantic in common:
            if semantic == "fc_logits":
                continue
            for row_index, sample_id in enumerate(sample_ids):
                metrics = compare_tensors(
                    brevitas[bs][semantic][row_index].reshape(1, -1),
                    qonnx[bs][semantic][row_index].reshape(1, -1),
                )
                rows.append({"model": model_name, "semantic_layer": semantic,
                             "brevitas_batch_size": int(bs), "sample_id": sample_id,
                             **{k: metrics[k] for k in ("logit_mae", "logit_mse", "logit_max_absolute_error",
                                                        "logit_p95_absolute_error", "logit_p99_absolute_error",
                                                        "mean_per_example_cosine_similarity", "exact_equality_percent")}})
    comparisons = _metric_rows(model_name, sample_ids, brevitas, qonnx)
    full = {
        "model": model_name, "status": "completed", "sample_count": len(positions),
        "validation_positions": positions, "sample_ids": sample_ids,
        "execution_engine": "QONNX custom execution: qonnx.core.onnx_exec.execute_onnx",
        "comparison_space": "real-valued float tensors/logits returned by Brevitas and QONNX execution",
        "comparisons": {row["comparison"]: {k: v for k, v in row.items() if k not in ("model", "comparison")}
                        for row in comparisons},
        "class_margin_by_path": {
            path_name: {bs: _margin(brevitas[bs]["fc_logits"] if path_name == "brevitas" else qonnx[bs]["__logits__"]).tolist()
                        for bs in ("1", "128")} for path_name in ("brevitas", "qonnx")},
        "intermediate_semantic_layers_compared": sorted(set(brevitas["1"]) & set(qonnx["1"])),
        "onnxruntime": _try_onnxruntime(path), "qonnx_batch128_graph": transform,
        "original_export_sha256_before": original_hash,
        "original_export_sha256_after": sha256(path),
        "original_export_unchanged": original_hash == sha256(path),
    }
    return full, rows, transform


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--model", choices=("all", *EXPORTS), default="all")
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
        "python": sys.version, "torch": torch.__version__, "device": "cpu",
        "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    before = {name: sha256(path) for name, path in EXPORTS.items()}
    results, intermediate, transforms = {}, [], {}
    errors = {}
    try:
        import brevitas, onnx, onnxruntime, qonnx
        env["versions"] = {"brevitas": brevitas.__version__, "onnx": onnx.__version__,
                           "onnxruntime": onnxruntime.__version__, "qonnx": getattr(qonnx, "__version__", "1.0.0")}
        from experiments.run_finn_export_validation import get_configs
        baseline, _spec, _resolved = get_configs()
        inputs, positions, sample_ids = (None, None, None)
        baseline, inputs, positions, sample_ids = _load_reference_data()
        models = list(EXPORTS) if args.model == "all" else [args.model]
        for name in models:
            try:
                result, rows, transform = run_model(name, baseline, inputs, positions, sample_ids, out)
                results[name] = result
                intermediate.extend(rows)
                transforms[name] = transform
                (out / f"execution_comparison_{'int8' if name == 'int8_reference' else 'mixed'}.json").write_text(
                    json.dumps(result, indent=2), encoding="utf-8")
            except Exception as exc:
                errors[name] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
                failed = {"model": name, "status": "failed", "error": errors[name]}
                (out / f"execution_comparison_{'int8' if name == 'int8_reference' else 'mixed'}.json").write_text(
                    json.dumps(failed, indent=2), encoding="utf-8")
    except Exception as exc:
        env["runtime_import_error"] = f"{type(exc).__name__}: {exc}"
        errors["environment"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    after = {name: sha256(path) for name, path in EXPORTS.items()}
    with (out / "qonnx_intermediate_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(intermediate[0]) if intermediate else ["model", "semantic_layer", "brevitas_batch_size", "sample_id"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(intermediate)
    (out / "execution_backend_metadata.json").write_text(json.dumps({
        "environment": env,
        "engines": {"brevitas": {"engine": "PyTorch/Brevitas", "device": "CPU", "mode": "eval/inference_mode"},
                    "qonnx": {"engine": "qonnx.core.onnx_exec.execute_onnx", "device": "CPU", "custom_ops": "QONNX custom execution"},
                    "onnxruntime": {"engine": "ONNX Runtime", "provider": "CPUExecutionProvider", "status_per_model": {n: r.get("onnxruntime") for n, r in results.items()}}},
        "errors": errors}, indent=2), encoding="utf-8")
    (out / "diagnostic_graph_transformations.json").write_text(json.dumps({
        "original_exports_unchanged": before == after, "original_sha256_before": before,
        "original_sha256_after": after, "models": transforms,
        "batch128_unsupported_if_transform_failed": "Failure is reported per candidate; original static-batch graph is never rewritten."}, indent=2), encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        labels, vals = [], []
        for name in EXPORTS:
            if name not in results:
                continue
            labels.extend([f"{name}\nBrevitas 1→128", f"{name}\nQONNX 1→128", f"{name}\nBrevitas/QONNX B1"])
            c = results[name]["comparisons"]
            vals.extend([c["brevitas_batch1_vs_batch128"]["logit_mae"], c["qonnx_batch1_vs_batch128"]["logit_mae"],
                         c["brevitas_batch1_vs_qonnx_batch1"]["logit_mae"]])
        if vals:
            fig, ax = plt.subplots(figsize=(10, 5)); ax.bar(range(len(vals)), vals); ax.set_xticks(range(len(vals)), labels, rotation=25, ha="right")
            ax.set_ylabel("Logit MAE"); ax.set_title("Batch and backend comparisons"); ax.grid(axis="y", alpha=.25); fig.tight_layout()
            fig.savefig(out / "qonnx_batch_comparison.png", dpi=160); plt.close(fig)
            fig, ax = plt.subplots(figsize=(10, 5)); ax.boxplot([[r.get("logit_max_absolute_error", 0) for r in intermediate if r["model"] == name] for name in EXPORTS if name in results], showfliers=False)
            ax.set_xticks(range(1, 1 + sum(n in results for n in EXPORTS)), [n for n in EXPORTS if n in results]); ax.set_ylabel("Layer max absolute error")
            ax.set_title("Intermediate QONNX versus Brevitas error"); ax.grid(axis="y", alpha=.25); fig.tight_layout(); fig.savefig(out / "qonnx_error_distribution.png", dpi=160); plt.close(fig)
    except Exception as exc:
        env["plot_error"] = f"{type(exc).__name__}: {exc}"
    summary = {"stage": "3D.3", "timestamp_utc": env["timestamp_utc"], "models_completed": list(results),
               "models_failed": errors, "original_exports_unchanged": before == after,
               "original_export_sha256_before": before, "original_export_sha256_after": after,
               "test_split_accessed": False, "finn_conversion_performed": False,
               "findings": {name: result.get("comparisons") for name, result in results.items()}}
    (out / "stage3d_3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# Stage 3D.3 — QONNX Execution Consistency Investigation", "",
             "## Method", "", "Compared the frozen QONNX exports with reconstructed Brevitas models on the same 43 Stage 3D.1 validation examples. Brevitas used full validation context at batch sizes 1 and 128. QONNX batch 1 used the original static graph; batch 128 used a separate deep copy with only batch I/O dimensions changed, stale value_info cleared, and QONNX shape inference rerun. The final partial validation batch is padded only in the diagnostic graph path and discarded after execution. Intermediate tensors were read from QONNX's full execution context and mapped to semantic layers. Stage 3D.2 stored metrics and capture metadata rather than raw activation tensors, so Brevitas activations were recaptured with the same semantic hooks and fixed sample set for direct tensor comparison. The existing `atol=1e-5`, `rtol=1e-5` tolerance was recorded and left unchanged.", "",
             "## Results", ""]
    for name, result in results.items():
        lines.extend([f"### {name}", ""])
        for comparison, metrics in result["comparisons"].items():
            lines.append(f"- `{comparison}`: MAE {metrics['logit_mae']:.8g}, max error {metrics['logit_max_absolute_error']:.8g}, p95 {metrics['logit_p95_absolute_error']:.8g}, p99 {metrics['logit_p99_absolute_error']:.8g}, cosine {metrics['mean_per_example_cosine_similarity']:.9g}, exact {metrics['exact_equality_percent']:.4g}%, prediction agreement {metrics['prediction_agreement_percent']:.4g}%, margin MAE {metrics['classification_margin_mae']:.8g}, within unchanged 1e-5/1e-5 tolerance: {metrics['within_existing_tolerance']}.")
        lines.append(f"- ONNX Runtime: **{result['onnxruntime']['status']}** — {result['onnxruntime'].get('error', 'session creation succeeded; execution not substituted for QONNX')}.")
        lines.append("")
    for name, error in errors.items():
        lines.extend([f"### {name}: blocked", "", f"`{error['type']}: {error['message']}`", ""])
    lines.extend(["## Interpretation and limitations", "", "Brevitas batch-shape differences are reported separately from Brevitas-versus-QONNX discrepancies, and QONNX batch-1 versus batch-128 differences isolate the QONNX executor/diagnostic batch transformation. These comparisons do not alone prove that export caused a discrepancy. ONNX Runtime is recorded independently and is not treated as QONNX execution. Full intermediate context is available only from QONNX's custom executor; reported tensor mappings are based on graph order and semantic op type. No FINN conversion was run. The final test set was not accessed.", "", f"Original export hashes unchanged: **{before == after}**.", ""])
    (out / "stage3d_3_report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "README.md").write_text(
        "# Stage 3D.3 artifacts\n\n"
        "Run from `mixed_precision_fpga` with:\n\n"
        "```powershell\npython -B -m experiments.run_qonnx_execution_consistency\n```\n\n"
        "The runner reads the two frozen QONNX exports, does not overwrite them, and writes comparisons and diagnostic batch-128 graph copies to this directory. QONNX Python execution and PyTorch/Brevitas are reported separately; ONNX Runtime is tested independently. The final CIFAR-10 test split is not loaded. See `stage3d_3_report.md` for measured results and limitations.\n",
        encoding="utf-8")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
