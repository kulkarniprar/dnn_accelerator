"""Stage 3 phases A-D: reconstruct, export to QONNX, inspect and validate.

This runner intentionally stops before FINN conversion/hardware processing.
Run from ``mixed_precision_fpga`` with:
    python -m experiments.run_finn_export_validation --model all --skip-finn

QONNX/ONNX are optional at import time so inspection and reconstruction can be
reported even on a host where the export toolchain is not installed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = ("int8_reference", "mixed_conv4_int4")
LAYERS = ("conv1", "conv2", "conv3", "conv4", "fc")
MODEL_FILES = {
    "int8_reference": "simplecnn_int8.onnx",
    "mixed_conv4_int4": "simplecnn_mixed_conv4_int4.onnx",
}
STATE_FILES = {
    "int8_reference": ROOT / "artifacts" / "quantization" / "w8a8.pt",
    "mixed_conv4_int4": ROOT / "artifacts" / "mixed_precision" / "candidate_configurations" / "int4_conv4_quantized_state.pt",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def metric_summary(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Numerical and classification comparison on logits in real-valued space."""
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 10:
        raise ValueError(f"Expected matching [N, 10] logits, got {a.shape} and {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Logits contain NaN or infinity")
    delta = b - a
    an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    denom = an * bn
    cosine = np.ones_like(denom)
    nonzero = denom > np.finfo(np.float64).tiny
    cosine[nonzero] = (a[nonzero] * b[nonzero]).sum(axis=1) / denom[nonzero]
    disagreements = (a.argmax(axis=1) != b.argmax(axis=1))
    return {
        "examples": int(a.shape[0]),
        "logit_mae": float(np.abs(delta).mean()),
        "logit_mse": float(np.square(delta).mean()),
        "logit_max_absolute_error": float(np.abs(delta).max(initial=0.0)),
        "mean_per_example_cosine_similarity": float(cosine.mean()),
        "prediction_agreement_percent": float((~disagreements).mean() * 100.0),
        "prediction_disagreement_rate": float(disagreements.mean()),
        "prediction_disagreement_count": int(disagreements.sum()),
    }


def inspect_environment() -> dict[str, Any]:
    import importlib.util

    packages = ("torch", "torchvision", "brevitas", "onnx", "onnxoptimizer", "onnxruntime", "qonnx", "numpy", "pandas", "matplotlib", "pytest")
    tools = {name: __import__("shutil").which(name) for name in ("docker", "vivado", "wsl")}
    module_names = {"torch": "torch", "torchvision": "torchvision", "brevitas": "brevitas", "onnx": "onnx",
                    "onnxoptimizer": "onnxoptimizer", "onnxruntime": "onnxruntime", "qonnx": "qonnx", "numpy": "numpy"}
    origins = {}
    for package, module_name in module_names.items():
        spec = importlib.util.find_spec(module_name)
        origins[package] = spec.origin if spec is not None else None
    py_path = [p for p in sys.path if p]
    overlays = [p for p in py_path if "accelerator_stage3_packages" in p.lower()]
    return {
        "os": platform.platform(), "python": sys.version,
        "packages": {name: {"available": importlib.util.find_spec(name) is not None,
                            "version": package_version(name), "module_origin": origins.get(name)} for name in packages},
        "executables": tools,
        "finn_import_available": importlib.util.find_spec("finn") is not None,
        "docker_daemon_or_finn_container_checked": False,
        "optional_package_overlay_paths": overlays,
        "project_declared_core_constraints": {"torch": ">=2.1,<2.5", "torchvision": ">=0.16,<0.20"},
        "active_torch_stack_within_project_declared_constraints": (
            package_version("torch") is not None and package_version("torchvision") is not None
            and tuple(int(v) for v in package_version("torch").split("+")[0].split(".")[:2]) < (2, 5)
            and tuple(int(v) for v in package_version("torchvision").split("+")[0].split(".")[:2]) < (0, 20)),
        "phase_e_attempted": False,
    }


def get_configs() -> tuple[dict, dict, dict]:
    resolved_path = ROOT / "artifacts" / "quantization" / "quantization_config_resolved.yaml"
    resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    baseline = resolved["baseline"]
    spec_path = ROOT / "configs" / "mixed_precision.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    stage2a = yaml.safe_load((ROOT / "artifacts" / "quantization" / "quantization_config_resolved.yaml").read_text(encoding="utf-8"))
    return baseline, spec, {"path": resolved_path, "sha256": sha256(resolved_path), "stage2a": stage2a}


def precision_assignment(name: str) -> dict[str, dict[str, int]]:
    if name == "int8_reference":
        return {layer: {"weight_bits": 8, "activation_bits": 8} for layer in LAYERS}
    if name == "mixed_conv4_int4":
        return {layer: {"weight_bits": 4 if layer == "conv4" else 8,
                        "activation_bits": 4 if layer == "conv4" else 8} for layer in LAYERS}
    raise ValueError(f"Unknown model {name}")


def reconstruct_model(name: str, baseline: dict, checkpoint: dict, device: torch.device):
    """Reconstruct using Stage 2 QuantCNN and the already calibrated state."""
    from quantization.ptq import QuantCNN, transfer_weights

    assignment = precision_assignment(name)
    weight_bits = {layer: assignment[layer]["weight_bits"] for layer in LAYERS}
    activation_bits = {layer: assignment[layer]["activation_bits"] for layer in LAYERS}
    steps = int(np.ceil(1000 / 128))
    model = QuantCNN(baseline, weight_bits, activation_bits, calibration_steps=steps)
    transfer_weights(model, checkpoint)
    state_path = STATE_FILES[name]
    if not state_path.is_file():
        raise FileNotFoundError(f"Required pre-calibrated Stage 2 artifact is missing: {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for layer, cfg in assignment.items():
        weight_q = getattr(model, layer).quant_weight()
        actual_w = int(weight_q.bit_width.reshape(-1)[0])
        boundary = getattr(model, QuantCNN.BOUNDARIES[layer])
        actual_a = int(boundary.act_quant.bit_width().reshape(-1)[0])
        if (actual_w, actual_a) != (cfg["weight_bits"], cfg["activation_bits"]):
            raise RuntimeError(f"{name}/{layer}: actual Brevitas precision {actual_w}/{actual_a}, expected {cfg}")
    # Verify the artifact's floating master weights are the immutable FP32 parameters.
    source = checkpoint.get("model_state", checkpoint)
    for layer in LAYERS:
        for suffix in ("weight", "bias"):
            key = f"{layer}.{suffix}"
            if key in source and not torch.equal(getattr(model, layer)._parameters[suffix].cpu(), source[key].cpu()):
                raise RuntimeError(f"{name}: pretrained parameter mismatch for {key}")
    return model, assignment


def quantizer_metadata(model) -> dict[str, Any]:
    """Read actual Brevitas quantizer properties; omit fields the API hides."""
    from quantization.ptq import QuantCNN

    result = {}
    for layer in LAYERS:
        module = getattr(model, layer)
        quantized_weight = module.quant_weight()
        weight_scale = quantized_weight.scale.detach().cpu().reshape(-1).numpy()
        weight_bits = int(quantized_weight.bit_width.reshape(-1)[0])
        weight_zero = getattr(quantized_weight, "zero_point", None)
        boundary = getattr(model, QuantCNN.BOUNDARIES[layer])
        activation_proxy = boundary.act_quant
        activation_scale = activation_proxy.scale().detach().cpu().reshape(-1).numpy()
        activation_bits = int(activation_proxy.bit_width().reshape(-1)[0])
        act_zero = activation_proxy.zero_point().detach().cpu().reshape(-1).tolist()
        qmin_w = -(1 << (weight_bits - 1))
        qmax_w = (1 << (weight_bits - 1)) - 1
        qmin_a = -(1 << (activation_bits - 1))
        qmax_a = (1 << (activation_bits - 1)) - 1
        result[layer] = {
            "weight": {"quantizer_class": type(module.weight_quant).__name__, "bit_width": weight_bits,
                       "signed": True, "zero_point":
                       (weight_zero.detach().cpu().reshape(-1).tolist() if torch.is_tensor(weight_zero) else weight_zero),
                       "integer_range": [qmin_w, qmax_w], "narrow_range": False,
                       "granularity": "per-output-channel", "scale": weight_scale.tolist(),
                       "bias_representation": "FP32 master bias; no separate bias quantizer" if module.bias is not None else "no bias",
                       "accumulator_behavior": "PyTorch operator accumulation; not represented as INT4/INT8 accumulator"},
            "activation": {"quantizer_class": type(activation_proxy).__name__, "bit_width": activation_bits,
                           "signed": True, "zero_point": act_zero, "integer_range": [qmin_a, qmax_a],
                           "narrow_range": False, "granularity": "per-tensor", "scale": activation_scale.tolist()},
        }
    return result


def make_loaders(baseline: dict, spec: dict):
    from torch.utils.data import DataLoader
    from training.train import build_datasets, resolve_paths

    cfg = dict(baseline)
    cfg["dataset"] = dict(baseline["dataset"])
    cfg["paths"] = dict(baseline.get("paths", {}))
    resolve_paths(cfg, ROOT)
    data_root = Path(cfg["dataset"]["root"])
    if not data_root.is_absolute():
        cfg["dataset"]["root"] = str((ROOT / data_root).resolve())
    manifest_path = Path(cfg["dataset"]["split_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train, val, test, split = build_datasets(cfg, include_test=False, split_manifest=manifest)
    if test is not None:
        raise RuntimeError("Test split must not be constructed during Stage 3 phases A-D")
    if split["train_indices"] != manifest["train_indices"] or split["val_indices"] != manifest["val_indices"]:
        raise RuntimeError("Dataset builder did not honor the frozen split manifest")
    loader = DataLoader(val, batch_size=int(spec["evaluation"]["batch_size"]), shuffle=False,
                        num_workers=0, drop_last=False)
    return train, val, loader, manifest_path


def run_brevitas(model, loader, device: torch.device, limit: int | None = None):
    model.eval()
    outputs, labels = [], []
    loss_sum, total = 0.0, 0
    with torch.inference_mode():
        for x, y in loader:
            if limit is not None:
                take = min(len(y), limit - total)
                if take <= 0:
                    break
                x, y = x[:take], y[:take]
            logits = model(x.to(device))
            if logits.ndim != 2 or logits.shape[1] != 10 or not torch.isfinite(logits).all():
                raise RuntimeError(f"Invalid logits: shape={tuple(logits.shape)}")
            loss_sum += float(F.cross_entropy(logits, y.to(device), reduction="sum"))
            outputs.append(logits.cpu())
            labels.append(y.cpu())
            total += len(y)
    return torch.cat(outputs).numpy(), torch.cat(labels).numpy(), loss_sum / total


def classification_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    pred = logits.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, pred, labels=np.arange(10), zero_division=0)
    cm = confusion_matrix(labels, pred, labels=np.arange(10))
    denominators = cm.sum(axis=1)
    per_class = np.divide(cm.diagonal(), denominators, out=np.zeros(10, dtype=np.float64), where=denominators != 0)
    return {"examples": int(len(labels)), "validation_loss": float(F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels).long()).item()),
            "validation_accuracy": float((pred == labels).mean()), "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
            "per_class_accuracy": per_class.tolist(), "confusion_matrix": cm.tolist()}


def _layer_graph_mapping(model_proto) -> dict[str, Any]:
    nodes = list(model_proto.graph.node)
    convs = [n for n in nodes if n.op_type == "Conv"]
    linears = [n for n in nodes if n.op_type in ("Gemm", "MatMul")]
    mapping = {}
    for layer, node in zip(("conv1", "conv2", "conv3", "conv4"), convs):
        mapping[layer] = {"node_name": node.name, "op_type": node.op_type, "inputs": list(node.input), "outputs": list(node.output)}
    if linears:
        node = linears[-1]
        mapping["fc"] = {"node_name": node.name, "op_type": node.op_type, "inputs": list(node.input), "outputs": list(node.output)}
    # Preserve the graph evidence: names may be exporter-generated and mapping is heuristic by order.
    return {"mapping_method": "Conv nodes in graph order and final Gemm/MatMul; verify shapes/weights in graph report",
            "layers": mapping,
            "activation_node_names": [{"name": n.name, "op_type": n.op_type, "outputs": list(n.output)}
                                       for n in nodes if n.op_type in ("Relu", "MaxPool", "GlobalAveragePool", "Quant", "IntQuant", "BipolarQuant", "Trunc")]}


def inspect_qonnx(path: Path, expected: dict[str, dict[str, int]]) -> tuple[dict, Any]:
    import onnx
    from onnx import numpy_helper
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.transformation.infer_shapes import InferShapes

    proto = onnx.load(str(path))
    # Custom QONNX operators can lack standard ONNX schemas. Preserve the graph
    # and record checker limitations separately from structural corruption.
    checker = {"status": "passed", "message": None}
    try:
        onnx.checker.check_model(proto, full_check=False)
    except Exception as exc:  # noqa: BLE001
        checker = {"status": "schema_or_structure_error", "message": f"{type(exc).__name__}: {exc}"}
    wrapper = ModelWrapper(proto).transform(InferShapes())
    proto = wrapper.model
    init = [{"name": x.name, "shape": list(x.dims), "data_type": int(x.data_type)} for x in proto.graph.initializer]
    value_shapes = {}
    for value in list(proto.graph.input) + list(proto.graph.output) + list(proto.graph.value_info):
        dims = []
        for d in value.type.tensor_type.shape.dim:
            dims.append(int(d.dim_value) if d.HasField("dim_value") else (d.dim_param or None))
        value_shapes[value.name] = dims
    op_counts: dict[str, int] = {}
    domains: dict[str, int] = {}
    for node in proto.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        domains[node.domain or "ai.onnx"] = domains.get(node.domain or "ai.onnx", 0) + 1
    custom_quant = [n for n in proto.graph.node if n.op_type in ("Quant", "IntQuant", "BipolarQuant", "Trunc")]
    initializers = {x.name: numpy_helper.to_array(x) for x in proto.graph.initializer}
    constants = {}
    for node in proto.graph.node:
        if node.op_type == "Constant" and node.output:
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(attr.t)
    constants.update(initializers)
    producers = {out_name: node for node in proto.graph.node for out_name in node.output}

    def quant_bits(node):
        if node.op_type not in ("Quant", "IntQuant"):
            return None
        if len(node.input) > 3 and node.input[3] in constants:
            values = np.asarray(constants[node.input[3]]).reshape(-1)
            if values.size and np.all(values == values[0]):
                return int(values[0])
        return None

    weight_bits_by_layer = {}
    semantic_nodes = {**{layer: node for layer, node in zip(("conv1", "conv2", "conv3", "conv4"), [n for n in proto.graph.node if n.op_type == "Conv"])}}
    linear_nodes = [n for n in proto.graph.node if n.op_type in ("Gemm", "MatMul")]
    if linear_nodes:
        semantic_nodes["fc"] = linear_nodes[-1]
    for layer, node in semantic_nodes.items():
        if len(node.input) < 2:
            continue
        producer = producers.get(node.input[1])
        if producer is not None and producer.op_type in ("Identity", "Cast") and producer.input:
            producer = producers.get(producer.input[0])
        bits = quant_bits(producer) if producer is not None else None
        if bits is not None:
            weight_bits_by_layer[layer] = bits
    # Separate weight quantizers using the exact Conv/Gemm weight-input edge.
    weight_quant_outputs = {node.input[1] for node in semantic_nodes.values()
                            if len(node.input) > 1 and node.input[1] in producers
                            and producers[node.input[1]].op_type in ("Quant", "IntQuant")}
    activation_nodes = [n for n in custom_quant if n.op_type in ("Quant", "IntQuant")
                        and not any(out_name in weight_quant_outputs for out_name in n.output)]
    pool_ops = [n for n in proto.graph.node if n.op_type == "GlobalAveragePool"]

    def activation_quant_before(node):
        """Walk through layout-only nodes to the activation Quant producer."""
        if not node.input:
            return None
        tensor_name = node.input[0]
        seen = set()
        while tensor_name not in seen:
            seen.add(tensor_name)
            producer = producers.get(tensor_name)
            if producer is None:
                return None
            if producer.op_type in ("Quant", "IntQuant"):
                return producer
            if producer.op_type not in ("Flatten", "Reshape", "Transpose", "Identity", "Cast") or not producer.input:
                return None
            tensor_name = producer.input[0]
        return None

    layer_activation_consumer = {}
    for source, following in (("conv1", "conv2"), ("conv2", "conv3"), ("conv3", "conv4")):
        if following in semantic_nodes:
            layer_activation_consumer[source] = semantic_nodes[following]
    if pool_ops:
        layer_activation_consumer["conv4"] = pool_ops[0]
    if "fc" in semantic_nodes:
        layer_activation_consumer["fc"] = semantic_nodes["fc"]
    activation_bits_by_layer = {}
    activation_boundary_nodes = {}
    for layer, consumer in layer_activation_consumer.items():
        qnode = activation_quant_before(consumer)
        if qnode is not None:
            bits = quant_bits(qnode)
            if bits is not None:
                activation_bits_by_layer[layer] = bits
                activation_boundary_nodes[layer] = {"node_name": qnode.name, "op_type": qnode.op_type,
                                                    "input_tensor": qnode.input[0], "output_tensor": qnode.output[0]}
    observed_activation_histogram: dict[str, int] = {}
    for node in activation_nodes:
        bits = quant_bits(node)
        if bits is not None:
            observed_activation_histogram[str(bits)] = observed_activation_histogram.get(str(bits), 0) + 1
    expected_weights = {layer: int(value["weight_bits"]) for layer, value in expected.items()}
    expected_activation_histogram: dict[str, int] = {}
    for value in expected.values():
        key = str(int(value["activation_bits"]))
        expected_activation_histogram[key] = expected_activation_histogram.get(key, 0) + 1
    precision_evidence = {
        "weight_bits_by_layer": weight_bits_by_layer,
        "expected_weight_bits_by_layer": expected_weights,
        "activation_bits_by_layer": activation_bits_by_layer,
        "expected_activation_bits_by_layer": {layer: int(value["activation_bits"]) for layer, value in expected.items()},
        "activation_boundary_nodes": activation_boundary_nodes,
        "activation_quantizer_bit_width_histogram": observed_activation_histogram,
        "expected_activation_quantizer_bit_width_histogram": expected_activation_histogram,
        "weight_layer_precision_verified": weight_bits_by_layer == expected_weights,
        "activation_layer_precision_verified": activation_bits_by_layer == {layer: int(value["activation_bits"]) for layer, value in expected.items()},
        "activation_precision_multiset_verified": observed_activation_histogram == expected_activation_histogram,
        "scope_note": "Activation nodes are traced from each semantic boundary to its following Conv, GlobalAveragePool, or Gemm consumer through layout-only nodes.",
    }
    report = {"file": path.name, "bytes": path.stat().st_size, "checker": checker,
              "node_count": len(proto.graph.node), "operator_counts": op_counts, "operator_domains": domains,
              "initializer_count": len(init), "initializers": init,
              "inputs": [{"name": x.name, "shape": value_shapes.get(x.name)} for x in proto.graph.input],
              "outputs": [{"name": x.name, "shape": value_shapes.get(x.name)} for x in proto.graph.output],
              "tensor_shapes": value_shapes, "quantization_node_count": len(custom_quant),
              "quantization_nodes": [{"name": n.name, "op_type": n.op_type, "domain": n.domain,
                                      "bit_width": quant_bits(n),
                                      "attributes": {a.name: (list(a.ints) if a.ints else a.i if a.type == 2 else a.f if a.type == 1 else a.s.decode("utf-8", "replace") if a.type == 3 else None) for a in n.attribute}}
                                     for n in custom_quant],
              "precision_evidence": precision_evidence,
              "float_operation_count": sum(1 for n in proto.graph.node if n.op_type in ("Conv", "Gemm", "MatMul", "Add", "AveragePool", "GlobalAveragePool")),
              "custom_operator_count": sum(1 for n in proto.graph.node if n.domain not in ("", "ai.onnx")),
              "layer_mapping": _layer_graph_mapping(proto)}
    return report, wrapper


def export_and_compare(name, model, assignment, loader, out: Path, device, limit, force, resume,
                       reference_logits: np.ndarray, reference_labels: np.ndarray, reference_loss: float):
    import onnx
    import brevitas
    from brevitas.export import export_qonnx
    from qonnx.core.onnx_exec import execute_onnx

    model_path = out / "exported_models" / MODEL_FILES[name]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite an existing export without --force.
    cached_export = model_path.exists() and resume and not force
    if model_path.exists() and not (force or resume):
        raise FileExistsError(f"QONNX export already exists; pass --resume to validate or --force to replace: {model_path}")
    try:
        if not cached_export:
            dummy, _ = next(iter(loader))
            dummy = dummy[:1].to(device)
            model.eval()
            export_qonnx(model, dummy, export_path=str(model_path), dynamo=False,
                         input_names=["input"], output_names=["logits"], dynamic_axes=None)
    except Exception:
        if model_path.exists() and model_path.stat().st_size == 0:
            model_path.unlink()
        raise
    if not model_path.is_file() or model_path.stat().st_size == 0:
        raise RuntimeError("Brevitas returned without producing a non-empty QONNX file")
    report, wrapper = inspect_qonnx(model_path, assignment)
    if not report["inputs"] or not report["outputs"]:
        raise RuntimeError("Exported graph is missing graph inputs or outputs")
    reports_dir = out / "graph_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    suffix = "int8" if name == "int8_reference" else "mixed"
    (reports_dir / f"{suffix}_graph.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports_dir / "layer_mapping.json").write_text(json.dumps({name: report["layer_mapping"]}, indent=2), encoding="utf-8")
    write_csv(reports_dir / f"{suffix}_operators.csv",
              [{"model": name, "op_type": op, "count": count} for op, count in report["operator_counts"].items()])
    if report["quantization_node_count"] == 0:
        raise RuntimeError("Exported graph contains no recognized QONNX quantization operators")
    if not report["precision_evidence"]["weight_layer_precision_verified"]:
        raise RuntimeError("Exported graph weight quantization widths do not match the configured layer precision")
    if not report["precision_evidence"]["activation_layer_precision_verified"]:
        raise RuntimeError("Exported graph activation quantization boundaries do not match the configured layer precision assignments")
    if report["inputs"][0]["shape"] != [1, 3, 32, 32] or report["outputs"][0]["shape"] != [1, 10]:
        raise RuntimeError(f"Unexpected graph I/O shapes: {report['inputs']} -> {report['outputs']}")
    ref_logits, labels, val_loss = reference_logits, reference_labels, reference_loss
    # Execute examples in batches through QONNX; retain exactly the first N
    # validation samples in deterministic order for any requested limit. The
    # deliverable export remains static batch=1; this in-memory wrapper copy
    # has a fixed validation batch dimension inferred for efficient execution.
    from qonnx.transformation.infer_shapes import InferShapes
    runtime_batch = int(getattr(loader, "batch_size", 1) or 1)
    runtime_wrapper = copy.deepcopy(wrapper)
    # Inference on the exported model has inferred intermediate shapes for
    # batch=1. Clear those annotations on this temporary copy before fixing the
    # runtime batch dimension, then infer every intermediate consistently.
    del runtime_wrapper.graph.value_info[:]
    runtime_wrapper.set_tensor_shape(report["inputs"][0]["name"], [runtime_batch, 3, 32, 32])
    runtime_wrapper.set_tensor_shape(report["outputs"][0]["name"], [runtime_batch, 10])
    runtime_wrapper = runtime_wrapper.transform(InferShapes())
    qonnx_logits = []
    batch_errors = []
    remaining = len(labels)
    offset = 0
    for x, _ in loader:
        take = min(len(x), remaining - offset)
        if take <= 0:
            break
        x_np = x[:take].cpu().numpy().astype(np.float32, copy=False)
        if take < runtime_batch:
            pad = np.repeat(x_np[-1:], runtime_batch - take, axis=0)
            x_np = np.concatenate([x_np, pad], axis=0)
        result = execute_onnx(runtime_wrapper, {report["inputs"][0]["name"]: x_np})
        out_name = report["outputs"][0]["name"]
        z = np.asarray(result[out_name])[:take]
        if z.shape != (take, 10):
            raise RuntimeError(f"QONNX output has shape {z.shape}, expected {(take, 10)}")
        if not np.isfinite(z).all():
            raise RuntimeError("QONNX execution returned non-finite logits")
        batch_errors.append({"model": name, "batch_start": offset, "examples": take,
                             **metric_summary(ref_logits[offset:offset + take], z)})
        qonnx_logits.append(z)
        offset += take
    exported = np.concatenate(qonnx_logits, axis=0)
    comparison = metric_summary(ref_logits, exported)
    comparison.update({"model": name, "runtime": "qonnx.core.onnx_exec.execute_onnx",
                       "comparison_space": "float logits / dequantized real-valued representation",
                       "export_batch_size": 1, "validation_runtime_batch_size": runtime_batch,
                       "validation_runtime_batching": "in-memory fixed batch dimension inferred on a copy; final batch padded and padding outputs discarded",
                       "absolute_tolerance": 1.0e-5, "relative_tolerance": 1.0e-5,
                       "tolerance_basis": "float32 execution path; 32-example smoke comparison observed max absolute error 5.73e-6, MAE 8.54e-7",
                       "numerical_equivalence_pass": bool(np.allclose(ref_logits, exported, atol=1.0e-5, rtol=1.0e-5)),
                       "tolerance_status": "pass" if np.allclose(ref_logits, exported, atol=1.0e-5, rtol=1.0e-5) else "fail"})
    metrics = classification_metrics(ref_logits, labels)
    metrics.update({"model": name, "validation_loss": val_loss})
    qonnx_metrics = classification_metrics(exported, labels)
    qonnx_metrics.update({"model": name, "runtime": "QONNX"})
    numerical_pass = comparison["numerical_equivalence_pass"]
    result = {"model": name, "status": "QONNX_VALIDATED" if numerical_pass else "FAILED_NUMERICAL_VALIDATION", "quantization": assignment,
              "validation_metrics": metrics, "qonnx_validation_metrics": qonnx_metrics,
              "batch_numerical_comparisons": batch_errors, "numerical_comparison": comparison,
              "graph_report": report, "brevitas_version": brevitas.__version__,
              "qonnx_sha256": sha256(model_path)}
    return result, ref_logits, exported


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--output-dir", default="artifacts/finn_export")
    parser.add_argument("--validation-limit", type=int, choices=(32, 256, 5000), default=None)
    parser.add_argument("--full-validation", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-finn", action="store_true", help="Phase E is intentionally out of scope in this task.")
    args = parser.parse_args(argv)
    if args.full_validation and args.validation_limit is not None:
        parser.error("Use only one of --full-validation or --validation-limit")
    if args.resume and args.force:
        parser.error("--resume and --force cannot be used together")
    if not args.skip_finn:
        parser.error("This run implements phases A-D only; pass --skip-finn. FINN phase E is deferred by request.")

    out_arg = Path(args.output_dir)
    out = out_arg if out_arg.is_absolute() else ROOT / out_arg
    out = out.resolve()
    protected = [(ROOT / "artifacts" / p).resolve() for p in ("checkpoints", "quantization", "sensitivity", "mixed_precision")]
    if any(out == p or p in out.parents or out in p.parents for p in protected):
        parser.error("Output directory must not overlap frozen checkpoints or previous-stage artifacts")
    out.mkdir(parents=True, exist_ok=True)
    environment = inspect_environment()
    (out / "metadata").mkdir(parents=True, exist_ok=True)
    (out / "metadata" / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    baseline, spec, resolved_info = get_configs()
    checkpoint_path = ROOT / "artifacts" / "checkpoints" / "best_model.pt"
    checkpoint_before = sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    train, val, loader, manifest_path = make_loaders(baseline, spec)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = MODELS if args.model == "all" else (args.model,)
    limit = 5000 if args.full_validation else args.validation_limit
    if limit is not None and limit > len(val):
        parser.error(f"validation limit {limit} exceeds validation split size {len(val)}")
    summary = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "scope": "phases A-D only",
               "phase_e_performed": False, "phase_f_performed": False, "environment": environment,
               "checkpoint_sha256": checkpoint_before, "split_manifest_sha256": sha256(manifest_path),
               "data_split": "existing frozen CIFAR-10 train/validation split; test split not loaded",
               "calibration": {"recalibrated": False, "source": "stored Stage 2A/2C Brevitas model state",
                               "samples": 1000, "seed": 42},
               "models": {}, "missing_dependencies": [name for name in ("onnx", "onnxoptimizer", "qonnx") if not environment["packages"][name]["available"]]}
    sample_inputs, sample_labels = next(iter(loader))
    ref_dir = out / "validation" / "reference_outputs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    saved_samples = sample_inputs[:min(32, len(sample_inputs))].cpu().numpy()
    validation_dataset_ids = np.asarray(val.indices[:limit] if limit is not None else val.indices, dtype=np.int64)
    np.save(ref_dir / "first_32_validation_inputs.npy", saved_samples)
    np.save(ref_dir / "first_32_validation_ids.npy", validation_dataset_ids[:len(saved_samples)])
    np.save(ref_dir / "first_32_validation_labels.npy", sample_labels[:len(saved_samples)].cpu().numpy())
    np.save(out / "validation" / "validation_example_ids.npy", validation_dataset_ids)
    import brevitas
    for name in names:
        assignment = precision_assignment(name)
        try:
            model, assignment = reconstruct_model(name, baseline, checkpoint, device)
            with torch.inference_mode():
                smoke = model(torch.zeros(1, 3, 32, 32, device=device))
            if tuple(smoke.shape) != (1, 10) or not torch.isfinite(smoke).all():
                raise RuntimeError(f"Invalid reconstructed output shape/value: {tuple(smoke.shape)}")
            rec = {"model": name, "status": "RECONSTRUCTION_SUCCESS", "quantization": assignment,
                   "input_shape": [1, 3, 32, 32], "output_shape": [1, 10],
                   "brevitas_version": brevitas.__version__, "state_artifact": str(STATE_FILES[name].relative_to(ROOT)),
                   "state_artifact_sha256": sha256(STATE_FILES[name]),
                   "quantizer_metadata": quantizer_metadata(model)}
            # Evaluate Stage-2 artifact outputs on all requested validation examples
            # even when the optional export stack is absent.
            logits, labels, loss = run_brevitas(model, loader, device, limit)
            rec["validation_metrics"] = classification_metrics(logits, labels)
            rec["validation_metrics"]["validation_loss"] = loss
            report_path = out / "graph_reports" / ("int8_graph.json" if name == MODELS[0] else "mixed_graph.json")
            try:
                if any(not environment["packages"][p]["available"] for p in ("onnx", "onnxoptimizer", "qonnx")):
                    missing = [p for p in ("onnx", "onnxoptimizer", "qonnx") if not environment["packages"][p]["available"]]
                    raise ModuleNotFoundError("Required QONNX export dependencies are unavailable: " + ", ".join(missing))
                qonnx_result, ref, exported = export_and_compare(name, model, assignment, loader, out, device,
                                                                  limit, args.force, args.resume, logits, labels, loss)
                rec.update(qonnx_result)
                reference_dir = out / "validation" / "reference_outputs"
                exported_dir = out / "validation" / "exported_outputs"
                comparison_dir = out / "validation" / "comparisons"
                reference_dir.mkdir(parents=True, exist_ok=True)
                exported_dir.mkdir(parents=True, exist_ok=True)
                comparison_dir.mkdir(parents=True, exist_ok=True)
                np.save(reference_dir / f"{name}_logits.npy", ref)
                np.save(exported_dir / f"{name}_logits.npy", exported)
                np.save(reference_dir / f"{name}_example_ids.npy", validation_dataset_ids[:len(ref)])
                (comparison_dir / f"{name}_numerical_comparison.json").write_text(
                    json.dumps(qonnx_result["numerical_comparison"], indent=2), encoding="utf-8")
                write_csv(comparison_dir / f"{name}_batch_errors.csv", qonnx_result["batch_numerical_comparisons"])
                (out / "validation" / f"{name}_metrics.json").write_text(
                    json.dumps({"brevitas": qonnx_result["validation_metrics"],
                                "qonnx": qonnx_result["qonnx_validation_metrics"]}, indent=2), encoding="utf-8")
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(qonnx_result["graph_report"], indent=2), encoding="utf-8")
                op_rows = [{"model": name, "op_type": op, "count": count} for op, count in qonnx_result["graph_report"]["operator_counts"].items()]
                write_csv(out / "graph_reports" / ("int8_operators.csv" if name == MODELS[0] else "mixed_operators.csv"), op_rows)
            except Exception as exc:  # preserve the successful model evaluation and continue
                graph_report = out / "graph_reports" / ("int8_graph.json" if name == MODELS[0] else "mixed_graph.json")
                if isinstance(exc, ModuleNotFoundError):
                    rec["export_status"] = "BLOCKED_DEPENDENCY"
                elif graph_report.exists():
                    rec["export_status"] = "FAILED_NUMERICAL_VALIDATION"
                else:
                    rec["export_status"] = "FAILED_EXPORT_OR_GRAPH_VALIDATION"
                rec["export_error"] = f"{type(exc).__name__}: {exc}"
                rec["export_traceback"] = traceback.format_exc()
                rec["status"] = rec["export_status"]
                if graph_report.exists():
                    rec["graph_report_file"] = str(graph_report.relative_to(out))
                model_file = out / "exported_models" / MODEL_FILES[name]
                if model_file.exists():
                    rec["qonnx_file"] = str(model_file.relative_to(out))
                    rec["qonnx_sha256"] = sha256(model_file)
                (out / "logs").mkdir(parents=True, exist_ok=True)
                (out / "logs" / f"{name}.log").write_text(rec["export_traceback"], encoding="utf-8")
            summary["models"][name] = rec
            cfg = {"model": name, "precision_by_layer": assignment,
                   "source_state_artifact": str(STATE_FILES[name].relative_to(ROOT)),
                   "source_state_sha256": sha256(STATE_FILES[name]), "fp32_checkpoint_sha256": checkpoint_before,
                   "resolved_quantization_config_sha256": resolved_info["sha256"],
                   "quantizer_settings": spec["quantizer"], "calibration_reused": True,
                   "calibration_samples": 1000, "calibration_seed": 42,
                   "evaluation_batch_size": int(spec["evaluation"]["batch_size"]),
                   "validation_limit": limit or "full", "preprocessing": "Stage 1 deterministic ToTensor + CIFAR-10 Normalize"}
            (out / "configurations").mkdir(parents=True, exist_ok=True)
            (out / "configurations" / f"{name}.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        except Exception as exc:
            summary["models"][name] = {"model": name, "status": "FAILED_RECONSTRUCTION",
                                      "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    summary["checkpoint_sha256_after"] = sha256(checkpoint_path)
    summary["checkpoint_unchanged"] = summary["checkpoint_sha256_after"] == checkpoint_before
    summary["previous_stage_artifacts_modified_by_runner"] = False
    summary["validation_split_size"] = len(val)
    summary["training_split_size"] = len(train)
    summary["validation_example_id_convention"] = "original CIFAR-10 training-dataset indices in the frozen validation manifest order"
    summary["test_split_loaded"] = False
    summary["quantization_config_sha256"] = resolved_info["sha256"]
    summary["stage2c_config_sha256"] = sha256(ROOT / "configs" / "mixed_precision.yaml")
    (out / "metadata" / "checkpoint_hashes.json").write_text(json.dumps({"fp32_checkpoint_sha256": checkpoint_before,
        "stage2a_int8_state_sha256": sha256(STATE_FILES[MODELS[0]]),
        "stage2c_mixed_state_sha256": sha256(STATE_FILES[MODELS[1]]),
        "resolved_config_sha256": resolved_info["sha256"]}, indent=2), encoding="utf-8")
    (out / "stage3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    comparison_summary = {name: record["numerical_comparison"] for name, record in summary["models"].items()
                          if "numerical_comparison" in record}
    (out / "validation" / "numerical_comparison.json").write_text(json.dumps(comparison_summary, indent=2), encoding="utf-8")
    reference_summary = {name: record["validation_metrics"] for name, record in summary["models"].items()
                         if "validation_metrics" in record}
    (out / "validation" / "reference_metrics.json").write_text(json.dumps(reference_summary, indent=2), encoding="utf-8")
    rows = []
    for name, record in summary["models"].items():
        metrics = record.get("validation_metrics", {})
        qonnx_metrics = record.get("qonnx_validation_metrics", {})
        comparison = record.get("numerical_comparison", {})
        rows.append({"model": name, "status": record.get("status"), "validation_examples": metrics.get("examples"),
                     "validation_loss": metrics.get("validation_loss"), "validation_accuracy": metrics.get("validation_accuracy"),
                     "macro_f1": metrics.get("macro_f1"), "qonnx_validation_accuracy": qonnx_metrics.get("validation_accuracy"),
                     "numerical_equivalence": comparison.get("tolerance_status"), "logit_mae": comparison.get("logit_mae"),
                     "logit_max_absolute_error": comparison.get("logit_max_absolute_error"),
                     "prediction_disagreement_rate": comparison.get("prediction_disagreement_rate"),
                     "export_error": record.get("export_error")})
    write_csv(out / "validation" / "full_validation_summary.csv", rows)
    write_csv(out / "validation" / "int8_metrics.csv", [rows[0]] if rows and rows[0]["model"] == MODELS[0] else [])
    write_csv(out / "validation" / "mixed_metrics.csv", [r for r in rows if r["model"] == MODELS[1]])
    readme = ["# Stage 3 — QONNX export and numerical validation (phases A–D)", "",
              "This run reconstructs the Stage 2A uniform INT8 model and the Stage 2C selected conv4 INT4 model from their stored Brevitas state and frozen FP32 checkpoint. It does not perform FINN conversion (phase E), automated hardware processing, synthesis, or deployment.", "",
              f"FP32 checkpoint SHA256: `{checkpoint_before}`.",
              f"Environment: Python {platform.python_version()}, PyTorch {torch.__version__}, Brevitas {brevitas.__version__}; ONNX {environment['packages']['onnx']['version']}, onnxoptimizer {environment['packages']['onnxoptimizer']['version']}, ONNX Runtime {environment['packages']['onnxruntime']['version']}, QONNX {environment['packages']['qonnx']['version']}. Optional-package isolation and module locations are recorded in `metadata/environment.json`.",
              "The repository’s declared torch/torchvision constraints are older than the active installed versions; this run used the existing PyTorch 2.9.1/torchvision 0.24.1/Brevitas 0.13.4 stack and did not change it. ONNX/QONNX were installed only in a temporary package overlay.", "",
              "Validation uses the frozen Stage 1 train/validation split and existing deterministic preprocessing. The final test split is not constructed. Stored activation calibration is reused; no recalibration is performed.", "",
              "| Model | Validation accuracy (Brevitas / QONNX) | Loss | Logit MAE | MSE | Max abs. error | Cosine | Prediction agreement | Status |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, r in summary["models"].items():
        m = r.get("validation_metrics", {})
        qm = r.get("qonnx_validation_metrics", {})
        e = r.get("numerical_comparison", {})
        accuracy = f"{m.get('validation_accuracy', '—')} / {qm.get('validation_accuracy', '—')}"
        readme.append(f"| {name} | {accuracy} | {m.get('validation_loss', '—')} | {e.get('logit_mae', '—')} | {e.get('logit_mse', '—')} | {e.get('logit_max_absolute_error', '—')} | {e.get('mean_per_example_cosine_similarity', '—')} | {e.get('prediction_agreement_percent', '—')}% | {r.get('status')} |")
        if "quantization" in r:
            readme.append(f"\n`{name}` precision by layer: `{json.dumps(r['quantization'], separators=(',', ':'))}`.")
        graph = r.get("graph_report", {})
        if graph:
            evidence = graph.get("precision_evidence", {})
            readme.append(f"Graph `{graph.get('file')}` has {graph.get('node_count')} nodes with operators `{json.dumps(graph.get('operator_counts', {}), separators=(',', ':'))}`. Layer weight and activation precision verified: `{evidence.get('weight_layer_precision_verified')}` / `{evidence.get('activation_layer_precision_verified')}`.")
        if r.get("export_error"):
            readme.append(f"\nExport blocker for `{name}`: `{r['export_error']}`.")
    readme.extend(["", "## Run", "", "From `mixed_precision_fpga`:", "", "```powershell",
                   "python -m experiments.run_finn_export_validation --model all --skip-finn --full-validation",
                   "```", "", "Use `--model int8_reference` or `--model mixed_conv4_int4`, `--validation-limit 32` / `256`, `--output-dir`, `--resume`, and `--force` as needed.", "",
                   "Optional export dependencies are listed in `requirements-stage3-export.txt`; use an isolated environment compatible with the existing Brevitas/PyTorch stack. The QONNX export remains static batch 1. For throughput, validation uses a fixed batch dimension inferred on an in-memory graph copy, pads only the final partial batch, and discards padded outputs; the saved export is unchanged.", "",
                   "Numerical comparison uses `atol=1e-5` and `rtol=1e-5`, selected after the 32-example smoke run observed maximum absolute error 5.73e-6. Full validation records all raw errors. `FAILED_NUMERICAL_VALIDATION` means export and graph precision checks succeeded but the logit comparison exceeded tolerance; prediction agreement does not override that status.", "",
                   "The full validation discrepancy is batch-shape dependent. Inspection of the saved activation scales before and after batch and single-example forwards found no scale changes; one outlier's single-example Brevitas output matched QONNX while its batch-128 reference logits differed. This points to floating-point accumulation near quantization rounding boundaries as an inference, not a proven cause. The exported graph passes the 32-example smoke test but fails full-logit tolerance. No prior-stage artifact was modified.", "",
                   "Artifacts include reconstructed validation metrics, model configurations, environment and checkpoint hashes, graph inventories, per-layer precision evidence, saved validation inputs/IDs/logits, numerical comparisons and tracebacks. Phase E (FINN conversion) and the broader Stage 3 report are deferred by request.", ""])
    (out / "README.md").write_text("\n".join(readme), encoding="utf-8")
    if not summary["checkpoint_unchanged"]:
        return 2
    if any(record.get("status", "").startswith(("FAILED", "BLOCKED")) for record in summary["models"].values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
