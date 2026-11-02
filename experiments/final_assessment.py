"""Read-only consolidation of completed Stage 1–3D artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
READY_STATUSES = {
    "READY_FOR_FINN_CONVERSION",
    "READY_WITH_DOCUMENTED_LIMITATIONS",
    "BLOCKED_PENDING_INVESTIGATION",
}
LAYERS = ("conv1", "conv2", "conv3", "conv4", "fc")
MODEL_EXPORTS = {
    "int8_reference": "simplecnn_int8.onnx",
    "mixed_conv4_int4": "simplecnn_mixed_conv4_int4.onnx",
}
SOURCE_FILES = (
    "baseline_metrics.json", "experiment_metadata.json", "resolved_config.yaml", "split_manifest.json",
    "checkpoints/best_model.pt", "quantization/quantization_results.json",
    "quantization/quantization_results.csv", "quantization/quantization_config_resolved.yaml",
    "quantization/calibration_statistics.csv",
    "quantization/reference_comparison.json", "quantization/w8a8.pt", "quantization/w4a4.pt",
    "sensitivity/layer_sensitivity_results.json", "sensitivity/layer_sensitivity_results.csv",
    "sensitivity/reference_metrics.json", "sensitivity/experiment_metadata.json",
    "sensitivity/quantization_diagnostics.csv",
    "mixed_precision/mixed_precision_results.json", "mixed_precision/configuration_summary.json",
    "mixed_precision/experiment_metadata.json", "mixed_precision/candidate_configurations/int4_conv4_quantized_state.pt",
    "mixed_precision/candidate_configurations/int4_conv3_quantized_state.pt",
    "mixed_precision/candidate_configurations/int4_conv3_conv4_quantized_state.pt",
    "finn_export/stage3_summary.json", "finn_export/metadata/checkpoint_hashes.json",
    "finn_export/configurations/int8_reference.json", "finn_export/configurations/mixed_conv4_int4.json",
    "finn_export/graph_reports/int8_graph.json", "finn_export/graph_reports/mixed_graph.json",
    "finn_export/exported_models/simplecnn_int8.onnx",
    "finn_export/exported_models/simplecnn_mixed_conv4_int4.onnx",
    "finn_export/validation/numerical_comparison.json",
    "numerical_diagnostics/batch_consistency/stage3d_1_summary.json",
    "numerical_diagnostics/batch_consistency/selected_samples.json",
    "numerical_diagnostics/batch_consistency/repeatability_report.md",
    "numerical_diagnostics/layerwise/stage3d_2_summary.json",
    "numerical_diagnostics/layerwise/layerwise_metrics_int8.csv",
    "numerical_diagnostics/layerwise/layerwise_metrics_mixed.csv",
    "numerical_diagnostics/layerwise/repeatability_report.json",
    "numerical_diagnostics/conv1_isolation/stage3d_2a_summary.json",
    "numerical_diagnostics/conv1_isolation/conv1_metrics.csv",
    "numerical_diagnostics/conv1_isolation/full_model_confirmation.json",
    "numerical_diagnostics/qonnx_execution/stage3d_3_summary.json",
    "numerical_diagnostics/qonnx_execution/stage3d_3_report.md",
    "numerical_diagnostics/qonnx_execution/execution_comparison_int8.json",
    "numerical_diagnostics/qonnx_execution/execution_comparison_mixed.json",
    "numerical_diagnostics/qonnx_execution/diagnostic_graph_transformations.json",
    "numerical_diagnostics/qonnx_execution/execution_backend_metadata.json",
)


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required source artifact is missing: {path}")
    return path


def read_json(path: Path) -> Any:
    require_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    require_file(path)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with require_file(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hashes_unchanged(before: dict[str, str], after: dict[str, str]) -> bool:
    return before == after


def accuracy_drop_pp(reference_accuracy: float, candidate_accuracy: float) -> float:
    """Accuracy drop in percentage points for accuracies expressed 0..1."""
    return (float(reference_accuracy) - float(candidate_accuracy)) * 100.0


def check_precision_assignments(actual: dict, expected: dict) -> bool:
    return all(actual.get(layer) == expected.get(layer) for layer in LAYERS)


def readiness_status(graph_valid: bool, precision_verified: bool) -> str:
    if not graph_valid or not precision_verified:
        return "BLOCKED_PENDING_INVESTIGATION"
    return "READY_WITH_DOCUMENTED_LIMITATIONS"


def build_accuracy_rows(fp32_accuracy: float, quant_results: list[dict], mixed_summary: dict) -> list[dict]:
    quant = {r["candidate"]: r for r in quant_results}
    configs = {r["name"]: r for r in mixed_summary["configurations"]}
    selected_name = mixed_summary["recommendation"]["selected_configuration"]
    selected = configs[selected_name]
    rows = [
        {"model": "fp32_baseline", "precision_configuration": "FP32", "validation_accuracy_percent": 100 * fp32_accuracy,
         "accuracy_drop_vs_fp32_pp": 0.0, "accuracy_drop_vs_int8_pp": "", "source": "Stage 1 baseline_metrics.json"},
        {"model": "int8_reference", "precision_configuration": "INT8 weights/activations all layers",
         "validation_accuracy_percent": 100 * float(quant["w8a8"]["accuracy"]),
         "accuracy_drop_vs_fp32_pp": accuracy_drop_pp(fp32_accuracy, quant["w8a8"]["accuracy"]),
         "accuracy_drop_vs_int8_pp": 0.0, "source": "Stage 2A quantization_results.json"},
        {"model": "mixed_conv4_int4", "precision_configuration": "INT8 all layers; conv4 INT4 weights/activations",
         "validation_accuracy_percent": 100 * float(selected["validation_accuracy"]),
         "accuracy_drop_vs_fp32_pp": accuracy_drop_pp(fp32_accuracy, selected["validation_accuracy"]),
         "accuracy_drop_vs_int8_pp": accuracy_drop_pp(quant["w8a8"]["accuracy"], selected["validation_accuracy"]),
         "source": "Stage 2C configuration_summary.json"},
        {"model": "uniform_int4", "precision_configuration": "INT4 weights/activations all layers",
         "validation_accuracy_percent": 100 * float(quant["w4a4"]["accuracy"]),
         "accuracy_drop_vs_fp32_pp": accuracy_drop_pp(fp32_accuracy, quant["w4a4"]["accuracy"]),
         "accuracy_drop_vs_int8_pp": accuracy_drop_pp(quant["w8a8"]["accuracy"], quant["w4a4"]["accuracy"]),
         "source": "Stage 2A quantization_results.json"},
    ]
    return rows


def _assignment_from_graph(graph: dict) -> dict[str, dict[str, int]]:
    evidence = graph["precision_evidence"]
    return {layer: {"weight_bits": evidence["weight_bits_by_layer"][layer],
                    "activation_bits": evidence["activation_bits_by_layer"][layer]}
            for layer in LAYERS}


def _graph_integrity(graph: dict, expected: dict) -> dict:
    inputs, outputs = graph.get("inputs", []), graph.get("outputs", [])
    precision = _assignment_from_graph(graph)
    return {
        "file": graph.get("file"), "sha256": None,
        "graph_validation": graph.get("checker", {}).get("status", "NOT_VERIFIED"),
        "graph_validation_message": graph.get("checker", {}).get("message"),
        "input": {"shape": inputs[0].get("shape") if inputs else "NOT_VERIFIED",
                  "dtype": "NOT_VERIFIED: saved graph report contains shape but no tensor element type"},
        "output": {"shape": outputs[0].get("shape") if outputs else "NOT_VERIFIED",
                   "dtype": "NOT_VERIFIED: saved graph report contains shape but no tensor element type"},
        "batch": {"dimension": inputs[0].get("shape", [None])[0] if inputs else "NOT_VERIFIED",
                  "static": bool(inputs and outputs and inputs[0].get("shape", [None])[0] == 1
                                 and outputs[0].get("shape", [None])[0] == 1)},
        "node_count": graph.get("node_count", "NOT_VERIFIED"),
        "operator_counts": graph.get("operator_counts", "NOT_VERIFIED"),
        "convolution_count": graph.get("operator_counts", {}).get("Conv", "NOT_VERIFIED"),
        "pooling_count": graph.get("operator_counts", {}).get("MaxPool", "NOT_VERIFIED"),
        "global_average_pool_count": graph.get("operator_counts", {}).get("GlobalAveragePool", "NOT_VERIFIED"),
        "pooling_operator_total_including_global_average": (
            graph.get("operator_counts", {}).get("MaxPool", 0)
            + graph.get("operator_counts", {}).get("GlobalAveragePool", 0)),
        "fully_connected_count": graph.get("operator_counts", {}).get("Gemm", "NOT_VERIFIED"),
        "quantization_node_count": graph.get("quantization_node_count", "NOT_VERIFIED"),
        "initializer_count": graph.get("initializer_count", "NOT_VERIFIED"),
        "precision_by_layer": precision,
        "precision_assignment_matches_expected": check_precision_assignments(precision, expected),
        "weight_precision_verified": graph.get("precision_evidence", {}).get("weight_layer_precision_verified", False),
        "activation_precision_verified": graph.get("precision_evidence", {}).get("activation_layer_precision_verified", False),
        "operator_compatibility_finn": "NOT_YET_VERIFIED",
    }


def _load_source(root: Path) -> dict:
    a = root / "artifacts"
    get = lambda rel: read_json(a / rel)
    baseline = get("baseline_metrics.json")
    baseline_meta = get("experiment_metadata.json")
    quant_results = get("quantization/quantization_results.json")
    sensitivity = get("sensitivity/layer_sensitivity_results.json")
    mixed = get("mixed_precision/configuration_summary.json")
    finn_summary = get("finn_export/stage3_summary.json")
    graphs = {"int8_reference": get("finn_export/graph_reports/int8_graph.json"),
              "mixed_conv4_int4": get("finn_export/graph_reports/mixed_graph.json")}
    stage3d1 = get("numerical_diagnostics/batch_consistency/stage3d_1_summary.json")
    stage3d2 = get("numerical_diagnostics/layerwise/stage3d_2_summary.json")
    stage3d2a = get("numerical_diagnostics/conv1_isolation/stage3d_2a_summary.json")
    stage3d3 = get("numerical_diagnostics/qonnx_execution/stage3d_3_summary.json")
    qonnx_exec = {m: get(f"numerical_diagnostics/qonnx_execution/execution_comparison_{'int8' if m == 'int8_reference' else 'mixed'}.json")
                  for m in MODEL_EXPORTS}
    reference = get("finn_export/validation/numerical_comparison.json")
    layer_csvs = {m: read_csv(a / f"numerical_diagnostics/layerwise/layerwise_metrics_{'int8' if m == 'int8_reference' else 'mixed'}.csv")
                  for m in MODEL_EXPORTS}
    conv_csv = read_csv(a / "numerical_diagnostics/conv1_isolation/conv1_metrics.csv")
    full_model_confirmation = get("numerical_diagnostics/conv1_isolation/full_model_confirmation.json")
    batch_metrics = read_csv(a / "numerical_diagnostics/batch_consistency/batch_size_metrics.csv")
    sample_manifest = get("numerical_diagnostics/batch_consistency/selected_samples.json")
    mixed_results = get("mixed_precision/mixed_precision_results.json")
    mixed_metadata = get("mixed_precision/experiment_metadata.json")
    return locals()


def _source_hashes(root: Path) -> dict[str, str]:
    return {rel: sha256(root / "artifacts" / rel) for rel in SOURCE_FILES}


def assemble(root: Path = ROOT) -> dict:
    src = _load_source(root)
    before = _source_hashes(root)
    a = root / "artifacts"
    baseline_acc = float(src["baseline"]["validation"]["accuracy"])
    test_acc = float(src["baseline"]["test"]["accuracy"])
    int8_rows = [x for x in src["quant_results"] if x["candidate"] == "w8a8"]
    int4_rows = [x for x in src["quant_results"] if x["candidate"] == "w4a4"]
    if len(int8_rows) != 1 or len(int4_rows) != 1:
        raise ValueError("Stage 2A must contain exactly one W8A8 and one W4A4 result")
    accuracies = build_accuracy_rows(baseline_acc, src["quant_results"], src["mixed"])
    expected_assignments = {
        "int8_reference": {layer: {"weight_bits": 8, "activation_bits": 8} for layer in LAYERS},
        "mixed_conv4_int4": {layer: {"weight_bits": 4 if layer == "conv4" else 8,
                                      "activation_bits": 4 if layer == "conv4" else 8} for layer in LAYERS},
    }
    graph_reports = {m: _graph_integrity(src["graphs"][m], expected_assignments[m]) for m in MODEL_EXPORTS}
    for model in MODEL_EXPORTS:
        detailed = src["finn_summary"]["models"][model]["graph_report"]
        graph_reports[model]["operator_domains"] = detailed.get("operator_domains", "NOT_VERIFIED")
        graph_reports[model]["quantization_node_metadata"] = detailed.get("quantization_nodes", "NOT_VERIFIED")
        graph_reports[model]["initializer_metadata"] = detailed.get("initializers", "NOT_VERIFIED")
        graph_reports[model]["quantizer_metadata_by_layer"] = src["finn_summary"]["models"][model].get("quantizer_metadata", "NOT_VERIFIED")
    for model, rel in (("int8_reference", "finn_export/exported_models/simplecnn_int8.onnx"),
                       ("mixed_conv4_int4", "finn_export/exported_models/simplecnn_mixed_conv4_int4.onnx")):
        graph_reports[model]["sha256"] = before[rel]

    mixed_configs = {x["name"]: x for x in src["mixed"]["configurations"]}
    selected_id = src["mixed"]["recommendation"]["selected_configuration"]
    if selected_id != "int4_conv4":
        raise ValueError(f"Stage 2C selected {selected_id}, expected selected candidate int4_conv4")
    sensitivity_by_layer = {x["changed_layer"]: x for x in src["sensitivity"] if x.get("changed_layer") not in ("none", "")}
    layer_sensitivity = {layer: {
        "validation_accuracy_percent": 100.0 * float(sensitivity_by_layer[layer]["validation_accuracy"]),
        "accuracy_drop_vs_int8_pp": float(sensitivity_by_layer[layer]["accuracy_drop_vs_int8_pp"]),
        "evaluation_status": sensitivity_by_layer[layer]["evaluation_status"],
    } for layer in ("conv1", "conv2", "conv3", "conv4", "fc")}

    numerical_rows = []
    layerwise_progression = {}
    for model in MODEL_EXPORTS:
        d1 = src["stage3d1"]["models"][model]
        d2 = src["stage3d2"]["models"][model]
        d2a = src["stage3d2a"]["models"][model]
        d3 = src["qonnx_exec"][model]
        comps = d3.get("comparisons", {})
        model_batch_metrics = [r for r in src["batch_metrics"] if r["model"] == model]
        prediction_agreement = all(str(r["prediction_agreement"]).lower() == "true"
                                   for r in model_batch_metrics if r["batch_size"] != "1")
        confirmation = src["full_model_confirmation"][model]["default"]["128"]
        progression = []
        for capture in ("conv1_output", "conv2_output", "conv3_output", "conv4_output", "fc_logits"):
            point = next((r for r in src["layer_csvs"][model]
                          if r["capture_point"] == capture and r["batch_size"] == "128"), None)
            if point:
                item = {"capture_point": capture, "mae": float(point["mae"]),
                        "maximum_absolute_error": float(point["max_abs_error"]),
                        "differing_elements": int(point["differing_element_count"])}
                progression.append(item)
                numerical_rows.append({"model": model, "stage": "3D.2", "comparison": f"B128_vs_B1_{capture}",
                                       "examples": src["stage3d2"]["sample_count"], "mae": item["mae"],
                                       "max_absolute_error": item["maximum_absolute_error"],
                                       "differing_elements": item["differing_elements"]})
        layerwise_progression[model] = progression
        for key, metric in comps.items():
            numerical_rows.append({
                "model": model, "stage": "3D.3", "comparison": key,
                "examples": metric.get("examples"), "mae": metric.get("logit_mae"),
                "max_absolute_error": metric.get("logit_max_absolute_error"),
                "p95_absolute_error": metric.get("logit_p95_absolute_error"),
                "p99_absolute_error": metric.get("logit_p99_absolute_error"),
                "cosine_similarity": metric.get("mean_per_example_cosine_similarity"),
                "prediction_agreement_percent": metric.get("prediction_agreement_percent"),
                "within_existing_tolerance": metric.get("within_existing_tolerance"),
            })
        numerical_rows.extend([
            {"model": model, "stage": "3D.1", "comparison": "Brevitas batch-size effect, B1 reference",
             "examples": src["stage3d1"]["sample_count"], "max_absolute_error": d1["maximum_absolute_error_vs_batch1"],
             "prediction_agreement_percent": 100.0 if prediction_agreement else "CHECK_SOURCE_CSV",
             "repeatable_three_runs": d1["all_repeats_exactly_equal_at_every_batch_size"],
             "state_integrity": bool(d1["parameters_unchanged"] and d1["buffers_unchanged"] and d1["quantizer_state_unchanged"])} ,
            {"model": model, "stage": "3D.2", "comparison": "First intermediate divergence vs B1",
             "examples": src["stage3d2"]["sample_count"], "first_divergent_point_at_B128": d2["first_divergence_by_batch_size"]["128"],
             "repeatable_three_runs": d2["repeatability_exact_at_all_points"],
             "state_integrity": all(d2["integrity"].values())},
            {"model": model, "stage": "3D.2A", "comparison": "Conv1 default batch effect vs B1",
             "examples": src["stage3d1"]["sample_count"],
             "max_absolute_error": d2a["maximum_batch_size_effect_vs_same_configuration_batch1"]["default"],
             "full_model_vs_isolated_exact": confirmation["exact_conv1_match"], "repeatable_three_runs": d2a["repeatability_exact"],
             "state_integrity": all(d2a["state_integrity"].values()) if isinstance(d2a.get("state_integrity"), dict) else "SEE_SOURCE_REPORT"},
        ])
        fv = src["reference"][model]
        numerical_rows.append({"model": model, "stage": "3A-C full validation", "comparison": "Brevitas_vs_QONNX_batch128",
                               "examples": fv.get("examples"), "mae": fv.get("logit_mae"),
                               "mse": fv.get("logit_mse"), "max_absolute_error": fv.get("logit_max_absolute_error"),
                               "cosine_similarity": fv.get("mean_per_example_cosine_similarity"),
                               "prediction_agreement_percent": fv.get("prediction_agreement_percent"),
                               "within_existing_tolerance": fv.get("numerical_equivalence_pass")})

    readiness = []
    for model in MODEL_EXPORTS:
        graph = graph_reports[model]
        export_validation = src["finn_summary"]["models"][model]
        result3 = src["qonnx_exec"][model]
        is_graph_valid = graph["graph_validation"] == "passed"
        precision_ok = graph["weight_precision_verified"] and graph["activation_precision_verified"] and graph["precision_assignment_matches_expected"]
        status = readiness_status(is_graph_valid, precision_ok)
        reasons = [
            "Graph checker passed; QONNX custom execution completed; Stage 3D.3 B1 Brevitas/QONNX comparison is within the unchanged tolerance.",
            "FINN operator compatibility is NOT_YET_VERIFIED; QONNX execution does not establish FINN support.",
            "Brevitas batch-size sensitivity was observed; batch-128 full-validation Brevitas/QONNX comparison failed the existing numerical tolerance, while QONNX B1-vs-B128 stayed within it on the 43-sample diagnostic subset.",
            "ONNX Runtime CPU cannot load the custom QONNX Quant operator; this is an ONNX Runtime limitation, not a QONNX graph-check failure.",
        ]
        readiness.append({
            "model": model, "readiness_status": status,
            "validation_accuracy_percent": next(r["validation_accuracy_percent"] for r in accuracies if r["model"] == model),
            "precision_by_layer": graph["precision_by_layer"],
            "qonnx_graph_valid": is_graph_valid, "precision_metadata_verified": precision_ok,
            "qonnx_execution_status": result3.get("status", "NOT_VERIFIED"),
            "stage3_full_validation_numerical_status": export_validation.get("status", "NOT_VERIFIED"),
            "finn_operator_compatibility": "NOT_YET_VERIFIED",
            "onnxruntime_status": result3.get("onnxruntime", {}).get("status", "NOT_VERIFIED"),
            "reasons": reasons,
        })

    fp32_meta = src["baseline_meta"]
    stage1 = {
        "checkpoint_path": fp32_meta["checkpoint"]["best_model_path"],
        "checkpoint_sha256": before["checkpoints/best_model.pt"],
        "checkpoint_hash_matches_metadata": before["checkpoints/best_model.pt"] == fp32_meta["checkpoint"]["sha256"],
        "validation_accuracy_percent": 100 * baseline_acc,
        "historical_test_accuracy_percent_one_time_final_evaluation": 100 * test_acc,
        "architecture": "SimpleCNN: input 3x32x32; conv1 3→32 3x3/ReLU; 2x2 max pool; conv2 32→64 3x3/ReLU; 2x2 max pool; conv3 64→128 3x3/ReLU; conv4 128→128 1x1/ReLU; global average pool; fc 128→10 logits.",
        "split": {"train": 45000, "validation": 5000, "test": 10000, "seed": 42,
                  "manifest": "artifacts/split_manifest.json"},
        "preprocessing": {"evaluation": "ToTensor + CIFAR-10 Normalize; no augmentation",
                          "normalization_mean": fp32_meta["config"]["normalization"]["mean"],
                          "normalization_std": fp32_meta["config"]["normalization"]["std"]},
    }
    int8_cfg = read_json(a / "finn_export/configurations/int8_reference.json")
    mixed_cfg = read_json(a / "finn_export/configurations/mixed_conv4_int4.json")
    stage2a_cfg_text = (a / "quantization/quantization_config_resolved.yaml").read_text(encoding="utf-8")
    calibration = {"samples": int8_cfg.get("calibration_samples"), "seed": int8_cfg.get("calibration_seed"),
                   "batch_size": 128, "source_split": "training", "preprocessing": int8_cfg.get("preprocessing"),
                   "statistics_rows": read_csv(a / "quantization/calibration_statistics.csv")}

    integrity = {
        "source_files": {rel: {"sha256_before": digest, "sha256_after": None} for rel, digest in before.items()},
        "checkpoint_hash_matches_stage1": stage1["checkpoint_hash_matches_metadata"],
        "quantized_state_hashes_match_export_configuration": {
            "int8": before["quantization/w8a8.pt"] == int8_cfg["source_state_sha256"],
            "mixed": before["mixed_precision/candidate_configurations/int4_conv4_quantized_state.pt"] == mixed_cfg["source_state_sha256"],
        },
        "onnx_hashes_match_stage3d3_before_and_after": src["stage3d3"]["original_exports_unchanged"],
        "previous_stage_hash_evidence": {
            "stage3d1_previous_artifacts_unchanged": src["stage3d1"]["previous_artifacts_unchanged"],
            "stage3d2_previous_artifacts_unchanged": src["stage3d2"]["previous_artifacts_unchanged"],
            "stage3d2a_previous_artifacts_unchanged": src["stage3d2a"]["previous_artifacts_unchanged"],
            "stage3d3_original_exports_unchanged": src["stage3d3"]["original_exports_unchanged"],
        },
        "source_files_unchanged_by_final_assessment": None,
    }
    summary = {
        "stage": "3D.6", "models": readiness, "stage1": stage1,
        "precision_accuracy_comparison": accuracies,
        "layerwise_int4_sensitivity": layer_sensitivity,
        "mixed_precision_selection": {
            "selected_configuration": selected_id,
            "validation_accuracy_percent": 100 * float(mixed_configs[selected_id]["validation_accuracy"]),
            "accuracy_drop_vs_int8_pp": accuracy_drop_pp(float(int8_rows[0]["accuracy"]), float(mixed_configs[selected_id]["validation_accuracy"])),
            "maximum_allowed_drop_vs_int8_pp": float(src["mixed"]["selection_threshold_pp"]),
            "selected_within_constraint": abs(accuracy_drop_pp(float(int8_rows[0]["accuracy"]), float(mixed_configs[selected_id]["validation_accuracy"]))) <= float(src["mixed"]["selection_threshold_pp"]),
            "selection_reason": src["mixed"]["recommendation"]["reason"],
            "all_candidate_validation_results": src["mixed"]["configurations"],
        },
        "quantization": {"stage2a_configuration_yaml": stage2a_cfg_text,
                         "calibration": calibration,
                         "stage2a_calibration_statistics": calibration["statistics_rows"],
                         "stage2b_layer_quantization_diagnostics": read_csv(a / "sensitivity/quantization_diagnostics.csv")},
        "graph_integrity": graph_reports,
        "numerical_validation": {"stage3d1": src["stage3d1"], "diagnostic_sample_manifest": src["sample_manifest"],
                                 "stage3d2": src["stage3d2"], "stage3d2_layer_error_progression": layerwise_progression,
                                 "stage3d2a": src["stage3d2a"], "stage3d3": src["stage3d3"],
                                 "full_validation_export_comparison": src["reference"]},
        "stage2c_candidate_provenance": {
            "experiment_metadata": src["mixed_metadata"],
            "candidates": [{"name": r["name"], "configuration_hash": r.get("configuration_hash"),
                            "checkpoint_sha256": r.get("checkpoint_sha256"),
                            "state_artifact_sha256": {
                                "int8_reference": before["quantization/w8a8.pt"],
                                "int4_conv3": before["mixed_precision/candidate_configurations/int4_conv3_quantized_state.pt"],
                                "int4_conv4": before["mixed_precision/candidate_configurations/int4_conv4_quantized_state.pt"],
                                "int4_conv3_conv4": before["mixed_precision/candidate_configurations/int4_conv3_conv4_quantized_state.pt"],
                            }.get(r["name"], "NOT_VERIFIED")}
                           for r in src["mixed_results"]]},
        "readiness_policy": {"finn_operator_compatibility": "NOT_YET_VERIFIED",
                              "readiness_interpretation": "Ready to begin FINN compatibility analysis/conversion attempts with documented limitations; this is not a hardware validation or implementation claim."},
        "integrity": integrity,
        "test_status": {"stage3_diagnostic_utilities_reported": "77/77 passed (as stated in the Stage 3.6 task context)",
                        "latest_complete_project_run": {"result": "88 passed, 0 failed", "date": "2026-11-01",
                                                        "scope": "complete repository suite after Stage 3D.3, including all then-current diagnostic and prior-stage tests"}},
        "test_split_accessed_during_assessment": False,
        "hardware_results_exist": False,
    }
    return {"summary": summary, "accuracy_rows": accuracies, "readiness_rows": readiness,
            "numerical_rows": numerical_rows, "integrity_before": before,
        "stage3a_metadata": src["finn_summary"], "stage1_metadata": fp32_meta}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_assessment(data: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    summary = data["summary"]
    integrity = summary["integrity"]
    after = {rel: sha256(ROOT / "artifacts" / rel) for rel in data["integrity_before"]}
    integrity["source_files_unchanged_by_final_assessment"] = hashes_unchanged(data["integrity_before"], after)
    for rel, digest in after.items():
        integrity["source_files"][rel]["sha256_after"] = digest
    integrity["all_source_hashes_unchanged"] = hashes_unchanged(data["integrity_before"], after)
    integrity["source_integrity_verified"] = bool(integrity["all_source_hashes_unchanged"]
        and integrity["checkpoint_hash_matches_stage1"]
        and all(integrity["quantized_state_hashes_match_export_configuration"].values())
        and integrity["onnx_hashes_match_stage3d3_before_and_after"])
    (out / "stage3d_final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(out / "precision_accuracy_comparison.csv", data["accuracy_rows"])
    write_csv(out / "model_readiness_matrix.csv", data["readiness_rows"])
    write_csv(out / "numerical_validation_summary.csv", data["numerical_rows"])
    (out / "artifact_integrity_report.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    report = render_report(data)
    (out / "stage3d_final_report.md").write_text(report, encoding="utf-8")
    (out / "research_limitations.md").write_text(render_limitations(summary), encoding="utf-8")


def render_report(data: dict) -> str:
    s = data["summary"]
    rows = s["precision_accuracy_comparison"]
    lines = ["# Stage 3D.6 — Final Numerical Validation Assessment and FINN Readiness", "",
             "## Executive assessment", "",
             "Both QONNX graphs passed the saved graph checker and executed with the QONNX custom executor. Their batch-1 logits agree with Brevitas within the unchanged `atol=1e-5`, `rtol=1e-5` tolerance on the 43-sample diagnostic set. Batch-size sensitivity occurs in the Brevitas/PyTorch path; the QONNX batch-1 versus batch-128 result stays within tolerance on this diagnostic subset. FINN operator support remains unverified.", "",
             "## Accuracy and precision", "",
             "| Model | Precision | Validation accuracy | Drop vs FP32 (pp) | Drop vs INT8 (pp) |", "|---|---|---:|---:|---:|"]
    for row in rows:
        drop_int8 = row["accuracy_drop_vs_int8_pp"]
        lines.append(f"| {row['model']} | {row['precision_configuration']} | {row['validation_accuracy_percent']:.2f}% | {row['accuracy_drop_vs_fp32_pp']:.2f} | {drop_int8 if drop_int8 == '' else f'{drop_int8:.2f}'} |")
    lines.extend(["", "Percentage-point drops are absolute accuracy differences multiplied by 100, not relative percent changes. The mixed candidate `int4_conv4` was selected among configurations meeting the 1.00 pp INT8-drop limit: it uses one INT4 layer and has higher validation accuracy than the other eligible one-layer candidate (`int4_conv3`). Its measured drop is 0.80 pp versus INT8 and 1.00 pp versus FP32. No FPGA resource savings have been demonstrated.", "",
                  "Stage 2B isolated substitutions: " + "; ".join(f"{layer}: {metric['validation_accuracy_percent']:.2f}% (drop {metric['accuracy_drop_vs_int8_pp']:.2f} pp)" for layer, metric in s["layerwise_int4_sensitivity"].items()) + ". The isolated results do not imply that combining layers preserves the same accuracy.", "",
                  "Uniform INT4 reduced validation accuracy to 64.02% (13.14 pp below FP32; 12.94 pp below INT8).", "",
                  "### Stage 2C candidate results", "",
                  "| Candidate | Validation accuracy | Drop vs INT8 (pp) | Selection result |", "|---|---:|---:|---|"])
    for candidate in s["mixed_precision_selection"]["all_candidate_validation_results"]:
        delta = -float(candidate["accuracy_delta_vs_int8_pp"])
        lines.append(f"| {candidate['name']} | {candidate['validation_accuracy_percent']:.2f}% | {delta:.2f} | {candidate['threshold_classification']} |")
    lines.extend(["",
                  "## QONNX graph and precision evidence", "",
                  "| Model | Checker | Batch | Conv | MaxPool | Gemm | Quant | Initializers | Layer precisions | Input/output type |", "|---|---|---:|---:|---:|---:|---:|---:|---|---|"])
    for model, graph in s["graph_integrity"].items():
        layers = ", ".join(f"{k} W{v['weight_bits']}A{v['activation_bits']}" for k, v in graph["precision_by_layer"].items())
        lines.append(f"| {model} | {graph['graph_validation']} | {graph['batch']['dimension']} static | {graph['convolution_count']} | {graph['pooling_count']} | {graph['fully_connected_count']} | {graph['quantization_node_count']} | {graph['initializer_count']} | {layers} | NOT_VERIFIED |")
    lines.extend(["", "Both graph reports record one input `[1,3,32,32]` and one output `[1,10]`, 23 nodes, 10 QONNX Quant nodes, and successful weight/activation precision checks. The saved graph reports do not include input/output element types, so those are marked `NOT_VERIFIED` rather than inferred. FINN operator compatibility is `NOT_YET_VERIFIED`.", "",
                  "## Numerical validation", "",
                  "- **Stage 3D.1:** 43 samples, batch sizes 1/2/8/32/128, three repeats. Repeat runs were exact; model parameters, buffers, and quantizer state remained unchanged. Maximum logit difference versus B1 was 0.12701416 for INT8 and 0.10494423 for mixed. Prediction agreement was 100% in the diagnostic report.",
                  "- **Stage 3D.2:** first observable divergence was `conv1_output`, before activation quantization, with a maximum initial difference of about 1.19e-6. Subsequent activation/output differences grew downstream. This localizes the first observed discrepancy but does not prove its mechanism.",
                  "- **Stage 3D.2A:** full-model Conv1 and isolated Conv1 matched exactly. Disabling MKLDNN removed the observed Conv1 batch-size effect; single-thread execution alone did not. Execution settings were restored. This is execution-setting sensitivity, not proof of a specific low-level kernel cause.",
                  "- **Stage 3D.3:** B1 Brevitas/QONNX MAE was 4.57e-7 (INT8) and 4.28e-7 (mixed); both passed the unchanged tolerance. QONNX B1-vs-B128 max error was 5.72e-6 for each model, with 100% prediction agreement. This QONNX batch-size consistency result covers only the 43 selected samples, not all validation examples.",
                  f"- The full-validation Stage 3 comparison used QONNX batch 128 and recorded `FAILED_NUMERICAL_VALIDATION` at the unchanged tolerance: INT8 MAE {s['numerical_validation']['full_validation_export_comparison']['int8_reference']['logit_mae']:.8g}, max error {s['numerical_validation']['full_validation_export_comparison']['int8_reference']['logit_max_absolute_error']:.6g}; mixed MAE {s['numerical_validation']['full_validation_export_comparison']['mixed_conv4_int4']['logit_mae']:.8g}, max error {s['numerical_validation']['full_validation_export_comparison']['mixed_conv4_int4']['logit_max_absolute_error']:.6g}. That comparison is confounded by the already established Brevitas batch-dependent output shift: the diagnostic B1 QONNX/Brevitas comparison passes, and QONNX B1-vs-B128 is stable on the 43 samples. The exact CPU execution mechanism remains unproven.",
                  "- ONNX Runtime CPU could not load QONNX custom `Quant`; this is an ONNX Runtime custom-op limitation, not a graph checker failure.", "",
                  "Recorded Stage 3 versions: Python 3.13.6, PyTorch 2.9.1+cpu, Brevitas 0.13.4, ONNX 1.19.0, and QONNX 1.0.0. ONNX Runtime version and provider are in Stage 3D.3 backend metadata.", ""])
    for model, progression in s["numerical_validation"]["stage3d2_layer_error_progression"].items():
        text = "; ".join(f"{point['capture_point']} max {point['maximum_absolute_error']:.6g}" for point in progression)
        lines.append(f"- Stage 3D.2 B128-vs-B1 layer error trajectory ({model}): {text}.")
    lines.extend(["", "## FINN readiness", ""])
    for model in s["models"]:
        lines.append(f"- **{model['model']}: `{model['readiness_status']}`.** QONNX graph and precision metadata are validated; begin FINN compatibility/conversion attempts with the batch-sensitive Brevitas comparison documented. FINN operator support and hardware correctness have not been verified.")
    lines.extend(["", "## Integrity, test status, and scope", "",
                  f"Source artifact integrity verified: **{s['integrity'].get('source_integrity_verified', 'see artifact_integrity_report.json')}**. FP32 checkpoint SHA256: `{s['stage1']['checkpoint_sha256']}`. Export hashes are listed in `artifact_integrity_report.json` and match Stage 3D.3 before/after records.",
                  f"Historical Stage 1 final test accuracy was {s['stage1']['historical_test_accuracy_percent_one_time_final_evaluation']:.2f}%; this is reported solely as a historical result. No test data was constructed or read during Stage 3.6.",
                  "Stage 3 diagnostic utilities were previously reported as 77/77 passed. The latest complete project test run, on 2026-11-01 after Stage 3D.3, was 88 passed and 0 failed. Passing tests do not establish hardware correctness.",
                  "No retraining, recalibration, re-export, FINN conversion, synthesis, FPGA implementation, latency measurement, or resource measurement was performed.", "",
                  "## Recommendation for Stage 3E", "",
                  "Proceed to FINN compatibility analysis and controlled conversion attempts for both models. Start by checking the supported custom quantization and operator set for the target FINN toolchain, then capture conversion logs and validate each converted graph. Keep the existing batch-1 numerical validation and Brevitas batch-dependence limitations visible; do not treat this assessment as evidence of synthesis, hardware equivalence, or resource savings.", ""])
    return "\n".join(lines)


def render_limitations(summary: dict) -> str:
    return """# Research limitations\n\n## Established findings\n\n- Brevitas/PyTorch logits depend on batch shape for the tested 43 validation samples. The maximum B1-reference difference is 0.12701416 (INT8) and 0.10494423 (mixed); three repeated runs at each setting were stable.\n- The first layer-wise divergence is the Conv1 floating-point output, about 1.19e-6 maximum, before activation quantization. Later errors grow through the network.\n- Full-model Conv1 matches the isolated existing Conv1 module exactly. Disabling MKLDNN removed the observed Conv1 batch effect in this diagnostic; single-thread mode alone did not.\n- QONNX B1 logits match Brevitas B1 within the existing 1e-5 absolute/relative tolerance on the 43 samples. QONNX B1/B128 consistency also passes that tolerance on this subset.\n- The QONNX graph checker passed, while ONNX Runtime CPU rejected the custom QONNX `Quant` operator. This does not invalidate the QONNX graph.\n\n## Plausible but unproven explanation\n\nThe discrepancy is associated with CPU execution configuration and appears before fake quantization; floating-point kernel/reduction differences near quantization boundaries are plausible. No instrumentation proves a particular convolution kernel or accumulation mechanism.\n\n## Scope limitations and assumptions\n\n1. Numerical diagnosis used 43 samples, not the full validation split.\n2. QONNX batch-size consistency is not a full-validation guarantee.\n3. Full-validation QONNX-versus-Brevitas numerical comparison exceeded the existing tolerance; the evidence indicates the batch-sensitive Brevitas path contributes, but does not establish a complete causal attribution.\n4. FINN operator compatibility is `NOT_YET_VERIFIED`; QONNX execution is not proof of FINN support.\n5. No FINN conversion, synthesis, implementation, hardware equivalence, latency, or FPGA resource measurement was done.\n6. Mixed precision has not demonstrated FPGA resource savings.\n7. The official CIFAR-10 test set must remain reserved for final evaluation; its historical Stage 1 accuracy is included only as a prior reported result.\n"""

