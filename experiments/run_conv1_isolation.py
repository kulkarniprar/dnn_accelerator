"""Stage 3D.2A controlled CPU Conv1 backend/thread isolation study."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch, yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from experiments.conv1_isolation import execute_full_batch_context
from experiments.layerwise_diagnostics import layerwise_metrics
from experiments.numerical_diagnostics import inspect_quantizer, sha256
from experiments.run_batch_consistency import DEFAULT_BATCH_SIZES, HASHED_ARTIFACTS, _buffer_hashes, _full_batch_context, _parameter_hashes, _quantization_state
from experiments.run_finn_export_validation import LAYERS, MODELS, reconstruct_model
from experiments.run_layerwise_diagnostics import _load_inputs

OUT = ROOT / "artifacts/numerical_diagnostics/conv1_isolation"
CONFIGS = (
    {"id": "default", "mkldnn_enabled": None, "intraop_threads": None},
    {"id": "mkldnn_disabled", "mkldnn_enabled": False, "intraop_threads": None},
    {"id": "single_thread", "mkldnn_enabled": None, "intraop_threads": 1},
    {"id": "mkldnn_disabled_single_thread", "mkldnn_enabled": False, "intraop_threads": 1},
)


def _safe(x: Any):
    if isinstance(x, dict): return {str(k): _safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_safe(v) for v in x]
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating): return float(x)
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, Path): return str(x)
    return x


def _json(path, data):
    path.write_text(json.dumps(_safe(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _hash_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _model_state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        if torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(str(tuple(tensor.shape)).encode("ascii"))
            digest.update(tensor.numpy().tobytes())
        else:
            digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


def _activation_metadata(model):
    from quantization.ptq import QuantCNN
    return {layer: inspect_quantizer(getattr(model, QuantCNN.BOUNDARIES[layer]).act_quant) for layer in LAYERS}


@contextmanager
def execution_configuration(config):
    """Apply diagnostic settings and restore CPU backend/thread globals."""
    original_mkldnn, original_threads = torch.backends.mkldnn.enabled, torch.get_num_threads()
    try:
        if config["mkldnn_enabled"] is not None:
            torch.backends.mkldnn.enabled = bool(config["mkldnn_enabled"])
        if config["intraop_threads"] is not None:
            torch.set_num_threads(int(config["intraop_threads"]))
        yield {
            "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
            "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
            "intraop_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
        }
    finally:
        torch.backends.mkldnn.enabled = original_mkldnn
        if torch.get_num_threads() != original_threads:
            torch.set_num_threads(original_threads)


def _conv_config(conv):
    return {
        "module_type": type(conv).__name__, "in_channels": conv.in_channels, "out_channels": conv.out_channels,
        "kernel_size": list(conv.kernel_size), "stride": list(conv.stride), "padding": list(conv.padding),
        "dilation": list(conv.dilation), "groups": conv.groups, "padding_mode": conv.padding_mode,
        "bias_present": conv.bias is not None, "weight_shape": list(conv.weight.shape),
        "weight_stride": list(conv.weight.stride()), "weight_dtype": str(conv.weight.dtype),
        "weight_contiguous": bool(conv.weight.is_contiguous()), "weight_sha256": _hash_tensor(conv.weight),
        "weight_values": conv.weight.detach().cpu().tolist(),
        "bias_values": conv.bias.detach().cpu().tolist() if conv.bias is not None else None,
    }


def _sample_rows(model, config, batch_size, ref, candidate, samples, comparison):
    rows = []
    for i, sample in enumerate(samples):
        rows.append({
            "model": model, "execution_configuration": config, "batch_size": batch_size,
            "sample_id": sample["sample_id"], "validation_index": int(sample["validation_index"]),
            "comparison": comparison, **layerwise_metrics(ref[i], candidate[i]),
        })
    return rows


def _run_model(model_name, model, all_inputs, samples, repeats):
    conv = model.conv1
    params_before, buffers_before = _parameter_hashes(model), _buffer_hashes(model)
    state_before, quant_before, activation_before = _model_state_hash(model), _quantization_state(model), _activation_metadata(model)
    modes_before = {name: module.training for name, module in model.named_modules()}
    conv_configuration = _conv_config(conv)
    results, rows, npz_arrays = {}, [], {}
    default_b1 = None
    reference_record = None

    for config in CONFIGS:
        config_report = {"settings": {}, "batch_sizes": {}}
        config_state_before = {
            "parameters": _parameter_hashes(model),
            "buffers": _buffer_hashes(model),
            "model_state": _model_state_hash(model),
            "quantizers": _quantization_state(model),
            "activation_quantizers": _activation_metadata(model),
            "module_modes": {name: module.training for name, module in model.named_modules()},
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "intraop_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
        }
        with execution_configuration(config) as settings:
            config_report["settings"] = settings
            for batch_size in DEFAULT_BATCH_SIZES:
                context, selected_rows, positions = _full_batch_context(all_inputs, samples, batch_size)
                runs, call_runs = [], []
                for repeat in range(repeats):
                    captures, calls = execute_full_batch_context(model, conv, context, batch_size, selected_rows)
                    runs.append(captures); call_runs.append(calls)
                    for tensor_name, tensor in captures.items():
                        npz_arrays[f"{config['id']}_b{batch_size}_r{repeat+1}_{tensor_name}"] = tensor.numpy()
                if config["id"] == "default" and batch_size == 1:
                    default_b1 = runs[0]["full_model_conv1"].clone()
                    reference_record = {
                        "conv1_configuration": conv_configuration,
                        "sample_inputs": runs[0]["model_input"].tolist(),
                        "sample_input_hashes": {s["sample_id"]: _hash_tensor(runs[0]["model_input"][i]) for i, s in enumerate(samples)},
                        "full_model_conv1_outputs": runs[0]["full_model_conv1"].tolist(),
                        "full_model_conv1_output_hashes": {s["sample_id"]: _hash_tensor(runs[0]["full_model_conv1"][i]) for i, s in enumerate(samples)},
                        "isolated_conv1_outputs": runs[0]["isolated_conv1"].tolist(),
                        "isolated_conv1_output_hashes": {s["sample_id"]: _hash_tensor(runs[0]["isolated_conv1"][i]) for i, s in enumerate(samples)},
                        "full_model_logits": runs[0]["full_model_logits"].tolist(),
                        "input_shape": list(runs[0]["model_input"].shape),
                        "input_stride": list(runs[0]["model_input"].stride()),
                        "input_dtype": str(runs[0]["model_input"].dtype),
                    }
                if default_b1 is None: raise RuntimeError("Default batch-1 reference was not created first")
                same_b1 = runs[0]["full_model_conv1"] if batch_size == 1 else runs[0]["full_model_conv1"]
                rep_metrics = [layerwise_metrics(runs[0]["full_model_conv1"], r["full_model_conv1"]) for r in runs[1:]]
                isolated_rep_metrics = [layerwise_metrics(runs[0]["isolated_conv1"], r["isolated_conv1"]) for r in runs[1:]]
                entry = {
                    "context_examples": len(context), "context_validation_positions": positions,
                    "actual_batch_sizes": [batch_size] * (len(context) // batch_size) + ([len(context) % batch_size] if len(context) % batch_size else []),
                    "padding_used": False,
                    "runs": [{
                        "run": i + 1,
                        "full_model_conv1_hash": _hash_tensor(run["full_model_conv1"]),
                        "isolated_conv1_hash": _hash_tensor(run["isolated_conv1"]),
                        "full_model_logits_hash": _hash_tensor(run["full_model_logits"]),
                        "full_vs_isolated_metrics": layerwise_metrics(run["full_model_conv1"], run["isolated_conv1"]),
                        "sample_output_hashes": {s["sample_id"]: _hash_tensor(run["full_model_conv1"][j]) for j, s in enumerate(samples)},
                    } for i, run in enumerate(runs)],
                    "repeatability": {
                        "exact_match_all_repeats": all(x["differing_element_count"] == 0 for x in rep_metrics),
                        "comparisons_to_run_1": rep_metrics,
                        "isolated_exact_match_all_repeats": all(x["differing_element_count"] == 0 for x in isolated_rep_metrics),
                        "isolated_comparisons_to_run_1": isolated_rep_metrics,
                    },
                    "conv1_full_vs_isolated": layerwise_metrics(runs[0]["full_model_conv1"], runs[0]["isolated_conv1"]),
                    "against_default_batch1": layerwise_metrics(default_b1, runs[0]["full_model_conv1"]),
                    "against_default_same_batch_size": None,
                    "against_same_configuration_batch1": None,
                    "execution_calls": call_runs[0],
                }
                if batch_size == 1:
                    config_report["batch_sizes"]["1_reference_tensor"] = runs[0]["full_model_conv1"].numpy()
                config_report["batch_sizes"][str(batch_size)] = entry
                rows.extend(_sample_rows(model_name, config["id"], batch_size, default_b1, runs[0]["full_model_conv1"], samples, "vs_default_batch1"))
                rows.extend(_sample_rows(model_name, config["id"], batch_size, runs[0]["full_model_conv1"], runs[0]["isolated_conv1"], samples, "full_model_vs_isolated"))
        config_report["settings_restored_after_context"] = (
            torch.backends.mkldnn.enabled == ORIGINAL_MKLDNN and torch.get_num_threads() == ORIGINAL_THREADS
        )
        config_report["state_integrity_before"] = config_state_before
        config_report["state_integrity_after"] = {
            "parameters": _parameter_hashes(model),
            "buffers": _buffer_hashes(model),
            "model_state": _model_state_hash(model),
            "quantizers": _quantization_state(model),
            "activation_quantizers": _activation_metadata(model),
            "module_modes": {name: module.training for name, module in model.named_modules()},
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "intraop_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
        }
        config_report["state_integrity_verified"] = (
            config_report["state_integrity_before"]["parameters"] == config_report["state_integrity_after"]["parameters"]
            and config_report["state_integrity_before"]["buffers"] == config_report["state_integrity_after"]["buffers"]
            and config_report["state_integrity_before"]["model_state"] == config_report["state_integrity_after"]["model_state"]
            and config_report["state_integrity_before"]["quantizers"] == config_report["state_integrity_after"]["quantizers"]
            and config_report["state_integrity_before"]["activation_quantizers"] == config_report["state_integrity_after"]["activation_quantizers"]
            and config_report["state_integrity_before"]["module_modes"] == config_report["state_integrity_after"]["module_modes"]
            and config_report["settings_restored_after_context"]
        )
        # Compute batch-size contrasts with the batch-1 outputs from this same configuration.
        same_reference = config_report["batch_sizes"]["1"]["runs"][0]
        # Tensor arrays are kept out of JSON; get exact batch-size reference tensors from NPZ cache.
        ref_array = torch.from_numpy(npz_arrays[f"{config['id']}_b1_r1_full_model_conv1"])
        for batch_size in DEFAULT_BATCH_SIZES:
            entry = config_report["batch_sizes"][str(batch_size)]
            cand_array = torch.from_numpy(npz_arrays[f"{config['id']}_b{batch_size}_r1_full_model_conv1"])
            entry["against_same_configuration_batch1"] = layerwise_metrics(ref_array, cand_array)
            default_batch = torch.from_numpy(npz_arrays[f"default_b{batch_size}_r1_full_model_conv1"])
            entry["against_default_same_batch_size"] = layerwise_metrics(default_batch, cand_array)
            rows.extend(_sample_rows(
                model_name, config["id"], batch_size, default_batch, cand_array,
                samples, "vs_default_same_batch_size",
            ))
        config_report["batch_sizes"].pop("1_reference_tensor", None)
        results[config["id"]] = config_report

    default_logits_b1 = torch.from_numpy(npz_arrays["default_b1_r1_full_model_logits"])
    for config in CONFIGS:
        config_id = config["id"]
        for batch_size in DEFAULT_BATCH_SIZES:
            entry = results[config_id]["batch_sizes"][str(batch_size)]
            candidate_logits = torch.from_numpy(npz_arrays[f"{config_id}_b{batch_size}_r1_full_model_logits"])
            default_same_batch = torch.from_numpy(npz_arrays[f"default_b{batch_size}_r1_full_model_logits"])
            vs_b1 = layerwise_metrics(default_logits_b1, candidate_logits)
            vs_same = layerwise_metrics(default_same_batch, candidate_logits)
            pred_b1 = default_logits_b1.argmax(dim=1)
            pred_candidate = candidate_logits.argmax(dim=1)
            pred_same = default_same_batch.argmax(dim=1)
            vs_b1["prediction_agreement_percent"] = float((pred_b1 == pred_candidate).float().mean() * 100.0)
            vs_b1["prediction_disagreement_count"] = int((pred_b1 != pred_candidate).sum())
            vs_same["prediction_agreement_percent"] = float((pred_same == pred_candidate).float().mean() * 100.0)
            vs_same["prediction_disagreement_count"] = int((pred_same != pred_candidate).sum())
            entry["full_model_logits_vs_default_batch1"] = vs_b1
            entry["full_model_logits_vs_default_same_batch"] = vs_same
            rows.extend(_sample_rows(
                model_name, config_id, batch_size, default_logits_b1, candidate_logits,
                samples, "full_model_logits_vs_default_batch1",
            ))

    modes_after = {name: module.training for name, module in model.named_modules()}
    integrity = {
        "parameters_unchanged": params_before == _parameter_hashes(model),
        "buffers_unchanged": buffers_before == _buffer_hashes(model),
        "model_state_unchanged": state_before == _model_state_hash(model),
        "quantizer_metadata_unchanged": quant_before == _quantization_state(model),
        "activation_quantizer_metadata_unchanged": activation_before == _activation_metadata(model),
        "module_modes_unchanged": modes_before == modes_after,
        "parameters_before_sha256": params_before, "parameters_after_sha256": _parameter_hashes(model),
        "buffers_before_sha256": buffers_before, "buffers_after_sha256": _buffer_hashes(model),
        "model_state_hash_before": state_before, "model_state_hash_after": _model_state_hash(model),
        "quantizer_metadata_before": quant_before, "quantizer_metadata_after": _quantization_state(model),
        "activation_quantizer_metadata_before": activation_before, "activation_quantizer_metadata_after": _activation_metadata(model),
    }
    return {
        "conv1_reference": reference_record, "experiments": results, "metrics_rows": rows,
        "state_integrity": integrity, "npz_arrays": npz_arrays,
    }


ORIGINAL_MKLDNN = torch.backends.mkldnn.enabled
ORIGINAL_THREADS = torch.get_num_threads()


def _environment():
    import brevitas
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(), "python": sys.version,
        "cpu": {"processor": platform.processor() or None, "machine": platform.machine(), "logical_cpu_count": os.cpu_count()},
        "torch_version": torch.__version__, "brevitas_version": brevitas.__version__,
        "mkldnn_available": bool(torch.backends.mkldnn.is_available()), "original_mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
        "original_intraop_threads": torch.get_num_threads(), "original_interop_threads": torch.get_num_interop_threads(),
        "device": "cpu", "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def _plots(out, rows):
    labels = [x["id"] for x in CONFIGS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for model in MODELS:
        means, maxima = [], []
        for label in labels:
            vals = [r for r in rows if r["model"] == model and r["execution_configuration"] == label and r["batch_size"] > 1 and r["comparison"] == "vs_default_batch1"]
            means.append(float(np.mean([r["mae"] for r in vals])) if vals else 0.0)
            maxima.append(max((r["max_abs_error"] for r in vals), default=0.0))
        axes[0].plot(labels, means, marker="o", label=model); axes[1].plot(labels, maxima, marker="o", label=model)
    for ax, title, ylabel in ((axes[0], "Mean Conv1 error", "MAE vs default batch-1"),
                              (axes[1], "Maximum Conv1 error", "Maximum absolute error")):
        ax.set_title(title); ax.set_ylabel(ylabel); ax.tick_params(axis="x", rotation=30); ax.grid(True, alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(out / "backend_comparison.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5)); data=[]; xlabels=[]
    for model in MODELS:
        for config in labels:
            data.append([r["max_abs_error"] for r in rows if r["model"] == model and r["execution_configuration"] == config and r["batch_size"] > 1 and r["comparison"] == "vs_default_batch1"])
            xlabels.append(f"{model}\n{config}")
    ax.boxplot(data, labels=xlabels, showfliers=False); ax.set_ylabel("Per-sample Conv1 maximum absolute error")
    ax.tick_params(axis="x", rotation=35); ax.grid(axis="y", alpha=.3); fig.tight_layout()
    fig.savefig(out / "conv1_error_distribution.png", dpi=160); plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--output-dir", default=str(OUT)); parser.add_argument("--repeats", type=int, default=3)
    args=parser.parse_args(argv)
    if args.repeats != 3: parser.error("This protocol requires exactly three repetitions")
    out=Path(args.output_dir); out=out if out.is_absolute() else ROOT/out; out.mkdir(parents=True,exist_ok=True)
    _baseline,samples,all_inputs,_selected=_load_inputs()
    env=_environment(); hashes_before={name:sha256(path) for name,path in HASHED_ARTIFACTS.items()}
    checkpoint=torch.load(ROOT/"artifacts/checkpoints/best_model.pt",map_location="cpu",weights_only=False)
    resolved=yaml.safe_load((ROOT/"artifacts/quantization/quantization_config_resolved.yaml").read_text(encoding="utf-8"))
    results,rows={},[]
    for name in MODELS:
        model,_=reconstruct_model(name,resolved["baseline"],checkpoint,torch.device("cpu"))
        result=_run_model(name,model,all_inputs,samples,args.repeats); results[name]=result; rows.extend(result["metrics_rows"])
        suffix="int8" if name=="int8_reference" else "mixed"
        _json(out/f"conv1_reference_{suffix}.json",{"model":name,"reference":result["conv1_reference"],"reference_definition":"default backend, batch size 1, first repetition"})
        _json(out/f"backend_experiments_{suffix}.json",{"model":name,"experiments":result["experiments"]})
        np.savez_compressed(out/f"conv1_outputs_{suffix}.npz",**result["npz_arrays"])
        del model
    hashes_after={name:sha256(path) for name,path in HASHED_ARTIFACTS.items()}
    _write_csv(out/"per_sample_conv1_metrics.csv",rows)
    aggregate_rows = []
    group_keys = sorted({(r["model"], r["execution_configuration"], r["batch_size"], r["comparison"]) for r in rows})
    for model_name, config_id, batch_size, comparison in group_keys:
        group = [r for r in rows if (r["model"], r["execution_configuration"], r["batch_size"], r["comparison"]) == (model_name, config_id, batch_size, comparison)]
        aggregate_rows.append({
            "model": model_name, "execution_configuration": config_id, "batch_size": batch_size,
            "comparison": comparison, "sample_count": len(group),
            "mae": float(np.mean([r["mae"] for r in group])),
            "mse": float(np.mean([r["mse"] for r in group])),
            "rmse": float(np.sqrt(np.mean([r["mse"] for r in group]))),
            "max_abs_error": max(r["max_abs_error"] for r in group),
            "maximum_relative_error": max(r["maximum_relative_error"] for r in group),
            "cosine_similarity": float(np.mean([r["cosine_similarity"] for r in group])),
            "exact_match_percent": float(np.mean([r["exact_match_percent"] for r in group])),
            "differing_element_count": sum(r["differing_element_count"] for r in group),
            "element_count": sum(r["element_count"] for r in group),
        })
    _write_csv(out/"conv1_metrics.csv",aggregate_rows)
    full_confirmation={name:{cfg:{batch:{"full_model_vs_isolated":entry["conv1_full_vs_isolated"],
        "full_logits_hashes_by_repeat":[x["full_model_logits_hash"] for x in entry["runs"]],
        "exact_conv1_match":entry["conv1_full_vs_isolated"]["differing_element_count"]==0,
        "full_model_logits_vs_default_batch1":entry["full_model_logits_vs_default_batch1"],
        "full_model_logits_vs_default_same_batch":entry["full_model_logits_vs_default_same_batch"]}
        for batch,entry in data["batch_sizes"].items()} for cfg,data in result["experiments"].items()}
        for name,result in results.items()}
    _json(out/"full_model_confirmation.json",full_confirmation)
    integrity={name:value["state_integrity"] for name,value in results.items()}
    _json(out/"state_integrity_report.json",integrity)
    restored=(torch.backends.mkldnn.enabled==env["original_mkldnn_enabled"] and torch.get_num_threads()==env["original_intraop_threads"] and torch.get_num_interop_threads()==env["original_interop_threads"])
    _json(out/"execution_configuration.json",{"environment":env,"configurations":list(CONFIGS),"batch_sizes":list(DEFAULT_BATCH_SIZES),"repetitions":args.repeats,"settings_restored_at_end":restored,"test_split_constructed_or_accessed":False})
    _plots(out,rows)
    summary={"stage":"3D.2A","timestamp_utc":env["timestamp_utc"],"previous_artifacts_unchanged":hashes_before==hashes_after,
        "artifact_hashes_before":hashes_before,"artifact_hashes_after":hashes_after,"settings_restored":restored,
        "test_split_constructed_or_accessed":False,"models":{}}
    for name,result in results.items():
        summary["models"][name]={
            "maximum_error_vs_default_batch1_by_configuration":{
                cfg:max((x["max_abs_error"] for x in result["metrics_rows"] if x["execution_configuration"]==cfg and x["batch_size"]>1 and x["comparison"]=="vs_default_batch1"),default=0.0)
                for cfg in [c["id"] for c in CONFIGS]},
            "maximum_error_vs_default_same_batch_by_configuration":{
                cfg:max((x["max_abs_error"] for x in result["metrics_rows"] if x["execution_configuration"]==cfg and x["comparison"]=="vs_default_same_batch_size"),default=0.0)
                for cfg in [c["id"] for c in CONFIGS]},
            "maximum_batch_size_effect_vs_same_configuration_batch1":{
                cfg:max((entry["against_same_configuration_batch1"]["max_abs_error"]
                         for batch,entry in data["batch_sizes"].items() if int(batch)>1),default=0.0)
                for cfg,data in result["experiments"].items()},
            "repeatability_exact":all(
                entry["repeatability"]["exact_match_all_repeats"] and entry["repeatability"]["isolated_exact_match_all_repeats"]
                for config in result["experiments"].values() for entry in config["batch_sizes"].values()),
            "state_integrity":result["state_integrity"]}
    _json(out/"stage3d_2a_summary.json",summary)
    report=["# Stage 3D.2A — Conv1 Batch-Dependent Execution Isolation","","## Method","",
        "The existing Conv1 module was hooked during full-model inference, then invoked independently using the exact captured input. The same Stage 3D.1 samples, frozen validation preprocessing, and stored quantized models were reused. Each execution setting was tested at batch sizes 1, 2, 8, 32, and 128 with three repetitions. Conv1 tensors are saved in compressed NPZ files; JSON reports contain hashes and comparison metrics. No padding, recalibration, test split, or QONNX execution was used.","",
        "## Comparison table","","| Model | Configuration | Batch | MAE vs default batch 1 | MAE vs default same batch | MAE vs config batch 1 | Full vs isolated exact | Repeatable |","|---|---|---:|---:|---:|---:|---|---|"]
    for name,result in results.items():
        for cfg in CONFIGS:
            for batch,entry in result["experiments"][cfg["id"]]["batch_sizes"].items():
                report.append(f"| {name} | {cfg['id']} | {batch} | {entry['against_default_batch1']['mae']:.8g} | {entry['against_default_same_batch_size']['mae']:.8g} | {entry['against_same_configuration_batch1']['mae']:.8g} | {entry['conv1_full_vs_isolated']['differing_element_count']==0} | {entry['repeatability']['exact_match_all_repeats'] and entry['repeatability']['isolated_exact_match_all_repeats']} |")
    report += ["","## Interpretation","","Changes under MKLDNN/thread configurations indicate sensitivity to execution settings but do not prove a particular kernel mechanism. Full-model versus isolated Conv1 metrics verify hook and module invocation consistency. Full-model logits are recorded on the diagnostic samples only; they are not a full-validation evaluation.","",
        f"Environment: PyTorch {env['torch_version']}; CPU {env['cpu']['processor'] or env['cpu']['machine']}; MKLDNN available={env['mkldnn_available']}, initially enabled={env['original_mkldnn_enabled']}; intra/inter-op threads={env['original_intraop_threads']}/{env['original_interop_threads']}.",
        f"Previous-stage artifact hashes unchanged: {hashes_before==hashes_after}. Backend/thread settings restored: {restored}. Test split accessed: False.","",
        "Artifacts include Conv1 reference JSONs, backend experiment JSONs, compressed Conv1 outputs, aggregate/per-sample CSVs, full-model confirmation, execution settings, state integrity, comparison plots, summary, and this report.",""]
    (out/"stage3d_2a_report.md").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps({"output_dir":str(out),"previous_artifacts_unchanged":hashes_before==hashes_after,"settings_restored":restored,"models":summary["models"]},indent=2))
    return 0

if __name__=="__main__": raise SystemExit(main())
