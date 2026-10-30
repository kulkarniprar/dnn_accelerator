"""Evaluate the four controlled Stage 2C Brevitas precision configurations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.metrics import CIFAR10_CLASSES
from models.cnn import build_model
from models.checkpoint import checkpoint_sha256
from quantization.ptq import QuantCNN, calibrate, transfer_weights, _evaluate
from experiments.run_layer_sensitivity import (
    evaluate_pair, _weight_diagnostics, _save_cm, _write_csv, _write_json,
    calibration_indices, LAYERS,
)


CONFIG_NAMES = ("int8_reference", "int4_conv3", "int4_conv4", "int4_conv3_conv4")
DEFAULT_SPEC = ROOT / "configs" / "mixed_precision.yaml"


def canonical_hash(value) -> str:
    packed = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(packed).hexdigest()


def validate_configurations(configurations: dict) -> None:
    if set(configurations) != set(CONFIG_NAMES):
        raise ValueError(f"Configurations must be exactly {CONFIG_NAMES}; got {tuple(configurations)}")
    expected_reduced = {
        "int8_reference": set(),
        "int4_conv3": {"conv3"},
        "int4_conv4": {"conv4"},
        "int4_conv3_conv4": {"conv3", "conv4"},
    }
    for config_name, assignment in configurations.items():
        if set(assignment) != set(LAYERS):
            raise ValueError(f"{config_name}: layer keys must be exactly {LAYERS}")
        reduced = set()
        for layer, precision in assignment.items():
            if set(precision) != {"weight_bits", "activation_bits"}:
                raise ValueError(f"{config_name}/{layer}: expected weight_bits and activation_bits")
            w, a = precision["weight_bits"], precision["activation_bits"]
            if w not in (4, 8) or a not in (4, 8):
                raise ValueError(f"{config_name}/{layer}: only INT4 and INT8 are supported")
            if w != 8 or a != 8:
                reduced.add(layer)
            if w != a:
                raise ValueError(f"{config_name}/{layer}: this Stage 2C experiment requires matching weight/activation precision")
        if reduced != expected_reduced[config_name]:
            raise ValueError(f"{config_name}: unintended precision assignment; reduced layers={sorted(reduced)}")


def config_precision_maps(assignment: dict):
    return (
        {layer: int(assignment[layer]["weight_bits"]) for layer in LAYERS},
        {layer: int(assignment[layer]["activation_bits"]) for layer in LAYERS},
    )


def validate_instantiated_model(model: QuantCNN, assignment: dict) -> None:
    weights, activations = config_precision_maps(assignment)
    proxy_ids=[]
    for layer in LAYERS:
        qweight=getattr(model,layer).quant_weight()
        actual_weight=int(qweight.bit_width.reshape(-1)[0])
        actual_activation=int(getattr(model,QuantCNN.BOUNDARIES[layer]).act_quant.bit_width().reshape(-1)[0])
        if actual_weight!=weights[layer] or actual_activation!=activations[layer]:
            raise ValueError(f"{layer}: Brevitas instantiated weight/activation widths {actual_weight}/{actual_activation}, expected {weights[layer]}/{activations[layer]}")
        proxy_ids.append(id(getattr(model,QuantCNN.BOUNDARIES[layer]).act_quant))
    if len(set(proxy_ids))!=len(proxy_ids):
        raise ValueError("Activation quantizer proxy is shared across layer boundaries")


def accuracy_delta_pp(candidate_accuracy: float, reference_accuracy: float) -> float:
    return (float(candidate_accuracy) - float(reference_accuracy)) * 100.0


def tensor_error_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    """Error summary in common real-valued space; reject shape/finite violations."""
    if reference.shape != candidate.shape:
        raise ValueError(f"Tensor shapes differ: {tuple(reference.shape)} != {tuple(candidate.shape)}")
    if reference.numel() == 0:
        raise ValueError("Cannot compare empty tensors")
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise ValueError("Cannot compare tensors containing NaN or infinity")
    a = reference.detach().double().reshape(reference.shape[0] if reference.ndim else 1, -1)
    b = candidate.detach().double().reshape(candidate.shape[0] if candidate.ndim else 1, -1)
    d = b - a
    ac, bc = a.norm(dim=1), b.norm(dim=1)
    denom = (ac * bc).clamp_min(torch.finfo(torch.float64).tiny)
    cosine = (a * b).sum(dim=1) / denom
    both_zero = (ac == 0) & (bc == 0)
    cosine = torch.where(both_zero, torch.ones_like(cosine), cosine)
    return {"mae": float(d.abs().mean()), "mse": float(d.square().mean()),
            "max_absolute_error": float(d.abs().max()), "cosine_similarity": float(cosine.mean())}


def cache_matches(result: dict, config_hash: str, checkpoint_hash: str) -> bool:
    return (result.get("evaluation_status") == "complete"
            and result.get("configuration_hash") == config_hash
            and result.get("checkpoint_sha256") == checkpoint_hash)


def validate_output_dir(path: Path, root: Path = ROOT) -> Path:
    resolved=path if path.is_absolute() else root/path
    resolved=resolved.resolve()
    protected=[(root/"artifacts"/"quantization").resolve(),(root/"artifacts"/"sensitivity").resolve(),
               (root/"artifacts"/"checkpoints").resolve()]
    if any(resolved==p or p in resolved.parents or resolved in p.parents for p in protected):
        raise ValueError("Output directory must be separate from Stage 1, 2A, and 2B artifacts")
    return resolved


def classify_configuration(name: str, delta_pp: float, threshold_pp: float) -> str:
    if name == "int8_reference":
        return "reference"
    return "within_accuracy_threshold" if delta_pp >= -threshold_pp else "outside_accuracy_threshold"


def choose_recommendation(results: dict[str, dict], threshold_pp: float) -> dict:
    if any(results.get(name, {}).get("evaluation_status") != "complete" for name in CONFIG_NAMES):
        return {"selected_configuration": None, "status": "incomplete",
                "reason": "All four configurations must complete before making a Stage 2C recommendation."}
    eligible = [name for name in CONFIG_NAMES if name != "int8_reference"
                and results[name]["accuracy_delta_vs_int8_pp"] >= -threshold_pp]
    if not eligible:
        return {"selected_configuration": "int8_reference", "status": "no_reduced_precision_candidate_met_threshold",
                "reason": "Retain uniform INT8; every reduced-precision candidate exceeded the configured accuracy-drop threshold."}
    def layer_weight_bits(name, layer):
        row=results[name]
        if f"{layer}_weight_bits" in row:
            return row[f"{layer}_weight_bits"]
        return row["configuration"]["precision_by_layer"][layer]["weight_bits"]
    reduced_count = {name: sum(1 for layer in LAYERS if layer_weight_bits(name,layer) == 4) for name in eligible}
    selected = max(eligible, key=lambda name: (reduced_count[name], results[name]["validation_accuracy"]))
    return {"selected_configuration": selected, "status": "candidate_met_threshold",
            "reason": "Selected the eligible configuration with the most INT4 layers; ties are resolved by validation accuracy."}


def _atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)), encoding="utf-8")
    tmp.replace(path)


def _tree_hash(path: Path) -> str:
    h = hashlib.sha256()
    if not path.exists():
        return h.hexdigest()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(file.relative_to(path).as_posix().encode("utf-8"))
        h.update(bytes.fromhex(checkpoint_sha256(file)))
    return h.hexdigest()


def _checkpoint_weight_hash(model: QuantCNN) -> str:
    h = hashlib.sha256()
    for name in LAYERS:
        layer = getattr(model, name)
        for key, tensor in (("weight", layer.weight), ("bias", layer.bias)):
            if tensor is not None:
                h.update(f"{name}.{key}".encode("ascii"))
                h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _candidate_config(name, assignment, spec, checkpoint_hash, split_hash, indices_hash, threshold_pp,
                     spec_hash, resolved_hash, int8_hash):
    return {
        "name": name,
        "precision_by_layer": assignment,
        "quantizer_settings": spec["quantizer"],
        "checkpoint_identifier": "artifacts/checkpoints/best_model.pt",
        "checkpoint_sha256": checkpoint_hash,
        "stage2a_uniform_int8_sha256": int8_hash,
        "stage2a_resolved_configuration_sha256": resolved_hash,
        "experiment_spec_sha256": spec_hash,
        "dataset_split_identifier": split_hash,
        "calibration": {**spec["calibration"], "subset_sha256": indices_hash,
                        "source_split": "training", "preprocessing": "ToTensor + CIFAR-10 Normalize; no augmentation"},
        "evaluation": {**spec["evaluation"], "preprocessing": "ToTensor + CIFAR-10 Normalize; deterministic order"},
        "accuracy_drop_threshold_pp": threshold_pp,
        "combined_additivity_tolerance_pp": float(spec.get("combined_additivity_tolerance_pp", 0.5)),
    }


def _rows_from_cache(result, all_results, logit_rows, layer_rows, diagnostics):
    all_results[result["name"]] = result
    logit_rows.append(result["logit_comparison"])
    layer_rows.extend(result["layer_output_errors"])
    diagnostics.extend(result["quantization_diagnostics"])


def _summary_row(result):
    row = {k: v for k, v in result.items() if k not in {
        "confusion_matrix", "per_class_accuracy", "logit_comparison", "layer_output_errors", "quantization_diagnostics",
        "failure_traceback", "configuration", "configuration_hash", "checkpoint_sha256", "calibration_indices_sha256",
    }}
    for layer in LAYERS:
        row[f"{layer}_weight_bits"] = result["configuration"]["precision_by_layer"][layer]["weight_bits"]
        row[f"{layer}_activation_bits"] = result["configuration"]["precision_by_layer"][layer]["activation_bits"]
    if "validation_accuracy" in row:
        row["validation_accuracy_percent"] = 100.0 * row["validation_accuracy"]
    return row


def _write_aggregate(out: Path, results: dict, logit_rows: list, layer_rows: list, diagnostics: list,
                     fp32_accuracy: float, int8_accuracy: float, threshold_pp: float):
    ordered = [results[n] for n in CONFIG_NAMES if n in results]
    result_rows = [_summary_row(r) for r in ordered]
    _write_csv(out / "mixed_precision_results.csv", result_rows)
    _atomic_json(out / "mixed_precision_results.json", ordered)
    _write_csv(out / "logit_comparison.csv", logit_rows)
    _write_csv(out / "layer_output_errors.csv", layer_rows)
    _write_csv(out / "quantization_diagnostics.csv", diagnostics)
    summary = {"configurations": result_rows,
               "recommendation": choose_recommendation(results, threshold_pp),
               "selection_threshold_pp": threshold_pp,
               "combined_precision_analysis": _combined_analysis(results)}
    _atomic_json(out / "configuration_summary.json", summary)
    _save_accuracy_plot(out / "accuracy_comparison.png", results, fp32_accuracy, int8_accuracy, threshold_pp)


def _combined_analysis(results):
    names = ("int4_conv3", "int4_conv4", "int4_conv3_conv4")
    if any(results.get(n, {}).get("evaluation_status") != "complete" for n in names):
        return {"status": "incomplete", "details": "Requires both isolated candidates and the combined candidate."}
    expected = results["int4_conv3"]["accuracy_delta_vs_int8_pp"] + results["int4_conv4"]["accuracy_delta_vs_int8_pp"]
    observed = results["int4_conv3_conv4"]["accuracy_delta_vs_int8_pp"]
    residual = observed - expected
    tolerance = results["int4_conv3_conv4"]["configuration"].get("combined_additivity_tolerance_pp", 0.5)
    relation = "approximately_additive" if abs(residual) <= tolerance else ("smaller_drop_than_additive" if residual > 0 else "larger_drop_than_additive")
    return {"individual_delta_sum_pp": expected, "combined_observed_delta_pp": observed,
            "combined_minus_additive_expectation_pp": residual, "classification": relation,
            "tolerance_pp": tolerance,
            "caveat": "Accuracy differences are descriptive and do not establish causal interaction."}


def _save_accuracy_plot(path, results, fp32_accuracy, int8_accuracy, threshold_pp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in CONFIG_NAMES if n in results and results[n].get("evaluation_status") == "complete"]
    names = [n for n in names if n == "int8_reference" or n.startswith("int4_")]
    labels = ["FP32", *names]
    values = [100*fp32_accuracy, *[100*results[n]["validation_accuracy"] for n in names]]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars=ax.bar(labels,values,color=["#777777"]+["#3569a8" if n=="int8_reference" else "#73a6d1" for n in names])
    ax.axhline(100*int8_accuracy,color="#b4473b",linestyle="--",label=f"INT8 reference: {100*int8_accuracy:.2f}%")
    threshold=100*int8_accuracy-threshold_pp
    ax.axhline(threshold,color="#d99528",linestyle=":",label=f"Threshold: {threshold:.2f}% (−{threshold_pp:.2f} pp)")
    ax.set_ylabel("Validation accuracy (%)"); ax.set_ylim(0,100); ax.set_title("Mixed-precision validation accuracy")
    ax.tick_params(axis="x",rotation=15); ax.grid(axis="y",alpha=.2); ax.legend()
    for bar,value in zip(bars,values): ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.5,f"{value:.2f}%",ha="center",fontsize=8)
    fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=160); plt.close(fig)


def _save_failure(config_name, config, config_hash, checkpoint_hash, exc, out, logger):
    trace = traceback.format_exc()
    logger.exception("Configuration %s failed", config_name)
    return {"name": config_name, "evaluation_status": "failed", "failure_reason": f"{type(exc).__name__}: {exc}",
            "failure_traceback": trace, "configuration": config, "configuration_hash": config_hash,
            "checkpoint_sha256": checkpoint_hash, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "logit_comparison": {}, "layer_output_errors": [], "quantization_diagnostics": []}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="all",choices=("all",*CONFIG_NAMES))
    parser.add_argument("--spec",default=str(DEFAULT_SPEC))
    parser.add_argument("--output-dir",default="artifacts/mixed_precision")
    parser.add_argument("--seed",type=int,default=None)
    parser.add_argument("--accuracy-drop-threshold",type=float,default=None)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--force",action="store_true")
    args=parser.parse_args(argv)
    if args.resume and args.force:
        parser.error("--resume and --force cannot be used together")
    import brevitas
    from training.train import build_datasets, resolve_paths, TransformSubset
    from torch.utils.data import DataLoader

    spec=yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    spec_file_hash=checkpoint_sha256(args.spec)
    assignments=spec["configurations"]
    validate_configurations(assignments)
    threshold=float(spec["accuracy_drop_threshold_pp"] if args.accuracy_drop_threshold is None else args.accuracy_drop_threshold)
    if threshold < 0:
        parser.error("--accuracy-drop-threshold must be nonnegative")
    selected_names=list(CONFIG_NAMES) if args.config=="all" else [args.config]
    try:
        out=validate_output_dir(Path(args.output_dir))
    except ValueError as exc:
        parser.error(str(exc))
    out.mkdir(parents=True,exist_ok=True)
    logger=logging.getLogger("mixed_precision"); logger.setLevel(logging.INFO); logger.handlers.clear()
    formatter=logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler=logging.FileHandler(out/"run.log",encoding="utf-8",mode="a"); file_handler.setFormatter(formatter); logger.addHandler(file_handler)
    stream=logging.StreamHandler(); stream.setFormatter(formatter); logger.addHandler(stream)

    resolved_path=Path(spec["reference_config"])
    if not resolved_path.is_absolute(): resolved_path=ROOT/resolved_path
    resolved=yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    resolved_hash=checkpoint_sha256(resolved_path)
    cfg=resolved["baseline"]
    if not Path(cfg["dataset"]["root"]).is_absolute(): cfg["dataset"]["root"]=str((ROOT/cfg["dataset"]["root"]).resolve())
    resolve_paths(cfg,ROOT)
    checkpoint_path=Path(spec["checkpoint"]); checkpoint_path=checkpoint_path if checkpoint_path.is_absolute() else ROOT/checkpoint_path
    int8_path=Path(spec["uniform_int8_artifact"]); int8_path=int8_path if int8_path.is_absolute() else ROOT/int8_path
    checkpoint_before=checkpoint_sha256(checkpoint_path)
    int8_hash=checkpoint_sha256(int8_path)
    split_path=Path(cfg["dataset"]["split_manifest"])
    split_before=checkpoint_sha256(split_path)
    stage2a_before=_tree_hash(ROOT/"artifacts"/"quantization")
    stage2b_before=_tree_hash(ROOT/"artifacts"/"sensitivity")
    checkpoint= torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    manifest=json.loads(split_path.read_text(encoding="utf-8"))
    train_ds,val_ds,_,split=build_datasets(cfg,include_test=False,split_manifest=manifest)
    if split["train_indices"]!=manifest["train_indices"] or split["val_indices"]!=manifest["val_indices"]:
        raise RuntimeError("Recomputed training/validation indices differ from the frozen split manifest")
    seed=int(spec["calibration"]["seed"] if args.seed is None else args.seed)
    spec["calibration"]["seed"]=seed
    spec_hash=canonical_hash(spec)
    sample_count=int(spec["calibration"]["samples"]); calibration_batch=int(spec["calibration"]["batch_size"])
    evaluation_batch=int(spec["evaluation"]["batch_size"])
    indices=calibration_indices(len(train_ds),sample_count,seed)
    indices_hash=hashlib.sha256(np.asarray(indices,dtype=np.int64).tobytes()).hexdigest()
    cal_ds=TransformSubset(train_ds.base,[train_ds.indices[i] for i in indices],val_ds.transform)
    calibration_loader=DataLoader(cal_ds,batch_size=calibration_batch,shuffle=False,num_workers=0)
    validation_loader=DataLoader(val_ds,batch_size=evaluation_batch,shuffle=False,num_workers=0)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp_model=build_model(cfg).to(device); fp_model.load_state_dict(checkpoint["model_state"],strict=True); fp_model.eval()
    fp32_metrics,_=_evaluate(fp_model,validation_loader,device)

    calibration_steps=math.ceil(sample_count/calibration_batch)
    all8_weights,all8_acts=config_precision_maps(assignments["int8_reference"])
    reference_model=QuantCNN(cfg,all8_weights,all8_acts,calibration_steps)
    transfer_weights(reference_model,checkpoint)
    ref_weight_hash_before=_checkpoint_weight_hash(reference_model)
    reference_calibration=calibrate(reference_model,calibration_loader,sample_count,seed)
    if _checkpoint_weight_hash(reference_model)!=ref_weight_hash_before:
        raise RuntimeError("Brevitas calibration modified pretrained affine weights")
    ref_state=torch.load(int8_path,map_location="cpu",weights_only=True)
    reference_model.load_state_dict(ref_state,strict=True); reference_model.to(device).eval()
    validate_instantiated_model(reference_model,assignments["int8_reference"])
    int8_metrics,_=_evaluate(reference_model,validation_loader,device)
    reference_tolerance=float(spec.get("reference_tolerance_pp",0.20))
    reference_error_pp=abs(accuracy_delta_pp(int8_metrics["accuracy"],0.7696))
    if reference_error_pp>reference_tolerance:
        raise RuntimeError(f"Uniform INT8 result differs from Stage 2A 76.96% by {reference_error_pp:.3f} pp (limit {reference_tolerance:.3f})")
    reference_payload={"int8_validation_metrics":int8_metrics,"fp32_validation_metrics":fp32_metrics,
                       "stage2a_accuracy":0.7696,"reference_reproducibility_error_pp":reference_error_pp,
                       "checkpoint_sha256":checkpoint_before,"split_manifest_sha256":split_before,
                       "calibration_indices_sha256":indices_hash,"calibration_seed":seed,"calibration_samples":sample_count,
                       "evaluation_batch_size":evaluation_batch,"macro_definition":"fixed 10 CIFAR-10 classes; macro means per-class metric; zero denominator contributes 0",
                       "quantizer_semantics":spec["quantizer"],"activation_calibration":reference_calibration}
    _atomic_json(out/"reference_metrics.json",reference_payload)

    all_results={}; logit_rows=[]; layer_rows=[]; diagnostic_rows=[]
    fp_base_config={"model":cfg["model"],"normalization":cfg["normalization"],"evaluation":spec["evaluation"]}
    threshold_pp=threshold
    (out/"confusion_matrices").mkdir(exist_ok=True)
    candidate_dir=out/"candidate_configurations"; candidate_dir.mkdir(exist_ok=True)
    history_dir=out/"candidate_history"; history_dir.mkdir(exist_ok=True)
    (candidate_dir/"stage2a_resolved_reference.yaml").write_text(yaml.safe_dump(resolved,sort_keys=False),encoding="utf-8")
    for config_name, assignment in assignments.items():
        obj=_candidate_config(config_name,assignment,spec,checkpoint_before,split_before,indices_hash,
                              threshold_pp,spec_hash,resolved_hash,int8_hash)
        (candidate_dir/f"{config_name}.yaml").write_text(yaml.safe_dump(obj,sort_keys=False),encoding="utf-8")

    # Construct a complete reference result; its comparison errors are exactly zero by definition.
    ref_assignment=assignments["int8_reference"]
    ref_cfg_obj=_candidate_config("int8_reference",ref_assignment,spec,checkpoint_before,
                                  split_before,indices_hash,threshold_pp,spec_hash,resolved_hash,int8_hash)
    ref_cfg_hash=canonical_hash(ref_cfg_obj)
    ref_cache_path=candidate_dir/"int8_reference_result.json"
    ref_result={"name":"int8_reference","evaluation_status":"complete","configuration":ref_cfg_obj,
                "configuration_hash":ref_cfg_hash,"checkpoint_sha256":checkpoint_before,
                "validation_loss":int8_metrics["loss"],"validation_accuracy":int8_metrics["accuracy"],
                "validation_accuracy_percent":100*int8_metrics["accuracy"],
                "macro_precision":int8_metrics["macro_precision"],"macro_recall":int8_metrics["macro_recall"],
                "macro_f1":int8_metrics["macro_f1"],"per_class_accuracy":int8_metrics["per_class_accuracy"],
                "confusion_matrix":int8_metrics["confusion_matrix"].tolist(),"accuracy_delta_vs_int8_pp":0.0,
                "accuracy_delta_vs_fp32_pp":accuracy_delta_pp(int8_metrics["accuracy"],fp32_metrics["accuracy"]),
                "threshold_classification":"reference","prediction_disagreement_count":0,"prediction_disagreement_rate":0.0,
                "prediction_disagreement_percent":0.0,"logit_mae":0.0,"logit_mse":0.0,
                "logit_max_absolute_error":0.0,"logit_cosine_similarity":1.0,
                "quantization_diagnostic_warnings":[],
                "logit_comparison":{"configuration":"int8_reference","logit_mae":0.0,"logit_mse":0.0,
                                     "logit_max_absolute_error":0.0,"mean_per_example_cosine_similarity":1.0,
                                     "prediction_disagreement_count":0,"prediction_disagreement_rate":0.0,
                                     "examples":len(val_ds)},
                "layer_output_errors":[],"quantization_diagnostics":[],"calibration_status":"reused_stage2a_reference_quantized_state",
                "completed_at_utc":datetime.now(timezone.utc).isoformat()}
    for layer in LAYERS:
        ref_result[f"{layer}_weight_bits"]=int(ref_assignment[layer]["weight_bits"])
        ref_result[f"{layer}_activation_bits"]=int(ref_assignment[layer]["activation_bits"])
    # Reference self-differences at all comparable boundaries are exactly zero.
    for layer in LAYERS:
        ref_result["layer_output_errors"].append({"configuration": "int8_reference", "layer": layer,
            "semantic_point": {"conv1":"post-ReLU+pool1","conv2":"post-ReLU+pool2","conv3":"post-ReLU","conv4":"post-ReLU","fc":"classifier logits"}[layer],
            "mae":0.0,"mse":0.0,"max_absolute_error":0.0})
    ref_cal_rows=[{**r,"calibration_status":"reused_stage2a_reference_scale"} for r in reference_calibration]
    ref_result["quantization_diagnostics"]=_weight_diagnostics(reference_model,"int8_reference",ref_cal_rows)
    old_ref=None
    if ref_cache_path.exists():
        try: old_ref=json.loads(ref_cache_path.read_text(encoding="utf-8"))
        except Exception: old_ref=None
    if old_ref and cache_matches(old_ref,ref_cfg_hash,checkpoint_before) and not args.force:
        ref_result=old_ref
        logger.info("Reusing verified INT8 reference result")
    else:
        if old_ref and not (args.resume or args.force):
            raise RuntimeError("INT8 reference cache is stale; use --resume to recompute or --force to replace")
        if old_ref:
            shutil.copy2(ref_cache_path,history_dir/f"int8_reference_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json")
        _atomic_json(ref_cache_path,{**ref_result,"configuration_hash":ref_cfg_hash,"checkpoint_sha256":checkpoint_before,
                                     "calibration_indices_sha256":indices_hash})
    _save_cm(out/"confusion_matrices"/"int8_reference.csv",ref_result["confusion_matrix"])
    all_results["int8_reference"]=ref_result
    logit_rows.append(ref_result["logit_comparison"])
    layer_rows.extend(ref_result["layer_output_errors"])
    diagnostic_rows.extend(ref_result["quantization_diagnostics"])

    # Save each candidate immediately; one failure does not stop the remaining experiment.
    for name in CONFIG_NAMES[1:]:
        assignment=assignments[name]
        if name not in selected_names:
            cache_path=candidate_dir/f"{name}_result.json"
            try: cached=json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else None
            except Exception: cached=None
            config_obj=_candidate_config(name,assignment,spec,checkpoint_before,split_before,indices_hash,
                                         threshold_pp,spec_hash,resolved_hash,int8_hash)
            expected_hash=canonical_hash(config_obj)
            if cached and cache_matches(cached,expected_hash,checkpoint_before):
                cached["cache_status"]="reused"
                _rows_from_cache(cached,all_results,logit_rows,layer_rows,diagnostic_rows)
            continue
        config_obj=_candidate_config(name,assignment,spec,checkpoint_before,split_before,indices_hash,
                                     threshold_pp,spec_hash,resolved_hash,int8_hash)
        config_hash=canonical_hash(config_obj)
        config_path=candidate_dir/f"{name}.yaml"
        config_path.write_text(yaml.safe_dump(config_obj,sort_keys=False),encoding="utf-8")
        cache_path=candidate_dir/f"{name}_result.json"
        cached=None
        if cache_path.exists():
            try: cached=json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception: cached=None
        if cached and cache_matches(cached,config_hash,checkpoint_before) and not args.force:
            logger.info("Reusing verified completed result for %s",name)
            cached["cache_status"]="reused"
            if "confusion_matrix" in cached:
                _save_cm(out/"confusion_matrices"/f"{name}.csv",cached["confusion_matrix"])
            _rows_from_cache(cached,all_results,logit_rows,layer_rows,diagnostic_rows)
            continue
        if cached and not cache_matches(cached,config_hash,checkpoint_before) and not (args.resume or args.force):
            error=f"Stale cached result for {name}; configuration/checkpoint hash mismatch. Use --resume to recompute or --force to replace."
            logger.error(error)
            failed={"name":name,"evaluation_status":"failed","failure_reason":error,
                    "configuration":config_obj,"configuration_hash":config_hash,"checkpoint_sha256":checkpoint_before,
                    "logit_comparison":{},"layer_output_errors":[],"quantization_diagnostics":[]}
            all_results[name]=failed
            continue
        if cached:
            archived=history_dir/f"{name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
            shutil.copy2(cache_path,archived)
        logger.info("Starting %s",name)
        try:
            weight_bits,activation_bits=config_precision_maps(assignment)
            model=QuantCNN(cfg,weight_bits,activation_bits,calibration_steps)
            transfer_weights(model,checkpoint)
            weight_before=_checkpoint_weight_hash(model)
            calibration_rows=calibrate(model,calibration_loader,sample_count,seed)
            if _checkpoint_weight_hash(model)!=weight_before:
                raise RuntimeError("Calibration changed pretrained affine weights")
            calibration_rows=[{**r,"calibration_status":"recalculated_candidate_due_to_precision_change"}
                              for r in calibration_rows]
            model.to(device).eval()
            # Verify instantiated layer settings before running the validation set.
            validate_instantiated_model(model,assignment)
            metrics,errors,disagreement=evaluate_pair(reference_model,model,validation_loader,device)
            delta_ref=accuracy_delta_pp(metrics["accuracy"],int8_metrics["accuracy"])
            delta_fp=accuracy_delta_pp(metrics["accuracy"],fp32_metrics["accuracy"])
            mismatch_count=int(round(disagreement*len(val_ds)))
            logit_err=errors["logits"]
            logit_row={"configuration":name,"logit_mae":logit_err["mae"],"logit_mse":logit_err["mse"],
                       "logit_max_absolute_error":logit_err["max_absolute_error"],
                       "mean_per_example_cosine_similarity":logit_err["cosine_similarity"],
                       "prediction_disagreement_count":mismatch_count,
                       "prediction_disagreement_rate":disagreement,
                       "prediction_disagreement_percent":100*disagreement,"examples":len(val_ds),
                       "comparison_space":"dequantized Brevitas outputs in real-valued FP32 space"}
            layer_error_rows=[]
            semantic={"conv1":"post-ReLU+pool1","conv2":"post-ReLU+pool2","conv3":"post-ReLU","conv4":"post-ReLU","fc":"classifier logits"}
            for layer in LAYERS:
                error=errors["logits"] if layer=="fc" else errors[layer]
                layer_error_rows.append({"configuration":name,"layer":layer,"semantic_point":semantic[layer],
                                        "mae":error["mae"],"mse":error["mse"],"max_absolute_error":error["max_absolute_error"],
                                        "comparison_space":"dequantized real-valued FP32"})
            diagnostics=_weight_diagnostics(model,name,calibration_rows)
            warning_layers=[]
            for row in diagnostics:
                warnings=[]
                if row["weight_saturation_fraction"]>0.01: warnings.append("weight_saturation_gt_1pct")
                if row["activation_clipping_fraction"]>0.01: warnings.append("activation_clipping_gt_1pct")
                row["diagnostic_warnings"]=";".join(warnings)
                if warnings: warning_layers.append(f"{row['layer']}:{','.join(warnings)}")
            result={"name":name,"evaluation_status":"complete","configuration":config_obj,
                    "configuration_hash":config_hash,"checkpoint_sha256":checkpoint_before,
                    "validation_loss":metrics["loss"],"validation_accuracy":metrics["accuracy"],
                    "validation_accuracy_percent":100*metrics["accuracy"],
                    "macro_precision":metrics["macro_precision"],"macro_recall":metrics["macro_recall"],
                    "macro_f1":metrics["macro_f1"],"per_class_accuracy":metrics["per_class_accuracy"],
                    "confusion_matrix":metrics["confusion_matrix"].tolist(),
                    "accuracy_delta_vs_int8_pp":delta_ref,"accuracy_delta_vs_fp32_pp":delta_fp,
                    "threshold_classification":classify_configuration(name,delta_ref,threshold_pp),
                    "prediction_disagreement_count":mismatch_count,"prediction_disagreement_rate":disagreement,
                    "prediction_disagreement_percent":100*disagreement,
                    "logit_mae":logit_err["mae"],"logit_mse":logit_err["mse"],
                    "logit_max_absolute_error":logit_err["max_absolute_error"],
                    "logit_cosine_similarity":logit_err["cosine_similarity"],
                    "logit_comparison":logit_row,"layer_output_errors":layer_error_rows,
                    "quantization_diagnostics":diagnostics,
                    "quantization_diagnostic_warnings":warning_layers,
                    "calibration_status":"recalculated_all_activation_boundaries_candidatewise",
                    "completed_at_utc":datetime.now(timezone.utc).isoformat()}
            for layer in LAYERS:
                result[f"{layer}_weight_bits"]=weight_bits[layer]
                result[f"{layer}_activation_bits"]=activation_bits[layer]
            _atomic_json(cache_path,{**result,"calibration_indices_sha256":indices_hash})
            _save_cm(out/"confusion_matrices"/f"{name}.csv",metrics["confusion_matrix"])
            torch.save(model.cpu().state_dict(),candidate_dir/f"{name}_quantized_state.pt")
            result["candidate_model_artifact"]=f"candidate_configurations/{name}_quantized_state.pt"
            all_results[name]=result
            _rows_from_cache(result,all_results,logit_rows,layer_rows,diagnostic_rows)
            logger.info("Completed %s: accuracy=%.4f, delta=%.2f pp",name,metrics["accuracy"],delta_ref)
        except Exception as exc:
            failed=_save_failure(name,config_obj,config_hash,checkpoint_before,exc,out,logger)
            all_results[name]=failed
        _write_aggregate(out,all_results,logit_rows,layer_rows,diagnostic_rows,
                         fp32_metrics["accuracy"],int8_metrics["accuracy"],threshold_pp)
        # Store failure records immediately too, including tracebacks.
        if all_results[name].get("evaluation_status")=="failed":
            _atomic_json(cache_path,all_results[name])

    # Record all configurations in canonical order, including not-selected states.
    for name in CONFIG_NAMES:
        if name not in all_results:
            all_results[name]={"name":name,"evaluation_status":"not_selected",
            "configuration":_candidate_config(name,assignments[name],spec,checkpoint_before,
                                   split_before,indices_hash,threshold_pp,spec_hash,resolved_hash,int8_hash)}
    recommendation=choose_recommendation(all_results,threshold_pp)
    combined=_combined_analysis(all_results)
    if combined.get("status")!="incomplete":
        combined["tolerance_pp"]=float(spec.get("combined_additivity_tolerance_pp",0.5))
        residual=combined["combined_minus_additive_expectation_pp"]
        tol=combined["tolerance_pp"]
        combined["classification"]=("approximately_additive" if abs(residual)<=tol else
                                     "smaller_drop_than_additive" if residual>0 else "larger_drop_than_additive")
    config_summary={"configurations":all_results,"recommendation":recommendation,
                    "combined_precision_analysis":combined,"accuracy_drop_threshold_pp":threshold_pp}
    _atomic_json(out/"configuration_summary.json",config_summary)

    # Persist canonical aggregate CSV/JSON after all configurations have settled.
    _write_aggregate(out,all_results,logit_rows,layer_rows,diagnostic_rows,
                     fp32_metrics["accuracy"],int8_metrics["accuracy"],threshold_pp)
    # Fill in evaluation context without exposing absolute local paths.
    try:
        git=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,check=False)
        git_commit=git.stdout.strip() if git.returncode==0 else None
    except Exception:
        git_commit=None
    checkpoint_after=checkpoint_sha256(checkpoint_path)
    split_after=checkpoint_sha256(split_path)
    stage2a_after=_tree_hash(ROOT/"artifacts"/"quantization")
    stage2b_after=_tree_hash(ROOT/"artifacts"/"sensitivity")
    unchanged=(checkpoint_before==checkpoint_after and split_before==split_after
               and stage2a_before==stage2a_after and stage2b_before==stage2b_after)
    metadata={"experiment_timestamp_utc":datetime.now(timezone.utc).isoformat(),"git_commit":git_commit,
              "python":sys.version,"platform":platform.platform(),"torch":torch.__version__,
              "torchvision":__import__("torchvision").__version__,"brevitas":brevitas.__version__,"numpy":np.__version__,
              "scikit_learn":version("scikit-learn"),"matplotlib":version("matplotlib"),"device":str(device),
              "random_seed":seed,"checkpoint_path":"artifacts/checkpoints/best_model.pt","checkpoint_sha256":checkpoint_before,
              "checkpoint_sha256_after":checkpoint_after,"checkpoint_unchanged":checkpoint_before==checkpoint_after,
              "split_identifier":split_before,"split_seed":cfg["dataset"]["split_seed"],"train_size":len(train_ds),
              "split_manifest_sha256_after":split_after,"split_manifest_unchanged":split_before==split_after,
              "validation_size":len(val_ds),"test_split_loaded":False,"calibration_subset_sha256":indices_hash,
              "calibration_samples":sample_count,"calibration_batch_size":calibration_batch,
              "validation_batch_size":evaluation_batch,"preprocessing":{"calibration":"ToTensor + Normalize; augmentation disabled",
              "validation":"ToTensor + Normalize; augmentation disabled","normalization":cfg["normalization"]},
              "configuration_hashes":{n:canonical_hash(_candidate_config(n,assignments[n],spec,checkpoint_before,
                  split_before,indices_hash,threshold_pp,spec_hash,resolved_hash,int8_hash)) for n in CONFIG_NAMES},
              "quantizer_settings":spec["quantizer"],"evaluation_status":{n:r.get("evaluation_status") for n,r in all_results.items()},
              "protected_artifact_tree_hashes_before":{"stage2a":stage2a_before,"stage2b":stage2b_before},
              "protected_artifact_tree_hashes_after":{"stage2a":stage2a_after,"stage2b":stage2b_after},
              "protected_artifacts_unchanged":stage2a_before==stage2a_after and stage2b_before==stage2b_after,
              "experiment_spec_file_sha256":spec_file_hash}
    _atomic_json(out/"experiment_metadata.json",metadata)
    _atomic_json(out/"reference_metrics.json",{**reference_payload,"configuration_summary":config_summary})
    _write_report(out/"README.md",all_results,recommendation,combined,threshold_pp,fp32_metrics["accuracy"],int8_metrics["accuracy"])

    if not unchanged:
        logger.critical("Protected source checkpoint, split manifest, or previous-stage artifacts changed")
        return 2
    if any(all_results[n].get("evaluation_status")=="failed" for n in selected_names):
        return 1
    logger.info("Finished; recommendation=%s; protected inputs and previous-stage artifacts are unchanged",
                recommendation["selected_configuration"])
    return 0


def _write_report(path, results, recommendation, combined, threshold, fp32, int8):
    lines=["# Stage 2C — Mixed-precision configuration evaluation", "",
           "All quantization uses the existing Brevitas `QuantCNN`, pretrained checkpoint, seeded training calibration subset, and validation preprocessing. The test split was not loaded.", "",
           f"Validation acceptance threshold: no more than {threshold:.2f} percentage points below uniform INT8 ({100*int8:.2f}%). FP32 validation accuracy: {100*fp32:.2f}%.", "",
           "| Configuration | Validation accuracy | Delta vs INT8 (pp) | Delta vs FP32 (pp) | Status |", "|---|---:|---:|---:|---|"]
    for name in CONFIG_NAMES:
        r=results.get(name,{})
        if r.get("evaluation_status")!="complete":
            lines.append(f"| {name} | — | — | — | {r.get('evaluation_status','not_run')}: {r.get('failure_reason','')} |")
        else:
            lines.append(f"| {name} | {100*r['validation_accuracy']:.2f}% | {r['accuracy_delta_vs_int8_pp']:+.2f} | {r['accuracy_delta_vs_fp32_pp']:+.2f} | {r['threshold_classification']} |")
    lines += ["", "## Configuration decision", "",f"Recommendation: **{recommendation.get('selected_configuration') or 'No selection'}** — {recommendation['reason']}", ""]
    if combined.get("status")=="complete":
        lines += [f"The isolated conv3/conv4 delta sum is {combined['individual_delta_sum_pp']:+.2f} pp; the combined observed delta is {combined['combined_observed_delta_pp']:+.2f} pp. The combined result is **{combined['classification']}** (observed minus additive expectation {combined['combined_minus_additive_expectation_pp']:+.2f} pp, tolerance {combined['tolerance_pp']:.2f} pp). This is descriptive and does not establish causation.", ""]
    lines += ["## Run commands", "",
              "Run these commands from the `mixed_precision_fpga` project directory:", "",
              "```powershell", "python -m experiments.run_mixed_precision --config all",
              "python -m experiments.run_mixed_precision --config int4_conv3",
              "python -m experiments.run_mixed_precision --config all --resume",
              "python -m experiments.run_mixed_precision --config all --force", "```", "",
              "Use `--output-dir`, `--seed`, and `--accuracy-drop-threshold` to override the corresponding defaults. The default output is `artifacts/mixed_precision/`; candidate configurations and result caches are stored under `candidate_configurations/`.", "",
              "## Output files", "",
              "`mixed_precision_results.csv/json` are the source-of-truth candidate metrics; `reference_metrics.json` stores FP32 and Stage 2A INT8 metrics. `configuration_summary.json` includes the recommendation and combined-delta analysis. `logit_comparison.csv`, `layer_output_errors.csv`, and `quantization_diagnostics.csv` contain numerical and quantizer details. Per-candidate confusion matrices are under `confusion_matrices/`; `accuracy_comparison.png` shows FP32, INT8 and evaluated mixed candidates. `experiment_metadata.json` records provenance and integrity checks; `run.log` records the run and any tracebacks.", "",
              "## Protocol and interpretation", "",
              "Validation metrics use the existing fixed ten-class macro implementation; a zero denominator contributes 0. Accuracy deltas are candidate percent accuracy minus reference percent accuracy. Logit and intermediate errors compare dequantized real-valued outputs on matching ordered batches. `fc` comparison is classifier logits; the preceding GAP activation is its quantized input.", "",
              "The `quantization_diagnostics.csv` reports Brevitas per-output-channel weight scales, per-tensor activation scales/ranges, calibration clipping/zero fractions, and weight saturation/zero fractions. Calibration is recomputed for each reduced-precision configuration at all activation boundaries because upstream changes affect downstream activation distributions. The INT8 reference reuses the Stage 2A calibrated state.", "",
              "This stage evaluates software accuracy and quantization behavior only. It reports no hardware resource or speed claims.", ""]
    path.write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    raise SystemExit(main())
