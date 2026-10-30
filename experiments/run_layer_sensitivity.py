"""Reproducible single-layer INT4 sensitivity study against Stage 2A INT8."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.metrics import CIFAR10_CLASSES
from models.cnn import build_model
from quantization.ptq import QuantCNN, calibrate, transfer_weights, _evaluate

LAYERS = QuantCNN.LAYERS
BOUNDARY_TO_LAYER = {v: k for k, v in QuantCNN.BOUNDARIES.items()}
BOUNDARY_NAMES = {"conv1": "post_relu_pool1", "conv2": "post_relu_pool2", "conv3": "post_relu", "conv4": "post_relu", "fc": "gap_to_fc"}
CANDIDATES = {
    "int8_reference": None,
    **{f"int4_{name}": name for name in LAYERS},
}


def precision_config(changed_layer: str | None) -> dict:
    weights = {layer: (4 if layer == changed_layer else 8) for layer in LAYERS}
    activations = {layer: (4 if layer == changed_layer else 8) for layer in LAYERS}
    return {"weight_bits": weights, "activation_bits": activations}


def calibration_indices(train_size: int, sample_count: int, seed: int) -> list[int]:
    generator=torch.Generator().manual_seed(seed)
    return torch.randperm(train_size,generator=generator)[:sample_count].tolist()


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _capture_hooks(model):
    latest = {}
    handles = []
    for layer_name, module_name in QuantCNN.BOUNDARIES.items():
        def hook(_module, _inputs, output, key=layer_name):
            latest[key] = output.detach().float().cpu()
        handles.append(getattr(model, module_name).register_forward_hook(hook))
    def logits_hook(_module, _inputs, output):
        latest["logits"] = output.detach().float().cpu()
    handles.append(model.fc.register_forward_hook(logits_hook))
    return latest, handles


def evaluate_pair(reference, candidate, loader, device):
    """Evaluate both models on identical batches and compare dequantized tensors."""
    ref_out, ref_hooks = _capture_hooks(reference)
    cand_out, cand_hooks = _capture_hooks(candidate)
    refs, preds, labels = [], [], []
    sums = {k: {"abs": 0.0, "sq": 0.0, "max": 0.0, "cos": 0.0, "n": 0} for k in [*LAYERS, "logits"]}
    disagreements = total = loss_sum = 0
    reference.eval(); candidate.eval()
    try:
        with torch.inference_mode():
            for x, y in loader:
                x=x.to(device); y=y.to(device)
                rz=reference(x); cz=candidate(x)
                if not torch.isfinite(rz).all() or not torch.isfinite(cz).all():
                    raise ValueError("Reference or candidate produced non-finite logits")
                refs.append(rz.cpu())
                preds.extend(cz.argmax(1).cpu().tolist()); labels.extend(y.cpu().tolist())
                disagreements += int((cz.argmax(1) != rz.argmax(1)).sum()); total += len(y)
                loss_sum += float(F.cross_entropy(cz,y,reduction="sum"))
                for layer in [*LAYERS, "logits"]:
                    a=ref_out[layer].reshape(ref_out[layer].shape[0],-1)
                    b=cand_out[layer].reshape(cand_out[layer].shape[0],-1)
                    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                        raise ValueError(f"Non-finite intermediate output at {layer}")
                    d=(b-a).double(); rec=sums[layer]
                    rec["abs"] += float(d.abs().sum()); rec["sq"] += float((d*d).sum())
                    rec["max"] = max(rec["max"],float(d.abs().max()))
                    rec["cos"] += float(F.cosine_similarity(a,b,dim=1).double().sum())
                    rec["n"] += d.numel();
                    # Cosine similarity is averaged per example, separately from tensor element count.
                    rec.setdefault("examples",0); rec["examples"] += a.shape[0]
    finally:
        for h in ref_hooks+cand_hooks: h.remove()
    from evaluation.metrics import compute_all_metrics
    # Candidate predictions, loss and labels are collected batch by batch.
    if total == 0:
        raise ValueError("Evaluation loader produced no examples")
    metrics=compute_all_metrics(labels,preds,loss_sum/total,num_classes=10)
    errors={}
    for layer,r in sums.items():
        errors[layer]={"mae":r["abs"]/r["n"],"mse":r["sq"]/r["n"],
                       "max_absolute_error":r["max"],"cosine_similarity":r["cos"]/r["examples"]}
    return metrics, errors, disagreements/total


def _weight_diagnostics(model, candidate, calibration_rows):
    act_stats={r["layer"]:r for r in calibration_rows}
    rows=[]
    for layer in LAYERS:
        module=getattr(model,layer); q=module.quant_weight()
        scale=q.scale.detach().float()
        value=q.value.detach().float()
        int_value=torch.round(value / scale)
        bits=model.weight_bits_by_layer[layer]; qmin=-(1 << (bits-1)); qmax=(1 << (bits-1))-1
        w=module.weight.detach().float()
        scale_for_weight=scale
        if scale_for_weight.ndim==w.ndim and all(s==1 for s in scale_for_weight.shape[1:]):
            scale_for_weight=scale_for_weight.reshape(w.shape[0],*([1]*(w.ndim-1)))
        raw_int=torch.round(w/scale_for_weight)
        layer_cal=act_stats[layer]
        rows.append({"candidate":candidate,"layer":layer,"weight_bits":bits,"weight_qmin":qmin,"weight_qmax":qmax,
                     "activation_bits":model.activation_bits_by_layer[layer],
                     "weight_scale_granularity":"per_output_channel","weight_scale_min":float(scale.min()),
                     "weight_scale_mean":float(scale.mean()),"weight_scale_max":float(scale.max()),
                     "weight_scales_json":json.dumps(scale.flatten().tolist()),
                     "weight_saturation_fraction":float(((raw_int<qmin)|(raw_int>qmax)).float().mean()),
                     "weight_zero_fraction":float((int_value==0).float().mean()),
                     "weight_min":float(w.min()),"weight_max":float(w.max()),"weight_mean":float(w.mean()),
                     "weight_std":float(w.std(unbiased=False)),"activation_scale":layer_cal["scale"],
                     "activation_min":layer_cal["min"],"activation_max":layer_cal["max"],
                     "activation_qmin":qmin*layer_cal["scale"],"activation_qmax":qmax*layer_cal["scale"],
                     "activation_clipping_fraction":layer_cal["clipping_fraction"],
                     "activation_zero_fraction":layer_cal["observed_zero_fraction"],
                     "calibration_status":layer_cal["calibration_status"]})
    return rows


def _save_cm(path: Path, cm):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow([""]+CIFAR10_CLASSES)
        for name,row in zip(CIFAR10_CLASSES,cm): w.writerow([name]+list(map(int,row)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(10),CIFAR10_CLASSES,rotation=45,ha="right"); ax.set_yticks(range(10),CIFAR10_CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(path.stem); fig.colorbar(im,ax=ax); fig.tight_layout()
    fig.savefig(path.with_suffix(".png"),dpi=150); plt.close(fig)


def _save_plot(results: list[dict], path: Path, reference_accuracy: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    complete=[r for r in results if r.get("evaluation_status")=="complete"]
    names=[r["candidate_id"] for r in complete]; values=[100*r["validation_accuracy"] for r in complete]
    fig,ax=plt.subplots(figsize=(10,5)); ax.bar(names,values,color=["#3569a8" if n=="int8_reference" else "#73a6d1" for n in names])
    ax.axhline(100*reference_accuracy,color="#b4473b",linestyle="--",label=f"INT8 reference ({100*reference_accuracy:.2f}%)")
    ax.set_ylabel("Validation accuracy (%)"); ax.set_ylim(0,100); ax.tick_params(axis="x",rotation=25); ax.legend(); ax.grid(axis="y",alpha=.2)
    fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=160); plt.close(fig)


def _persist(out, results, layer_errors, diagnostics):
    _write_csv(out/"layer_sensitivity_results.csv",results)
    _write_json(out/"layer_sensitivity_results.json",results)
    _write_csv(out/"layer_output_errors.csv",layer_errors)
    _write_csv(out/"quantization_diagnostics.csv",diagnostics)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-config",default="artifacts/quantization/quantization_config_resolved.yaml")
    p.add_argument("--checkpoint",default="artifacts/checkpoints/best_model.pt")
    p.add_argument("--uniform-int8",default="artifacts/quantization/w8a8.pt")
    p.add_argument("--output",default="artifacts/sensitivity")
    p.add_argument("--candidate",action="append",choices=list(CANDIDATES),help="Can be repeated; defaults to all six experiments.")
    p.add_argument("--rerun-failed",action="store_true")
    p.add_argument("--tolerant-drop-pp",type=float,default=0.25)
    p.add_argument("--moderate-drop-pp",type=float,default=1.50)
    args=p.parse_args(argv)
    import brevitas
    from torch.utils.data import DataLoader, Subset
    from training.train import build_datasets, resolve_paths, TransformSubset

    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    configs_dir=out/"candidate_configurations"; cm_dir=out/"confusion_matrices"
    configs_dir.mkdir(exist_ok=True); cm_dir.mkdir(exist_ok=True)
    ref_cfg_path=Path(args.reference_config)
    resolved=yaml.safe_load(ref_cfg_path.read_text(encoding="utf-8"))
    cfg=resolved["baseline"]; qcfg=resolved["quantization"]
    # Lock all data/model/evaluation values to Stage 2A's resolved configuration.
    if not Path(cfg["dataset"]["root"]).is_absolute(): cfg["dataset"]["root"]=str((ROOT/cfg["dataset"]["root"]).resolve())
    resolve_paths(cfg,ROOT)
    calib_cfg=qcfg["calibration"]; eval_cfg=qcfg["evaluation"]
    if not any(int(c.get("weight_bits",0))==8 and int(c.get("activation_bits",0))==8 for c in qcfg.get("candidates",[])):
        raise RuntimeError("Resolved Stage 2A configuration does not contain a uniform INT8 candidate")
    seed=int(calib_cfg["seed"]); sample_count=int(calib_cfg["samples"]); cal_batch=int(calib_cfg["batch_size"])
    val_batch=int(eval_cfg["batch_size"])
    candidates=args.candidate or list(CANDIDATES)
    checkpoint_path=Path(args.checkpoint); ref_artifact=Path(args.uniform_int8)
    checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    train_ds,val_ds,_,split=build_datasets(cfg,include_test=False)
    manifest_path=Path(cfg["dataset"]["split_manifest"])
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if split["train_indices"]!=manifest["train_indices"] or split["val_indices"]!=manifest["val_indices"]:
        raise RuntimeError("Recomputed split differs from Stage 1 split_manifest.json")
    selected=calibration_indices(len(train_ds),sample_count,seed)
    cal_ds=TransformSubset(train_ds.base,[train_ds.indices[i] for i in selected],val_ds.transform)
    cal_loader=DataLoader(cal_ds,batch_size=cal_batch,shuffle=False,num_workers=0)
    val_loader=DataLoader(val_ds,batch_size=val_batch,shuffle=False,num_workers=0)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    fp=build_model(cfg).to(device); fp.load_state_dict(checkpoint["model_state"],strict=True); fp.eval()
    fp_metrics,_=_evaluate(fp,val_loader,device)

    steps=(sample_count+cal_batch-1)//cal_batch
    int8=QuantCNN(cfg,8,8,steps); transfer_weights(int8,checkpoint); int8.to(device)
    ref_cal=calibrate(int8,cal_loader,sample_count,seed)
    state=torch.load(ref_artifact,map_location="cpu",weights_only=True)
    int8.load_state_dict(state,strict=True); int8.to(device).eval()
    ref_metrics,ref_logits=_evaluate(int8,val_loader,device)
    if abs(ref_metrics["accuracy"]-0.7696)>0.002:
        raise RuntimeError(f"Stage 2A INT8 reference accuracy {ref_metrics['accuracy']:.6f} differs from 76.96% by >0.20 pp")
    ref_payload={"checkpoint_sha256":checkpoint_hash,"reference_candidate":str(ref_artifact.resolve()),
                 "reference_config_path":str(ref_cfg_path.resolve()),"resolved_reference_config":resolved,
                 "validation_metrics":ref_metrics,"fp32_validation_metrics":fp_metrics,
                 "expected_stage2a_accuracy":0.7696,"calibration_seed":seed,"calibration_samples":sample_count,
                 "calibration_reference_statistics":ref_cal,"split":{"train_size":len(train_ds),"validation_size":len(val_ds),"split_seed":cfg["dataset"]["split_seed"]},
                 "activation_comparison":"dequantized real-valued tensors at independent Brevitas boundaries; logits compared before softmax"}
    _write_json(out/"reference_metrics.json",ref_payload)
    (out/"candidate_configurations"/"stage2a_resolved_reference.yaml").write_text(yaml.safe_dump(resolved,sort_keys=False),encoding="utf-8")

    results_file=out/"layer_sensitivity_results.json"
    results=json.loads(results_file.read_text(encoding="utf-8")) if results_file.exists() else []
    result_by={r["candidate_id"]:r for r in results}
    errors_file=out/"layer_output_errors.csv"
    layer_errors=[]
    if errors_file.exists():
        with errors_file.open(newline="",encoding="utf-8") as f: layer_errors=list(csv.DictReader(f))
    diag_file=out/"quantization_diagnostics.csv"
    diagnostics=[]
    if diag_file.exists():
        with diag_file.open(newline="",encoding="utf-8") as f: diagnostics=list(csv.DictReader(f))
    for cid in candidates:
        old=result_by.get(cid)
        if old and old.get("evaluation_status")=="complete": continue
        if old and old.get("evaluation_status")=="failed" and not args.rerun_failed: continue
        layer_errors=[r for r in layer_errors if r.get("candidate_id")!=cid]
        diagnostics=[r for r in diagnostics if r.get("candidate")==cid]
        changed=CANDIDATES[cid]; precision=precision_config(changed)
        candidate_config={"candidate_id":cid,"changed_layer":changed,"precision":precision,
                          "activation_boundaries":QuantCNN.BOUNDARIES,
                          "calibration":{"samples":sample_count,"seed":seed,"batch_size":cal_batch,"subset_index_sha256":hashlib.sha256(np.asarray(selected,dtype=np.int64).tobytes()).hexdigest(),"policy":"recalibrate all activation boundaries candidate-wise; upstream changes propagate downstream"},
                          "evaluation":{"split":"validation","samples":len(val_ds),"batch_size":val_batch,"shuffle":False}}
        _write_json(configs_dir/f"{cid}.json",candidate_config)
        row={"candidate_id":cid,"changed_layer":changed or "none","evaluation_status":"running","failure_reason":"",
             "calibration_status":"reused_stage2a_int8_artifact" if cid=="int8_reference" else "recalculated_all_activation_boundaries"}
        for layer in LAYERS:
            row[f"{layer}_weight_bits"]=precision["weight_bits"][layer]
            row[f"{layer}_activation_bits"]=precision["activation_bits"][layer]
        if old and old in results: results.remove(old)
        results.append(row); result_by[cid]=row; _persist(out,results,layer_errors,diagnostics)
        try:
            if cid=="int8_reference":
                model=int8
                calrows=[{**r,"calibration_status":"reused_stage2a_int8_artifact"} for r in ref_cal]
            else:
                model=QuantCNN(cfg,precision["weight_bits"],precision["activation_bits"],steps)
                transfer_weights(model,checkpoint); model.to(device)
                calrows=calibrate(model,cal_loader,sample_count,seed)
                calrows=[{**r,"calibration_status":"recalculated_candidatewise"} for r in calrows]
            metrics,errs,disagree=evaluate_pair(int8,model,val_loader,device)
            drop_ref=(ref_metrics["accuracy"]-metrics["accuracy"])*100
            drop_fp=(fp_metrics["accuracy"]-metrics["accuracy"])*100
            d=errs["logits"]
            row.update({"validation_loss":metrics["loss"],"validation_accuracy":metrics["accuracy"],
                        "macro_precision":metrics["macro_precision"],"macro_recall":metrics["macro_recall"],"macro_f1":metrics["macro_f1"],
                        "accuracy_drop_vs_int8_pp":drop_ref,"accuracy_drop_vs_fp32_pp":drop_fp,
                        "logit_mae":d["mae"],"logit_mse":d["mse"],"logit_max_absolute_error":d["max_absolute_error"],
                        "logit_cosine_similarity":d["cosine_similarity"],"prediction_disagreement_rate":disagree,
                        "evaluation_status":"complete","failure_reason":""})
            layer_errors.extend([{ "candidate_id":cid,"layer":k,"semantic_point":BOUNDARY_NAMES.get(k,"classifier_logits"),**v} for k,v in errs.items()])
            diagnostics.extend(_weight_diagnostics(model,cid,calrows))
            _save_cm(cm_dir/f"{cid}.csv",metrics["confusion_matrix"])
            _write_json(cm_dir/f"{cid}.json",metrics["confusion_matrix"])
            torch.save(model.cpu().state_dict(),out/"candidate_configurations"/f"{cid}_quantized_state.pt")
            model.to(device)
        except Exception as exc:
            row.update({"evaluation_status":"failed","failure_reason":f"{type(exc).__name__}: {exc}"})
        _persist(out,results,layer_errors,diagnostics)

    results=[result_by.get(cid, {"candidate_id":cid,"evaluation_status":"not_run"}) for cid in CANDIDATES]
    _persist(out,results,layer_errors,diagnostics)
    for cid in CANDIDATES:
        cm_json=cm_dir/f"{cid}.json"
        if cm_json.exists():
            _save_cm(cm_dir/f"{cid}.csv",json.loads(cm_json.read_text(encoding="utf-8")))
    _save_plot(results,out/"validation_accuracy.png",ref_metrics["accuracy"])
    from importlib.metadata import version, PackageNotFoundError
    def package_version(name):
        try: return version(name)
        except PackageNotFoundError: return None
    metadata={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"python":sys.version,"platform":platform.platform(),
              "torch":torch.__version__,"torchvision":__import__("torchvision").__version__,"numpy":np.__version__,"brevitas":brevitas.__version__,
              "scikit_learn":package_version("scikit-learn"),"matplotlib":package_version("matplotlib"),"pyyaml":package_version("PyYAML"),
              "device":str(device),"checkpoint_sha256":checkpoint_hash,"split_manifest_sha256":hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "split_seed":cfg["dataset"]["split_seed"],"calibration_seed":seed,"calibration_samples":sample_count,
              "validation_size":len(val_ds),"validation_batch_size":val_batch,"precision_policy":"only changed layer uses INT4 weights and activation; all others INT8",
              "classification_thresholds_pp":{"int4_tolerant_max_drop":args.tolerant_drop_pp,"moderately_sensitive_max_drop":args.moderate_drop_pp}}
    _write_json(out/"experiment_metadata.json",metadata)
    _write_json(out/"reference_metrics.json",{**ref_payload,"candidate_results":results})
    report=["# Layer-wise quantization sensitivity", "", f"Validation split: {len(val_ds)} examples. Test data was not loaded. Reference INT8 accuracy: {100*ref_metrics['accuracy']:.2f}%.",
            "",f"Classification thresholds: tolerant ≤ {args.tolerant_drop_pp:.2f} pp drop; moderate ≤ {args.moderate_drop_pp:.2f} pp; otherwise highly sensitive.",
            "These labels apply only to isolated layer substitutions and do not predict combined mixed precision.","", "| Layer | Candidate accuracy | Drop vs INT8 (pp) | Classification |", "|---|---:|---:|---|"]
    for layer in LAYERS:
        r=result_by.get(f"int4_{layer}",{})
        if r.get("evaluation_status")!="complete": report.append(f"| {layer} | — | — | Not evaluated ({r.get('failure_reason','not run')}) |")
        else:
            drop=r["accuracy_drop_vs_int8_pp"]
            label="INT4-tolerant" if drop<=args.tolerant_drop_pp else "Moderately sensitive" if drop<=args.moderate_drop_pp else "Highly sensitive"
            report.append(f"| {layer} | {100*r['validation_accuracy']:.2f}% | {drop:.2f} | {label} |")
    report += ["", "Candidate-specific calibration was recomputed at every activation boundary. Layer-output errors compare dequantized real-valued boundary tensors against the INT8 reference. See `quantization_diagnostics.csv` for weight scales, granularity, saturation, activation ranges, scales, clipping and zero fractions.", ""]
    (out/"README.md").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
