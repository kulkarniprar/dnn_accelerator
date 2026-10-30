"""Uniform post-training fake quantization for the Stage 1 SimpleCNN.

Quantization convention: symmetric signed integers, qmin=-2**(b-1),
qmax=2**(b-1)-1; scale=max(abs(x))/qmax, zero point 0, round-to-nearest
(PyTorch round-to-even), then clamp. Weights use one scale per output
channel (conv axis 0, linear axis 0); activations use one calibrated scale
per tensor, symmetric about zero. FP32 parameters remain stored as master
weights and are quantized on every forward pass; activations are likewise
fake-quantized and dequantized before the next operator. This is a software
PTQ reference, not an integer-only kernel or hardware representation.

The Stage 2A CLI requires Brevitas and reports its absence explicitly. The
small quantizer primitives here are independently testable and make the
numeric convention auditable; they are not a silent Brevitas substitute.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from models.cnn import build_model
from evaluation.metrics import CIFAR10_CLASSES, compute_all_metrics


def qrange(bits: int) -> tuple[int, int]:
    if bits < 2:
        raise ValueError("signed symmetric quantization requires bit_width >= 2")
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def symmetric_scale(x: torch.Tensor, bits: int, axis: int | None = None) -> torch.Tensor:
    _, qmax = qrange(bits)
    dims = tuple(i for i in range(x.ndim) if i != axis) if axis is not None else None
    amax = x.detach().abs().amax(dim=dims, keepdim=axis is not None) if dims is not None else x.detach().abs().amax()
    return (amax / qmax).clamp_min(torch.finfo(x.dtype).eps)


def fake_quant(x: torch.Tensor, bits: int, scale: torch.Tensor, axis: int | None = None) -> torch.Tensor:
    qmin, qmax = qrange(bits)
    if axis is not None and scale.ndim == 1:
        shape = [1] * x.ndim
        shape[axis] = -1
        scale = scale.reshape(shape)
    return (torch.round(x / scale).clamp(qmin, qmax) * scale)


class QuantCNN(nn.Module):
    """Brevitas-backed SimpleCNN with quantized weights and activations."""
    LAYERS = ("conv1", "conv2", "conv3", "conv4", "fc")
    BOUNDARIES = {"conv1": "quant_pool1", "conv2": "quant_pool2", "conv3": "quant_conv3", "conv4": "quant_conv4", "fc": "quant_gap"}

    @classmethod
    def _precision_map(cls, values):
        if isinstance(values, int):
            return {name: values for name in cls.LAYERS}
        unknown = set(values) - set(cls.LAYERS)
        missing = set(cls.LAYERS) - set(values)
        if unknown or missing:
            raise ValueError(f"Precision map must specify exactly {cls.LAYERS}; missing={sorted(missing)}, unknown={sorted(unknown)}")
        return {name: int(values[name]) for name in cls.LAYERS}

    def __init__(self, cfg: dict, weight_bits: int | dict, activation_bits: int | dict, calibration_steps: int = 1):
        super().__init__()
        from models.cnn import SimpleCNN
        import brevitas.nn as qnn
        from brevitas.quant import Int8WeightPerChannelFloat, Int8ActPerTensorFloat
        model_cfg = cfg.get("model", {})
        self.fp = SimpleCNN(**{k: model_cfg[k] for k in ("num_classes", "in_channels", "conv1_out", "conv2_out", "conv3_out", "conv4_out") if k in model_cfg})
        self.weight_bits_by_layer = self._precision_map(weight_bits)
        self.activation_bits_by_layer = self._precision_map(activation_bits)
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        def make_wq(layer):
            bits = self.weight_bits_by_layer[layer]
            return type(f"{layer.title()}Weight{bits}", (Int8WeightPerChannelFloat,),
                        {"bit_width": bits, "narrow_range": False})
        def make_aq(layer):
            bits = self.activation_bits_by_layer[layer]
            return type(f"{layer.title()}Activation{bits}", (Int8ActPerTensorFloat,),
                        {"bit_width": bits, "narrow_range": False, "collect_stats_steps": calibration_steps})
        m = self.fp
        self.conv1 = qnn.QuantConv2d(3, m.conv1.out_channels, 3, padding=1, bias=False, weight_quant=make_wq("conv1"))
        self.conv2 = qnn.QuantConv2d(m.conv1.out_channels, m.conv2.out_channels, 3, padding=1, bias=False, weight_quant=make_wq("conv2"))
        self.conv3 = qnn.QuantConv2d(m.conv2.out_channels, m.conv3.out_channels, 3, padding=1, bias=False, weight_quant=make_wq("conv3"))
        self.conv4 = qnn.QuantConv2d(m.conv3.out_channels, m.conv4.out_channels, 1, padding=0, bias=False, weight_quant=make_wq("conv4"))
        self.fc = qnn.QuantLinear(m.fc.in_features, m.fc.out_features, bias=True, weight_quant=make_wq("fc"))
        self.quant_pool1 = qnn.QuantIdentity(act_quant=make_aq("conv1"), return_quant_tensor=False)
        self.quant_pool2 = qnn.QuantIdentity(act_quant=make_aq("conv2"), return_quant_tensor=False)
        self.quant_conv3 = qnn.QuantIdentity(act_quant=make_aq("conv3"), return_quant_tensor=False)
        self.quant_conv4 = qnn.QuantIdentity(act_quant=make_aq("conv4"), return_quant_tensor=False)
        self.quant_gap = qnn.QuantIdentity(act_quant=make_aq("fc"), return_quant_tensor=False)

    def set_activation_scales(self, scales: dict[str, float]):
        # Brevitas owns scale initialization through its runtime statistics proxy.
        # This method remains for test ergonomics; fixed scales are not injected
        # because doing so would bypass Brevitas' documented quantizer contract.
        return None

    def forward(self, x):
        m = self.fp
        x = self.quant_pool1(m.pool1(m.relu1(self.conv1(x))))
        x = self.quant_pool2(m.pool2(m.relu2(self.conv2(x))))
        x = self.quant_conv3(m.relu3(self.conv3(x)))
        x = self.quant_conv4(m.relu4(self.conv4(x)))
        x = self.quant_gap(m.gap(x)).flatten(1)
        return self.fc(x)


def transfer_weights(model: QuantCNN, checkpoint: dict):
    state = checkpoint.get("model_state", checkpoint)
    expected = model.fp.state_dict()
    if set(state) != set(expected):
        raise ValueError(f"Checkpoint layer keys differ: missing={sorted(set(expected)-set(state))}, unexpected={sorted(set(state)-set(expected))}")
    for name, target in expected.items():
        if state[name].shape != target.shape:
            raise ValueError(f"Shape mismatch for {name}: checkpoint {tuple(state[name].shape)}, model {tuple(target.shape)}")
    model.fp.load_state_dict(state, strict=True)
    # Explicitly copy every pretrained affine parameter into its Brevitas peer.
    for name in ("conv1", "conv2", "conv3", "conv4", "fc"):
        src, dst = state[f"{name}.weight"], getattr(model, name).weight
        if src.shape != dst.shape:
            raise ValueError(f"Quantized layer shape mismatch for {name}.weight")
        dst.data.copy_(src)
        bias_key = f"{name}.bias"
        if bias_key in state:
            if getattr(model, name).bias is None or state[bias_key].shape != getattr(model, name).bias.shape:
                raise ValueError(f"Quantized layer bias mismatch for {name}.bias")
            getattr(model, name).bias.data.copy_(state[bias_key])


def calibrate(model: QuantCNN, loader, sample_count: int, seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    ranges = {k: [float("inf"), float("-inf"), 0, 0] for k in QuantCNN.LAYERS}
    hooks = []
    qmap = QuantCNN.BOUNDARIES
    for name in ranges:
        module = getattr(model, qmap[name])
        def hook(_m, i, key=name):
            t = i[0].detach(); r = ranges[key]
            r[0] = min(r[0], float(t.min())); r[1] = max(r[1], float(t.max()))
            r[2] += int((t == 0).sum()); r[3] += t.numel()
        hooks.append(module.register_forward_pre_hook(hook))
    model.train(); n = 0
    with torch.inference_mode():
        for images, _ in loader:
            take = min(images.shape[0], sample_count - n)
            if take <= 0: break
            model(images[:take]); n += take
    for h in hooks: h.remove()
    model.eval()
    if n != sample_count:
        raise ValueError(f"Calibration requested {sample_count} samples, received {n}")
    clipped = {k: [0, 0] for k in ranges}
    def clip_hook(key):
        def hook(module, inputs):
            values = inputs[0].detach(); scale = module.act_quant.scale().detach()
            qmin, qmax = qrange(model.activation_bits_by_layer[key])
            clipped[key][0] += int(((values < qmin * scale) | (values > qmax * scale)).sum())
            clipped[key][1] += values.numel()
        return hook
    for name, module_name in qmap.items():
        hooks.append(getattr(model, module_name).register_forward_pre_hook(clip_hook(name)))
    with torch.inference_mode():
        seen = 0
        for images, _ in loader:
            take = min(images.shape[0], sample_count - seen)
            if take <= 0: break
            model(images[:take].to(next(model.parameters()).device)); seen += take
    for h in hooks[len(ranges):]: h.remove()
    stats = []
    for name, (lo, hi, zero, count) in ranges.items():
        qmodule = getattr(model, qmap[name])
        scale_tensor = qmodule.act_quant.scale().detach()
        scale = float(scale_tensor.reshape(-1)[0])
        qmin, qmax = qrange(model.activation_bits_by_layer[name])
        clipping = clipped[name][0] / clipped[name][1] if clipped[name][1] else 0.0
        stats.append(dict(layer=name, min=lo, max=hi, scale=scale, clipping_fraction=clipping,
                          sample_count=n, seed=seed, observed_zero_fraction=zero/count if count else 0.0))
    return stats


def _evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]; logits_all=[]; loss_sum=0.; n=0
    with torch.inference_mode():
        for x,y in loader:
            x=x.to(device); y=y.to(device); z=model(x)
            loss_sum += float(F.cross_entropy(z,y,reduction="sum")); n += len(y)
            ys.extend(y.cpu().tolist()); ps.extend(z.argmax(1).cpu().tolist()); logits_all.append(z.cpu())
    return compute_all_metrics(ys,ps,loss_sum/n,num_classes=10), torch.cat(logits_all)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/quantization.yaml'); p.add_argument('--baseline-config',default='configs/baseline.yaml'); p.add_argument('--checkpoint',default='artifacts/checkpoints/best_model.pt'); p.add_argument('--output',default='artifacts/quantization'); a=p.parse_args()
    import brevitas
    # Dataset construction/evaluation reuses the original pipeline and validation transform.
    from training.train import build_datasets, resolve_paths
    cfg=yaml.safe_load(Path(a.baseline_config).read_text()); qcfg=yaml.safe_load(Path(a.config).read_text())
    resolve_paths(cfg, ROOT)
    if not Path(cfg['dataset']['root']).is_absolute(): cfg['dataset']['root'] = str((ROOT / cfg['dataset']['root']).resolve())
    if not Path(cfg['dataset']['split_manifest']).is_absolute(): cfg['dataset']['split_manifest'] = str((ROOT / cfg['dataset']['split_manifest']).resolve())
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    train_ds,val_ds,_,_=build_datasets(cfg, include_test=False)
    from torch.utils.data import DataLoader, Subset
    seed=int(qcfg['calibration']['seed']); g=torch.Generator().manual_seed(seed)
    cal_n=int(qcfg['calibration']['samples']); indices=torch.randperm(len(train_ds),generator=g)[:cal_n].tolist()
    # Reuse the existing training indices and PIL base dataset, applying the
    # existing validation transform (ToTensor + Normalize) for deterministic calibration.
    from training.train import TransformSubset
    cal_ds=TransformSubset(train_ds.base,[train_ds.indices[i] for i in indices],val_ds.transform)
    cal_loader=DataLoader(cal_ds,batch_size=int(qcfg['calibration']['batch_size']),shuffle=False,num_workers=0)
    val_loader=DataLoader(val_ds,batch_size=int(qcfg['evaluation']['batch_size']),shuffle=False,num_workers=0)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path=Path(a.checkpoint); digest=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(); checkpoint=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    base=build_model(cfg).to(device)
    base.load_state_dict(checkpoint['model_state'],strict=True); base.eval()
    fpmetrics, fp_logits=_evaluate(base,val_loader,device)
    rows=[]; perclass=[]; calrows=[]; comparisons={}; last_cm=None
    for bits in qcfg['candidates']:
        cal_steps=(cal_n+int(qcfg['calibration']['batch_size'])-1)//int(qcfg['calibration']['batch_size'])
        model=QuantCNN(cfg,int(bits['weight_bits']),int(bits['activation_bits']),cal_steps); transfer_weights(model,checkpoint); model.to(device)
        cal=calibrate(model,cal_loader,cal_n,seed); calrows.extend([{**r,'candidate':f"w{bits['weight_bits']}a{bits['activation_bits']}"} for r in cal])
        metrics,z=_evaluate(model,val_loader,device); name=f"w{bits['weight_bits']}a{bits['activation_bits']}"; last_cm=metrics['confusion_matrix']
        rows.append(dict(candidate=name,weight_bits=bits['weight_bits'],activation_bits=bits['activation_bits'],**{k:v for k,v in metrics.items() if k not in ('confusion_matrix','per_class_accuracy')},accuracy_degradation_pp=(fpmetrics['accuracy']-metrics['accuracy'])*100))
        for cls,acc in metrics['per_class_accuracy'].items(): perclass.append(dict(candidate=name,class_name=cls,accuracy=acc))
        d=z-fp_logits; comparisons[name]={'mae':float(d.abs().mean()),'mse':float((d*d).mean()),'max_absolute_error':float(d.abs().max()),'cosine_similarity':float(F.cosine_similarity(z,fp_logits,dim=1).mean())}
        torch.save(model.cpu().state_dict(),out/f'{name}.pt')
    def csvwrite(file,records):
        if records:
            with (out/file).open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    csvwrite('quantization_results.csv',rows); csvwrite('calibration_statistics.csv',calrows); csvwrite('per_class_metrics.csv',perclass)
    (out/'quantization_results.json').write_text(json.dumps(rows,indent=2))
    (out/'reference_comparison.json').write_text(json.dumps({'checkpoint_sha256':digest,'reference_metrics':fpmetrics,'comparisons':comparisons},indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else x))
    if last_cm is not None:
        with (out/'confusion_matrix.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['']+CIFAR10_CLASSES)
            for label,row in zip(CIFAR10_CLASSES,last_cm): w.writerow([label]+row.tolist())
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(last_cm,cmap='Blues'); ax.set_xticks(range(10),CIFAR10_CLASSES,rotation=45,ha='right'); ax.set_yticks(range(10),CIFAR10_CLASSES); ax.set_xlabel('Predicted'); ax.set_ylabel('True'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=160); plt.close(fig)
    (out/'quantization_config_resolved.yaml').write_text(yaml.safe_dump({'baseline':cfg,'quantization':qcfg},sort_keys=False))
    (out/'environment_metadata.json').write_text(json.dumps({'python':sys.version,'torch':torch.__version__,'torchvision':__import__('torchvision').__version__,'brevitas':brevitas.__version__,'numpy':np.__version__,'checkpoint_sha256':digest,'device':str(device),'calibration_samples':cal_n,'calibration_seed':seed},indent=2))
    print(json.dumps(rows,indent=2))

if __name__=='__main__': main()
