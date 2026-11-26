#!/usr/bin/env python3
"""
Stage 8A - Precision sweep: accuracy and QONNX export for every per-layer
precision assignment.

Each layer l in (conv1, conv2, conv3, conv4, fc) gets b_l in --bits (default 8, 4);
as in Stage 2B/2C, b_l is used for both the layer's weights and its output
activation quantiser (fc -> quant_gap). 2 options per layer -> 32 assignments.

The procedure is exactly the Stage 2C one: QuantCNN, transfer_weights, calibrate
(1000 training images from calibration_indices(45000, 1000, seed 42), batch 128,
on CPU), evaluation on the frozen 5000-image validation split with batch 128.
Data are read from the CIFAR-10 pickles directly (no torchvision), so the script
also runs inside the FINN container.

Built-in reproducibility check: assignments already measured in Stage 2B/2C must
reproduce their accuracy within --repro-tol-pp (default 0.20 pp).

Outputs (artifacts/stage8/):
  models/<tag>.onnx          QONNX export (tag = p + bits for conv1..fc, e.g. p88848)
  accuracy.json / .csv       accuracy, loss, calibration statistics, export check
  reproducibility.json       comparison with Stage 2B/2C

Usage (FINN container or project venv, from the project root):
  python experiments/run_stage8_precision_sweep.py            # all 32
  python experiments/run_stage8_precision_sweep.py --only p88888 p88848   # quick check
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _stub_if_missing(name: str) -> bool:
    """quantization.ptq imports the evaluation package, which imports tqdm, matplotlib
    and yaml at module level; none of them are used on this script's code path. Stub
    them if absent (e.g. in the FINN container) instead of failing."""
    try:
        __import__(name)
        return False
    except ImportError:
        import importlib.machinery
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        def _getattr(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return lambda *a, **k: None                          # any normal attribute -> no-op callable
        mod.__getattr__ = _getattr
        sys.modules[name] = mod
        return True


STUBBED = [m for m in ("yaml", "tqdm", "matplotlib", "matplotlib.pyplot") if _stub_if_missing(m)]
if "matplotlib" in STUBBED:
    sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]
yaml = None if "yaml" in STUBBED else __import__("yaml")

LAYERS = ("conv1", "conv2", "conv3", "conv4", "fc")
# accuracies measured in Stage 2B (layer sensitivity) and 2C (mixed precision)
KNOWN = {"p88888": 0.7696, "p88848": 0.7616, "p88488": 0.7604, "p88448": 0.7494,
         "p48888": 0.6368, "p84888": 0.7104, "p88884": 0.7322}


def tag_of(bits: dict) -> str:
    return "p" + "".join(str(bits[l]) for l in LAYERS)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- data
class Batches:
    """Re-iterable (images, labels) batches, ToTensor + Normalize, fixed order."""

    def __init__(self, x_u8: np.ndarray, y: np.ndarray, mean, std, batch: int):
        self.x, self.y, self.batch = x_u8, y, batch
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)

    def __len__(self):
        return (len(self.y) + self.batch - 1) // self.batch

    def __iter__(self):
        for i in range(0, len(self.y), self.batch):
            xb = torch.from_numpy(self.x[i:i + self.batch]).float().div(255.0)
            yield (xb - self.mean) / self.std, torch.from_numpy(self.y[i:i + self.batch])


def load_cifar_train(cifar_dir: Path):
    xs, ys = [], []
    for i in range(1, 6):
        with open(cifar_dir / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"].reshape(-1, 3, 32, 32))
        ys.extend(d[b"labels"])
    return np.concatenate(xs).astype(np.uint8), np.asarray(ys, dtype=np.int64)


# ----------------------------------------------------------------------------- model helpers
def load_cfg():
    p = ROOT / "configs" / "baseline.yaml"
    if yaml is not None and p.exists():
        return yaml.safe_load(p.read_text())
    return {"model": {}, "normalization": {"mean": [0.4914, 0.4822, 0.4465], "std": [0.2470, 0.2435, 0.2616]}}


def load_fp32_state(checkpoint: Path):
    """FP32 checkpoint; if absent, recover the frozen FP32 master weights from the
    Stage 2A uniform-INT8 Brevitas state (QuantCNN keeps them under 'fp.')."""
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        return ck, f"checkpoint {checkpoint} (sha256 {sha256(checkpoint)[:16]})"
    alt = ROOT / "artifacts" / "quantization" / "w8a8.pt"
    if not alt.exists():
        raise SystemExit(f"neither {checkpoint} nor {alt} found")
    st = torch.load(alt, map_location="cpu", weights_only=True)
    fp = {k[3:]: v for k, v in st.items() if k.startswith("fp.")}
    if not fp:
        raise SystemExit(f"{alt} has no 'fp.' keys; copy artifacts/checkpoints/best_model.pt from the Windows machine")
    return {"model_state": fp}, f"FP32 master weights recovered from {alt.name} (sha256 {sha256(alt)[:16]})"


def evaluate(model, loader, device):
    model.eval()
    correct, loss, n = 0, 0.0, 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            z = model(x)
            loss += float(F.cross_entropy(z, y, reduction="sum"))
            correct += int((z.argmax(1) == y).sum())
            n += len(y)
    return correct / n, loss / n


def export(model, path: Path, example: torch.Tensor):
    from brevitas.export import export_qonnx
    kw = dict(export_path=str(path), input_names=["input"], output_names=["logits"], dynamic_axes=None)
    try:
        export_qonnx(model, example, dynamo=False, **kw)
    except TypeError:
        export_qonnx(model, example, **kw)


def export_check(model, path: Path, xs: torch.Tensor):
    try:
        from qonnx.core.modelwrapper import ModelWrapper
        from qonnx.core.onnx_exec import execute_onnx
        from qonnx.transformation.infer_shapes import InferShapes
    except ImportError:
        return {"checked": False, "reason": "qonnx not installed"}
    m = ModelWrapper(str(path)).transform(InferShapes())
    iname, oname = m.graph.input[0].name, m.graph.output[0].name
    diffs, agree = [], 0
    with torch.inference_mode():
        for i in range(len(xs)):
            ref = model(xs[i:i + 1]).numpy().reshape(-1)        # batch 1, as in Stage 3D
            out = np.asarray(execute_onnx(m, {iname: xs[i:i + 1].numpy()})[oname]).reshape(-1)
            diffs.append(float(np.abs(ref - out).max()))
            agree += int(ref.argmax() == out.argmax())
    return {"checked": True, "samples": len(xs), "max_abs_logit_diff": max(diffs), "argmax_agree": agree}


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4])
    ap.add_argument("--only", nargs="*", default=None, help="tags, e.g. p88888 p88848")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "stage8")
    ap.add_argument("--cifar-dir", type=Path, default=ROOT / "data" / "cifar10" / "cifar-10-batches-py")
    ap.add_argument("--manifest", type=Path, default=ROOT / "artifacts" / "split_manifest.json")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "checkpoints" / "best_model.pt")
    ap.add_argument("--device", default="cpu", help="cpu reproduces Stage 2; cuda is faster")
    ap.add_argument("--calib-samples", type=int, default=1000)
    ap.add_argument("--calib-batch", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repro-tol-pp", type=float, default=0.20)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute even if results exist")
    a = ap.parse_args(argv)

    from quantization.ptq import QuantCNN, calibrate, transfer_weights
    (a.out / "models").mkdir(parents=True, exist_ok=True)
    res_path = a.out / "accuracy.json"
    results = json.loads(res_path.read_text()) if res_path.exists() and not a.force else {}

    cfg = load_cfg()
    mean = cfg.get("normalization", {}).get("mean", [0.4914, 0.4822, 0.4465])
    std = cfg.get("normalization", {}).get("std", [0.2470, 0.2435, 0.2616])
    checkpoint, ck_note = load_fp32_state(a.checkpoint)
    print(f"weights: {ck_note}")

    X, Y = load_cifar_train(a.cifar_dir)
    man = json.loads(a.manifest.read_text())
    train_idx = np.asarray(man["train_indices"], dtype=np.int64)
    val_idx = np.asarray(man["val_indices"], dtype=np.int64)
    g = torch.Generator().manual_seed(a.seed)
    cal_pos = torch.randperm(len(train_idx), generator=g)[: a.calib_samples].numpy()
    cal_idx = train_idx[cal_pos]
    cal_loader = Batches(X[cal_idx], Y[cal_idx], mean, std, a.calib_batch)
    val_loader = Batches(X[val_idx], Y[val_idx], mean, std, a.eval_batch)
    device = torch.device(a.device)
    steps = int(np.ceil(a.calib_samples / a.calib_batch))
    example = next(iter(val_loader))[0][:1]
    check_x = next(iter(val_loader))[0][:4]

    assignments = [dict(zip(LAYERS, b)) for b in itertools.product(*[a.bits] * len(LAYERS))]
    if a.only:
        assignments = [x for x in assignments if tag_of(x) in a.only]
    print(f"{len(assignments)} assignments, device {device}, calibration {a.calib_samples} samples seed {a.seed}")

    for k, bits in enumerate(assignments, 1):
        tag = tag_of(bits)
        onnx_p = a.out / "models" / f"{tag}.onnx"
        if tag in results and (a.no_export or onnx_p.exists()) and not a.force:
            print(f"[{k}/{len(assignments)}] {tag} cached  acc {100*results[tag]['accuracy']:.2f}%")
            continue
        t0 = time.time()
        torch.manual_seed(a.seed)
        model = QuantCNN(cfg, bits, bits, calibration_steps=steps)
        transfer_weights(model, checkpoint)
        cal = calibrate(model, cal_loader, a.calib_samples, a.seed)   # on CPU, as in Stage 2C
        model.to(device)
        acc, loss = evaluate(model, val_loader, device)
        rec = {"tag": tag, "bits": bits, "accuracy": acc, "loss": loss, "device": str(device),
               "calibration": cal, "seconds": None}
        if not a.no_export:
            model.cpu().eval()
            export(model, onnx_p, example)
            rec["onnx"] = str(onnx_p.relative_to(ROOT))
            rec["onnx_sha256"] = sha256(onnx_p)
            rec["export_check"] = export_check(model, onnx_p, check_x)
        rec["seconds"] = round(time.time() - t0, 1)
        results[tag] = rec
        res_path.write_text(json.dumps(results, indent=1))            # checkpoint after every model
        ec = rec.get("export_check", {})
        print(f"[{k}/{len(assignments)}] {tag}  acc {100*acc:.2f}%  loss {loss:.4f}  "
              f"export {'ok' if ec.get('checked') and ec.get('argmax_agree') == ec.get('samples') else ec}"
              f"  ({rec['seconds']}s)")

    # ---- reproducibility vs Stage 2B/2C
    repro = {}
    for t, ref in KNOWN.items():
        if t in results:
            d = 100 * (results[t]["accuracy"] - ref)
            repro[t] = {"stage2": ref, "stage8": results[t]["accuracy"], "diff_pp": d, "ok": abs(d) <= a.repro_tol_pp}
    (a.out / "reproducibility.json").write_text(json.dumps(repro, indent=2))

    with (a.out / "accuracy.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", *LAYERS, "accuracy_pct", "drop_vs_int8_pp", "loss"])
        ref = results.get("p" + "8" * 5, {}).get("accuracy")
        for t in sorted(results, key=lambda t: -results[t]["accuracy"]):
            r = results[t]
            w.writerow([t, *[r["bits"][l] for l in LAYERS], f"{100*r['accuracy']:.2f}",
                        f"{100*(ref - r['accuracy']):.2f}" if ref else "", f"{r['loss']:.4f}"])
    print("\nReproducibility vs Stage 2B/2C:")
    for t, r in repro.items():
        print(f"  {t}: stage2 {100*r['stage2']:.2f}%  now {100*r['stage8']:.2f}%  diff {r['diff_pp']:+.2f} pp  "
              f"{'OK' if r['ok'] else 'OUT OF TOLERANCE'}")
    ok = all(r["ok"] for r in repro.values())
    if "p88888" in repro and not repro["p88888"]["ok"]:
        print("!! uniform INT8 does not reproduce Stage 2A; check weights/data before using these results")
    print(f"\nresults: {res_path}  ({len(results)} assignments)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
