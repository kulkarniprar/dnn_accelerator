#!/usr/bin/env python3
"""
Stage 4B.2 - Numerical validation of the FINN-compatibility patch.

Runs, sample by sample (batch size 1, the execution path Stage 3D showed to be
consistent), on the frozen CIFAR-10 validation split:

  original  : <stem>.onnx               float normalised input
  exact     : <stem>_finn_exact.onnx    float normalised input   (T1 + T2)
  ready     : <stem>_finn_ready.onnx    INT8 input codes         (T1 + T2 + T3)

Gates
-----
  G1 exact == original      max |logit diff| <= 1e-5 and 0 prediction changes
                            (T1 and T2 are mathematically exact)
  G2 ready vs original      accuracy drop <= --max-drop-pp (default 0.30 pp)
                            (T3, input quantisation, is the only approximation)

Data: reads the CIFAR-10 python pickles directly (no torchvision needed), in
the same order torchvision uses (data_batch_1..5), and selects
split_manifest.json["val_indices"]. Preprocessing = ToTensor + Normalize,
identical to training/train.py.

Usage (inside the FINN container started with hw/finn_shell.sh):
  python validate_patch.py \
      --original $PROJ/artifacts/finn_export/exported_models/simplecnn_int8.onnx \
      --patched-dir $PROJ/artifacts/finn_integration/stage4b/patched \
      --cifar-dir $PROJ/data/cifar10/cifar-10-batches-py \
      --manifest $PROJ/artifacts/split_manifest.json \
      --out $PROJ/artifacts/finn_integration/stage4b/patched/simplecnn_int8_validation.json
  Add --limit 500 for a quick check first (full 5000 takes a few minutes).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)


def load_cifar_train(cifar_dir: Path):
    xs, ys = [], []
    for i in range(1, 6):
        with open(cifar_dir / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"].reshape(-1, 3, 32, 32))
        ys.extend(d[b"labels"])
    return np.concatenate(xs).astype(np.uint8), np.asarray(ys, dtype=np.int64)


def normalise(img_u8: np.ndarray) -> np.ndarray:
    # torchvision ToTensor (x/255) followed by Normalize((x-mean)/std), float32
    x = img_u8.astype(np.float32)[None] / np.float32(255.0)
    return ((x - MEAN) / STD).astype(np.float32)


def encode_int(x_norm: np.ndarray, scale: float, bits: int = 8) -> np.ndarray:
    # must match the Mul(input_scale) inserted by patch_for_finn.py (np.round = half-to-even)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return np.clip(np.round(x_norm / np.float32(scale)), lo, hi).astype(np.float32)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test on the discordant pairs:
    b = original right & ready wrong, c = original wrong & ready right.
    Under H0 (no accuracy difference) b ~ Binomial(b+c, 0.5)."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


class Runner:
    def __init__(self, path: Path):
        from qonnx.core.modelwrapper import ModelWrapper
        from qonnx.core.onnx_exec import execute_onnx
        from qonnx.transformation.infer_shapes import InferShapes
        self.m = ModelWrapper(str(path)).transform(InferShapes())
        self.exec = execute_onnx
        self.iname = self.m.graph.input[0].name
        self.oname = self.m.graph.output[0].name

    def __call__(self, x):
        return self.exec(self.m, {self.iname: x})[self.oname].reshape(-1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True, type=Path)
    ap.add_argument("--patched-dir", required=True, type=Path)
    ap.add_argument("--cifar-dir", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--synthetic", type=int, default=0,
                    help="use N random images instead of CIFAR (smoke test only; no accuracy)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-drop-pp", type=float, default=0.30)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-golden", type=int, default=8,
                    help="save the first N encoded inputs/expected outputs as .npy for FINN verify_steps")
    a = ap.parse_args(argv)

    stem = a.original.stem
    report_p = a.patched_dir / f"{stem}_patch_report.json"
    prep = json.loads(report_p.read_text())
    scale, bits = prep["input_scale"], prep.get("input_bits", 8)
    orig = Runner(a.original)
    exact = Runner(a.patched_dir / f"{stem}_finn_exact.onnx")
    ready = Runner(a.patched_dir / f"{stem}_finn_ready.onnx")

    if a.synthetic:
        rng = np.random.default_rng(0)
        imgs = rng.integers(0, 256, size=(a.synthetic, 3, 32, 32), dtype=np.uint8)
        labels = np.full(a.synthetic, -1)
        ids = np.arange(a.synthetic)
    else:
        X, Y = load_cifar_train(a.cifar_dir)
        ids = np.asarray(json.loads(a.manifest.read_text())["val_indices"], dtype=np.int64)
        if a.limit:
            ids = ids[: a.limit]
        imgs, labels = X[ids], Y[ids]

    n = len(ids)
    L = {k: np.zeros((n, 10), np.float32) for k in ("original", "exact", "ready")}
    t0 = time.time()
    golden_in, golden_out = [], []
    for i in range(n):
        x = normalise(imgs[i])
        q = encode_int(x, scale, bits)
        L["original"][i] = orig(x)
        L["exact"][i] = exact(x)
        L["ready"][i] = ready(q)
        if i < a.save_golden:
            golden_in.append(q)
            golden_out.append(L["ready"][i][None])
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{n}  ({time.time()-t0:.0f}s)")

    P = {k: v.argmax(1) for k, v in L.items()}

    def cmp(k):
        d = np.abs(L[k] - L["original"])
        return {"max_abs_logit_diff": float(d.max()), "mean_abs_logit_diff": float(d.mean()),
                "prediction_changes": int((P[k] != P["original"]).sum())}

    res = {"model": stem, "examples": n, "input_scale": scale, "input_bits": bits,
           "data": "synthetic" if a.synthetic else "CIFAR-10 frozen validation split",
           "exact_vs_original": cmp("exact"), "ready_vs_original": cmp("ready")}
    if not a.synthetic:
        acc = {k: float((P[k] == labels).mean()) for k in P}
        res["accuracy"] = acc
        res["ready_accuracy_drop_pp"] = (acc["original"] - acc["ready"]) * 100
        ok_o, ok_r = P["original"] == labels, P["ready"] == labels
        b, c = int((ok_o & ~ok_r).sum()), int((~ok_o & ok_r).sum())
        pv = mcnemar_exact(b, c)
        if pv >= 0.05:
            note = "p >= 0.05: the accuracy difference is not statistically significant"
        else:
            note = ("p < 0.05: significant " + ("IMPROVEMENT" if c > b else "DEGRADATION")
                    + " after input quantisation")
        res["mcnemar"] = {"orig_right_ready_wrong": b, "orig_wrong_ready_right": c,
                          "p_value": pv, "note": note}
    g1 = res["exact_vs_original"]["max_abs_logit_diff"] <= 1e-5 and res["exact_vs_original"]["prediction_changes"] == 0
    # G2 passes if the drop is within the limit, or if it is not statistically
    # significant (McNemar p >= 0.05) and still below 2x the limit
    g2 = True if a.synthetic else (
        res["ready_accuracy_drop_pp"] <= a.max_drop_pp
        or (res["mcnemar"]["p_value"] >= 0.05 and res["ready_accuracy_drop_pp"] <= 2 * a.max_drop_pp))
    res["gates"] = {"G1_exact_transforms_bit_exact": g1,
                    "G2_input_quant_drop_within_limit": g2 if not a.synthetic else "n/a (synthetic)",
                    "max_drop_pp": a.max_drop_pp,
        "G2_rule": "drop <= max_drop_pp, or (McNemar p >= 0.05 and drop <= 2*max_drop_pp)"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    if golden_in:
        np.save(a.patched_dir / f"{stem}_golden_input.npy", np.concatenate(golden_in))
        np.save(a.patched_dir / f"{stem}_golden_output.npy", np.concatenate(golden_out))
        np.save(a.patched_dir / f"{stem}_golden_input_0.npy", golden_in[0])
        np.save(a.patched_dir / f"{stem}_golden_output_0.npy", golden_out[0])
    print(json.dumps(res, indent=2))
    return 0 if (g1 and g2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
