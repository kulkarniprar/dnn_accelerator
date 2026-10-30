# Stage 3 — QONNX export and numerical validation (phases A–D)

This run reconstructs the Stage 2A uniform INT8 model and the Stage 2C selected conv4 INT4 model from their stored Brevitas state and frozen FP32 checkpoint. It does not perform FINN conversion (phase E), automated hardware processing, synthesis, or deployment.

FP32 checkpoint SHA256: `f81888eb3e08a657f57fc5c1c4e3a0f72d96f796163eeb330ddd3725b921783c`.
Environment: Python 3.13.6, PyTorch 2.9.1+cpu, Brevitas 0.13.4; ONNX 1.19.0, onnxoptimizer 0.4.2, ONNX Runtime 1.24.2, QONNX 1.0.0. Optional-package isolation and module locations are recorded in `metadata/environment.json`.
The repository’s declared torch/torchvision constraints are older than the active installed versions; this run used the existing PyTorch 2.9.1/torchvision 0.24.1/Brevitas 0.13.4 stack and did not change it. ONNX/QONNX were installed only in a temporary package overlay.

Validation uses the frozen Stage 1 train/validation split and existing deterministic preprocessing. The final test split is not constructed. Stored activation calibration is reused; no recalibration is performed.

| Model | Validation accuracy (Brevitas / QONNX) | Loss | Logit MAE | MSE | Max abs. error | Cosine | Prediction agreement | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| int8_reference | 0.7696 / 0.7696 | 0.6791524508476258 | 0.000246072141751647 | 8.115622294554616e-06 | 0.12701416015625 | 0.999999870156953 | 100.0% | FAILED_NUMERICAL_VALIDATION |

`int8_reference` precision by layer: `{"conv1":{"weight_bits":8,"activation_bits":8},"conv2":{"weight_bits":8,"activation_bits":8},"conv3":{"weight_bits":8,"activation_bits":8},"conv4":{"weight_bits":8,"activation_bits":8},"fc":{"weight_bits":8,"activation_bits":8}}`.
Graph `simplecnn_int8.onnx` has 23 nodes with operators `{"Quant":10,"Conv":4,"Relu":4,"MaxPool":2,"GlobalAveragePool":1,"Flatten":1,"Gemm":1}`. Layer weight and activation precision verified: `True` / `True`.
| mixed_conv4_int4 | 0.7616 / 0.7616 | 0.7012111716270447 | 0.00030591602578759194 | 1.2384097683183134e-05 | 0.2079310417175293 | 0.9999998069603641 | 100.0% | FAILED_NUMERICAL_VALIDATION |

`mixed_conv4_int4` precision by layer: `{"conv1":{"weight_bits":8,"activation_bits":8},"conv2":{"weight_bits":8,"activation_bits":8},"conv3":{"weight_bits":8,"activation_bits":8},"conv4":{"weight_bits":4,"activation_bits":4},"fc":{"weight_bits":8,"activation_bits":8}}`.
Graph `simplecnn_mixed_conv4_int4.onnx` has 23 nodes with operators `{"Quant":10,"Conv":4,"Relu":4,"MaxPool":2,"GlobalAveragePool":1,"Flatten":1,"Gemm":1}`. Layer weight and activation precision verified: `True` / `True`.

## Run

From `mixed_precision_fpga`:

```powershell
python -m experiments.run_finn_export_validation --model all --skip-finn --full-validation
```

Use `--model int8_reference` or `--model mixed_conv4_int4`, `--validation-limit 32` / `256`, `--output-dir`, `--resume`, and `--force` as needed.

Optional export dependencies are listed in `requirements-stage3-export.txt`; use an isolated environment compatible with the existing Brevitas/PyTorch stack. The QONNX export remains static batch 1. For throughput, validation uses a fixed batch dimension inferred on an in-memory graph copy, pads only the final partial batch, and discards padded outputs; the saved export is unchanged.

Numerical comparison uses `atol=1e-5` and `rtol=1e-5`, selected after the 32-example smoke run observed maximum absolute error 5.73e-6. Full validation records all raw errors. `FAILED_NUMERICAL_VALIDATION` means export and graph precision checks succeeded but the logit comparison exceeded tolerance; prediction agreement does not override that status.

The full validation discrepancy is batch-shape dependent. Inspection of the saved activation scales before and after batch and single-example forwards found no scale changes; one outlier's single-example Brevitas output matched QONNX while its batch-128 reference logits differed. This points to floating-point accumulation near quantization rounding boundaries as an inference, not a proven cause. The exported graph passes the 32-example smoke test but fails full-logit tolerance. No prior-stage artifact was modified.

Artifacts include reconstructed validation metrics, model configurations, environment and checkpoint hashes, graph inventories, per-layer precision evidence, saved validation inputs/IDs/logits, numerical comparisons and tracebacks. Phase E (FINN conversion) and the broader Stage 3 report are deferred by request.
