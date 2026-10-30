# Stage 2C — Mixed-precision configuration evaluation

All quantization uses the existing Brevitas `QuantCNN`, pretrained checkpoint, seeded training calibration subset, and validation preprocessing. The test split was not loaded.

Validation acceptance threshold: no more than 1.00 percentage points below uniform INT8 (76.96%). FP32 validation accuracy: 77.16%.

| Configuration | Validation accuracy | Delta vs INT8 (pp) | Delta vs FP32 (pp) | Status |
|---|---:|---:|---:|---|
| int8_reference | 76.96% | +0.00 | -0.20 | reference |
| int4_conv3 | 76.04% | -0.92 | -1.12 | within_accuracy_threshold |
| int4_conv4 | 76.16% | -0.80 | -1.00 | within_accuracy_threshold |
| int4_conv3_conv4 | 74.94% | -2.02 | -2.22 | outside_accuracy_threshold |

## Configuration decision

Recommendation: **int4_conv4** — Selected the eligible configuration with the most INT4 layers; ties are resolved by validation accuracy.

## Run commands

Run these commands from the `mixed_precision_fpga` project directory:

```powershell
python -m experiments.run_mixed_precision --config all
python -m experiments.run_mixed_precision --config int4_conv3
python -m experiments.run_mixed_precision --config all --resume
python -m experiments.run_mixed_precision --config all --force
```

Use `--output-dir`, `--seed`, and `--accuracy-drop-threshold` to override the corresponding defaults. The default output is `artifacts/mixed_precision/`; candidate configurations and result caches are stored under `candidate_configurations/`.

## Output files

`mixed_precision_results.csv/json` are the source-of-truth candidate metrics; `reference_metrics.json` stores FP32 and Stage 2A INT8 metrics. `configuration_summary.json` includes the recommendation and combined-delta analysis. `logit_comparison.csv`, `layer_output_errors.csv`, and `quantization_diagnostics.csv` contain numerical and quantizer details. Per-candidate confusion matrices are under `confusion_matrices/`; `accuracy_comparison.png` shows FP32, INT8 and evaluated mixed candidates. `experiment_metadata.json` records provenance and integrity checks; `run.log` records the run and any tracebacks.

## Protocol and interpretation

Validation metrics use the existing fixed ten-class macro implementation; a zero denominator contributes 0. Accuracy deltas are candidate percent accuracy minus reference percent accuracy. Logit and intermediate errors compare dequantized real-valued outputs on matching ordered batches. `fc` comparison is classifier logits; the preceding GAP activation is its quantized input.

The `quantization_diagnostics.csv` reports Brevitas per-output-channel weight scales, per-tensor activation scales/ranges, calibration clipping/zero fractions, and weight saturation/zero fractions. Calibration is recomputed for each reduced-precision configuration at all activation boundaries because upstream changes affect downstream activation distributions. The INT8 reference reuses the Stage 2A calibrated state.

This stage evaluates software accuracy and quantization behavior only. It reports no hardware resource or speed claims.
