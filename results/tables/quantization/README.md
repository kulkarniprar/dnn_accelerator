# Stage 2A uniform PTQ results

Run with `python -m quantization.ptq --baseline-config configs/baseline.yaml --config configs/quantization.yaml` from the `mixed_precision_fpga` directory. The command reuses the frozen FP32 checkpoint and exact deterministic 45,000/5,000 split. It calibrates on 1,000 examples selected from the training split with seed 42 and deterministic `ToTensor` plus CIFAR-10 normalization.

| Model | Validation accuracy | Loss | Accuracy change vs FP32 |
|---|---:|---:|---:|
| FP32 reference | 77.16% | 0.67795 | — |
| INT8 weights / INT8 activations | 76.96% | 0.67915 | -0.20 pp |
| INT4 weights / INT4 activations | 64.02% | 1.25931 | -13.14 pp |

See `quantization_results.csv/json`, `calibration_statistics.csv`, `per_class_metrics.csv`, `confusion_matrix.csv/png`, and `reference_comparison.json` for the complete measured results. The confusion matrix is for the final listed candidate (INT4). Quantized artifacts are the `w8a8.pt` and `w4a4.pt` state dictionaries. The FP32 checkpoint SHA-256 is recorded in `environment_metadata.json` and the reference comparison.
