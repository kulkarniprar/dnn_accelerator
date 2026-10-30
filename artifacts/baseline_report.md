# FP32 Baseline CNN — Baseline Report

> **Stage 1 of the FINN Mixed-Precision FPGA Optimization Pipeline**
> Generated: 2026-10-28 19:41:42

## Model Architecture

| Component | Details |
|-----------|---------|
| Name | SimpleCNN |
| Input | RGB 32x32 |
| Layers | Conv1(32) -> Pool -> Conv2(64) -> Pool -> Conv3(128) -> Conv4(128,1x1) -> GAP -> FC(10) |
| Total Parameters | 110,698 |
| Trainable Parameters | 110,698 |

## Evaluation Results

| Split | Accuracy | Macro F1 |
|-------|----------|----------|
| Validation | 77.16% | — |
| **Test (final, one-shot)** | **76.46%** | **0.7624** |

> > WARNING: The test set was evaluated **once** after checkpoint selection.
> It must not be used to tune hyperparameters, precision settings, or architecture choices in subsequent stages.

## Training

- Optimizer: AdamW  (lr=0.001, weight_decay=0.0001)
- Scheduler: CosineAnnealingLR  (T_max=50, eta_min=0.0)
- Epochs completed: 50
- Best validation loss: 0.677954
- Total training time: 9565.3s

## Analytical MAC Estimates (per image)

| Layer | MACs | Note |
|-------|------|------|
| Conv1 | 884,736 | analytical estimate |
| Conv2 | 4,718,592 | analytical estimate |
| Conv3 | 4,718,592 | analytical estimate |
| Conv4 | 1,048,576 | analytical estimate |
| FC    | 1,280 | analytical estimate |

> These are analytical estimates from tensor dimensions. They are **not** measured latency, FPGA resource usage, or FINN compilation results.

## Artifacts

| File | Description |
|------|-------------|
| `best_model.pt` | Best validation-loss checkpoint |
| `last_model.pt` | Final checkpoint (for resuming) |
| `training_history.csv` | Per-epoch loss, accuracy, LR |
| `baseline_metrics.json` | Val and test metrics (distinguished) |
| `per_class_metrics.csv` | Per-class accuracy |
| `confusion_matrix.csv` / `.png` | Confusion matrix |
| `training_curves.png` | Loss, accuracy, LR plots |
| `weight_statistics.csv` | Per-layer weight stats |
| `activation_statistics.csv` | Per-layer activation stats |
| `layer_macs.csv` | Analytical MAC counts |
| `reference_outputs/` | FP32 layer output tensors |
| `experiment_metadata.json` | Full provenance record |
| `inference_benchmark.json` | Software timing (not FPGA) |

## Limitations

- This stage implements FP32 training only. No quantization, QAT, or FINN hardware generation is performed.
- Software timing in `inference_benchmark.json` is not FPGA latency and should not be compared to FINN results.
- Activation statistics are measured at Conv/Linear outputs before ReLU; they will change after quantization.
- The FP32 model is not directly synthesizable on FPGA; subsequent stages handle QONNX export and FINN build.

## Next Steps (not implemented in this stage)

1. Brevitas PTQ / QAT for each precision candidate.
2. Layer sensitivity analysis (using `reference_outputs/` for comparison).
3. QONNX export and FINN hardware generation targeting ZCU104.
4. Resource usage and performance evaluation on FPGA.
