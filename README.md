# FP32 Baseline CNN — FINN Mixed-Precision FPGA Pipeline (Stage 1)

> **Stage**: 1 of N — Floating-Point Baseline Training and Profiling  
> **Target hardware**: AMD ZCU104 FPGA (via FINN; not implemented in this stage)  
> **Python**: 3.10+  
> **Framework**: PyTorch + torchvision  

---

## Project Overview

This repository implements **Stage 1** of a hardware-aware mixed-precision neural-network optimization system targeting the AMD ZCU104 FPGA using FINN.

Stage 1 produces:
- A reproducible FP32 CNN trained on CIFAR-10.
- Full evaluation artifacts (accuracy, confusion matrix, per-class metrics).
- Layer-level weight and activation statistics for later quantization sensitivity analysis.
- FP32 reference outputs for comparison against quantized candidates.
- Analytical MAC estimates and software-timing benchmarks.

**No quantization, QAT, FINN hardware generation, or optimization is performed in this stage.**

---

## Project Structure

```
mixed_precision_fpga/
├── configs/
│   └── baseline.yaml        ← All hyperparameters and paths
├── data/
│   └── README.md            ← CIFAR-10 download instructions
├── models/
│   ├── cnn.py               ← SimpleCNN architecture
│   └── checkpoint.py        ← Save/load with RNG state and SHA-256
├── training/
│   ├── train.py             ← Full training loop
│   ├── engine.py            ← train_one_epoch, evaluate
│   └── scheduler.py         ← LR scheduler factory
├── evaluation/
│   ├── evaluate.py          ← Evaluation runner + artifact writers
│   ├── metrics.py           ← Top-1 acc, confusion matrix, P/R/F1
│   ├── confusion_matrix.py  ← Confusion matrix plotter
│   └── inference_benchmark.py ← Software timing benchmark
├── profiling/
│   ├── weight_stats.py      ← Per-layer weight statistics
│   ├── activation_stats.py  ← Per-layer activation statistics (hooks)
│   ├── capture_reference.py ← FP32 reference outputs + comparison utils
│   └── mac_counter.py       ← Analytical MAC estimator
├── tests/
│   ├── test_model.py        ← Shape, param, finiteness tests
│   ├── test_metrics.py      ← Metric function unit tests
│   └── test_data_split.py   ← Split size, disjoint, stratification tests
├── artifacts/               ← Generated artifacts (see README inside)
├── results/                 ← Downstream analysis outputs
├── main.py                  ← Pipeline orchestrator
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
# Create a virtual environment (Python 3.10 recommended)
python -m venv .venv
.venv\Scripts\activate   # Windows PowerShell

pip install -r requirements.txt
```

To record the exact installed versions:
```bash
pip freeze > artifacts/installed_versions.txt
```

### 2. Run unit tests (no GPU needed)

```bash
# Fast tests only (no dataset download)
cd mixed_precision_fpga
pytest -m "not slow" -v

# All tests including dataset-dependent ones
pytest -v
```

### 3. Smoke test (1 epoch, 2 batches — CI check)

```bash
cd mixed_precision_fpga
python main.py --config configs/baseline.yaml --smoke-test
```

### 4. Full training pipeline

```bash
cd mixed_precision_fpga
python main.py --config configs/baseline.yaml
```

This runs all 5 stages:
1. **Train** — 50 epochs, saves `best_model.pt` and `last_model.pt`
2. **Evaluate** — test-set evaluation (one shot)
3. **Profile** — weight stats, activation stats, MAC counts, reference outputs
4. **Benchmark** — software-timing inference benchmark
5. **Report** — `experiment_metadata.json` and `baseline_report.md`

### 5. Resume interrupted training

```bash
python main.py --config configs/baseline.yaml --resume
```

### 6. Individual stages

```bash
# Evaluate only (requires best_model.pt)
python main.py --config configs/baseline.yaml --only-evaluate

# Profile only (requires best_model.pt)
python main.py --config configs/baseline.yaml --only-profile

# Skip profiling (train + evaluate + benchmark + report)
python main.py --config configs/baseline.yaml --no-profile
```

### 7. Evaluate a specific checkpoint on val or test

```bash
python -m evaluation.evaluate \
    --config configs/baseline.yaml \
    --checkpoint artifacts/checkpoints/best_model.pt \
    --split test
```

---

## Architecture

```
Input [B, 3, 32, 32]
  └─ Conv1 (3→32, 3×3, pad=1) → ReLU → MaxPool2d(2×2)   →  [B, 32, 16, 16]
  └─ Conv2 (32→64, 3×3, pad=1) → ReLU → MaxPool2d(2×2)  →  [B, 64,  8,  8]
  └─ Conv3 (64→128, 3×3, pad=1) → ReLU                  →  [B, 128, 8,  8]
  └─ Conv4 (128→128, 1×1) → ReLU                         →  [B, 128, 8,  8]
  └─ Global Average Pooling                               →  [B, 128]
  └─ FC (128→10)                                          →  [B, 10]  (logits)
```

Layer names `conv1`, `conv2`, `conv3`, `conv4`, `fc` are stable identifiers
for subsequent quantization and hardware-mapping stages.

---

## Analytical MAC Estimates (per image)

> These are **analytical estimates** from tensor dimensions, not measured latency or FPGA resource usage.

| Layer | MACs |
|-------|------|
| Conv1 | 884,736 |
| Conv2 | 4,718,592 |
| Conv3 | 4,718,592 |
| Conv4 | 1,048,576 |
| FC    | 1,280 |
| **Total** | **11,371,776** |

---

## Configuration

All hyperparameters live in [`configs/baseline.yaml`](configs/baseline.yaml). Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `training.epochs` | 50 | Maximum training epochs |
| `training.batch_size` | 128 | Mini-batch size |
| `training.lr` | 0.001 | Initial learning rate (AdamW) |
| `training.weight_decay` | 0.0001 | L2 regularization |
| `training.scheduler` | cosine_annealing | LR schedule |
| `training.early_stopping.enabled` | true | Early stopping on val loss |
| `training.early_stopping.patience` | 10 | Epochs without improvement |
| `dataset.split_seed` | 42 | Reproducibility seed |

Override any value by editing `baseline.yaml`; no source code changes needed.

---

## Output Artifacts

After a full pipeline run, `artifacts/` contains:

| File | Description |
|------|-------------|
| `checkpoints/best_model.pt` | Best val-loss checkpoint |
| `checkpoints/last_model.pt` | Latest checkpoint (for resume) |
| `training_history.csv` | Per-epoch train/val loss, accuracy, LR |
| `baseline_metrics.json` | Val + test metrics (clearly separated) |
| `per_class_metrics.csv` | Per-class accuracy |
| `confusion_matrix.csv/.png` | Confusion matrix |
| `training_curves.png` | Loss / accuracy / LR plots |
| `weight_statistics.csv/.json` | Per-layer weight stats + histograms |
| `activation_statistics.csv` | Per-layer activation stats |
| `layer_macs.csv` | Analytical MAC estimates |
| `reference_outputs/` | FP32 layer output tensors for comparison |
| `experiment_metadata.json` | Full provenance (seed, versions, hash) |
| `inference_benchmark.json` | Software timing (NOT FPGA latency) |
| `baseline_report.md` | Human-readable summary |
| `split_manifest.json` | Exact train/val split indices |
| `resolved_config.yaml` | Exact config used for this experiment |

---

## Test-Set Policy

> The official CIFAR-10 test set (10,000 images) is evaluated **once** after checkpoint selection.
>
> It must NOT be used for:
> - Hyperparameter tuning
> - Checkpoint selection or early stopping
> - Architecture changes
> - Quantization precision selection in later stages
>
> All tuning decisions in later stages must use the **validation set**.

---

## Reproducibility

- Random seed 42 is applied to Python, NumPy, PyTorch (CPU + CUDA).
- `torch.backends.cudnn.deterministic = True` and `benchmark = False`.
- Dataset split indices are saved in `artifacts/split_manifest.json`.
- Checkpoint SHA-256 is recorded in `experiment_metadata.json`.
- A copy of the resolved configuration is saved alongside each experiment.

Minor non-determinism may remain from CUDA parallelism on some hardware.

---

## Compatibility Notes

- Python 3.10+ required.
- PyTorch 2.1–2.4 supported (see `requirements.txt`).
- CPU execution works; CUDA is auto-detected and preferred.
- Tested on Windows with PowerShell; Linux/macOS also supported.
- Brevitas is not required for the Stage 1 FP32 pipeline; it is required for the Stage 2A PTQ command below. FINN remains out of scope.

## Stage 2A — Uniform PTQ

Uniform INT8 and INT4 post-training quantization with Brevitas is implemented in `quantization/ptq.py`. Run from this directory with:

```bash
python -m quantization.ptq --baseline-config configs/baseline.yaml --config configs/quantization.yaml
```

The run reuses the frozen checkpoint and 45k/5k split, calibrates on 1,000 deterministically selected training examples, and evaluates only the existing validation split. Results and quantized state dictionaries are written to `artifacts/quantization/`. The recorded run achieved FP32 77.16%, INT8 76.96%, and INT4 64.02% validation accuracy. No test-set evaluation, retraining, QONNX, FINN, or hardware mapping is part of this stage.

## Stage 2C — Mixed precision

Run `python -m experiments.run_mixed_precision --config all` for the uniform INT8 reference and three predefined candidates. Use `--config int4_conv3`, `int4_conv4`, or `int4_conv3_conv4` for an individual run; `--resume` validates and reuses completed results, while `--force` reruns them. Stage 2C artifacts and the measured recommendation are documented in `artifacts/mixed_precision/README.md`.

## Stage 2B — Layer sensitivity

Run `python -m experiments.run_layer_sensitivity` from this directory to verify the uniform INT8 reference and evaluate each isolated single-layer INT4 substitution. Candidate selection, resume behavior, output files, and sensitivity thresholds are documented in [`experiments/README.md`](experiments/README.md); generated results go to `artifacts/sensitivity/`.

---

## License

See repository root.
