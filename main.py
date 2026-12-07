"""
main.py
=======
Top-level orchestrator for the FP32 baseline training and profiling pipeline.

Stages (controlled by CLI flags)
---------------------------------
1. train     — Train the CNN and save best/last checkpoints.
2. evaluate  — Evaluate best checkpoint on the test set.
3. profile   — Collect weight, activation, MAC, and reference stats.
4. benchmark — Run inference timing benchmark.
5. report    — Assemble baseline_report.md and experiment_metadata.json.

Run all stages (typical usage):
    python main.py --config configs/baseline.yaml

Smoke test (CI):
    python main.py --config configs/baseline.yaml --smoke-test

Resume interrupted training:
    python main.py --config configs/baseline.yaml --resume --no-profile

Individual stages:
    python main.py --config configs/baseline.yaml --only-evaluate
    python main.py --config configs/baseline.yaml --only-profile
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

import torch
import yaml

# ---------------------------------------------------------------------------
# Windows UTF-8 fix: reconfigure stdout/stderr to avoid UnicodeEncodeError
# from Unicode characters (e.g. em-dashes, arrows) in log messages.
# ---------------------------------------------------------------------------
import platform as _platform
if _platform.system() == "Windows":
    import io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_paths(cfg: dict, base: Path) -> None:
    """Resolve relative paths in cfg['paths'] against *base* (in-place)."""
    for key, val in cfg.get("paths", {}).items():
        if isinstance(val, str) and not Path(val).is_absolute():
            cfg["paths"][key] = str((base / val).resolve())
    # Also resolve dataset root
    ds = cfg.get("dataset", {})
    if "root" in ds and not Path(ds["root"]).is_absolute():
        ds["root"] = str((base / ds["root"]).resolve())
    if "split_manifest" in ds and not Path(ds["split_manifest"]).is_absolute():
        ds["split_manifest"] = str((base / ds["split_manifest"]).resolve())


# ---------------------------------------------------------------------------
# Software version metadata
# ---------------------------------------------------------------------------

def collect_software_versions() -> dict:
    import torchvision
    import numpy as np
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        versions["cuda_version"] = torch.version.cuda  # type: ignore[attr-defined]
        versions["cudnn_version"] = str(torch.backends.cudnn.version())
        versions["gpu_name"] = torch.cuda.get_device_name(0)
    return versions


def checkpoint_sha256(path: str | Path) -> str:
    """SHA-256 hash of a file (for provenance tracking)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Stage: Train
# ---------------------------------------------------------------------------

def stage_train(cfg: dict, resume: bool, smoke_test: bool) -> dict:
    from training.train import train
    log.info("=" * 60)
    log.info("STAGE 1: Training")
    log.info("=" * 60)
    return train(cfg, resume=resume, smoke_test=smoke_test)


# ---------------------------------------------------------------------------
# Stage: Evaluate
# ---------------------------------------------------------------------------

def stage_evaluate(cfg: dict) -> dict:
    import torch.nn as nn
    from models.cnn import build_model
    from models.checkpoint import load_weights_only
    from training.train import build_datasets, build_dataloaders
    from evaluation.evaluate import (
        run_evaluation, save_per_class_csv, save_confusion_matrix_csv, plot_training_curves
    )
    from evaluation.confusion_matrix import plot_confusion_matrix

    log.info("=" * 60)
    log.info("STAGE 2: Evaluation (test set — one shot)")
    log.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    ckpt_path = cfg["paths"]["best_model"]
    load_weights_only(ckpt_path, model, device=device)

    _, val_ds, test_ds, _ = build_datasets(cfg)
    _, val_loader, test_loader = build_dataloaders(cfg, None, val_ds, test_ds)

    criterion = nn.CrossEntropyLoss()

    # Validation metrics (for reference, do NOT use to change anything)
    val_metrics = run_evaluation(model, val_loader, criterion, device, desc="Val (reference)")

    # Test metrics (final, one-shot)
    test_metrics = run_evaluation(model, test_loader, criterion, device, desc="Test (final)")

    log.info(
        "Val  — acc=%.4f  loss=%.5f  macro_f1=%.4f",
        val_metrics["accuracy"], val_metrics["loss"], val_metrics["macro_f1"],
    )
    log.info(
        "Test — acc=%.4f  loss=%.5f  macro_f1=%.4f",
        test_metrics["accuracy"], test_metrics["loss"], test_metrics["macro_f1"],
    )

    paths = cfg["paths"]

    # Save artifacts
    save_per_class_csv(test_metrics["per_class_accuracy"], paths["per_class_metrics"])
    save_confusion_matrix_csv(test_metrics["confusion_matrix"], paths["confusion_matrix_csv"])
    plot_confusion_matrix(test_metrics["confusion_matrix"], save_path=paths["confusion_matrix_png"])

    # Training curves (from history CSV)
    history_csv = Path(paths["training_history"])
    if history_csv.exists():
        plot_training_curves(history_csv, paths["training_curves_png"])

    # baseline_metrics.json
    baseline_metrics = {
        "validation": {
            "accuracy": val_metrics["accuracy"],
            "loss": val_metrics["loss"],
            "macro_precision": val_metrics["macro_precision"],
            "macro_recall": val_metrics["macro_recall"],
            "macro_f1": val_metrics["macro_f1"],
            "note": "Validation metrics — used only for checkpoint selection (not tuning)",
        },
        "test": {
            "accuracy": test_metrics["accuracy"],
            "loss": test_metrics["loss"],
            "macro_precision": test_metrics["macro_precision"],
            "macro_recall": test_metrics["macro_recall"],
            "macro_f1": test_metrics["macro_f1"],
            "note": "Official test set metrics — evaluated once after checkpoint selection",
        },
    }
    with open(paths["baseline_metrics"], "w", encoding="utf-8") as f:
        json.dump(baseline_metrics, f, indent=2)
    log.info("Baseline metrics saved -> %s", paths["baseline_metrics"])

    return {
        "val_metrics": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in val_metrics.items() if k != "confusion_matrix"},
        "test_metrics": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in test_metrics.items() if k != "confusion_matrix"},
    }


# ---------------------------------------------------------------------------
# Stage: Profile
# ---------------------------------------------------------------------------

def stage_profile(cfg: dict) -> dict:
    import torch.nn as nn
    from models.cnn import build_model
    from models.checkpoint import load_weights_only
    from training.train import build_datasets, build_dataloaders
    from profiling.weight_stats import collect_weight_stats, save_weight_stats_csv, save_weight_stats_json
    from profiling.activation_stats import collect_activation_stats, save_activation_stats_csv
    from profiling.mac_counter import count_macs, save_mac_csv
    from profiling.capture_reference import capture_reference_outputs

    log.info("=" * 60)
    log.info("STAGE 3: Profiling")
    log.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    ckpt_path = cfg["paths"]["best_model"]
    load_weights_only(ckpt_path, model, device=device)
    model.eval()

    paths = cfg["paths"]
    prof_cfg = cfg.get("profiling", {})
    n_bins = int(prof_cfg.get("histogram_bins", 64))

    # Weight stats
    log.info("Collecting weight statistics …")
    weight_stats = collect_weight_stats(model, n_bins=n_bins)
    save_weight_stats_csv(weight_stats, paths["weight_statistics_csv"])
    save_weight_stats_json(
        weight_stats,
        str(paths["weight_statistics_csv"]).replace(".csv", ".json")
    )

    # Activation stats (calibration subset)
    log.info("Collecting activation statistics …")
    _, val_ds, _, _ = build_datasets(cfg)
    calib_cfg = dict(cfg["training"])
    calib_cfg["batch_size"] = int(prof_cfg.get("calibration_batch_size", 128))
    calib_cfg["num_workers"] = cfg["training"].get("num_workers", 4)
    calib_cfg["pin_memory"] = cfg["training"].get("pin_memory", True)

    from torch.utils.data import DataLoader
    _num_workers = 0 if platform.system() == "Windows" else int(cfg["training"].get("num_workers", 4))
    calib_loader = DataLoader(
        val_ds,
        batch_size=int(prof_cfg.get("calibration_batch_size", 128)),
        shuffle=False,
        num_workers=_num_workers,
    )
    act_stats = collect_activation_stats(
        model, calib_loader, device,
        max_samples=int(prof_cfg.get("calibration_samples", 1000)),
        n_bins=n_bins,
        calibration_set_id="val_subset_first_1000",
    )
    save_activation_stats_csv(act_stats, paths["activation_statistics_csv"])

    # MAC counts
    log.info("Computing analytical MAC estimates …")
    model_cfg = cfg.get("model", {})
    mac_data = count_macs(
        model, device,
        in_channels=int(model_cfg.get("in_channels", 3)),
        img_size=int(model_cfg.get("img_size", 32)),
    )
    save_mac_csv(mac_data, paths["layer_macs_csv"])

    # Reference output capture
    log.info("Capturing reference outputs …")
    ref_loader = DataLoader(
        val_ds,
        batch_size=int(prof_cfg.get("reference_batch_size", 64)),
        shuffle=False,
        num_workers=_num_workers,
    )
    ref_manifest = capture_reference_outputs(
        model, ref_loader, device,
        output_dir=paths["reference_outputs_dir"],
        max_images=int(prof_cfg.get("reference_samples", 256)),
    )

    return {
        "n_weight_layers": len(weight_stats),
        "n_act_layers": len(act_stats),
        "total_macs": sum(r["macs_per_image"] for r in mac_data),
        "reference_manifest": ref_manifest,
    }


# ---------------------------------------------------------------------------
# Stage: Benchmark
# ---------------------------------------------------------------------------

def stage_benchmark(cfg: dict) -> dict:
    import torch.nn as nn
    from models.cnn import build_model
    from models.checkpoint import load_weights_only
    from training.train import build_datasets, build_dataloaders
    from evaluation.inference_benchmark import run_benchmark, save_benchmark
    from torch.utils.data import DataLoader

    log.info("=" * 60)
    log.info("STAGE 4: Inference Benchmark (software timing only)")
    log.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    ckpt_path = cfg["paths"]["best_model"]
    load_weights_only(ckpt_path, model, device=device)

    bench_cfg = cfg.get("benchmark", {})
    _, val_ds, _, _ = build_datasets(cfg)
    _bench_workers = 0 if platform.system() == "Windows" else cfg["training"].get("num_workers", 4)
    bench_loader = DataLoader(
        val_ds,
        batch_size=int(bench_cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=_bench_workers,
    )

    results = run_benchmark(
        model, bench_loader, device,
        warmup_iterations=int(bench_cfg.get("warmup_iterations", 20)),
        benchmark_iterations=int(bench_cfg.get("benchmark_iterations", 100)),
    )
    save_benchmark(results, cfg["paths"]["inference_benchmark"])
    return results


# ---------------------------------------------------------------------------
# Stage: Experiment metadata + baseline report
# ---------------------------------------------------------------------------

def stage_report(cfg: dict, training_result: dict, eval_result: dict, profile_result: dict) -> None:
    log.info("=" * 60)
    log.info("STAGE 5: Experiment metadata & baseline report")
    log.info("=" * 60)

    paths = cfg["paths"]
    from models.cnn import build_model
    device = torch.device("cpu")
    model = build_model(cfg)
    total_params = model.count_parameters(False)
    trainable_params = model.count_parameters(True)

    # Checkpoint hash
    best_ckpt = Path(paths["best_model"])
    ckpt_hash = checkpoint_sha256(best_ckpt) if best_ckpt.exists() else "not found"

    # CUDA memory peak
    peak_mem = None
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)

    metadata = {
        "experiment_name": "fp32_baseline_cifar10",
        "stage": "Stage 1 — FP32 Baseline",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": int(cfg["training"]["seed"]),
        "dataset": {
            "name": "CIFAR-10",
            "train_size": cfg["dataset"]["train_size"],
            "val_size": cfg["dataset"]["val_size"],
            "test_size": cfg["dataset"]["test_size"],
            "split_seed": cfg["dataset"]["split_seed"],
        },
        "model": {
            "name": "SimpleCNN",
            "total_params": total_params,
            "trainable_params": trainable_params,
        },
        "training": {
            "best_val_loss": training_result.get("best_val_loss"),
            "total_duration_s": training_result.get("total_duration_s"),
            "peak_cuda_memory_mb": peak_mem,
        },
        "evaluation": eval_result,
        "checkpoint": {
            "best_model_path": str(paths["best_model"]),
            "sha256": ckpt_hash,
        },
        "software": collect_software_versions(),
        "config": cfg,
    }

    with open(paths["experiment_metadata"], "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    log.info("Experiment metadata saved -> %s", paths["experiment_metadata"])

    # ---- baseline_report.md ----
    test_acc = eval_result.get("test_metrics", {}).get("accuracy", "N/A")
    test_f1  = eval_result.get("test_metrics", {}).get("macro_f1", "N/A")
    val_acc  = eval_result.get("val_metrics", {}).get("accuracy", "N/A")
    n_epochs = len(training_result.get("history", []))

    if isinstance(test_acc, float):
        test_acc_str = f"{test_acc*100:.2f}%"
        test_f1_str  = f"{test_f1:.4f}"
        val_acc_str  = f"{val_acc*100:.2f}%"
    else:
        test_acc_str = str(test_acc)
        test_f1_str  = str(test_f1)
        val_acc_str  = str(val_acc)

    report = f"""# FP32 Baseline CNN — Baseline Report

> **Stage 1 of the FINN Mixed-Precision FPGA Optimization Pipeline**
> Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}

## Model Architecture

| Component | Details |
|-----------|---------|
| Name | SimpleCNN |
| Input | RGB 32x32 |
| Layers | Conv1(32) -> Pool -> Conv2(64) -> Pool -> Conv3(128) -> Conv4(128,1x1) -> GAP -> FC(10) |
| Total Parameters | {total_params:,} |
| Trainable Parameters | {trainable_params:,} |

## Evaluation Results

| Split | Accuracy | Macro F1 |
|-------|----------|----------|
| Validation | {val_acc_str} | — |
| **Test (final, one-shot)** | **{test_acc_str}** | **{test_f1_str}** |

> > WARNING: The test set was evaluated **once** after checkpoint selection.
> It must not be used to tune hyperparameters, precision settings, or architecture choices in subsequent stages.

## Training

- Optimizer: AdamW  (lr={cfg["training"]["lr"]}, weight_decay={cfg["training"]["weight_decay"]})
- Scheduler: CosineAnnealingLR  (T_max={cfg["training"]["epochs"]}, eta_min={cfg["training"]["eta_min"]})
- Epochs completed: {n_epochs}
- Best validation loss: {training_result.get("best_val_loss", "N/A"):.6f}
- Total training time: {training_result.get("total_duration_s", 0):.1f}s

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
3. QONNX export and FINN hardware generation targeting the EDGE Artix-7 (XC7A50T).
4. Resource usage and performance evaluation on FPGA.
"""

    report_path = Path(paths["baseline_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    log.info("Baseline report saved -> %s", report_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FP32 Baseline CNN Pipeline for FINN Mixed-Precision FPGA Optimization"
    )
    p.add_argument("--config", default="configs/baseline.yaml", help="Path to YAML config file")
    p.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    p.add_argument("--smoke-test", action="store_true",
                   help="Quick sanity check: 1 epoch, 2 batches")
    p.add_argument("--no-train", action="store_true", help="Skip training stage")
    p.add_argument("--no-evaluate", action="store_true", help="Skip evaluation stage")
    p.add_argument("--no-profile", action="store_true", help="Skip profiling stage")
    p.add_argument("--no-benchmark", action="store_true", help="Skip benchmark stage")
    p.add_argument("--only-evaluate", action="store_true", help="Run only evaluation stage")
    p.add_argument("--only-profile", action="store_true", help="Run only profiling stage")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (_HERE / cfg_path).resolve()

    cfg = load_yaml(cfg_path)
    resolve_paths(cfg, _HERE)

    # Save a copy of the resolved config alongside artifacts
    art_dir = Path(cfg["paths"]["artifacts_dir"])
    art_dir.mkdir(parents=True, exist_ok=True)
    with open(art_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    only_eval = args.only_evaluate
    only_prof = args.only_profile

    training_result: dict = {"history": [], "best_val_loss": float("inf"), "total_duration_s": 0}
    eval_result: dict = {}
    profile_result: dict = {}

    # Stage 1: Train
    if not args.no_train and not only_eval and not only_prof:
        training_result = stage_train(cfg, resume=args.resume, smoke_test=args.smoke_test)

    # Stage 2: Evaluate
    if not args.no_evaluate and not only_prof:
        best_ckpt = Path(cfg["paths"]["best_model"])
        if best_ckpt.exists():
            eval_result = stage_evaluate(cfg)
        else:
            log.warning("Best checkpoint not found; skipping evaluation.")

    # Stage 3: Profile
    if not args.no_profile and not only_eval:
        best_ckpt = Path(cfg["paths"]["best_model"])
        if best_ckpt.exists():
            profile_result = stage_profile(cfg)
        else:
            log.warning("Best checkpoint not found; skipping profiling.")

    # Stage 4: Benchmark
    if not args.no_benchmark and not only_eval and not only_prof:
        best_ckpt = Path(cfg["paths"]["best_model"])
        if best_ckpt.exists():
            stage_benchmark(cfg)
        else:
            log.warning("Best checkpoint not found; skipping benchmark.")

    # Stage 5: Report
    if not only_eval and not only_prof:
        stage_report(cfg, training_result, eval_result, profile_result)

    log.info("Pipeline complete.")


if __name__ == "__main__":
    main()
