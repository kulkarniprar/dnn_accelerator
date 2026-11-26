# Artifacts

This directory contains all training and profiling output artifacts.

Do NOT commit large binary files (`.pt` checkpoints, `.png` plots with embedded pixel data) to source control. Only commit CSVs, JSONs, and the report markdown.

## Contents after a full pipeline run

| File / Directory | Description |
|---|---|
| `checkpoints/best_model.pt` | Best validation-loss checkpoint |
| `checkpoints/last_model.pt` | Final training checkpoint |
| `training_history.csv` | Per-epoch metrics |
| `baseline_metrics.json` | Final val + test metrics |
| `per_class_metrics.csv` | Per-class accuracy |
| `confusion_matrix.csv` | Confusion matrix (raw counts) |
| `confusion_matrix.png` | Confusion matrix plot |
| `training_curves.png` | Loss, accuracy, LR curves |
| `weight_statistics.csv` | Per-layer weight stats |
| `weight_statistics.json` | Full weight stats with histograms |
| `activation_statistics.csv` | Per-layer activation stats |
| `layer_macs.csv` | Analytical MAC estimates |
| `reference_outputs/` | FP32 reference output tensors |
| `experiment_metadata.json` | Full provenance record |
| `inference_benchmark.json` | Software timing stats |
| `baseline_report.md` | Human-readable summary |
| `split_manifest.json` | Train/val split indices |
| `resolved_config.yaml` | Exact config used for this run |
