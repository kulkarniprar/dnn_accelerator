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

## Hardware stages (after the pipeline in the main README)

| Directory | Description |
|---|---|
| `finn_integration/stage4b/` | patched FINN-ready models, golden files, estimate builds for the XC7A50T (`build/<model>_Artix7-50T_baseline/`) |
| `dse/` | Stages 5-7 for the XC7A50T: block reports, configuration spaces, Pareto fronts, selected foldings |
| `stage8/` | Stage 8: precision assignments (`models/`, `patched/`, `accuracy.json`), FINN tables and joint optimum per board (`config_space/`, `joint_Artix7-50T/`) |
| `hw_builds/artix7/` | board builds: `src/` (FINN estimate builds), `<design>/` (FINN IP, `vivado/` bitstream and reports), `logs/` |
| `figures/` | collected plots and per-design hardware figures (`hw/viz/make_visuals.sh`) |

