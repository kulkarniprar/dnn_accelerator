# Stage 2C runner

`run_mixed_precision.py` evaluates exactly the four configurations in `configs/mixed_precision.yaml` using the existing Brevitas `QuantCNN`, pretrained FP32 checkpoint, Stage 2A INT8 model state, and frozen split manifest. It recalibrates all activation boundaries for each mixed candidate on the same seeded 1,000 training examples. It never constructs the test split.

Run from `mixed_precision_fpga`:

```powershell
python -m experiments.run_mixed_precision --config all
python -m experiments.run_mixed_precision --config int4_conv3
python -m experiments.run_mixed_precision --config all --resume
```

Use `--output-dir`, `--seed`, `--accuracy-drop-threshold`, and `--force` as needed. Completed results are cached by effective configuration and checkpoint hashes. Stale cache entries are rejected; `--resume` recomputes stale entries, and `--force` reruns valid completed entries while archiving their prior result.

The accuracy delta is `candidate accuracy percent - INT8 reference accuracy percent`, in percentage points. The default acceptance threshold is 1.00 pp. Recommendation is based on validation accuracy and the number of reduced layers. Combined accuracy interaction is reported as a descriptive comparison with the sum of isolated deltas, not as a causal inference.
