# Stage 2B layer sensitivity

Run the complete sensitivity study from `mixed_precision_fpga`:

```bash
python -m experiments.run_layer_sensitivity
```

By default the runner verifies and loads the frozen Stage 2A uniform INT8 artifact, then evaluates the reference and five isolated layer substitutions. Use `--candidate int4_conv3` (repeat the option to select several candidates), `--output artifacts/sensitivity_trial`, and `--rerun-failed` to control runs. Completed candidates are skipped when resuming; each result is flushed to disk after its evaluation, so later failures do not discard prior results.

Every candidate uses an independent Brevitas weight and activation quantizer per layer. `conv1` activation maps to the post-ReLU/max-pool-1 boundary, `conv2` to post-ReLU/max-pool-2, `conv3` and `conv4` to their post-ReLU boundaries, and `fc` activation to the quantized GAP input. The logits remain unquantized, matching Stage 2A. All activation boundaries are recalibrated candidate-wise because an upstream precision change can alter downstream activation distributions. Calibration uses the same seeded training subset and deterministic preprocessing as Stage 2A.

The generated report classifies only isolated substitutions. Default thresholds are 0.25 pp for INT4-tolerant and 1.50 pp for moderately sensitive; larger drops are highly sensitive. Both thresholds can be changed with CLI options. Results do not predict combined precision choices.
