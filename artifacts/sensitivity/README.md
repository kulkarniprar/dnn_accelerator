# Layer-wise quantization sensitivity

Validation split: 5000 examples. Test data was not loaded. Reference INT8 accuracy: 76.96%.

Classification thresholds: tolerant ≤ 0.25 pp drop; moderate ≤ 1.50 pp; otherwise highly sensitive.
These labels apply only to isolated layer substitutions and do not predict combined mixed precision.

| Layer | Candidate accuracy | Drop vs INT8 (pp) | Classification |
|---|---:|---:|---|
| conv1 | 63.68% | 13.28 | Highly sensitive |
| conv2 | 71.04% | 5.92 | Highly sensitive |
| conv3 | 76.04% | 0.92 | Moderately sensitive |
| conv4 | 76.16% | 0.80 | Moderately sensitive |
| fc | 73.22% | 3.74 | Highly sensitive |

Candidate-specific calibration was recomputed at every activation boundary. Layer-output errors compare dequantized real-valued boundary tensors against the INT8 reference. See `quantization_diagnostics.csv` for weight scales, granularity, saturation, activation ranges, scales, clipping and zero fractions.
