# Stage 8: joint precision + parallelism (ZCU104)

32 precision assignments × folding = 1.85e+09 designs; budget LUT <= 161280, BRAM_18K <= 499, DSP <= 1382. Exact joint front: 396 designs in 0.2s.
Uniform INT8 accuracy (Brevitas, Stage 8A): 76.96%.

## Best accuracy at each throughput tier

| min FPS | joint optimum | uniform INT8 | Stage 2C (conv4 INT4) |
|---:|---|---|---|
| 21 | 76.96% (p88888, 7522 LUT) | 76.96% (p88888, 7522 LUT) | 76.16% (p88848, 6451 LUT) |
| 100 | 76.96% (p88888, 9287 LUT) | 76.96% (p88888, 9287 LUT) | 76.16% (p88848, 8161 LUT) |
| 500 | 76.96% (p88888, 16210 LUT) | 76.96% (p88888, 16210 LUT) | 76.16% (p88848, 14754 LUT) |
| 1000 | 76.96% (p88888, 25335 LUT) | 76.96% (p88888, 25335 LUT) | 76.16% (p88848, 23439 LUT) |
| 2000 | 76.96% (p88888, 43575 LUT) | 76.96% (p88888, 43575 LUT) | 76.16% (p88848, 40799 LUT) |
| 2700 | 76.96% (p88888, 43575 LUT) | 76.96% (p88888, 43575 LUT) | 76.16% (p88848, 40799 LUT) |
| 5000 | 76.96% (p88888, 79969 LUT) | 76.96% (p88888, 79969 LUT) | 76.16% (p88848, 75433 LUT) |
| 10000 | 76.96% (p88888, 152611 LUT) | 76.96% (p88888, 152611 LUT) | 76.16% (p88848, 144555 LUT) |

## Maximum throughput at each accuracy floor

| max drop vs INT8 | joint optimum | uniform INT8 | Stage 2C (conv4 INT4) |
|---:|---|---|---|
| 0 pp | 10768 FPS (p88888, 152611 LUT) | 10768 FPS (p88888, 152611 LUT) | not feasible |
| 0.5 pp | 10768 FPS (p88888, 152611 LUT) | 10768 FPS (p88888, 152611 LUT) | not feasible |
| 1 pp | 10768 FPS (p88888, 152611 LUT) | 10768 FPS (p88888, 152611 LUT) | 10768 FPS (p88848, 144555 LUT) |
| 2 pp | 10768 FPS (p88888, 152611 LUT) | 10768 FPS (p88888, 152611 LUT) | 10768 FPS (p88848, 144555 LUT) |
| 5 pp | 10768 FPS (p88888, 152611 LUT) | 10768 FPS (p88888, 152611 LUT) | 10768 FPS (p88848, 144555 LUT) |

## NSGA-II vs exact joint front

| seed | evaluations | front size | exact points found | IGD | HV ratio (error–cycles) | time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 24,120 | 120 | 7 | 0.1032 | 0.998 | 2.2 |
| 1 | 24,120 | 120 | 5 | 0.0876 | 1.000 | 2.1 |
| 2 | 24,120 | 120 | 12 | 0.0780 | 1.000 | 2.1 |

NSGA-II evaluates 24,120 designs per run, i.e. 1.30e-05 of the joint space.

Accuracies are Brevitas PTQ on the 5000-image validation split (batch 128); verify selected designs on the FINN-ready QONNX model (`stage8_verify.sh`). Hardware numbers are FINN estimates.
Plots: `accuracy_vs_fps.png`, `lut_vs_fps_by_accuracy_floor.png`, `nsga2_vs_exact.png`. Folding configs: `folding/*.json`.
