# Stage 8: joint precision + parallelism (Artix7-50T)

32 precision assignments × folding = 1.85e+09 designs; budget LUT <= 22820, BRAM_18K <= 120. Exact joint front: 236 designs in 0.2s.
Uniform INT8 accuracy (Brevitas, Stage 8A): 76.96%.

## Best accuracy at each throughput tier

| min FPS | joint optimum | uniform INT8 | Stage 2C (conv4 INT4) |
|---:|---|---|---|
| 21 | 76.96% (p88888, 7943 LUT) | 76.96% (p88888, 7943 LUT) | 76.16% (p88848, 6872 LUT) |
| 100 | 76.96% (p88888, 9708 LUT) | 76.96% (p88888, 9708 LUT) | 76.16% (p88848, 8582 LUT) |
| 250 | 76.96% (p88888, 12056 LUT) | 76.96% (p88888, 12056 LUT) | 76.16% (p88848, 10820 LUT) |
| 500 | 76.96% (p88888, 16631 LUT) | 76.96% (p88888, 16631 LUT) | 76.16% (p88848, 15175 LUT) |
| 680 | 76.04% (p88488, 20392 LUT) | not feasible | not feasible |
| 1000 | 76.04% (p88488, 21355 LUT) | not feasible | not feasible |
| 1350 | 76.04% (p88488, 21355 LUT) | not feasible | not feasible |
| 2000 | 67.90% (p44488, 20340 LUT) | not feasible | not feasible |

## Maximum throughput at each accuracy floor

| max drop vs INT8 | joint optimum | uniform INT8 | Stage 2C (conv4 INT4) |
|---:|---|---|---|
| 0 pp | 678 FPS (p88888, 16631 LUT) | 678 FPS (p88888, 16631 LUT) | not feasible |
| 0.5 pp | 678 FPS (p88888, 16631 LUT) | 678 FPS (p88888, 16631 LUT) | not feasible |
| 1 pp | 1356 FPS (p88488, 21355 LUT) | 678 FPS (p88888, 16631 LUT) | 678 FPS (p88848, 15175 LUT) |
| 2 pp | 1356 FPS (p88488, 21355 LUT) | 678 FPS (p88888, 16631 LUT) | 678 FPS (p88848, 15175 LUT) |
| 5 pp | 1356 FPS (p88488, 21355 LUT) | 678 FPS (p88888, 16631 LUT) | 678 FPS (p88848, 15175 LUT) |

## NSGA-II vs exact joint front

| seed | evaluations | front size | exact points found | IGD | HV ratio (error–cycles) | time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 24,120 | 120 | 33 | 0.0558 | 0.997 | 2.0 |
| 1 | 24,120 | 120 | 30 | 0.0629 | 0.997 | 2.0 |
| 2 | 24,120 | 120 | 36 | 0.0688 | 0.997 | 2.0 |

NSGA-II evaluates 24,120 designs per run, i.e. 1.30e-05 of the joint space.

Accuracies are Brevitas PTQ on the 5000-image validation split (batch 128); verify selected designs on the FINN-ready QONNX model (`stage8_verify.sh`). Hardware numbers are FINN estimates.
Plots: `accuracy_vs_fps.png`, `lut_vs_fps_by_accuracy_floor.png`, `nsga2_vs_exact.png`. Folding configs: `folding/*.json`.
