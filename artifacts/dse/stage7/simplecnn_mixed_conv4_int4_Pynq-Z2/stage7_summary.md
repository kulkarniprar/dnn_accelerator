# Stage 7: hardware optimisation (simplecnn_mixed_conv4_int4_Pynq-Z2_baseline, Pynq-Z2)

Design space: 57,802,752 folding configurations; objectives ['cycles', 'LUT', 'BRAM_18K']; budget LUT <= 37240, BRAM_18K <= 224.

**Exact Pareto front:** 21 designs in 0.01s; throughput 21.2 to 1356 FPS within budget.

## Selected designs

| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |
|---|---:|---:|---:|---:|---:|---|
| min_lut_ge_100fps | 113 | 27.633 | 8589 | 56 | 0 | 1×1, 4×2, 1×8, 1×2, 1×1 |
| min_lut_ge_500fps | 678 | 6.573 | 15191 | 69 | 0 | 2×3, 4×8, 4×8, 1×8, 1×1 |
| min_lut_ge_1000fps | 1356 | 3.467 | 23916 | 83 | 0 | 4×3, 8×8, 8×8, 1×16, 1×1 |
| max_fps_within_budget | 1356 | 3.467 | 23916 | 83 | 0 | 4×3, 8×8, 8×8, 1×16, 1×1 |
| min_resources | 21 | 116.562 | 6872 | 53 | 0 | 1×1, 1×1, 1×1, 1×1, 1×1 |

## Exact optimum vs FINN SetFolding (emulated), same throughput

| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 21 | 6872 | 6872 | 0.0% | 53 | 53 | yes |
| 24 | 42 | 7116 | 7116 | 0.0% | 53 | 53 | yes |
| 45 | 85 | 7592 | 7592 | 0.0% | 54 | 54 | yes |
| 94 | 95 | 8539 | 8529 | 0.1% | 56 | 56 | yes |
| 105 | 113 | 8599 | 8589 | 0.1% | 56 | 56 | yes |
| 117 | 170 | 8845 | 8723 | 1.4% | 56 | 56 | yes |
| 179 | 191 | 10724 | 10594 | 1.2% | 64 | 63 | yes |
| 199 | 339 | 10845 | 10827 | 0.2% | 64 | 63 | yes |
| 339 | 381 | 15010 | 14724 | 1.9% | 69 | 68 | yes |
| 420 | 678 | 15259 | 15191 | 0.4% | 69 | 69 | yes |
| 715 | 763 | 23590 | 22953 | 2.7% | 83 | 81 | yes |
| 796 | 1356 | 24103 | 23916 | 0.8% | 83 | 82 | yes |

Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: 0.7% (max 2.7%).

## NSGA-II vs exact front

| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 21 | 21 | 0.0000 | 1.000 | 0.99 |
| 1 | 22 | 21 | 0.0000 | 1.000 | 1.12 |
| 2 | 22 | 18 | 0.0001 | 1.000 | 0.93 |

Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.
All numbers are FINN analytical estimates (no FIFOs, width converters or shell); validate selected designs with `stage7_validate.sh` and later with Vivado.
