# Stage 7: hardware optimisation (simplecnn_mixed_conv4_int4_baseline, ZCU104)

Design space: 57,802,752 folding configurations; objectives ['cycles', 'LUT', 'BRAM_18K', 'DSP']; budget LUT <= 161280, BRAM_18K <= 499, DSP <= 1382.

**Exact Pareto front:** 29 designs in 0.01s; throughput 21.2 to 10768 FPS within budget.

## Selected designs

| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |
|---|---:|---:|---:|---:|---:|---|
| min_lut_ge_100fps | 113 | 28.027 | 8161 | 56 | 1 | 1×1, 4×2, 1×8, 1×2, 2×1 |
| min_lut_ge_500fps | 678 | 7.502 | 14754 | 69 | 1 | 2×3, 8×4, 4×8, 1×8, 2×1 |
| min_lut_ge_1000fps | 1356 | 4.541 | 23439 | 83 | 1 | 4×3, 8×8, 8×8, 1×16, 2×1 |
| min_lut_ge_2000fps | 2713 | 2.704 | 40799 | 99 | 1 | 8×3, 16×8, 8×16, 1×32, 2×1 |
| min_lut_ge_5000fps | 5425 | 1.556 | 75433 | 136 | 1 | 16×3, 16×16, 16×16, 1×64, 2×1 |
| min_lut_ge_10000fps | 10768 | 0.893 | 144555 | 268 | 1 | 32×3, 32×16, 8×64, 1×128, 2×1 |
| max_fps_within_budget | 10768 | 0.893 | 144555 | 268 | 1 | 32×3, 32×16, 8×64, 1×128, 2×1 |
| min_resources | 21 | 116.556 | 6451 | 53 | 1 | 1×1, 1×1, 1×1, 1×1, 2×1 |

## Exact optimum vs FINN SetFolding (emulated), same throughput

| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 21 | 6451 | 6451 | 0.0% | 53 | 53 | yes |
| 25 | 42 | 6695 | 6695 | 0.0% | 53 | 53 | yes |
| 47 | 85 | 7171 | 7164 | 0.1% | 54 | 54 | yes |
| 89 | 95 | 8111 | 8101 | 0.1% | 56 | 56 | yes |
| 105 | 113 | 8171 | 8161 | 0.1% | 56 | 56 | yes |
| 123 | 170 | 8417 | 8288 | 1.5% | 56 | 56 | yes |
| 198 | 339 | 10417 | 10399 | 0.2% | 64 | 63 | yes |
| 376 | 381 | 14547 | 14273 | 1.9% | 69 | 68 | yes |
| 441 | 678 | 14796 | 14754 | 0.3% | 69 | 69 | yes |
| 712 | 763 | 23057 | 22476 | 2.5% | 83 | 81 | yes |
| 836 | 1356 | 23554 | 23439 | 0.5% | 83 | 82 | yes |
| 1583 | 2713 | 41078 | 40799 | 0.7% | 99 | 99 | yes |
| 3000 | 3052 | 74143 | 71565 | 3.5% | 132 | 129 | yes |
| 3519 | 5335 | 76132 | 75433 | 0.9% | 136 | 136 | yes |
| 5683 | 5335 | 112229 | 75433 | 32.8% | 204 | 136 | yes |
| 6668 | 5335 | 116207 | 75433 | 35.1% | 211 | 136 | yes |

Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: 5.0% (max 35.1%).

## NSGA-II vs exact front

| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 50 | 17 | 0.0532 | 1.000 | 0.81 |
| 1 | 57 | 23 | 0.0532 | 1.000 | 0.73 |
| 2 | 50 | 23 | 0.1029 | 0.998 | 0.73 |

Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.
All numbers are FINN analytical estimates (no FIFOs, width converters or shell); validate selected designs with `stage7_validate.sh` and later with Vivado.
