# Stage 7: hardware optimisation (simplecnn_mixed_conv4_int4_baseline, ZCU104)

Design space: 57,802,752 folding configurations; objectives ['cycles', 'LUT', 'BRAM_18K', 'DSP']; budget LUT <= 161280, BRAM_18K <= 499, DSP <= 1382.

**Exact Pareto front:** 29 designs in 0.01s; throughput 21.2 to 10768 FPS within budget.

## Selected designs

| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |
|---|---:|---:|---:|---:|---:|---|
| min_lut_ge_100fps | 113 | 27.633 | 8168 | 56 | 1 | 1×1, 4×2, 1×8, 1×2, 1×1 |
| min_lut_ge_500fps | 678 | 6.573 | 14770 | 69 | 1 | 2×3, 4×8, 4×8, 1×8, 1×1 |
| min_lut_ge_1000fps | 1356 | 3.467 | 23495 | 83 | 1 | 4×3, 8×8, 8×8, 1×16, 1×1 |
| min_lut_ge_2000fps | 2713 | 1.857 | 40851 | 99 | 1 | 8×3, 8×16, 8×16, 1×32, 1×1 |
| min_lut_ge_5000fps | 5425 | 1.069 | 75573 | 136 | 1 | 16×3, 16×16, 16×16, 1×64, 1×1 |
| min_lut_ge_10000fps | 10768 | 0.653 | 144695 | 268 | 1 | 32×3, 32×16, 8×64, 1×128, 1×1 |
| max_fps_within_budget | 10768 | 0.653 | 144695 | 268 | 1 | 32×3, 32×16, 8×64, 1×128, 1×1 |
| min_resources | 21 | 116.562 | 6451 | 53 | 1 | 1×1, 1×1, 1×1, 1×1, 1×1 |

## Exact optimum vs FINN SetFolding (emulated), same throughput

| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 21 | 6451 | 6451 | 0.0% | 53 | 53 | yes |
| 25 | 42 | 6695 | 6695 | 0.0% | 53 | 53 | yes |
| 47 | 85 | 7171 | 7171 | 0.0% | 54 | 54 | yes |
| 89 | 95 | 8118 | 8108 | 0.1% | 56 | 56 | yes |
| 105 | 113 | 8178 | 8168 | 0.1% | 56 | 56 | yes |
| 123 | 170 | 8424 | 8302 | 1.4% | 56 | 56 | yes |
| 198 | 339 | 10424 | 10406 | 0.2% | 64 | 63 | yes |
| 376 | 381 | 14589 | 14303 | 2.0% | 69 | 68 | yes |
| 441 | 678 | 14838 | 14770 | 0.5% | 69 | 69 | yes |
| 712 | 763 | 23169 | 22532 | 2.7% | 83 | 81 | yes |
| 836 | 1356 | 23682 | 23495 | 0.8% | 83 | 82 | yes |
| 1583 | 2713 | 41263 | 40851 | 1.0% | 99 | 99 | yes |
| 3000 | 3052 | 74363 | 71719 | 3.6% | 132 | 129 | yes |
| 3519 | 5335 | 76544 | 75573 | 1.3% | 136 | 136 | yes |
| 5683 | 5335 | 112641 | 75573 | 32.9% | 204 | 136 | yes |
| 6668 | 5335 | 117131 | 75573 | 35.5% | 211 | 136 | yes |

Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: 5.1% (max 35.5%).

## NSGA-II vs exact front

| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 28 | 26 | 0.0531 | 1.000 | 0.96 |
| 1 | 29 | 17 | 0.0532 | 1.000 | 0.9 |
| 2 | 29 | 26 | 0.0531 | 1.000 | 0.83 |

Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.
All numbers are FINN analytical estimates (no FIFOs, width converters or shell); validate selected designs with `stage7_validate.sh` and later with Vivado.
