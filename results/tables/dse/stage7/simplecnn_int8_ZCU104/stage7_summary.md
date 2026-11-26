# Stage 7: hardware optimisation (simplecnn_int8_baseline, ZCU104)

Design space: 57,802,752 folding configurations; objectives ['cycles', 'LUT', 'BRAM_18K', 'DSP']; budget LUT <= 161280, BRAM_18K <= 499, DSP <= 1382.

**Exact Pareto front:** 29 designs in 0.01s; throughput 21.2 to 10768 FPS within budget.

## Selected designs

| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |
|---|---:|---:|---:|---:|---:|---|
| min_lut_ge_100fps | 113 | 28.027 | 9287 | 60 | 1 | 1×1, 4×2, 1×8, 1×2, 2×1 |
| min_lut_ge_500fps | 678 | 7.502 | 16210 | 73 | 1 | 2×3, 8×4, 4×8, 1×8, 2×1 |
| min_lut_ge_1000fps | 1356 | 4.541 | 25335 | 87 | 1 | 4×3, 8×8, 8×8, 1×16, 2×1 |
| min_lut_ge_2000fps | 2713 | 2.704 | 43575 | 103 | 1 | 8×3, 16×8, 8×16, 1×32, 2×1 |
| min_lut_ge_5000fps | 5425 | 1.556 | 79969 | 143 | 1 | 16×3, 16×16, 16×16, 1×64, 2×1 |
| min_lut_ge_10000fps | 10768 | 0.893 | 152611 | 282 | 1 | 32×3, 32×16, 8×64, 1×128, 2×1 |
| max_fps_within_budget | 10768 | 0.893 | 152611 | 282 | 1 | 32×3, 32×16, 8×64, 1×128, 2×1 |
| min_resources | 21 | 116.556 | 7522 | 57 | 1 | 1×1, 1×1, 1×1, 1×1, 2×1 |

## Exact optimum vs FINN SetFolding (emulated), same throughput

| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 21 | 7522 | 7522 | 0.0% | 57 | 57 | yes |
| 25 | 42 | 7766 | 7766 | 0.0% | 57 | 57 | yes |
| 47 | 85 | 8242 | 8235 | 0.1% | 58 | 58 | yes |
| 89 | 95 | 9182 | 9172 | 0.1% | 60 | 60 | yes |
| 105 | 113 | 9297 | 9287 | 0.1% | 60 | 60 | yes |
| 123 | 170 | 9543 | 9414 | 1.4% | 60 | 60 | yes |
| 198 | 339 | 11653 | 11635 | 0.2% | 68 | 67 | yes |
| 376 | 381 | 15783 | 15509 | 1.7% | 73 | 72 | yes |
| 441 | 678 | 16252 | 16210 | 0.3% | 73 | 73 | yes |
| 712 | 763 | 24513 | 23932 | 2.4% | 87 | 85 | yes |
| 836 | 1356 | 25450 | 25335 | 0.5% | 87 | 86 | yes |
| 1583 | 2713 | 43854 | 43575 | 0.6% | 103 | 103 | yes |
| 3000 | 3052 | 76919 | 74341 | 3.4% | 136 | 133 | yes |
| 3519 | 5335 | 80668 | 79969 | 0.9% | 143 | 143 | yes |
| 5683 | 5335 | 116765 | 79969 | 31.5% | 211 | 143 | yes |
| 6668 | 5335 | 124263 | 79969 | 35.6% | 225 | 143 | yes |

Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: 4.9% (max 35.6%).

## NSGA-II vs exact front

| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 56 | 26 | 0.0521 | 1.000 | 0.87 |
| 1 | 55 | 23 | 0.0521 | 1.000 | 0.75 |
| 2 | 54 | 25 | 0.0521 | 1.000 | 0.73 |

Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.
All numbers are FINN analytical estimates (no FIFOs, width converters or shell); validate selected designs with `stage7_validate.sh` and later with Vivado.
