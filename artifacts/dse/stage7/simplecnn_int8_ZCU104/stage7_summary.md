# Stage 7: hardware optimisation (simplecnn_int8_baseline, ZCU104)

Design space: 57,802,752 folding configurations; objectives ['cycles', 'LUT', 'BRAM_18K', 'DSP']; budget LUT <= 161280, BRAM_18K <= 499, DSP <= 1382.

**Exact Pareto front:** 29 designs in 0.02s; throughput 21.2 to 10768 FPS within budget.

## Selected designs

| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |
|---|---:|---:|---:|---:|---:|---|
| min_lut_ge_100fps | 113 | 27.633 | 9294 | 60 | 1 | 1×1, 4×2, 1×8, 1×2, 1×1 |
| min_lut_ge_500fps | 678 | 6.573 | 16226 | 73 | 1 | 2×3, 4×8, 4×8, 1×8, 1×1 |
| min_lut_ge_1000fps | 1356 | 3.467 | 25391 | 87 | 1 | 4×3, 8×8, 8×8, 1×16, 1×1 |
| min_lut_ge_2000fps | 2713 | 1.857 | 43627 | 103 | 1 | 8×3, 8×16, 8×16, 1×32, 1×1 |
| min_lut_ge_5000fps | 5425 | 1.069 | 80109 | 143 | 1 | 16×3, 16×16, 16×16, 1×64, 1×1 |
| min_lut_ge_10000fps | 10768 | 0.653 | 152751 | 282 | 1 | 32×3, 32×16, 8×64, 1×128, 1×1 |
| max_fps_within_budget | 10768 | 0.653 | 152751 | 282 | 1 | 32×3, 32×16, 8×64, 1×128, 1×1 |
| min_resources | 21 | 116.562 | 7522 | 57 | 1 | 1×1, 1×1, 1×1, 1×1, 1×1 |

## Exact optimum vs FINN SetFolding (emulated), same throughput

| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 21 | 7522 | 7522 | 0.0% | 57 | 57 | yes |
| 25 | 42 | 7766 | 7766 | 0.0% | 57 | 57 | yes |
| 47 | 85 | 8242 | 8242 | 0.0% | 58 | 58 | yes |
| 89 | 95 | 9189 | 9179 | 0.1% | 60 | 60 | yes |
| 105 | 113 | 9304 | 9294 | 0.1% | 60 | 60 | yes |
| 123 | 170 | 9550 | 9428 | 1.3% | 60 | 60 | yes |
| 198 | 339 | 11660 | 11642 | 0.2% | 68 | 67 | yes |
| 376 | 381 | 15825 | 15539 | 1.8% | 73 | 72 | yes |
| 441 | 678 | 16294 | 16226 | 0.4% | 73 | 73 | yes |
| 712 | 763 | 24625 | 23988 | 2.6% | 87 | 85 | yes |
| 836 | 1356 | 25586 | 25391 | 0.8% | 87 | 86 | yes |
| 1583 | 2713 | 44079 | 43627 | 1.0% | 103 | 103 | yes |
| 3000 | 3052 | 77179 | 74495 | 3.5% | 136 | 133 | yes |
| 3519 | 5335 | 81216 | 80109 | 1.4% | 143 | 143 | yes |
| 5683 | 5335 | 117313 | 80109 | 31.7% | 211 | 143 | yes |
| 6668 | 5335 | 125579 | 80109 | 36.2% | 225 | 143 | yes |

Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: 5.1% (max 36.2%).

## NSGA-II vs exact front

| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 27 | 22 | 0.0521 | 1.000 | 1.19 |
| 1 | 28 | 24 | 0.0521 | 1.000 | 1.23 |
| 2 | 28 | 25 | 0.0521 | 1.000 | 1.27 |

Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.
All numbers are FINN analytical estimates (no FIFOs, width converters or shell); validate selected designs with `stage7_validate.sh` and later with Vivado.
