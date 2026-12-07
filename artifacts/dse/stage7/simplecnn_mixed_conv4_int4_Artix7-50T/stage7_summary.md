# Stage 7: hardware optimisation (simplecnn_mixed_conv4_int4_Artix7-50T_baseline, Artix7-50T)

Design space: 57,802,752 folding configurations; objectives ['cycles', 'LUT', 'BRAM_18K']; budget LUT <= 22820, BRAM_18K <= 120.

**Exact Pareto front:** 15 designs in 0.01s; throughput 21.2 to 678 FPS within budget.

## Selected designs

| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |
|---|---:|---:|---:|---:|---:|---|
| min_lut_ge_100fps | 113 | 28.034 | 8582 | 56 | 0 | 1×1, 4×2, 1×8, 1×2, 1×1 |
| min_lut_ge_250fps | 339 | 13.242 | 10820 | 64 | 0 | 1×3, 4×4, 2×8, 1×4, 1×1 |
| min_lut_ge_500fps | 678 | 7.508 | 15175 | 69 | 0 | 2×3, 8×4, 4×8, 1×8, 1×1 |
| max_fps_within_budget | 678 | 7.508 | 15175 | 69 | 0 | 2×3, 8×4, 4×8, 1×8, 1×1 |
| min_resources | 21 | 116.562 | 6872 | 53 | 0 | 1×1, 1×1, 1×1, 1×1, 1×1 |

## Exact optimum vs FINN SetFolding (emulated), same throughput

| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 21 | 6872 | 6872 | 0.0% | 53 | 53 | yes |
| 23 | 42 | 7116 | 7116 | 0.0% | 53 | 53 | yes |
| 43 | 85 | 7592 | 7585 | 0.1% | 54 | 54 | yes |
| 88 | 95 | 8532 | 8522 | 0.1% | 56 | 56 | yes |
| 96 | 113 | 8592 | 8582 | 0.1% | 56 | 56 | yes |
| 115 | 170 | 8838 | 8709 | 1.5% | 56 | 56 | yes |
| 179 | 191 | 10717 | 10580 | 1.3% | 64 | 63 | yes |
| 195 | 339 | 10838 | 10820 | 0.2% | 64 | 63 | yes |
| 364 | 381 | 14968 | 14694 | 1.8% | 69 | 68 | yes |
| 398 | 678 | 15217 | 15175 | 0.3% | 69 | 69 | yes |

Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: 0.5% (max 1.8%).

## NSGA-II vs exact front

| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 14 | 0.0001 | 1.000 | 0.93 |
| 1 | 16 | 15 | 0.0000 | 1.000 | 0.81 |
| 2 | 16 | 15 | 0.0000 | 1.000 | 0.92 |

Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.
All numbers are FINN analytical estimates (no FIFOs, width converters or host interface); validate selected designs with `stage7_validate.sh` and later with Vivado.
