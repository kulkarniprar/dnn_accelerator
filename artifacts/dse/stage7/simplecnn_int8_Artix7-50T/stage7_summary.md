# Stage 7: hardware optimisation (simplecnn_int8_Artix7-50T_baseline, Artix7-50T)

Design space: 57,802,752 folding configurations; objectives ['cycles', 'LUT', 'BRAM_18K']; budget LUT <= 22820, BRAM_18K <= 120.

**Exact Pareto front:** 15 designs in 0.01s; throughput 21.2 to 678 FPS within budget.

## Selected designs

| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |
|---|---:|---:|---:|---:|---:|---|
| min_lut_ge_100fps | 113 | 28.034 | 9708 | 60 | 0 | 1×1, 4×2, 1×8, 1×2, 1×1 |
| min_lut_ge_250fps | 339 | 13.242 | 12056 | 68 | 0 | 1×3, 4×4, 2×8, 1×4, 1×1 |
| min_lut_ge_500fps | 678 | 7.508 | 16631 | 73 | 0 | 2×3, 8×4, 4×8, 1×8, 1×1 |
| max_fps_within_budget | 678 | 7.508 | 16631 | 73 | 0 | 2×3, 8×4, 4×8, 1×8, 1×1 |
| min_resources | 21 | 116.562 | 7943 | 57 | 0 | 1×1, 1×1, 1×1, 1×1, 1×1 |

## Exact optimum vs FINN SetFolding (emulated), same throughput

| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 21 | 7943 | 7943 | 0.0% | 57 | 57 | yes |
| 23 | 42 | 8187 | 8187 | 0.0% | 57 | 57 | yes |
| 43 | 85 | 8663 | 8656 | 0.1% | 58 | 58 | yes |
| 88 | 95 | 9603 | 9593 | 0.1% | 60 | 60 | yes |
| 96 | 113 | 9718 | 9708 | 0.1% | 60 | 60 | yes |
| 115 | 170 | 9964 | 9835 | 1.3% | 60 | 60 | yes |
| 179 | 191 | 11843 | 11706 | 1.2% | 68 | 67 | yes |
| 195 | 339 | 12074 | 12056 | 0.1% | 68 | 67 | yes |
| 364 | 381 | 16204 | 15930 | 1.7% | 73 | 72 | yes |
| 398 | 678 | 16673 | 16631 | 0.3% | 73 | 73 | yes |

Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: 0.5% (max 1.7%).

## NSGA-II vs exact front

| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 15 | 0.0000 | 1.000 | 0.81 |
| 1 | 16 | 15 | 0.0000 | 1.000 | 0.78 |
| 2 | 16 | 15 | 0.0000 | 1.000 | 0.79 |

Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.
All numbers are FINN analytical estimates (no FIFOs, width converters or host interface); validate selected designs with `stage7_validate.sh` and later with Vivado.
