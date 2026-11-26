# Stage 7: hardware optimisation (simplecnn_mixed_conv4_int4_Pynq-Z2_baseline, Pynq-Z2)

Design space: 57,802,752 folding configurations; objectives ['cycles', 'LUT', 'BRAM_18K']; budget LUT <= 37240, BRAM_18K <= 224.

**Exact Pareto front:** 21 designs in 0.01s; throughput 21.2 to 1356 FPS within budget.

## Selected designs

| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |
|---|---:|---:|---:|---:|---:|---|
| min_lut_ge_100fps | 113 | 28.034 | 8582 | 56 | 0 | 1×1, 4×2, 1×8, 1×2, 1×1 |
| min_lut_ge_500fps | 678 | 7.508 | 15175 | 69 | 0 | 2×3, 8×4, 4×8, 1×8, 1×1 |
| min_lut_ge_1000fps | 1356 | 4.547 | 23860 | 83 | 0 | 4×3, 8×8, 8×8, 1×16, 1×1 |
| max_fps_within_budget | 1356 | 4.547 | 23860 | 83 | 0 | 4×3, 8×8, 8×8, 1×16, 1×1 |
| min_resources | 21 | 116.562 | 6872 | 53 | 0 | 1×1, 1×1, 1×1, 1×1, 1×1 |

## Exact optimum vs FINN SetFolding (emulated), same throughput

| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 21 | 6872 | 6872 | 0.0% | 53 | 53 | yes |
| 24 | 42 | 7116 | 7116 | 0.0% | 53 | 53 | yes |
| 45 | 85 | 7592 | 7585 | 0.1% | 54 | 54 | yes |
| 94 | 95 | 8532 | 8522 | 0.1% | 56 | 56 | yes |
| 105 | 113 | 8592 | 8582 | 0.1% | 56 | 56 | yes |
| 117 | 170 | 8838 | 8709 | 1.5% | 56 | 56 | yes |
| 179 | 191 | 10717 | 10580 | 1.3% | 64 | 63 | yes |
| 199 | 339 | 10838 | 10820 | 0.2% | 64 | 63 | yes |
| 339 | 381 | 14968 | 14694 | 1.8% | 69 | 68 | yes |
| 420 | 678 | 15217 | 15175 | 0.3% | 69 | 69 | yes |
| 715 | 763 | 23478 | 22897 | 2.5% | 83 | 81 | yes |
| 796 | 1356 | 23975 | 23860 | 0.5% | 83 | 82 | yes |

Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: 0.7% (max 2.5%).

## NSGA-II vs exact front

| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 22 | 20 | 0.0000 | 1.000 | 0.84 |
| 1 | 22 | 21 | 0.0000 | 1.000 | 0.8 |
| 2 | 22 | 20 | 0.0000 | 1.000 | 0.91 |

Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.
All numbers are FINN analytical estimates (no FIFOs, width converters or shell); validate selected designs with `stage7_validate.sh` and later with Vivado.
