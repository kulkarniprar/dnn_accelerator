# Stage 7: hardware optimisation (simplecnn_int8_Pynq-Z2_baseline, Pynq-Z2)

Design space: 57,802,752 folding configurations; objectives ['cycles', 'LUT', 'BRAM_18K']; budget LUT <= 37240, BRAM_18K <= 224.

**Exact Pareto front:** 21 designs in 0.01s; throughput 21.2 to 1356 FPS within budget.

## Selected designs

| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |
|---|---:|---:|---:|---:|---:|---|
| min_lut_ge_100fps | 113 | 27.633 | 9715 | 60 | 0 | 1×1, 4×2, 1×8, 1×2, 1×1 |
| min_lut_ge_500fps | 678 | 6.573 | 16647 | 73 | 0 | 2×3, 4×8, 4×8, 1×8, 1×1 |
| min_lut_ge_1000fps | 1356 | 3.467 | 25812 | 87 | 0 | 4×3, 8×8, 8×8, 1×16, 1×1 |
| max_fps_within_budget | 1356 | 3.467 | 25812 | 87 | 0 | 4×3, 8×8, 8×8, 1×16, 1×1 |
| min_resources | 21 | 116.562 | 7943 | 57 | 0 | 1×1, 1×1, 1×1, 1×1, 1×1 |

## Exact optimum vs FINN SetFolding (emulated), same throughput

| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | 21 | 7943 | 7943 | 0.0% | 57 | 57 | yes |
| 24 | 42 | 8187 | 8187 | 0.0% | 57 | 57 | yes |
| 45 | 85 | 8663 | 8663 | 0.0% | 58 | 58 | yes |
| 94 | 95 | 9610 | 9600 | 0.1% | 60 | 60 | yes |
| 105 | 113 | 9725 | 9715 | 0.1% | 60 | 60 | yes |
| 117 | 170 | 9971 | 9849 | 1.2% | 60 | 60 | yes |
| 179 | 191 | 11850 | 11720 | 1.1% | 68 | 67 | yes |
| 199 | 339 | 12081 | 12063 | 0.1% | 68 | 67 | yes |
| 339 | 381 | 16246 | 15960 | 1.8% | 73 | 72 | yes |
| 420 | 678 | 16715 | 16647 | 0.4% | 73 | 73 | yes |
| 715 | 763 | 25046 | 24409 | 2.5% | 87 | 85 | yes |
| 796 | 1356 | 26007 | 25812 | 0.7% | 87 | 86 | yes |

Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: 0.7% (max 2.5%).

## NSGA-II vs exact front

| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 21 | 21 | 0.0000 | 1.000 | 0.97 |
| 1 | 22 | 20 | 0.0000 | 1.000 | 1.08 |
| 2 | 16 | 15 | 0.1874 | 0.994 | 1.13 |

Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.
All numbers are FINN analytical estimates (no FIFOs, width converters or shell); validate selected designs with `stage7_validate.sh` and later with Vivado.
