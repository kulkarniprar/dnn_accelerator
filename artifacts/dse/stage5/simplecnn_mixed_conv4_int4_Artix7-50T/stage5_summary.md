# Stage 5: hardware graph analysis (simplecnn_mixed_conv4_int4_Artix7-50T_baseline, Artix7-50T)

Evaluator vs builder report: **MATCH** (totals evaluator {'LUT': 7432.0, 'BRAM_18K': 53.0, 'URAM': 0.0, 'DSP': 0.0}, report {'BRAM_18K': 53.0, 'LUT': 7432.0, 'URAM': 0.0, 'DSP': 0.0})

## Blocks (baseline folding)

| block | MVAU | MW×MH | Cin | nodes | cycles | share | LUT | BRAM_18K | DSP | legal PE | legal SIMD | configs |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---:|
| conv1 | MVAU_hls_0 | 27×32 | 3 | FMPadding, ConvolutionInputGenerator, MVAU, ConvolutionInputGenerator, Pool | 884,736 | 19% | 1522 | 1 | 0 | [1, 2, 4, 8, 16, 32] | [1, 3] | 12 |
| conv2 | MVAU_hls_1 | 288×64 | 32 | FMPadding, ConvolutionInputGenerator, MVAU, ConvolutionInputGenerator, Pool | 4,718,592 | 100% | 1918 | 9 | 0 | [1, 2, 4, 8, 16, 32, 64] | [1, 2, 4, 8, 16, 32] | 42 |
| conv3 | MVAU_hls_2 | 576×128 | 64 | FMPadding, ConvolutionInputGenerator, MVAU | 4,718,592 | 100% | 1172 | 36 | 0 | [1, 2, 4, 8, 16, 32, 64, 128] | [1, 2, 4, 8, 16, 32, 64] | 56 |
| conv4 | MVAU_hls_3 | 128×128 | 128 | MVAU, GlobalAccPool, Thresholding | 1,048,576 | 22% | 2399 | 4 | 0 | [1, 2, 4, 8, 16, 32, 64, 128] | [1, 2, 4, 8, 16, 32, 64, 128] | 64 |
| fc | MVAU_hls_4 | 128×10 | 128 | MVAU, ElementwiseMul, ElementwiseAdd | 1,280 | 0% | 421 | 3 | 0 | [1, 2, 5, 10] | [1, 2, 4, 8, 16, 32, 64, 128] | 32 |

- Throughput 21.2 FPS at 100 MHz; bottleneck conv2.
- Totals: LUT 7432 (22.8%), BRAM_18K 53 (35.3%), URAM 0, DSP 0 (0.0%) of Artix7-50T.
- Design space: 57,802,752 folding configurations (product of per-block counts).
- Upper bound with maximum folding on every MVAU: 10851 FPS (ignoring resources and non-MVAU nodes).
- Unassigned nodes: none
