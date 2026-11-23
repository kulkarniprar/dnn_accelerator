# Stage 4B build summary: simplecnn_mixed_conv4_int4

Build dir: `/home/manohara/Projects/dnn_accelerator/artifacts/finn_integration/stage4b/build/simplecnn_mixed_conv4_int4_baseline`

## HW node histogram

- FMPadding_rtl: 3
- ConvolutionInputGenerator_rtl: 5
- MVAU_hls: 4
- Pool_hls: 2
- GlobalAccPool_hls: 1
- Thresholding_rtl: 1
- MVAU_rtl: 1
- ElementwiseMul_hls: 1
- ElementwiseAdd_hls: 1

## Layer -> MVAU mapping

| layer | MVAU | MW | MH | in | w | out | PE | SIMD | thresholds | cycles | ok |
|---|---|---:|---:|---|---|---|---:|---:|---|---:|---|
| conv1 | MVAU_hls_0 | 27 | 32 | INT8 | INT8 | UINT7 | 1 | 1 | True | 884736 | yes |
| conv2 | MVAU_hls_1 | 288 | 64 | UINT7 | INT8 | UINT7 | 1 | 1 | True | 4718592 | yes |
| conv3 | MVAU_hls_2 | 576 | 128 | UINT7 | INT8 | UINT7 | 1 | 1 | True | 4718592 | yes |
| conv4 | MVAU_hls_3 | 128 | 128 | UINT7 | INT4 | UINT3 | 1 | 1 | True | 1048576 | yes |
| fc | MVAU_rtl_0 | 128 | 10 | UINT7 | INT8 | INT20 | 1 | 1 | False | 1280 | yes |

## Network estimate

```
{
  "critical_path_cycles": 11396713,
  "max_cycles": 4718592,
  "max_cycles_node_name": "MVAU_hls_1",
  "estimated_throughput_fps": 21.192762586805557,
  "estimated_latency_ns": 113967130.0
}
```

## Total resource estimate

```
{
  "BRAM_18K": 53.0,
  "LUT": 7011.0,
  "URAM": 0.0,
  "DSP": 1.0
}
```

## Numerical trace vs patched QONNX (golden samples)

| step | executed | max abs diff | argmax agree |
|---|---|---:|---:|
| step_qonnx_to_finn | yes | 1.91e-06 | 8/8 |
| step_tidy_up | yes | 1.91e-06 | 8/8 |
| step_streamline | yes | 1.07e-06 | 8/8 |
| step_cnn_gap_to_hw | yes | 1.07e-06 | 8/8 |
| step_convert_to_hw | yes | 1.07e-06 | 8/8 |
| step_check_hw_coverage | yes | 1.07e-06 | 8/8 |
| step_create_dataflow_partition | yes | 1.07e-06 | 8/8 |
| step_specialize_layers | yes | 1.07e-06 | 8/8 |
| step_minimize_bit_width | yes | 1.07e-06 | 8/8 |
| step_generate_estimate_reports | yes | 1.07e-06 | 8/8 |
