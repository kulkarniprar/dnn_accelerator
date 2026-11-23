# Stage 4B — FINN dataflow conversion: summary

**Status: COMPLETE** (run of 2026-11-23, log `logs/run_stage4b_20261123T045417.log`)
Project commit 85035b4 · FINN 38c42bf (v1.0.0-alpha container) · estimate-only build, no Vivado
Target board for estimates: ZCU104 (xczu7ev), 100 MHz (10 ns)

## 1. What was done

The first conversion attempt (`attempt1_phase_e/`) stopped at `ConvertQuantActToMultiThreshold`.
The exported QONNX graphs were patched so FINN could convert them (`hw/stage4b/patch_for_finn.py`):

| Step | Change | Effect on numbers |
|---|---|---|
| T1 | Relu → MaxPool → Quant reordered to Relu → Quant → MaxPool (blocks 1–2) | Exact: Quant is monotone, so Quant(max x) = max(Quant x) |
| T2 | Every activation Quant with an input provably ≥ 0 (quant_pool1, quant_pool2, quant_conv3, quant_conv4, quant_gap): signed b-bit → unsigned (b−1)-bit, same scale, separate bit-width constant | Exact: a signed quantiser on a non-negative input only uses codes 0…2^(b−1)−1 |
| T3 | Graph input = INT8 code of the normalised image, followed by Mul(s), s = 0.016744 | Approximate: the only lossy step |

Precision after patching: activations UINT7 (INT8 model); quant_conv4 UINT3 in the mixed model;
weights unchanged (INT8, conv4 INT4 in the mixed model).

## 2. Numerical validation (CIFAR-10 frozen validation split, 5000 images, batch size 1, QONNX execution)

| Model | Original QONNX | Patched, exact (T1+T2) | Patched, FINN-ready (T1+T2+T3) | Δ | McNemar (b / c, p) |
|---|---:|---:|---:|---:|---|
| Uniform INT8 | 76.96 % | 76.96 % (max logit Δ 0.0) | **77.10 %** | +0.14 pp | 20 / 27, p = 0.38 (n.s.) |
| Mixed (conv4 INT4) | 76.16 % | 76.16 % (max logit Δ 0.0) | **76.54 %** | +0.38 pp | 30 / 49, p = 0.042 |

b = original right, patched wrong; c = original wrong, patched right.

- T1 + T2 are bit-exact on all 5000 images for both models (0 prediction changes).
- Input quantisation (T3) changes 62 (INT8) and 99 (mixed) predictions in both directions and does not reduce accuracy.
  For the mixed model the small gain is nominally significant (p = 0.042). It is best read as "no loss":
  the flips come from conv4's 3-bit activation rounding the other way after small input changes, and
  raising the input to 9 or 10 bits barely reduced the logit error (synthetic test).
- **Reference accuracies for all later hardware comparisons: 77.10 % (INT8) and 76.54 % (mixed)**, i.e.
  the FINN-ready models, not the original QONNX models.

## 3. FINN build

All 10 steps succeeded for both models:
qonnx_to_finn → tidy_up → streamline → cnn_gap_to_hw (custom) → convert_to_hw → check_hw_coverage (custom)
→ create_dataflow_partition → specialize_layers → minimize_bit_width → generate_estimate_reports.

- One contiguous dataflow partition (positions 1–19). Only the input Transpose (NCHW→NHWC) stays in software.
- The final FC scale and bias also run in hardware (ElementwiseMul_hls, ElementwiseAdd_hls).
- Numerical trace vs the patched QONNX model (8 golden samples): max |Δ| ≤ 1.9e-6 and 8/8 argmax
  agreement after every step. For specialised HLS/RTL nodes this checks the generic FINN op semantics
  (python); bit-true cppsim/rtlsim checks need Vivado/Vitis.

### Hardware graph (both models)

| Node type | Count | Role |
|---|---:|---|
| FMPadding_rtl | 3 | zero padding for conv1–3 |
| ConvolutionInputGenerator_rtl | 5 | sliding windows: 3 for conv1–3, 2 for the max-pool layers |
| MVAU_hls | 4 | conv1–conv4 with fused thresholds (activation) |
| MVAU_rtl | 1 | fc (no activation) |
| Pool_hls | 2 | 2×2 max pooling |
| GlobalAccPool_hls | 1 | global average pooling (sum; 1/64 folded into thresholds) |
| Thresholding_rtl | 1 | quant_gap |
| ElementwiseMul_hls / ElementwiseAdd_hls | 1 / 1 | fc output scale and bias |

### Layer → MVAU mapping (baseline folding PE = SIMD = 1)

| Layer | MVAU | MW × MH | Input | Weights | Output | Cycles |
|---|---|---|---|---|---|---:|
| conv1 | MVAU_hls_0 | 27 × 32 | INT8 | INT8 | UINT7 | 884,736 |
| conv2 | MVAU_hls_1 | 288 × 64 | UINT7 | INT8 | UINT7 | **4,718,592** |
| conv3 | MVAU_hls_2 | 576 × 128 | UINT7 | INT8 | UINT7 | **4,718,592** |
| conv4 | MVAU_hls_3 | 128 × 128 | UINT7 | INT8 (mixed: INT4) | UINT7 (mixed: UINT3) | 1,048,576 |
| fc | MVAU_rtl_0 | 128 × 10 | UINT7 | INT8 | INT20 | 1,280 |

Cycles = MW · MH · output pixels / (PE · SIMD), e.g. conv2: 288 · 64 · 16 · 16 = 4,718,592.

### Estimates (FINN analytical, ZCU104 at 100 MHz)

| Model | LUT | BRAM_18K | DSP | URAM | Throughput | Latency | Bottleneck |
|---|---:|---:|---:|---:|---:|---:|---|
| Uniform INT8 | 8,082 | 57 | 1 | 0 | 21.2 FPS | 114.0 ms | conv2 = conv3 |
| Mixed (conv4 INT4) | 7,011 (−13.3 %) | 53 (−7.0 %) | 1 | 0 | 21.2 FPS | 114.0 ms | conv2 = conv3 |

Device utilisation of the INT8 baseline (datasheet capacities):
ZCU104 ≈ 3.5 % LUT, 9.1 % BRAM_18K; PYNQ-Z2 ≈ 15.2 % LUT, 20.4 % BRAM_18K.

## 4. Findings that matter for Stages 5–8

1. **Precision buys resources, parallelism buys speed.** At equal folding, conv4 INT4 saves 13 % LUT and
   7 % BRAM but leaves throughput unchanged: cycles depend only on MW · MH · pixels / (PE · SIMD).
   The joint optimizer (Stage 8) should turn the resources freed by lower precision into more PE/SIMD.
2. **conv2 and conv3 are equal bottlenecks** (4.72 M cycles each). Any speed-up needs both parallelised
   together. conv1 (0.88 M) and conv4 (1.05 M) follow; fc is negligible.
3. **Large headroom.** The fully folded design uses about 3.5 % of the ZCU104's LUTs, so the search space is
   limited mainly by legal PE/SIMD values (divisors of MH and MW, SIMD tied to the SWG input channels), not by
   resources. On the PYNQ-Z2 the resource budget binds much sooner.
4. **DSP = 1.** FINN's estimate maps the narrow multiplications to LUTs. Real synthesis may differ;
   verify in the first Vivado build.
5. The Stage 2 sensitivity results used signed activations after ReLU, so "INT4" activations had only 3
   effective bits. That likely overstates INT4 sensitivity (see README §6).

## 5. Artifacts

| Path (under `artifacts/finn_integration/stage4b/`) | Content |
|---|---|
| `patched/*_patch_report.json` | every graph edit with before/after values |
| `patched/*_validation.json` | accuracy, logit differences, McNemar test |
| `build/<model>_baseline/stage4b_step_log.json` | per-step op histograms |
| `build/<model>_baseline/hw_coverage.json` | dataflow coverage check |
| `build/<model>_baseline/report/` | FINN estimate reports (per-layer resources, cycles, network performance) |
| `build/<model>_baseline/stage4b_analysis/` | HW node table, layer mapping, legal folding space, numerical trace |
| `attempt1_phase_e/` | first (failed) conversion attempt, kept as evidence |

Scripts: `hw/stage4b/` (patch_for_finn.py, validate_patch.py, build_dataflow.py, analyze_build.py, run_stage4b.sh).
