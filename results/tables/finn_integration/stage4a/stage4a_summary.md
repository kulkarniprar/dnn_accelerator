# Stage 4A Summary: FINN Environment Verification and QONNX Model Inspection

Date: 2026-11-19
Scope: read-only inspection. No training, recalibration, evaluation, FINN transformations,
synthesis, or PE/SIMD changes. Original models and earlier artifacts were not modified.
Details: environment_report.md.

## 1. Outcome
| Item | Status |
|---|---|
| FINN environment recorded (version, commit, image, libraries) | Done |
| FINN imports (finn, qonnx, onnx, brevitas) | OK |
| Vivado/Vitis | Not accessible (not needed for 4A) |
| FINN quick verification | Partially failed: 4 failed (network), 2732 passed, 16 skipped |
| Both QONNX models located, hashed, copy verified against original | Done |
| Both models loaded and inspected; graphs valid | Done |
| Layer mapping (five named layers) | Done, with ambiguous node ownership marked |
| Operator compatibility classified | Done, hardware status not claimed |
| Intermediate tensor shapes | Incomplete (not annotated in the models) |

## 2. Environment
- FINN v1.0.0-alpha, commit 38c42bf95abbdad493db0b0f5053060074698908
- Docker image: xilinx/finn:v1.0.0-alpha.xrt_202420.2.18.179_22.04-amd64-xrt (e104f52ae3d3)
- Python 3.10.12; ONNX 1.17.0; QONNX 0.4.0.post1.dev280+gf5c9819.d20261119;
  Brevitas 0.12.2.dev51+gaad4d5a2
- Vivado/Vitis: not accessible (FINN_XILINX_PATH/VERSION unset; tools not on PATH).

### Quick verification
4 failed, 2732 passed, 16 skipped, 5 xfailed, 1 xpassed (105.08 s).
All four failures are `ConnectionResetError: [Errno 104]` during downloads of pretrained
Brevitas BNN-PYNQ checkpoints (cnv_1w1a, tfc_2w2a, sfc_1w1a) from github.com. The failing
tests did not reach their export/transform logic, so those paths are not exercised by this
run. Cause of the reset is unknown. Rerun of the four tests: TODO (result / not run).
The environment verification is therefore recorded as not clean.

## 3. Models inspected
Copies of the files in ~/Downloads, byte-identical to the originals (SHA256 verified).

| | Uniform INT8 | Mixed (conv4 INT4) |
|---|---|---|
| Original path | /home/manohara/Downloads/simplecnn_int8.onnx | /home/manohara/Downloads/simplecnn_mixed_conv4_int4.onnx |
| Inspected copy | .../stage4a/inputs/simplecnn_int8.onnx | .../stage4a/inputs/simplecnn_mixed_conv4_int4.onnx |
| Size (bytes) | 451,995 | 452,061 |
| SHA256 | 663cbc0373c292f015748f1bdb2899e8b3573c6e3a893bc45d4691c6f7ed7a1e | 483414a32be7af669d6b59f2286b4f19dc11bc6b28127045becf5a47408b0dc2 |
| Opset | ai.onnx 20; qonnx.custom_op.general 2 | same |
| Input | `input` [1,3,32,32] | same |
| Output | `logits` [1,10] | same |
| Nodes / initializers | 23 / 18 | 23 / 19 |
| onnx.checker | valid | valid |

## 4. Graph structure (identical topology)
4 Conv, 4 Relu, 2 MaxPool, 1 GlobalAveragePool, 1 Flatten, 1 Gemm, 10 Quant
(qonnx.custom_op.general). Execution order:
conv1 -> relu1 -> pool1 -> quant_pool1 -> conv2 -> relu2 -> pool2 -> quant_pool2 ->
conv3 -> relu3 -> quant_conv3 -> conv4 -> relu4 -> quant_conv4 -> gap -> quant_gap ->
Flatten -> fc. Each Conv/Gemm has a weight Quant node on its weight initializer.

All 20 Quant nodes (both models): signed=1, narrow=0, rounding_mode=ROUND, zero-point 0.
Weight scales are per-output-channel (32, 64, 128, 128, 10 values); activation scales
are per-tensor scalars.

## 5. Layer mapping
Basis: preserved node names, graph order, and weight shapes.

| Layer | Weight dims | Input dims | Output dims | Weight bits (U / M) | Output act. quant bits (U / M) |
|---|---|---|---|---|---|
| conv1 | [32,3,3,3] | [1,3,32,32] | not annotated | 8 / 8 | 8 / 8 (quant_pool1) |
| conv2 | [64,32,3,3] | [1,32,16,16] | not annotated | 8 / 8 | 8 / 8 (quant_pool2) |
| conv3 | [128,64,3,3] | [1,64,8,8] | not annotated | 8 / 8 | 8 / 8 (quant_conv3) |
| conv4 | [128,128,1,1] | [1,128,8,8] | not annotated | 8 / **4** | 8 / **4** (quant_conv4) |
| fc | [10,128] | not annotated | [1,10] | 8 / 8 | none (output not quantized) |

All five weight shapes match the expected CNN definition in both models.
Each layer expands to: weight Quant + Conv/Gemm (+ Relu for conv layers).

Ambiguous mappings:
- MaxPool (pool1, pool2) and the activation Quant nodes that follow them (quant_pool1,
  quant_pool2) sit between layers and could belong to either neighbour.
- quant_conv3 and quant_conv4 follow their conv/Relu with no pool; ownership by the
  preceding conv is likely, but not established.
- Unassigned intermediate ops: gap (GlobalAveragePool), quant_gap, Flatten.
- layer_mapping.json labels conv3/conv4 post-nodes "pool/act-quant"; the label is inexact
  there since those blocks have no pool.

## 6. Differences: mixed vs uniform
- conv4 weight quantizer: 8-bit -> 4-bit (scales about 16x larger).
- quant_conv4 activation: 8-bit, scale 0.3021 -> 4-bit, scale 4.822.
- quant_gap: 8-bit in both; scale 0.0832 -> 0.0847.
- Initializers 18 vs 19: the mixed model has one extra scalar,
  /conv4/weight_quant/export_handler/Constant_1_output_0 = 4.0 (bitwidth constant).
  Nothing exists only in the uniform model. That quant_conv4 shares this constant is
  consistent with the reports but input wiring was not checked.
- No other structural or attribute differences.
- Precision check: uniform = all 8-bit. Mixed = conv4 weights and conv4 output
  activation 4-bit; everything else 8-bit. conv4's input activation (quant_conv3) is 8-bit.

## 7. Compatibility status (operator_compatibility.csv)
| Level | Status |
|---|---|
| ONNX/QONNX graph validity | Verified (onnx.checker, both models) |
| FINN/QONNX import | ModelWrapper loads both models; nothing beyond that checked |
| FINN dataflow conversion | Not yet checked (no transformations run) |
| Hardware implementation | Not yet checked (Vivado/Vitis inaccessible) |

Expected but unverified: Quant, Conv, MaxPool, GlobalAveragePool, Gemm, Relu and Flatten
will each need transformation or decomposition. No claim is made that either model is
synthesizable.

## 8. Open items
- Rerun the four network-failed quicktests, or document a persistent restriction on
  GitHub downloads (their code paths are currently not exercised).
- Skip reasons for the 16 skipped tests were not reviewed.
- Intermediate shapes missing: output dims of conv1-conv4 and input dims of fc. Shape
  inference is needed on a working copy in the next stage.
- Vivado/Vitis not accessible; no hardware-level checks possible.

## 9. Issues to resolve before hardware graph conversion
1. conv1 receives unquantized float input; an input quantization/pre-processing decision
   is needed.
2. Activation quantizers are signed despite non-negative post-ReLU inputs; the 4-bit one
   has only 8 usable levels (0..7).
3. conv4 is only partly 4-bit (4-bit weights and output activation, 8-bit input).
4. Quantizers follow MaxPool in blocks 1-2; reordering likely needed in streamlining.
5. Per-channel weight scales: handling in streamlining is unverified.
6. FC (Gemm) output is not quantized.
7. 8-bit activations imply large threshold tables (hardware risk, not a failure).
8. GlobalAveragePool and Flatten handling in FINN is unverified.
9. Missing intermediate shape annotations.
10. Resolve or document the four quicktest failures.
11. Obtain Vivado/Vitis (with matching FINN_XILINX_VERSION) before any synthesis stage.
