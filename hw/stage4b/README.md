# Stage 4B kit: FINN dataflow conversion for SimpleCNN

## 1. Why your Stage 4B run stopped

`phase_e_convert.py` failed at `ConvertQuantActToMultiThreshold` with:

> FINN only supports unsigned and non-narrow Quant nodes for Relu activations.

The diagnosis covers four problems: the one that stopped you, and three that would stop you later.

| # | Problem in the exported QONNX | Where | Effect |
|---|---|---|---|
| P1 | Relu followed by a **signed** Quant | quant_conv3, quant_conv4 | The current error |
| P2 | Relu → MaxPool → Quant | blocks 1–2 | No FINN handler absorbs that Relu, so a float Relu with no hardware version would be left in the graph |
| P3 | conv1 gets a float input | graph input | An MVAU needs integer inputs |
| P4 | All 10 Quant nodes share the same bit-width constants (`/conv1/.../Constant_2_output_0` = 8.0; in the mixed model `/conv4/.../Constant_1_output_0` = 4.0 is shared by the conv4 weights and the quant_conv4 activation) | all | Editing a constant in place would also change the **weight** bit widths |

## 2. The fix (graph patch, no retraining)

| Step | Change | Numerical effect |
|---|---|---|
| T1 | Relu→MaxPool→Quant becomes Relu→Quant→MaxPool | **Exact.** Quant is monotone, so Quant(max x) = max(Quant x) |
| T2 | Each Quant whose input is provably ≥ 0 (after a ReLU, or after GlobalAveragePool of unsigned values, as for `quant_gap`): signed b-bit becomes **unsigned (b−1)-bit**, same scale, with its own new bit-width constant | **Exact.** The input is ≥ 0, so the signed quantizer could only ever output 0…2^(b−1)−1 |
| T3 | The graph input becomes an INT8 code `q = clip(round(x_norm/s), −128, 127)`, followed by `Mul(s)`, with s = 2.1159/127 = 0.016744 | **Approximate.** The only lossy step. Zero padding stays exact |

Result (first real run, 500 images): T1+T2 bit-exact on both models; INT8 −0.2 pp, mixed −0.8 pp (13 flips, net −4, not significant).
INT8 model activations become UINT7 (127 thresholds per channel instead of 255). In the mixed model, quant_conv4 becomes UINT3 (7 thresholds).

**Already tested here** on your two ONNX files using qonnx execution: T1+T2 give identical logits (max |diff| = 0.0) on both models. T3 changed 2/300 (INT8) and 7/300 (mixed) predictions on random-noise images, which is a worst case. Your run on the real validation split gives the actual figure.

## 3. What to run

### 3.0 Directory layout (one-time, see `migrate_layout.sh`)
FINN stays at `~/accelerator/finn`. Everything else lives in the project, and the project is
mounted into the FINN container **at its own path**:
```
~/Projects/dnn_accelerator/
├── hw/                                  code that runs inside the FINN container
│   ├── finn_shell.sh                    starts FINN docker with the project mounted
│   ├── stage4a/                         inspect_qonnx.py, build_outputs.py
│   └── stage4b/                         this kit (+ legacy/phase_e_convert.py)
├── artifacts/
│   ├── finn_export/exported_models/     canonical QONNX models (Stage 3, already in git, SHA256-checked)
│   └── finn_integration/
│       ├── PATHS.md                     old /artifacts/... paths -> new paths
│       ├── stage4a/                     4A reports
│       └── stage4b/
│           ├── attempt1_phase_e/        the failed first attempt (evidence)
│           ├── patched/                 4B.1-4B.2 outputs
│           ├── build/<model>_Artix7-50T_baseline/  4B.3-4B.4 outputs
│           └── logs/
└── data/cifar10/cifar-10-batches-py/    already there from Stage 1
```

### 3.1 Run (inside the FINN container)
```bash
bash ~/Projects/dnn_accelerator/hw/finn_shell.sh        # host: opens the FINN container
# inside the container:
cd ~/Projects/dnn_accelerator
LIMIT=500 bash hw/stage4b/run_stage4b.sh                # quick pass, about 2 min
bash hw/stage4b/run_stage4b.sh                          # full 5000-image validation
TARGET_FPS=1000 bash hw/stage4b/run_stage4b.sh          # optional: SetFolding build too
```
For each model it runs the four sub-stages in order. You can also run them individually:

| Sub-stage | Script | Output (under artifacts/finn_integration/stage4b/) |
|---|---|---|
| 4B.1 patch | `patch_for_finn.py` | `patched/<m>_finn_exact.onnx`, `<m>_finn_ready.onnx`, `<m>_patch_report.json` |
| 4B.2 validate | `validate_patch.py` | `patched/<m>_validation.json`, golden `.npy` files |
| 4B.3 FINN build | `build_dataflow.py` | `build/<m>_Artix7-50T_baseline/` (intermediate models, `report/`, `stage4b_step_log.json`, `hw_coverage.json`) |
| 4B.4 analysis | `analyze_build.py` | `build/<m>_Artix7-50T_baseline/stage4b_analysis/` (summary, HW nodes, layer mapping, folding space, numerical trace) |

No step needs Vivado or Vitis. This is an *estimate-only* FINN build, which stops after `step_generate_estimate_reports`.
The target part is the XC7A50T of the EDGE Artix-7 board (`BOARD=Artix7-50T`, the default). The bitstream flow for the board starts from these builds' `step_specialize_layers` model (`hw/stage9/build_artix.sh`).
Git keeps every JSON/CSV/MD report. Regenerable `.onnx` and `.npy` files under `stage4b/` are ignored.

## 4. Acceptance criteria for Stage 4B

| Gate | Pass condition | Expected |
|---|---|---|
| G1 | `exact_vs_original.max_abs_logit_diff` ≤ 1e-5, 0 prediction changes | 0.0 / 0 |
| G2 | `ready_accuracy_drop_pp` ≤ 0.30, or not statistically significant (McNemar p ≥ 0.05) and ≤ 0.60 | Small. Reference QONNX accuracy: 76.96% (INT8), 76.16% (mixed) |
| G3 | Every builder step is OK in `stage4b_step_log.json` | |
| G4 | `hw_coverage.json` → `non_hw_inside_dataflow: []`, giving a single dataflow partition | head: maybe a Transpose; tail: Mul/Add (FC scale + bias) run in software |
| G5 | `layer_to_hw.csv`: 5 MVAUs, MW/MH = conv1 27×32, conv2 288×64, conv3 576×128, conv4 128×128, fc 128×10 | all `match = yes` |
| G6 | `numerical_trace.json`: argmax agrees on all golden samples for every executed step | |

Expected HW graph, roughly: FMPadding + ConvInpGen + MVAU(+thresholds) for conv1–3; StreamingMaxPool after conv1 and conv2; MVAU for conv4 (1×1, possibly without a ConvInpGen); GlobalAccPool + Thresholding (quant_gap); MVAU without thresholds for fc. Weight types are INT8, except conv4 in the mixed model, which is INT4.

## 5. If something fails

The step log records the operator histogram before and after each step, plus the full traceback. Quick guide:

| Fails at | Likely cause | Next move |
|---|---|---|
| `patch_for_finn.py` assertion | Graph differs from the Stage 4A inspection | Compare `*_patch_report.json` with the Stage 4A report |
| G2 fails | Input quantization causes rounding flips in later coarse quantizers (mainly the 3-bit `quant_conv4` in the mixed model) | Check `mcnemar` in the validation JSON. More input bits (`INPUT_BITS=9`) barely helps: tested, 8→10 bits cut the error by only about 13% |
| `step_qonnx_to_finn` | Quant handler compatibility | Read the traceback in `stage4b_step_log.json` |
| `step_streamline` leaves `Mul`/`Add`/`Relu` mid-graph | Absorption order | Check the `hist_after` of streamline in the step log |
| `step_cnn_gap_to_hw` | Name or behaviour of `InferGlobalAccPoolLayer` in this FINN commit | Read the traceback. Check the name with: `grep -n "class Infer" src/finn/transformation/fpgadataflow/convert_to_hw_layers.py` |
| `step_check_hw_coverage` | A node FINN cannot map | `hw_coverage.json` names it |
| `step_minimize_bit_width`: `assert (orig_thres_matrix >= 0).all()` | A signed quantizer on an unsigned input (was `quant_gap`) | Fixed in T2 (non-negative input rule) |
| `numerical_trace` after `step_specialize_layers` | HLS/RTL variants only run in cppsim/rtlsim | The analysis maps them back to generic FINN ops and runs those in Python (`executed_as`). Bit-true HLS/RTL simulation comes with Vivado |

## 6. What this changes for the thesis

1. **Stage 2 INT4 activation results were really 3-bit.** A signed 4-bit quantizer after ReLU has only 8 usable levels. That probably inflates the INT4 sensitivity drops (Conv1 −13.3 pp, 2A INT4 −13.1 pp). This is worth a short note in the thesis. Later, an optional "Stage 2D" could re-run PTQ with unsigned activation quantizers (Brevitas `QuantReLU` with `Uint8ActPerTensorFloat`, or setting `signed=False`). That would likely make more layers INT4-tolerant and enlarge the optimizer's search space. Keep the current models for 4B so the numbers stay comparable.
2. **The precision knob is unsigned activations.** In Stages 6–8, an "8-bit" activation should mean UINT8 after ReLU. Threshold memory scales with 2^bits per channel, so activation bit width is a direct BRAM/LUT lever for the optimizer.
3. `folding_space.json` is the starting point for Stage 6. It lists every HW node with its legal PE/SIMD values from the real graph. It replaces the illustrative tables in the plan.
