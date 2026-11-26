# Stages 5–7: hardware design-space exploration (hw/dse)

Takes the Stage 4B FINN graphs and finds the best folding (PE/SIMD per layer)
for each board: the exact Pareto front of throughput vs LUT/BRAM/DSP, compared
with FINN's own heuristic and with NSGA-II.

## Method in one paragraph

The FINN graph is a linear chain. Every hardware node belongs to the **block** of one
MVAU (= one layer): input side (FMPadding + sliding-window generator), the MVAU, output
side (max-pool, global pool, thresholding, final scale/bias). The MVAU's PE and SIMD are
the decision variables. The other nodes in the block take matching folding, so stream
widths match and no width converters are needed. FINN's estimate for a node depends only
on that node's attributes, so a design's estimate is **separable**: throughput cycles =
max over blocks; LUT, BRAM, DSP and latency = sums over blocks. Stage 6 therefore
evaluates each legal block configuration **once** with FINN's own estimators (about 200
calls). Stage 7 then finds the **exact** Pareto front over all ~5.8×10⁷ designs by dynamic
programming, in under a second.

## Files

| File | Runs in | Stage | What it does |
|---|---|---|---|
| `finn_eval.py` | FINN container | 5–6 | blocks, legal PE/SIMD, FINN estimator calls, folding-config writer |
| `stage5_analyze.py` | FINN container | 5 | block report; re-computes FINN's estimates and **checks them against the builder report** |
| `stage6_config_space.py` | FINN container | 6 | evaluates every legal block config; **checks separability** on random full designs |
| `pareto.py` | anywhere | 7 | exact Pareto DP, 2-D hypervolume, IGD |
| `nsga2.py` | anywhere | 7 | NSGA-II with constrained domination |
| `stage7_optimize.py` | anywhere | 7 | exact front, FINN-SetFolding emulation, NSGA-II, selected designs, plots |
| `stage7_validate.py` | FINN container | 7c | rebuilds selected designs with the FINN builder and compares |
| `stage7_compare.py` | anywhere | 7d | INT8 vs mixed: minimum resources at equal throughput |
| `run_stage5_7.sh` | FINN container | 5–7 | runs everything for both models × both boards |

## Run

```bash
bash hw/finn_shell.sh                      # host: open the FINN container
cd $PROJ && bash hw/dse/run_stage5_7.sh    # container
```
For the Pynq-Z2 it first runs an estimate-only 4B build with `--board Pynq-Z2`, because FINN
picks different HLS/RTL variants for 7-series devices. Outputs go to `artifacts/dse/`.

## Checks to look at

| Check | Where | Expected |
|---|---|---|
| Evaluator reproduces the builder report | `stage5/*/stage5_summary.md` (first line) | **MATCH** |
| Separability | stage 6 console: `separability OK` | OK on 20 random designs |
| Validation builds | `stage7/*/validation/validation_summary.md` | all `match = yes` |

If the first check says MISMATCH, send me `stage5_report.json`: it lists each mismatching
node and metric. Most likely an estimator needs another argument in this FINN version
(easy to fix in `finn_eval.node_res`).

## Outputs (artifacts/dse/)

| Path | Content |
|---|---|
| `stage5/<model>_<board>/` | block table, bottleneck, legal values, design-space size, upper-bound FPS |
| `config_space/<model>_<board>.json` | every block config with FINN estimates; input for Stage 7 and 8 |
| `stage7/<model>_<board>/pareto_front.csv` | exact front (FPS, latency, LUT, BRAM, DSP, folding) |
| `stage7/<model>_<board>/selected_designs.json` + `folding/*.json` | chosen designs; FINN folding configs for `build_dataflow.py --folding-config` |
| `stage7/<model>_<board>/fps_vs_lut.png`, `fps_vs_bram.png` | exact front vs NSGA-II vs FINN heuristic, with the board budget |
| `stage7/<model>_<board>/stage7_summary.md` | the tables for the thesis |
| `stage7/compare_<board>/` | INT8 vs mixed at equal throughput |

## Assumptions and limits (state these in the thesis)

1. **Estimates, not synthesis.** All numbers are FINN's analytical estimates. They don't include
   FIFOs, data-width converters or the Zynq shell, which is why the budget uses 70 % of LUTs
   and 80 % of BRAM/DSP (`--cap` to change). Stages 9–10 measure the real numbers.
2. **Tied auxiliary folding.** Pool, threshold and window-generator nodes follow their MVAU's
   PE/SIMD. FINN's SetFolding folds them independently and inserts width converters, so its
   real resource numbers can differ slightly from our emulation of it. Use real SetFolding
   builds (`build_dataflow.py --target-fps N`) for the final comparison.
3. **SIMD ≤ input channels** for conv layers (sliding-window constraint). `--allow-parallel-window`
   in Stage 6 also allows SIMD = MW through the RTL window generator's parallel mode. It is
   untested; validate before using it.
4. **Fixed clock** of 100 MHz (`--clk-ns`). Higher clocks scale FPS linearly if timing closes.

## Bitstream for a selected design (after Vivado is installed)

```bash
python hw/stage4b/build_dataflow.py --bitfile \
    --model $PROJ/artifacts/finn_integration/stage4b/patched/simplecnn_int8_finn_ready.onnx \
    --folding-config $PROJ/artifacts/dse/stage7/simplecnn_int8_ZCU104/folding/min_lut_ge_1000fps.json \
    --golden-dir $PROJ/artifacts/finn_integration/stage4b/patched \
    --board ZCU104 --out $PROJ/artifacts/hw_builds/simplecnn_int8_ZCU104_1000fps --force
```
Use a design of about 1000 FPS for the first bitstream, not the PE=SIMD=1 baseline.
FINN sizes FIFOs by RTL simulation, and the baseline's 11 M cycles per image would make
that take hours. `--fifo fixed` skips the simulation (default depths; throughput may then
fall short of the estimate).

---

# Stage 8: joint precision + parallelism

Each layer gets INT8 or INT4 (weights and output activation together, as in Stage 2B/2C),
which gives 2⁵ = 32 precision assignments. Accuracy depends only on the assignment, and for a
fixed assignment the hardware objectives are separable (Stage 7). So the **exact** joint
Pareto front over accuracy, throughput, LUT and BRAM is the Pareto-filtered union of the 32
exact hardware fronts: 1.85×10⁹ designs, in seconds. NSGA-II runs on the same joint space and
is scored against the exact front. That's the evidence it can be trusted for bigger precision
sets (e.g. `--bits 8 6 4`, 243 assignments), where building every FINN table gets expensive.

| Step | Script | Runs in | Time |
|---|---|---|---|
| 8A accuracy + export | `experiments/run_stage8_precision_sweep.py` | FINN container or project venv | ~4 s per assignment on CPU |
| 8B FINN tables | `hw/dse/run_stage8_hw.sh` | FINN container | ~30–60 s per assignment per board |
| 8C joint optimisation | `hw/dse/stage8_joint.py` (via `run_stage8_joint.sh`) | anywhere | seconds |
| 8D verification | `hw/dse/stage8_verify.py` (`VERIFY=1`) | FINN container | ~1 min per design + accuracy check |

```bash
# inside the FINN container, from $PROJ
python experiments/run_stage8_precision_sweep.py      # 8A: 32 assignments -> artifacts/stage8/
bash hw/dse/run_stage8_hw.sh                          # 8B: tables for ZCU104 + Pynq-Z2 (resumable)
VERIFY=1 LIMIT=1000 bash hw/dse/run_stage8_joint.sh   # 8C + 8D
```

**Check after 8A:** `artifacts/stage8/reproducibility.json`. The assignments already measured in
Stage 2B/2C (p88888 76.96 %, p88848 76.16 %, p88488 76.04 %, p88448 74.94 %, p48888 63.68 %,
p84888 71.04 %, p88884 73.22 %) should reproduce within 0.2 pp. If p88888 doesn't, stop: the
weights or data differ from Stage 2.

The FP32 checkpoint (`artifacts/checkpoints/best_model.pt`) isn't in git. If it's missing, 8A
recovers the frozen FP32 master weights from `artifacts/quantization/w8a8.pt` (they're stored in
the Brevitas state under `fp.`), and the reproducibility check confirms they're right.

**Outputs (`artifacts/stage8/joint_<board>/`):**
`stage8_summary.md` (best accuracy per throughput tier, max throughput per accuracy floor, vs
uniform INT8 and the Stage 2C choice; NSGA-II vs exact), `joint_front.csv`,
`accuracy_vs_fps.png`, `lut_vs_fps_by_accuracy_floor.png`, `nsga2_vs_exact.png`,
`selected_joint.json` + `folding/*.json` (each design names its FINN-ready model:
`artifacts/stage8/patched/<tag>_finn_ready.onnx`).
