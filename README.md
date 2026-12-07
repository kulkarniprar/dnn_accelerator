# Hardware-Aware Mixed-Precision CNN Accelerator on the EDGE Artix-7

An automated framework that picks **per-layer precision (INT8 / INT4)** and **per-layer parallelism (folding)** together, builds the result as a FINN dataflow accelerator, and runs it on an **EDGE Artix-7 board (XC7A50T)**. A PC sends images over USB-UART; the FPGA classifies them and shows the class on its 7-segment display and LCD.

| | |
|---|---|
| **Model** | SimpleCNN, CIFAR-10 (4 conv + GAP + FC, 11.4 M MACs/image) |
| **Board** | EDGE Artix-7 · xc7a50tftg256-1 · 32,600 LUT · 150 BRAM18 · 120 DSP · no processor |
| **Toolchain** | PyTorch · Brevitas 0.13.4 · QONNX · FINN v1.0.0-alpha (`38c42bf`) · Vivado/Vitis HLS 2024.2 |
| **Python** | 3.10+ |

---

## Headline result (measured on the board)

Three bitstreams, placed and routed on the same XC7A50T at 100 MHz and run on the board. Each design's output was checked bit-exact against FINN's model of it.

| | Baseline `a_base` | Ours `a_ours` | Ours `a_ours_680` |
|---|---|---|---|
| Method | Uniform INT8 + FINN `SetFolding` | Joint precision × folding | Same model, folded to the baseline's speed |
| Precision (conv1…fc) | 8-8-8-8-8 | 8-8-**4**-8-8 | 8-8-**4**-8-8 |
| **Throughput (measured on chip)** | 678 FPS | **1,356 FPS (2.0×)** | 678 FPS |
| **Latency per image (measured)** | 1.91 ms | **0.99 ms** | 1.95 ms |
| Accuracy on the board (first 1,000 test images) | 76.6 % | 75.4 % | 75.4 % |
| Validation accuracy (software, FINN-ready graph / Brevitas) | 77.10 % | 76.04 % | 76.04 % |
| LUT (post-route, incl. host interface) | 23,359 (72 %) | 20,809 (64 %) | **15,212 (47 %)** |
| BRAM tiles | 75 (100 %) | 61.5 (82 %) | 61 (81 %) |
| DSP | 5 | 5 | 5 |
| Timing slack @ 100 MHz | +0.419 ns | +0.441 ns | +0.378 ns |
| Power (Vivado estimate, total / dynamic) | 0.454 / 0.378 W | 0.419 / 0.343 W | 0.385 / 0.310 W |
| Dynamic energy per image | 0.56 mJ | **0.25 mJ** | 0.46 mJ |

**Twice the throughput in the same chip with fewer LUTs and BRAMs, or the same throughput with 35 % fewer LUTs, for about −1 pp accuracy.**

> Validation accuracies use the 5,000-image validation split; selection never uses the test set. On-board accuracy is a final check on test images, run after selection. Throughput and latency come from the FPGA's cycle counter. Power is Vivado's estimate (the board has no current sensors).
> The three designs come from the earlier Pynq-Z2 design-space study, re-folded to fit the XC7A50T. The DSE scripts now target the XC7A50T; re-running Stages 4B–8 regenerates the study for this board (see Quick start).

---

## Pipeline

| Stage | What it does | Output |
|---|---|---|
| **1** | FP32 baseline training and profiling | `artifacts/` (metrics, stats, reference outputs) |
| **2A** | Uniform post-training quantisation (INT8, INT4) | `artifacts/quantization/` |
| **2B** | Layer sensitivity: one layer at INT4 at a time | `artifacts/sensitivity/` |
| **2C** | Mixed-precision candidates | `artifacts/mixed_precision/` |
| **3** | QONNX export and execution-consistency checks | `artifacts/finn_export/` |
| **4A/4B** | FINN integration: exact graph patch, bit-exact validation, estimate builds for the XC7A50T | `artifacts/finn_integration/` |
| **5** | Hardware graph analysis (blocks, cycles, resources) | `artifacts/dse/stage5/` |
| **6** | Legal folding configuration space per layer | `artifacts/dse/config_space/` |
| **7** | Folding optimisation: exact Pareto DP + NSGA-II, validated by FINN builds | `artifacts/dse/stage7/` |
| **8** | Joint precision × folding: 32 assignments, accuracy sweep, exact joint front | `artifacts/stage8/` |
| **9** | XC7A50T bitstreams: FINN IP + host interface RTL + Vivado | `artifacts/hw_builds/artix7/` |
| **10** | Real vs estimated resources, timing, power, floorplans | `artifacts/figures/`, `artifacts/hw_builds/artix7/*/vivado/` |
| **11** | On-board test: bit-exactness, accuracy, throughput, latency, live demo | `hw/artix7/host/` |

### Key accuracy numbers (validation split)

| Model | Accuracy |
|---|---|
| FP32 | 77.16 % |
| INT8 (Brevitas) | 76.96 % |
| INT4 uniform | 64.02 % |
| INT8, FINN-ready graph | 77.10 % |
| conv4 INT4, FINN-ready graph | 76.54 % |

Of the 32 per-layer INT8/INT4 assignments, only three stay within 1 pp of INT8: `p88888` (76.96 %), `p88848` (76.16 %) and `p88488` (76.04 %). The tag lists the bits of conv1, conv2, conv3, conv4, fc, so `p88488` is conv3 at INT4.

---

## Repository layout

```
dnn_accelerator/
├── configs/            YAML configs (baseline, quantisation, mixed precision, export)
├── models/             SimpleCNN + checkpoint utilities
├── training/           training loop, scheduler
├── evaluation/         metrics, confusion matrix, software benchmark
├── profiling/          weight/activation stats, MAC counter, reference outputs
├── quantization/       Brevitas PTQ
├── experiments/        Stage 2-3 and Stage 8A experiment runners
├── hw/
│   ├── finn_shell.sh   start the FINN container (project mounted at the same path)
│   ├── stage4a/        QONNX inspection
│   ├── stage4b/        graph patch, validation, FINN estimate-build driver (--board Artix7-50T)
│   ├── dse/            Stages 5-8: analysis, config space, Pareto DP, NSGA-II, joint optimiser
│   ├── stage9/         build_artix.sh: bitstreams for the board, build summary
│   ├── artix7/         the board design: FINN IP build, RTL (UART, host FSM, displays), XDC,
│   │                   Vivado Tcl, host scripts (test, demo), simulation
│   └── viz/            per-layer utilisation plots, floorplan colouring
├── tests/              pytest suite
├── third_party/finn/   FINN (git submodule)
├── artifacts/          all generated outputs (large, partly git-ignored)
└── results/            curated results for the report: figures, tables, bitstreams
```

---

## Quick start

### Software stages (1-3, 8A): host Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -m "not slow"                                    # fast tests

python main.py --config configs/baseline.yaml           # Stage 1: train, evaluate, profile
python -m quantization.ptq --baseline-config configs/baseline.yaml --config configs/quantization.yaml   # 2A
python -m experiments.run_layer_sensitivity             # 2B
python -m experiments.run_mixed_precision --config all  # 2C
python experiments/run_stage8_precision_sweep.py        # 8A: 32 precision assignments
```

CIFAR-10 goes in `data/cifar10/cifar-10-batches-py` (see `data/README.md`).

### Hardware stages (4-9): inside the FINN container

```bash
bash hw/finn_shell.sh            # then, inside:
cd /home/<you>/Projects/dnn_accelerator    # the repo is mounted at its host path

bash hw/stage4b/run_stage4b.sh   # 4B: patch, validate, estimate build for the XC7A50T
bash hw/dse/run_stage5_7.sh      # 5-7: analysis, config space, folding optimisation
bash hw/dse/run_stage8_hw.sh     # 8B: hardware tables for every precision assignment
bash hw/dse/run_stage8_joint.sh  # 8C: joint optimisation  (VERIFY=1 for 8D)
bash hw/stage9/build_artix.sh finn     # 9a: FINN IP for each design (about 1 h each)
```

All of these are estimate-only except 9a (HLS/RTL generation). The board is `Artix7-50T` throughout.

### Bitstreams and the board (9b-11): on the host

```bash
source /tools/Xilinx/Vivado/2024.2/settings64.sh
bash hw/stage9/build_artix.sh vivado   # 9b: Vivado synthesis, place & route, bitstream
bash hw/viz/make_visuals.sh            # 10: per-layer utilisation, floorplan Tcl

# 11: program and test (USB cable plugged in; not from inside the container)
vivado -mode batch -nojournal -nolog -source hw/artix7/vivado/program_fpga.tcl \
    -tclargs artifacts/hw_builds/artix7/a_ours/vivado/a_ours.bit
python3 hw/artix7/host/find_input_encoding.py artifacts/hw_builds/artix7/a_*   # once per build
python3 hw/artix7/host/artix_host.py --build artifacts/hw_builds/artix7/a_ours --port /dev/ttyUSB1 --n 10000
python3 hw/artix7/host/demo.py --build artifacts/hw_builds/artix7/a_ours --port /dev/ttyUSB1 --cifar 10
```

Details, board pins and troubleshooting: `hw/artix7/README.md`.

**Requirements:** Vivado 2024.2 at `/tools/Xilinx` with the Artix-7 device family installed, and about 16 GB RAM plus swap (HLS on wide layers can need over 10 GB). The host tools' Python packages are in `requirements.txt`. Keep `~/finn_builds` while you may rebuild: the Vivado step reads the per-layer IP from there.

---

## How the optimiser works

1. **Exact graph patch (4B).** It reorders ops and turns signed activations that are never negative into unsigned ones, so FINN can map everything to hardware. The patched graph is checked bit-exact against the original.
2. **Separable cost model (5-6).** Each layer is a block whose cycles and resources depend only on its own folding (PE × SIMD), with FINN-style minimal folding for padding, pooling and thresholding.
3. **Exact Pareto front (7).** A dynamic program over the blocks gives the true FPS-vs-resource front within the XC7A50T budget; NSGA-II is run as a cross-check. The selected designs are rebuilt with FINN to confirm the estimates match.
4. **Joint search (8).** Each precision assignment has its own hardware table, and the joint front pairs measured accuracy with throughput and resources.
5. **Board build (9).** The chosen folding is applied, and each threshold layer goes to LUT-RAM or BRAM, whichever mix fits the 50T. A small RTL host interface (UART at 2 Mbaud, image buffer, cycle counter, LCD/7-segment output) wraps the FINN IP.

---

## Findings from real hardware

- **Measured throughput matched FINN's cycle estimate** within 0.02 % for all three designs (678.1 / 1,356.2 / 678.1 FPS).
- FINN's LUT estimate was within about ±15 % of Vivado, and too high for the low-precision design.
- BRAM was **underestimated by 12-44 %**, mainly because the estimate runs before FIFO sizing: the FIFOs alone add 23-38 BRAM18.
- The baseline fills all 75 BRAM tiles of the 50T, which is what stops it going faster. The INT4 conv3 halves that layer's weight memory (57 → 29 BRAM18), which frees the room for 2× parallelism.
- Only 5 DSPs are used: FINN builds these low-bit multipliers from LUTs.

Report with figures: per-layer resources, floorplans, host-interface FSM (see `results/`).

---

## Test-set policy

The CIFAR-10 test set (10,000 images) is used **only for final evaluation**: once for the trained checkpoint, and again on the board to confirm the hardware gives the expected accuracy. It is never used for hyperparameter tuning, checkpoint selection, architecture changes or precision selection. Every decision uses the 45k/5k train/validation split in `artifacts/split_manifest.json`.

## Reproducibility

- Seed 42 for Python, NumPy and PyTorch; deterministic cuDNN.
- Split indices, resolved configs, checkpoint SHA-256 and environment versions are saved with each run.
- FINN is pinned as a submodule; every build writes a step log with model, board, part and folding.
- Each board build records its model, folding, FINN estimate and Vivado results (`artix_io.json`, `vivado/summary.json`); `hw/stage9/build_artix.sh summary` tabulates them.

## License

See repository root.
