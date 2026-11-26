# Hardware-Aware Mixed-Precision CNN Accelerator on PYNQ-Z2

An automated framework that picks **per-layer precision (INT8 / INT4)** and **per-layer parallelism (folding)** together, then builds the result as a FINN dataflow accelerator on the **PYNQ-Z2 (Zynq-7020)**.

| | |
|---|---|
| **Model** | SimpleCNN, CIFAR-10 (4 conv + GAP + FC, 11.4 M MACs/image) |
| **Board** | PYNQ-Z2 · xc7z020clg400-1 · 53,200 LUT · 280 BRAM18 · 220 DSP |
| **Toolchain** | PyTorch · Brevitas 0.13.4 · QONNX · FINN v1.0.0-alpha (`38c42bf`) · Vivado/Vitis HLS 2024.2 |
| **Python** | 3.10+ |

---

## Headline result

Both designs are real bitstreams, placed and routed on the same chip at 100 MHz.

| | Baseline | Ours |
|---|---|---|
| Method | Uniform INT8 + FINN `SetFolding` | Joint precision × folding optimisation |
| Precision (conv1…fc) | 8-8-8-8-8 | 8-8-**4**-8-8 |
| Throughput (FINN estimate) | 1,334 FPS | **2,713 FPS (2.03×)** |
| Validation accuracy | 77.10 % | 76.04 % |
| LUT | 30,438 (57 %) | 36,100 (68 %) |
| BRAM | 61 % | **51 %** |
| DSP | 5 (2 %) | 5 (2 %) |
| Timing slack @ 100 MHz | +0.444 ns | +0.201 ns |
| Power (Vivado estimate) | 2.049 W | 2.072 W |
| Energy per image | ~1.54 mJ | **~0.76 mJ** |

**About 2× the throughput and half the energy per image, for 19 % more LUTs, fewer BRAMs and −1.06 pp accuracy.**

> Accuracies are on the 5,000-image validation split; the test set is never used for selection.
> FPS and power are estimates until on-board measurement (Stage 11).

---

## Pipeline

| Stage | What it does | Output |
|---|---|---|
| **1** | FP32 baseline training and profiling | `artifacts/` (metrics, stats, reference outputs) |
| **2A** | Uniform post-training quantisation (INT8, INT4) | `artifacts/quantization/` |
| **2B** | Layer sensitivity: one layer at INT4 at a time | `artifacts/sensitivity/` |
| **2C** | Mixed-precision candidates | `artifacts/mixed_precision/` |
| **3** | QONNX export and execution-consistency checks | `artifacts/finn_export/` |
| **4A/4B** | FINN integration: exact graph patch, bit-exact validation, estimate builds | `artifacts/finn_integration/` |
| **5** | Hardware graph analysis (blocks, cycles, resources) | `artifacts/dse/stage5/` |
| **6** | Legal folding configuration space per layer | `artifacts/dse/config_space/` |
| **7** | Folding optimisation: exact Pareto DP + NSGA-II, validated by FINN builds | `artifacts/dse/stage7/` |
| **8** | Joint precision × folding: 32 assignments, accuracy sweep, exact joint front | `artifacts/stage8/` |
| **9** | PYNQ-Z2 bitstreams (baseline vs ours) | `artifacts/hw_builds/pynq/` |
| **10** | Real vs estimated resources, timing, floorplans | `artifacts/figures/pynq/` |
| **11** | On-board deployment and FPS measurement | *in progress* |

### Key accuracy numbers (validation split)

| Model | Accuracy |
|---|---|
| FP32 | 77.16 % |
| INT8 (Brevitas) | 76.96 % |
| INT4 uniform | 64.02 % |
| INT8, FINN-ready graph | 77.10 % |
| conv4 INT4, FINN-ready graph | 76.54 % |

Of the 32 per-layer INT8/INT4 assignments, only three stay within 1 pp of INT8: `p88888` (76.96 %), `p88848` (76.16 %) and `p88488` (76.04 %).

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
│   ├── stage4b/        graph patch, validation, FINN build driver
│   ├── dse/            Stages 5-8: analysis, config space, Pareto DP, NSGA-II, joint optimiser
│   ├── stage9/         bitstream builds (build_pynq.sh)
│   ├── viz/            Vivado export, per-layer utilisation, floorplan colouring
│   └── board_files/    PYNQ-Z2 board files (FINN no longer ships them)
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

### Hardware stages (4-10): inside the FINN container

```bash
bash hw/finn_shell.sh            # then, inside:
cd $PROJ

bash hw/stage4b/run_stage4b.sh   # 4B: patch, validate, estimate build
bash hw/dse/run_stage5_7.sh      # 5-7: analysis, config space, folding optimisation
bash hw/dse/run_stage8_hw.sh     # 8B: hardware tables for every precision assignment
bash hw/dse/run_stage8_joint.sh  # 8C: joint optimisation  (VERIFY=1 for 8D)
bash hw/stage9/build_pynq.sh     # 9:  PYNQ-Z2 bitstreams (hours; run in tmux)
bash hw/viz/make_visuals.sh      # 10: reports, per-layer utilisation, floorplan Tcl
```

The scripts default to PYNQ-Z2. Prefix `BOARDS="ZCU104 Pynq-Z2"` to include the ZCU104.

**Requirements for Stage 9:** Vivado 2024.2 at `/tools/Xilinx`, about 16 GB RAM plus swap (HLS on wide layers can need over 10 GB), and the PYNQ-Z2 board files (restored automatically from `hw/board_files/`).

---

## How the optimiser works

1. **Exact graph patch (4B).** It reorders ops and turns signed activations that are never negative into unsigned ones, so FINN can map everything to hardware. The patched graph is checked bit-exact against the original.
2. **Separable cost model (5-6).** Each layer is a block whose cycles and resources depend only on its own folding (PE × SIMD), with FINN-style minimal folding for padding, pooling and thresholding.
3. **Exact Pareto front (7).** A dynamic program over the blocks gives the true FPS-vs-resource front; NSGA-II is run as a cross-check. The selected designs are rebuilt with FINN to confirm the estimates match.
4. **Joint search (8).** Each precision assignment has its own hardware table, and the joint front pairs measured accuracy with throughput and resources.
5. **Board-aware build (9).** INT8 layers request DSPs and INT4 layers use LUTs, weights go in BRAM, and standalone RTL thresholding is used. The same style is applied to the baseline for a fair comparison.

---

## Findings from real hardware (Stage 10)

- FINN's LUT estimates were **15-25 % too high** overall, and about 4× too high on conv4.
- BRAM was **underestimated by 2-4×** on the small layers.
- FIFOs (1.5-2k LUT) and the Zynq platform (about 6.7k LUT) aren't in FINN's estimate at all.
- HLS built the 8-bit multipliers from LUTs despite the DSP setting, so only 5 DSPs are used.
- In ours, conv3 at INT4 costs no more LUTs than INT8 conv3 does in the baseline (7.7k vs 7.9k), with 60 % fewer BRAMs. That's what frees area for the faster conv1/conv2.

Figures: `results/figures/pynq/` (per-layer utilisation, Vivado summaries, floorplans).

---

## Test-set policy

The CIFAR-10 test set (10,000 images) is evaluated **once**, after checkpoint selection. It is never used for hyperparameter tuning, checkpoint selection, architecture changes or precision selection. Every decision uses the 45k/5k train/validation split in `artifacts/split_manifest.json`.

## Reproducibility

- Seed 42 for Python, NumPy and PyTorch; deterministic cuDNN.
- Split indices, resolved configs, checkpoint SHA-256 and environment versions are saved with each run.
- FINN is pinned as a submodule; every build writes a step log with model, board and folding.
- Optimiser tables are checked for freshness against `hw/dse/finn_eval.py` before any bitstream build.

## License

See repository root.
