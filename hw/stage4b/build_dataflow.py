#!/usr/bin/env python3
"""
Stage 4B.3 - FINN dataflow conversion (estimate-only build, no Vivado needed).
With --bitfile (Stage 9-10): continues through HLS/RTL generation, FIFO sizing,
stitched IP, Vivado synthesis + place & route + bitstream, and the PYNQ driver.

Runs the FINN builder on a *_finn_ready.onnx model from patch_for_finn.py:

  step_qonnx_to_finn            Quant -> MultiThreshold, weights folded to INT
  step_tidy_up
  step_streamline               scales/biases absorbed into thresholds,
                                convs lowered to Im2Col + MatMul, NHWC layout
  step_cnn_gap_to_hw   (custom) GlobalAveragePool -> GlobalAccPool + Mul(1/64),
                                re-streamline so the Mul folds into quant_gap
  step_convert_to_hw            MatMul+MT -> MVAU, Im2Col -> ConvInpGen,
                                MaxPool -> StreamingMaxPool, MT -> Thresholding
  step_check_hw_coverage (custom) fails loudly if a non-HW node sits between
                                HW nodes (would split the dataflow partition)
  step_create_dataflow_partition
  step_specialize_layers        choose HLS/RTL variants for xczu7ev (ZCU104)
  step_target_fps_parallelization  only if --target-fps is given
  step_apply_folding_config     only if --folding-config is given
  step_minimize_bit_width
  step_generate_estimate_reports   analytical LUT/BRAM/DSP/cycles per layer

None of these steps call Vivado or Vitis HLS.

Usage (inside the FINN container started with hw/finn_shell.sh):
  python build_dataflow.py \
      --model $PROJ/artifacts/finn_integration/stage4b/patched/simplecnn_int8_finn_ready.onnx \
      --golden-dir $PROJ/artifacts/finn_integration/stage4b/patched \
      --out $PROJ/artifacts/finn_integration/stage4b/build/int8_baseline
  Optional: --target-fps 5000      (let FINN's SetFolding pick PE/SIMD)
            --folding-config f.json (apply a given PE/SIMD config)
"""
from __future__ import annotations

import argparse
import json
import shutil
import traceback
from collections import Counter
from pathlib import Path

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
import finn.transformation.fpgadataflow.convert_to_hw_layers as to_hw
import finn.transformation.streamline.absorb as absorb
from finn.transformation.streamline import Streamline
from finn.transformation.streamline.reorder import MoveScalarLinearPastInvariants
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.general import (GiveReadableTensorNames, GiveUniqueNodeNames,
                                          RemoveUnusedTensors)
from qonnx.transformation.infer_data_layouts import InferDataLayouts
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes

HW_DOMAIN_PREFIX = "finn.custom_op.fpgadataflow"
RETIRED_BOARDS = {"Pynq-Z1", "Pynq-Z2"}
CAPACITY = {"ZCU104": {"LUT": 230400, "BRAM_18K": 624, "DSP": 1728},
            "Pynq-Z2": {"LUT": 53200, "BRAM_18K": 280, "DSP": 220}}
# room left for the Zynq shell (DMAs, interconnect, PS glue), which OOC synthesis of the accelerator excludes
SHELL_RESERVE = {"ZCU104": {"LUT": 8000, "BRAM_18K": 8, "DSP": 0},
                 "Pynq-Z2": {"LUT": 5000, "BRAM_18K": 6, "DSP": 0}}
FIT = {"board": None, "margin": 0.95}
STEP_LOG: list = []


def hist(model: ModelWrapper) -> dict:
    return dict(Counter(n.op_type for n in model.graph.node))


def is_hw(node) -> bool:
    return node.domain.startswith(HW_DOMAIN_PREFIX)


# ----------------------------------------------------------------------------- custom steps
def step_cnn_gap_to_hw(model: ModelWrapper, cfg) -> ModelWrapper:
    """GlobalAveragePool -> GlobalAccPool (HW) + scalar Mul(1/(H*W)); then fold that Mul
    and the surrounding transposes into the following MultiThreshold (quant_gap)."""
    model = model.transform(to_hw.InferGlobalAccPoolLayer())
    model = model.transform(MoveScalarLinearPastInvariants())
    model = model.transform(Streamline())
    model = model.transform(absorb.AbsorbTransposeIntoMultiThreshold())
    model = model.transform(absorb.AbsorbConsecutiveTransposes())
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(InferDataLayouts())
    model = model.transform(RemoveUnusedTensors())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    return model


def step_check_hw_coverage(model: ModelWrapper, cfg) -> ModelWrapper:
    """Every node between the first and last HW node must itself be HW, otherwise
    CreateDataflowPartition produces more than one partition."""
    nodes = list(model.graph.node)
    flags = [is_hw(n) for n in nodes]
    report = {"nodes": [{"name": n.name, "op_type": n.op_type, "hw": f} for n, f in zip(nodes, flags)]}
    if any(flags):
        first, last = flags.index(True), len(flags) - 1 - flags[::-1].index(True)
        inner = [n for n, f in zip(nodes[first:last + 1], flags[first:last + 1]) if not f]
        report["head_sw_nodes"] = [n.op_type for n in nodes[:first]]
        report["tail_sw_nodes"] = [n.op_type for n in nodes[last + 1:]]
        report["non_hw_inside_dataflow"] = [{"name": n.name, "op_type": n.op_type} for n in inner]
    else:
        report["non_hw_inside_dataflow"] = "NO HW NODES AT ALL"
    out = Path(cfg.output_dir) / "hw_coverage.json"
    out.write_text(json.dumps(report, indent=2))
    bad = report["non_hw_inside_dataflow"]
    if bad:
        raise RuntimeError(f"non-HW nodes inside the dataflow region: {bad}  (see {out})")
    return model


def _ooc_resources(d: dict) -> dict:
    def g(*keys):
        for k in keys:
            if k in d and d[k] not in (None, ""):
                try:
                    return float(d[k])
                except (TypeError, ValueError):
                    pass
        return None
    bram18 = g("BRAM_18K")
    b36 = g("BRAM_36K")
    if bram18 is not None and b36 is not None:
        bram18 = bram18 + 2 * b36
    elif bram18 is None:
        b = g("BRAM")
        bram18 = 2 * b if b is not None else None
    return {"LUT": g("LUT"), "BRAM_18K": bram18, "DSP": g("DSP"), "FF": g("FF"),
            "WNS": g("WNS"), "fmax_mhz": g("fmax_mhz")}


def step_ooc_synth(model: ModelWrapper, cfg) -> ModelWrapper:
    """Out-of-context synthesis of the stitched accelerator IP (no shell, no place & route):
    real post-synthesis LUT/FF/BRAM/DSP and an fmax estimate in ~10-30 min.
    Uses FINN's builder step if this FINN version has one, else FINN's SynthOutOfContext."""
    import ast
    from finn.builder.build_dataflow_steps import build_dataflow_step_lookup as lk
    named = [k for k in lk if "out_of_context" in k or "ooc" in k]
    rep = Path(cfg.output_dir) / "report"
    rep.mkdir(parents=True, exist_ok=True)
    if named:
        model = lk[named[0]](model, cfg)
        if list(rep.glob("ooc*json")):
            return model
    from finn.transformation.fpgadataflow.synth_ooc import SynthOutOfContext
    model = model.transform(SynthOutOfContext(part=cfg._resolve_fpga_part(), clk_period_ns=cfg.synth_clk_period_ns))
    raw = model.get_metadata_prop("res_total_ooc_synth")
    if not raw:
        raise RuntimeError("OOC synthesis produced no result (metadata res_total_ooc_synth missing)")
    try:
        res = ast.literal_eval(raw)
    except Exception:  # noqa: BLE001
        res = json.loads(raw.replace("'", '"'))
    (rep / "ooc_synth_and_timing.json").write_text(json.dumps(res, indent=2, default=str))
    return model


def step_check_fit(model: ModelWrapper, cfg) -> ModelWrapper:
    """After out-of-context synthesis: stop before the long Vivado run if the accelerator
    plus a reserve for the Zynq shell does not fit the device."""
    rep = Path(cfg.output_dir) / "report" / "ooc_synth_and_timing.json"
    if not rep.exists():
        cands = list((Path(cfg.output_dir) / "report").glob("ooc*json"))
        if not cands:
            raise RuntimeError("fit check: no OOC synthesis report found")
        rep = cands[0]
    real = _ooc_resources(json.loads(rep.read_text()))
    board = FIT["board"]
    cap, res = CAPACITY[board], SHELL_RESERVE[board]
    rows, ok = {}, True
    for k in ("LUT", "BRAM_18K", "DSP"):
        if real[k] is None:
            continue
        need = real[k] + res[k]
        avail = FIT["margin"] * cap[k]
        rows[k] = {"accelerator": real[k], "shell_reserve": res[k], "needed": need, "available": avail,
                   "fits": need <= avail}
        ok &= need <= avail
    out = {"board": board, "margin": FIT["margin"], "ooc": real, "check": rows, "fits": ok}
    (Path(cfg.output_dir) / "report" / "fit_check.json").write_text(json.dumps(out, indent=2))
    print(f"FIT CHECK {board}: " + ", ".join(f"{k} {v['needed']:.0f}/{v['available']:.0f}" for k, v in rows.items())
          + f" -> {'FITS' if ok else 'DOES NOT FIT'}")
    if not ok:
        raise RuntimeError("design does not fit the device (see report/fit_check.json)")
    return model


STYLE = {"dsp_min_wbits": None, "weights_in_bram": False, "log": []}


def step_resource_style(model: ModelWrapper, cfg) -> ModelWrapper:
    """Hardware style for small devices (Zynq-7020): MVAUs whose weights have >= dsp_min_wbits
    bits compute on DSP blocks (resType=dsp), narrower ones on LUTs (resType=lut); weights
    and thresholds go to block RAM instead of LUT-RAM. Runs after folding, before
    bit-width minimisation, so it applies to SetFolding and to given folding configs alike."""
    from qonnx.custom_op.registry import getCustomOp
    for n in model.graph.node:
        if not n.op_type.startswith("MVAU"):
            continue
        inst = getCustomOp(n)
        types = inst.get_nodeattr_types()
        rec = {"node": n.name}
        try:
            wb = inst.get_weight_datatype().bitwidth()
        except Exception:  # noqa: BLE001
            wb = None
        rec["wbits"] = wb
        if STYLE["dsp_min_wbits"] is not None and "resType" in types and wb is not None:
            v = "dsp" if wb >= STYLE["dsp_min_wbits"] else "lut"
            inst.set_nodeattr("resType", v)
            rec["resType"] = v
            rec["dsp_lanes"] = int(inst.get_nodeattr("PE")) * int(inst.get_nodeattr("SIMD")) if v == "dsp" else 0
        if STYLE["weights_in_bram"] and "ram_style" in types:
            # weights only: ram_style_thresholds=block puts every threshold level of every PE lane
            # in its own BRAM (2221 RAMB18 on a 280-RAMB18 device in the first PYNQ attempt)
            try:
                inst.set_nodeattr("ram_style", "block")
                rec["ram_style"] = "block"
            except Exception as e:  # noqa: BLE001
                rec["ram_style"] = f"not set: {e}"
        STYLE["log"].append(rec)
    # standalone Thresholding nodes (standalone_thresholds=True): smallest PE that keeps up with
    # the slowest MVAU, so they never limit throughput (as FINN's SetFolding would do)
    mv_cycles = [getCustomOp(n).get_exp_cycles() for n in model.graph.node if n.op_type.startswith("MVAU")]
    target = max(mv_cycles) if mv_cycles else None
    for n in model.graph.node:
        if not n.op_type.startswith("Thresholding") or target is None:
            continue
        inst = getCustomOp(n)
        ch = int(inst.get_nodeattr("NumChannels"))
        cur = int(inst.get_nodeattr("PE"))
        chosen = cur
        for d in [d for d in range(1, ch + 1) if ch % d == 0]:
            inst.set_nodeattr("PE", d)
            if inst.get_exp_cycles() <= target:
                chosen = d
                break
        inst.set_nodeattr("PE", max(chosen, 1))
        STYLE["log"].append({"node": n.name, "PE": int(inst.get_nodeattr("PE")),
                             "cycles": int(inst.get_exp_cycles()), "target": int(target)})
    lanes = sum(r.get("dsp_lanes", 0) for r in STYLE["log"])
    (Path(cfg.output_dir) / "resource_style.json").write_text(json.dumps(
        {"dsp_min_wbits": STYLE["dsp_min_wbits"], "weights_in_bram": STYLE["weights_in_bram"],
         "mvau": STYLE["log"], "dsp_lanes_total": lanes}, indent=2))
    print(f"resource style: DSP for wbits>={STYLE['dsp_min_wbits']}, weights in BRAM={STYLE['weights_in_bram']}, "
          f"DSP lanes={lanes}")
    return model


def logged(step):
    """Wrap a builder step (string or callable) so op histograms and errors are recorded."""
    from finn.builder.build_dataflow_steps import build_dataflow_step_lookup
    fn = step if callable(step) else build_dataflow_step_lookup[step]
    name = step if isinstance(step, str) else step.__name__

    def wrapper(model, cfg):
        before = hist(model)
        try:
            model = fn(model, cfg)
            STEP_LOG.append({"step": name, "ok": True, "hist_before": before, "hist_after": hist(model)})
            return model
        except Exception as e:  # noqa: BLE001 - record and re-raise
            STEP_LOG.append({"step": name, "ok": False, "hist_before": before,
                             "error": {"type": type(e).__name__, "message": str(e),
                                       "traceback": traceback.format_exc()}})
            raise
    wrapper.__name__ = name
    return wrapper


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--golden-dir", type=Path, help="dir with <stem>_golden_input_0.npy / _output_0.npy")
    ap.add_argument("--board", default="ZCU104")
    ap.add_argument("--clk-ns", type=float, default=10.0)
    ap.add_argument("--target-fps", type=int, default=None)
    ap.add_argument("--folding-config", type=Path, default=None)
    ap.add_argument("--force", action="store_true", help="delete --out if it exists")
    ap.add_argument("--bitfile", action="store_true",
                    help="full flow: HLS/RTL generation, FIFO sizing, stitched IP, Vivado bitstream, "
                         "PYNQ driver (needs FINN_XILINX_PATH/VERSION)")
    ap.add_argument("--fifo", choices=["auto", "fixed"], default="auto",
                    help="auto: FINN sizes FIFOs by rtlsim (slow for slow designs); fixed: default depths")
    ap.add_argument("--rtlsim-perf", action="store_true", help="also measure throughput in rtlsim")
    ap.add_argument("--rtlsim-verify", action="store_true", help="verify the stitched IP in rtlsim")
    ap.add_argument("--dsp-min-wbits", type=int, default=None,
                    help="MVAUs with weight bits >= N use DSP blocks, narrower ones LUTs (e.g. 8 on Pynq-Z2)")
    ap.add_argument("--weights-in-bram", action="store_true",
                    help="put MVAU weights in block RAM instead of LUT-RAM")
    ap.add_argument("--standalone-thresholds", action="store_true",
                    help="separate RTL Thresholding nodes (binary search) instead of thresholds fused into "
                         "the HLS MVAU (127 parallel comparators per lane for 7-bit activations)")
    ap.add_argument("--no-fit-check", action="store_true",
                    help="with --bitfile: skip the out-of-context synthesis + fit check before the full Vivado run")
    ap.add_argument("--fit-margin", type=float, default=0.95,
                    help="fit check: usable fraction of the device (default 0.95)")
    ap.add_argument("--stop-step", default=None,
                    help="stop after this builder step, e.g. step_set_fifo_depths (quick feasibility test)")
    ap.add_argument("--mute-config-check", action="store_true",
                    help="turn FINN config-check errors into warnings (automatic for retired Zynq-7000 "
                         "boards Pynq-Z1/Pynq-Z2, which FINN still builds for but no longer officially supports)")
    a = ap.parse_args(argv)

    if a.out.exists():
        if not a.force:
            raise SystemExit(f"{a.out} exists; use --force to overwrite")
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)

    steps = ["step_qonnx_to_finn", "step_tidy_up", "step_streamline", step_cnn_gap_to_hw,
             "step_convert_to_hw", step_check_hw_coverage, "step_create_dataflow_partition",
             "step_specialize_layers"]
    if a.target_fps:
        steps.append("step_target_fps_parallelization")
    if a.folding_config:
        steps.append("step_apply_folding_config")
    if a.dsp_min_wbits is not None or a.weights_in_bram or a.standalone_thresholds:
        steps.append(step_resource_style)
    steps += ["step_minimize_bit_width", "step_generate_estimate_reports"]
    outputs = [build_cfg.DataflowOutputType.ESTIMATE_REPORTS]
    if a.bitfile:
        steps += ["step_hw_codegen", "step_hw_ipgen", "step_set_fifo_depths", "step_create_stitched_ip"]
        outputs += [build_cfg.DataflowOutputType.STITCHED_IP]
        if a.rtlsim_perf:
            steps.append("step_measure_rtlsim_performance")
            outputs.append(build_cfg.DataflowOutputType.RTLSIM_PERFORMANCE)
        if not a.no_fit_check:
            steps += [step_ooc_synth, step_check_fit]
        steps += ["step_synthesize_bitfile", "step_make_driver", "step_deployment_package"]
        outputs += [build_cfg.DataflowOutputType.BITFILE, build_cfg.DataflowOutputType.PYNQ_DRIVER,
                    build_cfg.DataflowOutputType.DEPLOYMENT_PACKAGE]

    verify = {}
    stem = a.model.stem.replace("_finn_ready", "")
    if a.golden_dir:
        gi = a.golden_dir / f"{stem}_golden_input_0.npy"
        go = a.golden_dir / f"{stem}_golden_output_0.npy"
        if gi.exists() and go.exists():
            verify = dict(
                verify_steps=[build_cfg.VerificationStepType.QONNX_TO_FINN_PYTHON,
                              build_cfg.VerificationStepType.TIDY_UP_PYTHON,
                              build_cfg.VerificationStepType.STREAMLINED_PYTHON],
                verify_input_npy=str(gi), verify_expected_output_npy=str(go),
                verify_save_full_context=False)
            if a.bitfile and a.rtlsim_verify:
                verify["verify_steps"].append(build_cfg.VerificationStepType.STITCHED_IP_RTLSIM)

    FIT["board"], FIT["margin"] = a.board, a.fit_margin
    STYLE["dsp_min_wbits"], STYLE["weights_in_bram"] = a.dsp_min_wbits, a.weights_in_bram
    mute = a.mute_config_check or a.board in RETIRED_BOARDS
    if a.board in RETIRED_BOARDS:
        print(f"NOTE: {a.board} is retired from official FINN support (Vivado 2024.2); muting the config "
              "check as FINN's own message suggests. Estimates are unaffected; bitstreams are unofficial.")
    cfg = build_cfg.DataflowBuildConfig(
        output_dir=str(a.out),
        board=a.board,
        synth_clk_period_ns=a.clk_ns,
        target_fps=a.target_fps,
        folding_config_file=str(a.folding_config) if a.folding_config else None,
        steps=[logged(s) for s in steps],
        generate_outputs=outputs,
        save_intermediate_models=True,
        verbose=True,
        enable_build_pdb_debug=False,   # default True drops into pdb on error and hangs the run
        **({"mute_config_assertions": True} if mute else {}),
        **({"stop_step": a.stop_step} if a.stop_step else {}),
        **({"standalone_thresholds": True} if a.standalone_thresholds else {}),
        **({"shell_flow_type": build_cfg.ShellFlowType.VIVADO_ZYNQ,
            "auto_fifo_depths": a.fifo == "auto"} if a.bitfile else {}),
        **verify,
    )
    status = "ok"
    try:
        rc = build.build_dataflow_cfg(str(a.model), cfg)
        status = "ok" if rc == 0 else f"builder returned {rc}"
    except Exception as e:  # noqa: BLE001
        status = f"exception: {type(e).__name__}: {e}"
    if any(not s["ok"] for s in STEP_LOG):
        status = "failed at " + next(s["step"] for s in STEP_LOG if not s["ok"])
    (a.out / "stage4b_step_log.json").write_text(json.dumps(
        {"model": str(a.model), "status": status, "board": a.board, "clk_ns": a.clk_ns,
         "bitfile": a.bitfile, "fifo": a.fifo, "dsp_min_wbits": a.dsp_min_wbits,
         "weights_in_bram": a.weights_in_bram, "standalone_thresholds": a.standalone_thresholds,
         "target_fps": a.target_fps, "folding_config": str(a.folding_config) if a.folding_config else None,
         "steps": STEP_LOG}, indent=2))
    print(f"\n=== Stage 4B build: {status} ===")
    for s in STEP_LOG:
        print(f"  {'OK ' if s['ok'] else 'ERR'} {s['step']:<36} {s.get('hist_after', s.get('error', {}).get('message'))}")
    print(f"  log: {a.out/'stage4b_step_log.json'}")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
