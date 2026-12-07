#!/usr/bin/env python3
"""
Build the FINN accelerator IP for the EDGE Artix-7 board (XC7A50T-1FTG256C) and export
everything the Vivado project (hw/artix7/vivado/build_vivado.tcl) needs.

--src is an estimate build from hw/stage4b/build_dataflow.py --board Artix7-50T (it keeps
intermediate_models/step_specialize_layers.onnx and stage4b_step_log.json, which names the
FINN-ready model). hw/stage9/build_artix.sh makes these source builds and calls this script.

Run INSIDE the FINN container (hw/finn_shell.sh), from the repo root.

Two modes
---------
retarget  (same folding, same FIFO depths, new FPGA part)
    Starts from <src>/intermediate_models/step_set_fifo_depths.onnx (a build that already
    went through FIFO sizing) and only redoes HLS/RTL IP generation and IP stitching.

        python hw/artix7/finn/build_finn_artix.py retarget --src <fifo-sized build> --name <name>

refold    (new folding chosen so it fits the 50T)
    Starts from <src>/intermediate_models/step_specialize_layers.onnx (before
    folding), tries each candidate in order (highest throughput first), checks
    FINN's resource estimate against the 50T budget and builds the first that fits.
    Candidates are folding JSON files (your DSE output) or 'fps:<N>' (FINN's
    automatic folding for N frames/s).

        python hw/artix7/finn/build_finn_artix.py refold --style auto \
            --src artifacts/hw_builds/artix7/src/p88488 --name a_ours \
            --candidates artifacts/stage8/joint_Artix7-50T/folding/best_acc_ge_1350fps.json

    Add --estimate-only to just print the fit table for all candidates.

Output: artifacts/hw_builds/artix7/<name>/
    stitched_ip/ip/          packaged FINN IP (added to the Vivado project)
    artix_io.json            stream widths, datatypes, shapes (used by Tcl + host)
    finn_ip.tcl              variables sourced by hw/artix7/vivado/build_vivado.tcl
    golden/                  golden input/output of the FINN-ready model (from validate_patch.py)
    report/                  FINN estimates + out-of-context synthesis results
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

# --------------------------------------------------------------------------- #
PARTS = {
    # part: (LUT, FF, BRAM_18K, DSP)
    "xc7a35tftg256-1": (20800, 41600, 100, 90),
    "xc7a50tftg256-1": (32600, 65200, 150, 120),
    "xc7a100tftg256-1": (63400, 126800, 270, 240),
}
DEFAULT_PART = "xc7a50tftg256-1"
# Resources kept free for the host-interface glue (UART, image buffer, LCD).
GLUE_LUT, GLUE_BRAM18 = 1500, 2

# Attributes copied from the source build for nodes the new folding does not set
# (keeps your custom resource-style choices, e.g. step_resource_style).
INHERIT_KEYS = ("ram_style", "resType", "mem_mode", "runtime_writeable_weights",
                "ram_style_thresholds", "depth_trigger_uram", "depth_trigger_bram",
                "impl_style")
FOLDING_KEYS = ("PE", "SIMD", "parallel_window")

PATCHED_DIR = os.path.join("artifacts", "finn_integration", "stage4b", "patched")
OUT_ROOT = os.path.join("artifacts", "hw_builds", "artix7")


def log(msg):
    print("[artix-build] " + msg, flush=True)


def finn_imports():
    try:
        import finn.builder.build_dataflow as build
        import finn.builder.build_dataflow_config as build_cfg
        from qonnx.core.modelwrapper import ModelWrapper
        from qonnx.custom_op.registry import getCustomOp
    except ImportError as e:
        sys.exit("FINN not importable (%s). Run this inside your FINN docker/env." % e)
    return build, build_cfg, ModelWrapper, getCustomOp


# --------------------------------------------------------------------------- #
# Model helpers
# --------------------------------------------------------------------------- #
CLEAR_NODE_ATTRS = ("code_gen_dir_ipgen", "ipgen_path", "ip_path", "ip_vlnv",
                    "code_gen_dir_cppsim", "executable_path", "rtlsim_so", "rtlsim_trace")
CLEAR_META = ("vivado_stitch_proj", "vivado_stitch_vlnv", "vivado_stitch_ifnames",
              "wrapper_filename", "vivado_pynq_proj", "vivado_synth_rpt", "bitfile",
              "hw_handoff", "platform", "res_total_ooc_synth", "exec_mode")


def clean_model(src_onnx, dst_onnx):
    """Drop all paths to previously generated code so FINN regenerates it."""
    _, _, ModelWrapper, getCustomOp = finn_imports()
    model = ModelWrapper(src_onnx)
    n_cleared = 0
    for node in model.graph.node:
        try:
            inst = getCustomOp(node)
        except Exception:
            continue
        for a in CLEAR_NODE_ATTRS:
            try:
                if inst.get_nodeattr(a) not in ("", None):
                    inst.set_nodeattr(a, "")
                    n_cleared += 1
            except Exception:
                pass
    for k in CLEAR_META:
        if model.get_metadata_prop(k) is not None:
            model.set_metadata_prop(k, "")
    model.save(dst_onnx)
    log("cleaned %s -> %s (%d stale attrs cleared)" % (os.path.basename(src_onnx), dst_onnx, n_cleared))
    return dst_onnx


def inherit_styles(model_path, src_build, folding_json):
    """Copy non-folding attributes (ram_style, mem_mode, ...) from the source build."""
    _, _, ModelWrapper, getCustomOp = finn_imports()
    src_cfg_p = os.path.join(src_build, "final_hw_config.json")
    if not os.path.exists(src_cfg_p):
        log("no final_hw_config.json in source build -> styles not inherited")
        return
    with open(src_cfg_p) as f:
        src_cfg = json.load(f)
    fold = {}
    if folding_json and os.path.exists(folding_json):
        with open(folding_json) as f:
            fold = json.load(f)
    model = ModelWrapper(model_path)
    n = 0
    for node in model.graph.node:
        if node.name not in src_cfg:
            continue
        inst = getCustomOp(node)
        for k in INHERIT_KEYS:
            if k in src_cfg[node.name] and k not in fold.get(node.name, {}):
                try:
                    inst.set_nodeattr(k, src_cfg[node.name][k])
                    n += 1
                except Exception:
                    pass
    model.save(model_path)
    log("inherited %d style attributes from %s" % (n, src_cfg_p))


def force_bram(model_path, thr_trigger):
    """Move weight memories (MVAU/VVAU) and threshold tables into block RAM."""
    _, _, ModelWrapper, getCustomOp = finn_imports()
    model = ModelWrapper(model_path)
    changes = []
    for node in model.graph.node:
        try:
            inst = getCustomOp(node)
        except Exception:
            continue
        op = node.op_type
        attrs = inst.get_nodeattr_types()
        if op.startswith(("MVAU", "VVAU")):
            if "mem_mode" in attrs and inst.get_nodeattr("mem_mode") != "internal_decoupled":
                inst.set_nodeattr("mem_mode", "internal_decoupled")
                changes.append("%s.mem_mode=internal_decoupled" % node.name)
            if "ram_style" in attrs and inst.get_nodeattr("ram_style") != "block":
                inst.set_nodeattr("ram_style", "block")
                changes.append("%s.ram_style=block" % node.name)
        elif op.startswith("Thresholding") and thr_trigger:
            if "depth_trigger_bram" in attrs:
                inst.set_nodeattr("depth_trigger_bram", int(thr_trigger))
                changes.append("%s.depth_trigger_bram=%d" % (node.name, thr_trigger))
            if "depth_trigger_uram" in attrs:
                inst.set_nodeattr("depth_trigger_uram", NO_URAM_DEPTH)   # Artix-7 has no URAM
            elif "ram_style" in attrs:
                inst.set_nodeattr("ram_style", "block")
                changes.append("%s.ram_style=block" % node.name)
    model.save(model_path)
    log("style=bram: %d changes: %s" % (len(changes), ", ".join(changes) or "-"))


def _node_res(inst, part):
    try:
        r = inst.node_res_estimation(part)
    except TypeError:
        r = inst.node_res_estimation()
    return float(r.get("LUT", 0)), float(r.get("BRAM_18K", 0)), float(r.get("URAM", 0))


def set_thr_mode(inst, mode, thr_trigger):
    """Thresholding_rtl memory placement.
    FINN rule: both triggers 0 -> all LUT-RAM; otherwise depth >= uram_trigger -> URAM,
    else depth >= bram_trigger -> BRAM, else LUT-RAM (so a 0 trigger means 'always')."""
    if mode == "lut":
        inst.set_nodeattr("depth_trigger_bram", 0)
        inst.set_nodeattr("depth_trigger_uram", 0)
    else:
        inst.set_nodeattr("depth_trigger_bram", int(thr_trigger))
        inst.set_nodeattr("depth_trigger_uram", NO_URAM_DEPTH)


def auto_thresholds(model_path, part, lut_frac, bram_frac, thr_trigger):
    """Choose per threshold layer: LUT-RAM or BRAM, so that both budgets are met.
    Brute force over all 2^k assignments using FINN's per-node estimates."""
    _, _, ModelWrapper, getCustomOp = finn_imports()
    model = ModelWrapper(model_path)
    thr, nodes_all = [], []
    tot_lut = tot_bram = 0.0
    for node in model.graph.node:
        try:
            inst = getCustomOp(node)
        except Exception:
            continue
        l, b, _ = _node_res(inst, part)
        tot_lut += l
        tot_bram += b
        types = inst.get_nodeattr_types()
        if node.op_type.startswith("Thresholding") and "depth_trigger_bram" in types and "depth_trigger_uram" in types:
            cur = (inst.get_nodeattr("depth_trigger_bram"), inst.get_nodeattr("depth_trigger_uram"))
            set_thr_mode(inst, "lut", thr_trigger)
            l0, b0, _ = _node_res(inst, part)
            set_thr_mode(inst, "bram", thr_trigger)
            l1, b1, u1 = _node_res(inst, part)
            inst.set_nodeattr("depth_trigger_bram", cur[0])
            inst.set_nodeattr("depth_trigger_uram", cur[1])
            thr.append((node.name, inst, (l0, b0), (l1, b1), (l, b)))
    if not thr:
        log("auto: no Thresholding_rtl layers")
        return None
    rest_lut = tot_lut - sum(t[4][0] for t in thr)
    rest_bram = tot_bram - sum(t[4][1] for t in thr)
    lut, _, bram, _ = PARTS[part]
    lut_lim, bram_lim = lut * lut_frac - GLUE_LUT, bram * bram_frac - GLUE_BRAM18
    best = None
    for mask in range(1 << len(thr)):
        L, B = rest_lut, rest_bram
        for i, t in enumerate(thr):
            c = t[3] if (mask >> i) & 1 else t[2]
            L += c[0]
            B += c[1]
        score = max(L / lut_lim, B / bram_lim)
        if best is None or score < best[0]:
            best = (score, mask, L, B)
    score, mask, L, B = best
    chosen = []
    for i, t in enumerate(thr):
        to_bram = bool((mask >> i) & 1)
        set_thr_mode(t[1], "bram" if to_bram else "lut", thr_trigger)
        chosen.append("%s->%s" % (t[0], "BRAM" if to_bram else "LUT"))
    model.save(model_path)
    log("auto thresholds: %s | est. LUT %.0f / %.0f, BRAM18 %.0f / %.0f%s" % (
        ", ".join(chosen), L, lut_lim, B, bram_lim, "" if score <= 1 else "  (no assignment fits)"))
    return {"assignment": chosen, "LUT": L, "BRAM_18K": B, "fits": score <= 1}


NO_URAM_DEPTH = 1 << 24   # a depth no memory reaches -> URAM never selected

MEM_ATTRS = ("PE", "SIMD", "mem_mode", "ram_style", "resType", "depth_trigger_bram",
             "depth_trigger_uram", "impl_style", "depth")


def cmd_diagnose(a):
    """Per-layer resource estimate + memory configuration of an estimate build."""
    _, _, ModelWrapper, getCustomOp = finn_imports()
    d = a.dir.rstrip("/")
    with open(os.path.join(d, "report", "estimate_layer_resources.json")) as f:
        est = json.load(f)
    onnx = None
    for name in ("step_generate_estimate_reports", "step_minimize_bit_width",
                 "step_apply_folding_config", "step_target_fps_parallelization"):
        p = os.path.join(d, "intermediate_models", name + ".onnx")
        if os.path.exists(p):
            onnx = p
            break
    attrs = {}
    if onnx:
        model = ModelWrapper(onnx)
        for node in model.graph.node:
            try:
                inst = getCustomOp(node)
            except Exception:
                continue
            types = inst.get_nodeattr_types()
            attrs[node.name] = {k: inst.get_nodeattr(k) for k in MEM_ATTRS if k in types}
    rows = [(k, v) for k, v in est.items() if k != "total" and isinstance(v, dict)]
    rows.sort(key=lambda kv: -float(kv[1].get("LUT", 0)))
    tot = est.get("total", {})
    print("%-34s %8s %6s %7s %5s  %s" % ("layer", "LUT", "%tot", "BRAM18", "URAM", "config"))
    for k, v in rows:
        lut = float(v.get("LUT", 0))
        print("%-34s %8.0f %5.1f%% %7.1f %5.0f  %s" % (k, lut, 100 * lut / max(float(tot.get("LUT", 1)), 1),
                                                       float(v.get("BRAM_18K", 0)), float(v.get("URAM", 0)),
                                                       attrs.get(k, "")))
    print("%-34s %8.0f %6s %7.1f %5.0f" % ("TOTAL", float(tot.get("LUT", 0)), "", float(tot.get("BRAM_18K", 0)),
                                         float(tot.get("URAM", 0))))


def read_estimate(out_dir):
    p = os.path.join(out_dir, "report", "estimate_layer_resources.json")
    with open(p) as f:
        d = json.load(f)
    tot = d.get("total") or {}
    perf = {}
    pp = os.path.join(out_dir, "report", "estimate_network_performance.json")
    if os.path.exists(pp):
        with open(pp) as f:
            perf = json.load(f)
    return {"LUT": float(tot.get("LUT", 0)), "BRAM_18K": float(tot.get("BRAM_18K", 0)),
            "DSP": float(tot.get("DSP", 0)), "URAM": float(tot.get("URAM", 0)),
            "fps": perf.get("estimated_throughput_fps")}


def fits(est, part, lut_frac, bram_frac):
    lut, _, bram, dsp = PARTS[part]
    lut_lim = lut * lut_frac - GLUE_LUT
    bram_lim = bram * bram_frac - GLUE_BRAM18
    ok = est["LUT"] <= lut_lim and est["BRAM_18K"] <= bram_lim and est["DSP"] <= dsp and est["URAM"] == 0
    return ok, {"LUT_limit": lut_lim, "BRAM18_limit": bram_lim,
                "LUT_pct": 100 * est["LUT"] / lut, "BRAM_pct": 100 * est["BRAM_18K"] / bram}


# --------------------------------------------------------------------------- #
# FINN runs
# --------------------------------------------------------------------------- #
def make_cfg(out_dir, part, clk_ns, steps, outputs, **kw):
    _, build_cfg, _, _ = finn_imports()
    O = build_cfg.DataflowOutputType
    gen = [getattr(O, o) for o in outputs if hasattr(O, o)]
    return build_cfg.DataflowBuildConfig(
        output_dir=out_dir, fpga_part=part, synth_clk_period_ns=clk_ns,
        steps=steps, generate_outputs=gen, save_intermediate_models=True,
        verbose=True, **kw)


def run_finn(model_path, cfg):
    build, _, _, _ = finn_imports()
    rc = build.build_dataflow_cfg(model_path, cfg)
    if rc != 0:
        sys.exit("FINN build failed (see %s/build_dataflow.log)" % cfg.output_dir)


def fifo_kwargs(strategy):
    _, build_cfg, _, _ = finn_imports()
    if strategy == "off":
        return {"auto_fifo_depths": False}
    m = getattr(build_cfg, "AutoFIFOSizingMethod", None)
    kw = {"auto_fifo_depths": True}
    if m is not None:
        kw["auto_fifo_strategy"] = getattr(m, strategy.upper())
    return kw


def finn_step_names():
    """Names of the build steps this FINN version knows (None if it can't be determined)."""
    names = set()
    try:
        import finn.builder.build_dataflow_steps as bds
        lk = getattr(bds, "build_dataflow_step_lookup", None)
        if isinstance(lk, dict):
            names |= set(lk.keys())
        names |= {n for n in dir(bds) if n.startswith("step_")}
    except Exception:
        pass
    try:
        import finn.builder.build_dataflow_phases as bdp
        names |= {n for n in dir(bdp) if n.startswith("step_")}
        lk = getattr(bdp, "build_dataflow_step_lookup", None) or getattr(bdp, "phase_lookup", None)
        if isinstance(lk, dict):
            names |= set(lk.keys())
    except Exception:
        pass
    return names or None


def ooc_step_name():
    names = finn_step_names()
    if names is None:
        return "step_out_of_context_synthesis"
    for cand in ("step_out_of_context_synthesis", "step_ooc_synthesis", "step_synthesize_ooc"):
        if cand in names:
            return cand
    for n in sorted(names):
        if "ooc" in n or "out_of_context" in n:
            return n
    return None


def back_end(model_path, out_dir, part, clk_ns, ooc, start_with_fifo, fifo):
    steps = ["step_hw_codegen", "step_hw_ipgen"]
    kw = {}
    if start_with_fifo:
        steps.append("step_set_fifo_depths")
        kw.update(fifo_kwargs(fifo))
    steps.append("step_create_stitched_ip")
    outputs = ["STITCHED_IP"]
    if ooc:
        name = ooc_step_name()
        if name:
            steps.append(name)
            outputs.append("OOC_SYNTH")
        else:
            log("this FINN has no out-of-context synthesis step -> skipped (Vivado reports real numbers)")
    cfg = make_cfg(out_dir, part, clk_ns, steps, outputs, **kw)
    run_finn(model_path, cfg)
    last = steps[-1]
    return os.path.join(out_dir, "intermediate_models", last + ".onnx")


# --------------------------------------------------------------------------- #
# Export for Vivado + host
# --------------------------------------------------------------------------- #
def export_io(final_onnx, out_dir, src_build, part, clk_ns, mode_info):
    _, _, ModelWrapper, getCustomOp = finn_imports()
    model = ModelWrapper(final_onnx)
    first = getCustomOp(model.graph.node[0])
    last = getCustomOp(model.graph.node[-1])
    in_fold = list(first.get_folded_input_shape())
    out_fold = list(last.get_folded_output_shape())
    in_w = int(first.get_instream_width_padded())
    out_w = int(last.get_outstream_width_padded())
    idt = model.get_tensor_datatype(model.graph.input[0].name)
    odt = model.get_tensor_datatype(model.graph.output[0].name)
    io = {
        "name": os.path.basename(out_dir.rstrip("/")), "part": part, "clk_mhz": 1000.0 / clk_ns,
        "in_width": in_w, "in_words_per_image": int(np.prod(in_fold[1:-1])),
        "in_elems_per_word": int(in_fold[-1]), "idt": idt.name, "idt_bits": int(idt.bitwidth()),
        "ishape_normal": list(model.get_tensor_shape(model.graph.input[0].name)),
        "ishape_folded": in_fold,
        "out_width": out_w, "out_words_per_image": int(np.prod(out_fold[1:-1])),
        "out_elems_per_word": int(out_fold[-1]), "odt": odt.name, "odt_bits": int(odt.bitwidth()),
        "odt_signed": bool(odt.signed()),
        "oshape_normal": list(model.get_tensor_shape(model.graph.output[0].name)),
        "oshape_folded": out_fold,
        "ifnames": model.get_metadata_prop("vivado_stitch_ifnames"),
        "vlnv": model.get_metadata_prop("vivado_stitch_vlnv"),
        "source_build": src_build, "mode": mode_info,
    }
    if io["in_width"] % 8 or io["out_width"] % 8:
        sys.exit("stream widths must be byte multiples (got in=%d out=%d)" % (in_w, out_w))
    ifn = json.loads(io["ifnames"] or "{}")
    if ifn:
        s = [x[0] if isinstance(x, list) else x for x in ifn.get("s_axis", [])]
        m = [x[0] if isinstance(x, list) else x for x in ifn.get("m_axis", [])]
        if s != ["s_axis_0"] or m != ["m_axis_0"] or ifn.get("aximm") or ifn.get("axilite"):
            sys.exit("unexpected FINN interfaces %s: top_artix7.v expects one s_axis_0 + one "
                     "m_axis_0 and no AXI-lite/MM (use internal weights, no runtime-writable)." % ifn)

    # packaged IP: FINN copies the stitch project into <out>/stitched_ip
    ip_repo = os.path.join(out_dir, "stitched_ip", "ip")
    if not os.path.isdir(ip_repo):
        proj = model.get_metadata_prop("vivado_stitch_proj") or ""
        ip_repo = os.path.join(proj, "ip")
    io["ip_repo"] = os.path.relpath(ip_repo, out_dir)

    # performance / resources
    for fn, key in (("estimate_network_performance.json", "finn_estimate"),
                    ("ooc_synth_and_timing.json", "ooc_synth")):
        p = os.path.join(out_dir, "report", fn)
        if os.path.exists(p):
            with open(p) as f:
                io[key] = json.load(f)
    try:
        io["finn_estimate_resources"] = read_estimate(out_dir)
    except Exception:
        pass

    # golden I/O + model name: the FINN-ready model the source build was made from
    # (stage4b_step_log.json written by hw/stage4b/build_dataflow.py), e.g.
    # artifacts/stage8/patched/p88488_finn_ready.onnx -> model "p88488", golden files next to it.
    model_path = None
    meta_p = os.path.join(src_build, "stage4b_step_log.json")
    if os.path.exists(meta_p):
        with open(meta_p) as f:
            model_path = json.load(f).get("model")
    if model_path:
        model_name = os.path.basename(model_path).replace("_finn_ready.onnx", "").replace(".onnx", "")
        gsrc = os.path.dirname(model_path)
        if not os.path.isdir(gsrc):                     # absolute path from inside the container
            gsrc = PATCHED_DIR if model_name.startswith("simplecnn") else os.path.join("artifacts", "stage8", "patched")
    else:
        log("WARNING: no stage4b_step_log.json in %s; model name guessed" % src_build)
        model_name = "simplecnn_int8" if "base" in os.path.basename(src_build) else "unknown"
        gsrc = PATCHED_DIR
    io["model"] = model_name
    gdir = os.path.join(out_dir, "golden")
    os.makedirs(gdir, exist_ok=True)
    for kind in ("input", "output"):
        for suf in ("_golden_%s.npy" % kind, "_golden_%s_0.npy" % kind):
            p = os.path.join(gsrc, model_name + suf)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(gdir, "golden_%s.npy" % kind))
                break
        else:
            log("WARNING: no golden %s for %s in %s" % (kind, model_name, gsrc))
    vdir = os.path.join(src_build, "verification_output")
    if os.path.isdir(vdir):
        for fn in os.listdir(vdir):
            if fn.startswith("verify_") and fn.endswith(".npy"):
                shutil.copy2(os.path.join(vdir, fn), os.path.join(gdir, fn))

    with open(os.path.join(out_dir, "artix_io.json"), "w") as f:
        json.dump(io, f, indent=2, default=str)

    generics = ("IN_W={in_width} IN_WORDS={in_words_per_image} OUT_W={out_width} "
                "OUT_WORDS={out_words_per_image} OUT_ELEM_W={odt_bits} "
                "OUT_ELEMS_PER_WORD={out_elems_per_word} OUT_SIGNED={s} CLK_MHZ={clk}").format(
        s=int(io["odt_signed"]), clk=int(round(io["clk_mhz"])), **io)
    with open(os.path.join(out_dir, "finn_ip.tcl"), "w") as f:
        f.write("# generated by build_finn_artix.py\n")
        f.write("set FINN_BUILD_NAME {%s}\n" % io["name"])
        f.write("set FINN_PART {%s}\n" % part)
        f.write("set FINN_IP_REPO [file normalize [file join [file dirname [info script]] {%s}]]\n" % io["ip_repo"])
        f.write("set FINN_VLNV {%s}\n" % io["vlnv"])
        f.write("set FINN_CLK_MHZ %d\n" % int(round(io["clk_mhz"])))
        f.write("set FINN_GENERICS {%s}\n" % generics)
    log("exported artix_io.json + finn_ip.tcl")
    log("  input : %d-bit words x %d per image (%s)" % (in_w, io["in_words_per_image"], idt.name))
    log("  output: %d-bit words x %d per image (%s, %d per word)" % (
        out_w, io["out_words_per_image"], odt.name, io["out_elems_per_word"]))
    return io


# --------------------------------------------------------------------------- #
def cmd_retarget(a):
    src = a.src.rstrip("/")
    out = os.path.abspath(os.path.join(OUT_ROOT, a.name))
    os.makedirs(out, exist_ok=True)
    start = os.path.join(src, "intermediate_models", "step_set_fifo_depths.onnx")
    if not os.path.exists(start):
        sys.exit("missing %s" % start)
    # copy estimate reports from the source (same folding)
    for fn in ("estimate_layer_resources.json", "estimate_network_performance.json"):
        p = os.path.join(src, "report", fn)
        if os.path.exists(p):
            os.makedirs(os.path.join(out, "report"), exist_ok=True)
            shutil.copy2(p, os.path.join(out, "report", fn))
    try:
        est = read_estimate(out)
        ok, lim = fits(est, a.part, a.lut_frac, a.bram_frac)
        log("source estimate: LUT %.0f (%.0f%%), BRAM18 %.0f (%.0f%%) on %s -> %s" % (
            est["LUT"], lim["LUT_pct"], est["BRAM_18K"], lim["BRAM_pct"], a.part, "fits" if ok else "OVER BUDGET"))
        if not ok and not a.force:
            sys.exit("Estimate exceeds the budget. Use 'refold' or --force.")
    except FileNotFoundError:
        pass
    model = clean_model(start, os.path.join(out, "start_retarget.onnx"))
    final = back_end(model, out, a.part, a.clk_ns, not a.no_ooc, start_with_fifo=False, fifo="off")
    export_io(final, out, src, a.part, a.clk_ns, {"mode": "retarget", "from": "step_set_fifo_depths"})
    log("DONE -> %s" % out)


def cmd_refold(a):
    src = a.src.rstrip("/")
    start = os.path.join(src, "intermediate_models", "step_specialize_layers.onnx")
    if not os.path.exists(start):
        sys.exit("missing %s" % start)
    base_out = os.path.abspath(os.path.join(OUT_ROOT, a.name))
    table = []
    chosen = None
    for i, cand in enumerate(a.candidates):
        tag = os.path.splitext(os.path.basename(cand))[0] if not cand.startswith("fps:") else "fps" + cand[4:]
        out = base_out + "__est_" + tag + ("" if a.style == "inherit" else "_" + a.style)
        os.makedirs(out, exist_ok=True)
        model = clean_model(start, os.path.join(out, "start_refold.onnx"))
        kw = {}
        if cand.startswith("fps:"):
            kw["target_fps"] = int(cand[4:])
            steps = ["step_target_fps_parallelization", "step_minimize_bit_width", "step_generate_estimate_reports"]
            fold_json = None
        else:
            kw["folding_config_file"] = os.path.abspath(cand)
            steps = ["step_apply_folding_config", "step_minimize_bit_width", "step_generate_estimate_reports"]
            fold_json = cand
        # phase 1a: fold
        cfg = make_cfg(out, a.part, a.clk_ns, steps[:1], ["ESTIMATE_REPORTS"], **kw)
        run_finn(model, cfg)
        folded = os.path.join(out, "intermediate_models", steps[0] + ".onnx")
        if a.style == "inherit":
            inherit_styles(folded, src, fold_json)
        if a.style in ("bram", "auto"):
            inherit_styles(folded, src, fold_json)
            force_bram(folded, a.thr_bram_trigger)
        # phase 1b: bit widths + estimates
        cfg = make_cfg(out, a.part, a.clk_ns, steps[1:], ["ESTIMATE_REPORTS"], **kw)
        run_finn(folded, cfg)
        if a.style == "auto":
            m = os.path.join(out, "intermediate_models", "step_generate_estimate_reports.onnx")
            tmp = os.path.join(out, "thr_auto.onnx")
            shutil.copy2(m, tmp)
            if auto_thresholds(tmp, a.part, a.lut_frac, a.bram_frac, a.thr_bram_trigger) is not None:
                cfg = make_cfg(out, a.part, a.clk_ns, ["step_generate_estimate_reports"], ["ESTIMATE_REPORTS"], **kw)
                run_finn(tmp, cfg)
        est = read_estimate(out)
        ok, lim = fits(est, a.part, a.lut_frac, a.bram_frac)
        table.append((cand, est, lim, ok, out))
        why = [] if ok else [n for n, bad in (("LUT", est["LUT"] > lim["LUT_limit"]),
                                              ("BRAM", est["BRAM_18K"] > lim["BRAM18_limit"]),
                                              ("URAM", est["URAM"] > 0)) if bad]
        fps_s = "%.0f" % est["fps"] if est["fps"] else "?"
        log("candidate %-44s fps=%-6s LUT=%6.0f (%5.1f%%) BRAM18=%4.0f (%5.1f%%) URAM=%3.0f DSP=%3.0f  %s" % (
            os.path.basename(cand), fps_s, est["LUT"], lim["LUT_pct"], est["BRAM_18K"], lim["BRAM_pct"],
            est["URAM"], est["DSP"], "FITS" if ok else "too big: " + "+".join(why)))
        if ok and chosen is None:
            chosen = (cand, out)
            if not a.estimate_only:
                break
    with open(base_out + "__fit_table.json", "w") as f:
        json.dump([{"candidate": c, "estimate": e, "limits": l, "fits": o} for c, e, l, o, _ in table], f, indent=2)
    if a.estimate_only:
        log("estimate-only: see %s__fit_table.json" % base_out)
        return
    if chosen is None:
        sys.exit("No candidate fits the %s budget. Try lower 'fps:<N>' candidates." % a.part)
    cand, est_dir = chosen
    out = base_out
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(est_dir, out)
    log("building chosen candidate %s in %s" % (cand, out))
    model = os.path.join(out, "intermediate_models", "step_generate_estimate_reports.onnx")
    final = back_end(model, out, a.part, a.clk_ns, not a.no_ooc, start_with_fifo=True, fifo=a.fifo)
    export_io(final, out, src, a.part, a.clk_ns, {"mode": "refold", "candidate": cand})
    log("DONE -> %s" % out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("retarget", "refold"):
        p = sub.add_parser(name)
        p.add_argument("--src", required=True, help="estimate build from hw/stage4b/build_dataflow.py, e.g. artifacts/hw_builds/artix7/src/p88488")
        p.add_argument("--name", required=True, help="output name under artifacts/hw_builds/artix7/")
        p.add_argument("--part", default=DEFAULT_PART, choices=sorted(PARTS))
        p.add_argument("--clk-ns", type=float, default=10.0, help="accelerator clock period (default 10 ns = 100 MHz)")
        p.add_argument("--lut-frac", type=float, default=0.80, help="max fraction of LUTs for FINN (default 0.80)")
        p.add_argument("--bram-frac", type=float, default=0.90)
        p.add_argument("--no-ooc", action="store_true", help="skip FINN out-of-context synthesis")
        if name == "retarget":
            p.add_argument("--force", action="store_true", help="build even if the estimate is over budget")
        else:
            p.add_argument("--candidates", nargs="+", required=True,
                           help="folding JSONs and/or fps:<N>, highest throughput first")
            p.add_argument("--fifo", default="largefifo_rtlsim", choices=["largefifo_rtlsim", "characterize", "off"],
                           help="FIFO sizing (off = keep shallow FIFOs; safe for a plain feed-forward CNN)")
            p.add_argument("--estimate-only", action="store_true")
            p.add_argument("--style", default="inherit", choices=["inherit", "default", "bram", "auto"],
                           help="memory style: inherit = copy from source build; default = FINN defaults; "
                                "bram = weights + thresholds in block RAM (saves LUTs); "
                                "auto = per threshold layer LUT or BRAM, whichever mix fits (recommended)")
            p.add_argument("--thr-bram-trigger", type=int, default=64,
                           help="with --style bram: threshold tables at least this deep go to BRAM (0 = leave)")
    p = sub.add_parser("diagnose", help="per-layer LUT/BRAM estimate of a build dir")
    p.add_argument("dir")
    a = ap.parse_args()
    {"retarget": cmd_retarget, "refold": cmd_refold, "diagnose": cmd_diagnose}[a.cmd](a)


if __name__ == "__main__":
    main()
