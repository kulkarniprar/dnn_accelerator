"""
FINN-side evaluator for the design-space exploration (Stages 5-7).

Runs INSIDE the FINN container. Everything FINN-specific lives here so the
optimizer (pareto.py, nsga2.py, stage7_optimize.py) stays plain Python.

Key idea: block decomposition
-----------------------------
The FINN graph of SimpleCNN is a linear chain. Every HW node is assigned to the
block of one MVAU (= one original layer):

  input side  : FMPadding + ConvolutionInputGenerator that feed the MVAU
  the MVAU    : PE, SIMD are the decision variables
  output side : nodes after the MVAU up to the next block's input side
                (max-pool SWG + Pool, GlobalAccPool, Thresholding, Elementwise ops)

Auxiliary nodes are folded as FINN's SetFolding does: the window generator
feeding the MVAU takes the MVAU's SIMD; all others get the smallest PE/SIMD
whose cycles stay within the block's MVAU cycles (see block_attrs).

Because each node's FINN estimate depends only on its own attributes, a design's
estimate is separable:
  throughput cycles = max over blocks,  latency cycles = sum over blocks,
  LUT/BRAM/URAM/DSP = sum over blocks.
So evaluating every legal configuration of every block once (a few hundred FINN
estimator calls) gives the exact FINN estimate of every one of the ~10^7 designs.
stage5_analyze.py checks this against the builder's own report.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

RES_KEYS = ("LUT", "BRAM_18K", "URAM", "DSP")
LAYER_NAMES = ["conv1", "conv2", "conv3", "conv4", "fc"]

# Target device: EDGE Artix-7 board, XC7A50T-1FTG256C. Datasheet capacities, BRAM in 18K units;
# 7-series parts have no UltraRAM. The bitstream flow for this board is hw/artix7/.
BOARDS = {
    "Artix7-50T": {"fpgapart": "xc7a50tftg256-1",
                   "capacity": {"LUT": 32600, "BRAM_18K": 150, "URAM": 0, "DSP": 120}},
}
DEFAULT_BOARD = "Artix7-50T"


def divisors(n: int) -> list:
    n = int(n)
    return [d for d in range(1, n + 1) if n % d == 0]


# ----------------------------------------------------------------------------- FINN access
def load_model(path):
    from qonnx.core.modelwrapper import ModelWrapper
    return ModelWrapper(str(path))


def inst_of(node):
    from qonnx.custom_op.registry import getCustomOp
    return getCustomOp(node)


def is_mvau(node) -> bool:
    return node.op_type.startswith("MVAU") or node.op_type.startswith("MatrixVectorActivation")


def attr_types(inst) -> dict:
    return inst.get_nodeattr_types()


def has_attr(inst, name) -> bool:
    return name in attr_types(inst)


def channels(inst) -> int:
    for fn in (lambda: inst.get_normal_input_shape()[-1],
               lambda: inst.get_normal_input_shape(0)[-1]):
        try:
            return int(fn())
        except Exception:  # noqa: BLE001
            pass
    for k in ("NumChannels", "Channels", "IFMChannels", "MH"):
        if has_attr(inst, k):
            return int(inst.get_nodeattr(k))
    raise RuntimeError(f"cannot determine channel count of {inst.onnx_node.name}")


def node_cycles(inst) -> int:
    return int(inst.get_exp_cycles())


def node_res(inst, fpgapart: str) -> dict:
    try:
        r = inst.node_res_estimation(fpgapart)
    except TypeError:
        r = inst.node_res_estimation()
    return {k: float(r.get(k, 0.0)) for k in RES_KEYS}


# ----------------------------------------------------------------------------- blocks
def discover_blocks(model) -> list:
    nodes = list(model.graph.node)
    mv = [i for i, n in enumerate(nodes) if is_mvau(n)]
    if not mv:
        raise RuntimeError("no MVAU nodes found; is this a 4B model after step_specialize_layers?")
    blocks = []
    for k, i in enumerate(mv):
        name = LAYER_NAMES[k] if len(mv) == len(LAYER_NAMES) else f"layer{k}"
        blocks.append({"name": name, "mvau": nodes[i].name, "in": [], "out": []})

    def feeds_mvau(n) -> bool:
        cur = n
        for _ in range(4):
            cons = model.find_consumer(cur.output[0])
            if cons is None:
                return False
            if is_mvau(cons):
                return True
            if not (cons.op_type.startswith("FMPadding") or cons.op_type.startswith("ConvolutionInputGenerator")):
                return False
            cur = cons
        return False

    for i, n in enumerate(nodes):
        if is_mvau(n):
            continue
        input_side = (n.op_type.startswith("FMPadding") or n.op_type.startswith("ConvolutionInputGenerator")) \
            and feeds_mvau(n)
        if input_side:
            k = next(k for k, j in enumerate(mv) if j > i)
            blocks[k]["in"].append(n.name)
        else:
            prev = [k for k, j in enumerate(mv) if j < i]
            if prev:
                blocks[prev[-1]]["out"].append(n.name)
            else:  # software-ish head node in the partition: attach to first block
                blocks[0]["in"].append(n.name)

    by_name = {n.name: n for n in nodes}
    for b in blocks:
        mi = inst_of(by_name[b["mvau"]])
        b["MW"] = int(mi.get_nodeattr("MW"))
        try:
            b["wbits"] = int(mi.get_weight_datatype().bitwidth())
        except Exception:  # noqa: BLE001
            b["wbits"] = None
        b["MH"] = int(mi.get_nodeattr("MH"))
        swg = [x for x in b["in"] if by_name[x].op_type.startswith("ConvolutionInputGenerator")]
        b["swg"] = swg[0] if swg else None
        b["Cin"] = channels(inst_of(by_name[swg[0]])) if swg else b["MW"]
        b["swg_is_rtl"] = bool(swg) and by_name[swg[0]].op_type.endswith("_rtl")
        b["op_types"] = {x: by_name[x].op_type for x in [b["mvau"]] + b["in"] + b["out"]}
    return blocks


def legal_configs(block: dict, allow_parallel_window: bool = False) -> list:
    pes = divisors(block["MH"])
    if block["swg"]:
        simds = divisors(block["Cin"])
        if allow_parallel_window and block["swg_is_rtl"] and block["MW"] not in simds:
            simds.append(block["MW"])        # RTL SWG outputs the whole window per cycle
    else:
        simds = divisors(block["MW"])
    return [(p, s) for p in pes for s in simds]


def _minimal_fold(inst, attr: str, c: int, target: int) -> int:
    """Smallest divisor of c for `attr` whose node cycles <= target (largest if none)."""
    for d in divisors(c):
        inst.set_nodeattr(attr, int(d))
        if node_cycles(inst) <= target:
            return int(d)
    inst.set_nodeattr(attr, int(c))
    return int(c)


def block_attrs(model, block: dict, pe: int, simd: int) -> dict:
    """Node attribute settings for one block configuration (FINN folding-config format).

    Auxiliary nodes are folded the way FINN's SetFolding does it: the window generator
    feeding the MVAU takes the MVAU's SIMD (min with its channels); every other node
    (FMPadding, max-pool window + Pool, GlobalAccPool, Thresholding, Elementwise) gets
    the SMALLEST legal PE/SIMD whose cycles do not exceed this block's MVAU cycles.
    FINN then inserts width converters where widths differ, as it does for SetFolding.
    (v1 tied all auxiliary nodes to the MVAU width; FINN's FIFO-sizing simulation did
    not complete for such designs.) The result depends only on this block, so the
    separability used by the optimiser still holds."""
    by_name = {n.name: n for n in model.graph.node}
    mi = inst_of(by_name[block["mvau"]])
    mi.set_nodeattr("PE", int(pe))
    mi.set_nodeattr("SIMD", int(simd))
    target = node_cycles(mi)
    out = {block["mvau"]: {"PE": int(pe), "SIMD": int(simd)}}
    for name in block["in"]:
        inst = inst_of(by_name[name])
        if not has_attr(inst, "SIMD"):
            continue
        c = channels(inst)
        if name == block["swg"]:
            a = {"SIMD": int(min(simd, c))}
            if has_attr(inst, "parallel_window"):
                a["parallel_window"] = int(simd > c)
            for k, v in a.items():
                inst.set_nodeattr(k, v)
        else:
            a = {"SIMD": _minimal_fold(inst, "SIMD", c, target)}
        out[name] = a
    outs = block["out"]
    i = 0
    while i < len(outs):
        name = outs[i]
        inst = inst_of(by_name[name])
        key = "PE" if has_attr(inst, "PE") else ("SIMD" if has_attr(inst, "SIMD") else None)
        nxt = outs[i + 1] if i + 1 < len(outs) else None
        if (by_name[name].op_type.startswith("ConvolutionInputGenerator") and nxt
                and by_name[nxt].op_type.startswith("Pool")):
            # max-pool pair: window generator SIMD == Pool PE, smallest value meeting the target
            pinst = inst_of(by_name[nxt])
            c = channels(inst)
            chosen = c
            for d in divisors(c):
                inst.set_nodeattr("SIMD", int(d))
                pinst.set_nodeattr("PE", int(d))
                if max(node_cycles(inst), node_cycles(pinst)) <= target:
                    chosen = d
                    break
            inst.set_nodeattr("SIMD", int(chosen))
            pinst.set_nodeattr("PE", int(chosen))
            out[name] = {"SIMD": int(chosen)}
            if has_attr(inst, "parallel_window"):
                out[name]["parallel_window"] = 0
            out[nxt] = {"PE": int(chosen)}
            i += 2
            continue
        if key:
            out[name] = {key: _minimal_fold(inst, key, channels(inst), target)}
        i += 1
    return out


def apply_attrs(model, attrs: dict) -> None:
    by_name = {n.name: n for n in model.graph.node}
    for name, kv in attrs.items():
        inst = inst_of(by_name[name])
        for k, v in kv.items():
            inst.set_nodeattr(k, v)


def evaluate_nodes(model, names: list, fpgapart: str) -> dict:
    by_name = {n.name: n for n in model.graph.node}
    rows = {}
    for name in names:
        inst = inst_of(by_name[name])
        rows[name] = {"cycles": node_cycles(inst), **node_res(inst, fpgapart)}
    return rows


def evaluate_block(model, block: dict, pe: int, simd: int, fpgapart: str) -> dict:
    attrs = block_attrs(model, block, pe, simd)
    apply_attrs(model, attrs)
    names = [block["mvau"]] + block["in"] + block["out"]
    rows = evaluate_nodes(model, names, fpgapart)
    rec = {"PE": int(pe), "SIMD": int(simd),
           "cycles": max(r["cycles"] for r in rows.values()),
           "latency_cycles": sum(r["cycles"] for r in rows.values()),
           "bottleneck_node": max(rows, key=lambda k: rows[k]["cycles"]),
           "node_attrs": attrs, "node_estimates": rows}
    for k in RES_KEYS:
        rec[k] = sum(r[k] for r in rows.values())
    return rec


def current_folding(model) -> dict:
    out = {}
    for n in model.graph.node:
        inst = inst_of(n)
        kv = {k: int(inst.get_nodeattr(k)) for k in ("PE", "SIMD", "parallel_window") if has_attr(inst, k)}
        if kv:
            out[n.name] = kv
    return out


def write_folding_config(path, node_attrs: dict) -> None:
    cfg = {"Defaults": {}}
    cfg.update(node_attrs)
    Path(path).write_text(json.dumps(cfg, indent=2))
