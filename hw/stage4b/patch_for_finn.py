#!/usr/bin/env python3
"""
Stage 4B.1 - FINN-compatibility patch for the SimpleCNN QONNX models.

Why this exists
---------------
The Stage 4B conversion attempt (phase_e_convert.py) stopped at
ConvertQuantActToMultiThreshold with:

    ValueError: FINN only supports unsigned and non-narrow Quant nodes for Relu activations.

The exported graph also has three other properties that would stop FINN later:

  P1  Relu -> signed Quant        (quant_conv3, quant_conv4)        -> the error above
  P2  Relu -> MaxPool -> Quant    (blocks 1 and 2): no FINN handler absorbs a
      Relu that is not directly followed by a Quant, so a float Relu node would
      be left in the graph and has no hardware implementation.
  P3  conv1 receives a float tensor. A FINN MVAU needs integer inputs.
  P4  Every Quant node (weights and activations) shares the same bit-width
      constant initialisers. Editing one in place would silently change the
      bit width of the weight quantisers too.

What the patch does (each step stated with its numerical effect)
----------------------------------------------------------------
  T1  Reorder  Relu -> MaxPool -> Quant   into   Relu -> Quant -> MaxPool.
      EXACT: Quant (round + clip) is monotone non-decreasing, so
      Quant(max(x)) == max(Quant(x)) element-wise.

  T2  For every activation Quant whose input is provably >= 0 (fed by a Relu, or by
      an unsigned Quant through MaxPool / GlobalAveragePool / ...):
      signed b-bit -> unsigned (b-1)-bit, same scale, zero-point 0, narrow=0.
      EXACT: the input is >= 0, so a signed b-bit quantiser can only produce
      codes 0 .. 2^(b-1)-1, which is precisely the unsigned (b-1)-bit range.
      Covers quant_pool1/2, quant_conv3/4 and quant_gap (FINN's Thresholding
      rejects negative thresholds on an unsigned input).
      Each patched node gets its OWN new bit-width initialiser (fixes P4).
         INT8 model : 8-bit signed  -> 7-bit unsigned (128 levels, 127 thresholds)
         mixed conv4: 4-bit signed  -> 3-bit unsigned (8 levels,   7 thresholds)

  T3  Integer input. The graph input becomes the INT<n> code q of the normalised
      image (n = --input-bits, default 8), followed by Mul(s_in):
          q = clip(round(x_norm / s_in), -2^(n-1), 2^(n-1)-1)
      s_in = max over channels of max(mean/std, (1-mean)/std) / (2^(n-1)-1), so the full
      normalised CIFAR-10 range is covered with no clipping. Zero padding of conv1
      stays exact because q = 0 <=> x = 0.
      APPROXIMATE: this is the only step that changes numbers. Its step size
      (~0.0167) is close to one 8-bit pixel step in normalised units (~0.016),
      so the expected accuracy change is very small, but it must be measured
      (validate_patch.py does that).

Outputs (per model)
-------------------
  <stem>_finn_exact.onnx   T1 + T2 only, float input. Must match the original
                           model bit-for-bit (validation gate 1).
  <stem>_finn_ready.onnx   T1 + T2 + T3, INT8 input. The model FINN consumes.
  <stem>_patch_report.json Every edit made, with before/after values.

Usage (inside the FINN container started with hw/finn_shell.sh)
---------------------------------
  python patch_for_finn.py --model $PROJ/artifacts/finn_export/exported_models/simplecnn_int8.onnx \
                           --out-dir $PROJ/artifacts/finn_integration/stage4b/patched
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

CIFAR_MEAN = [0.4914, 0.4822, 0.4465]   # configs/baseline.yaml
CIFAR_STD = [0.2470, 0.2435, 0.2616]


# ----------------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def attrs(node) -> dict:
    out = {}
    for a in node.attribute:
        v = helper.get_attribute_value(a)
        out[a.name] = v.decode() if isinstance(v, bytes) else v
    return out


def set_int_attr(node, name: str, value: int) -> None:
    for a in node.attribute:
        if a.name == name:
            a.i = int(value)
            return
    node.attribute.append(helper.make_attribute(name, int(value)))


class Graph:
    def __init__(self, model: onnx.ModelProto):
        self.m = model
        self.g = model.graph

    def init(self, name):
        for i in self.g.initializer:
            if i.name == name:
                return numpy_helper.to_array(i)
        return None

    def add_init(self, name, value):
        arr = np.asarray(value, dtype=np.float32)
        self.g.initializer.append(numpy_helper.from_array(arr, name))
        return name

    def producer(self, tensor):
        for n in self.g.node:
            if tensor in n.output:
                return n
        return None

    def consumers(self, tensor):
        return [n for n in self.g.node if tensor in n.input]

    def is_act_quant(self, n):
        # activation quantisers have a non-initialiser data input
        return n.op_type == "Quant" and self.init(n.input[0]) is None


def toposort(graph: onnx.GraphProto) -> None:
    avail = {i.name for i in graph.input} | {i.name for i in graph.initializer} | {""}
    pending = list(graph.node)
    ordered = []
    while pending:
        progressed = False
        for n in list(pending):
            if all(i in avail for i in n.input):
                ordered.append(n)
                avail.update(n.output)
                pending.remove(n)
                progressed = True
        if not progressed:
            raise RuntimeError("graph has a cycle or dangling input: "
                               + ", ".join(n.name for n in pending))
    del graph.node[:]
    graph.node.extend(ordered)


def input_scale(mean, std, bits: int = 8) -> float:
    lim = max(max(m / s, (1.0 - m) / s) for m, s in zip(mean, std))
    return float(lim / (2 ** (bits - 1) - 1))


def set_finn_datatype(model: onnx.ModelProto, tensor: str, dtype: str) -> None:
    """Same storage qonnx ModelWrapper.set_tensor_datatype uses."""
    g = model.graph
    for qa in g.quantization_annotation:
        if qa.tensor_name == tensor:
            for kv in qa.quant_parameter_tensor_names:
                if kv.key == "finn_datatype":
                    kv.value = dtype
                    return
            qa.quant_parameter_tensor_names.append(
                onnx.StringStringEntryProto(key="finn_datatype", value=dtype))
            return
    qa = onnx.TensorAnnotation(tensor_name=tensor)
    qa.quant_parameter_tensor_names.append(
        onnx.StringStringEntryProto(key="finn_datatype", value=dtype))
    g.quantization_annotation.append(qa)


# ----------------------------------------------------------------------------- transforms
def t1_quant_before_maxpool(G: Graph, log: list) -> None:
    for mp in [n for n in G.g.node if n.op_type == "MaxPool"]:
        relu = G.producer(mp.input[0])
        cons = G.consumers(mp.output[0])
        if relu is None or relu.op_type != "Relu" or len(cons) != 1 or not G.is_act_quant(cons[0]):
            continue
        q = cons[0]
        if len(G.consumers(relu.output[0])) != 1:
            raise RuntimeError(f"{relu.name} output has more than one consumer; refusing to reorder")
        r_out, p_out, q_out = relu.output[0], mp.output[0], q.output[0]
        # Relu -> Quant -> MaxPool, keeping the MaxPool output name equal to the old
        # Quant output so all downstream nodes are untouched.
        q.input[0] = r_out
        q.output[0] = p_out          # reuse tensor name as the Quant -> MaxPool link
        mp.input[0] = p_out
        mp.output[0] = q_out
        log.append({"transform": "T1_reorder_quant_before_maxpool", "relu": relu.name,
                    "quant": q.name, "maxpool": mp.name, "exact": True})
    toposort(G.g)


# ops whose output is >= 0 whenever their (data) input is >= 0
NONNEG_PRESERVING = {"MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool",
                     "Flatten", "Reshape", "Transpose", "Identity", "Squeeze", "Unsqueeze"}


def t2_unsigned_after_relu(G: Graph, log: list) -> None:
    """Signed b-bit -> unsigned (b-1)-bit for every activation Quant whose input is
    provably >= 0: fed by a Relu, by an unsigned Quant, or through ops that preserve
    non-negativity (MaxPool, GlobalAveragePool, ...). Walks the graph in topological
    order so a Quant made unsigned here makes its consumers' inputs non-negative too
    (needed for quant_gap: Relu -> quant_conv4 -> GlobalAveragePool -> quant_gap)."""
    nonneg = set()
    for n in list(G.g.node):
        if n.op_type == "Relu":
            nonneg.add(n.output[0])
            continue
        if n.op_type in NONNEG_PRESERVING and n.input[0] in nonneg:
            nonneg.add(n.output[0])
            continue
        if not G.is_act_quant(n):
            continue
        a = attrs(n)
        if a.get("signed", 1) == 0:
            nonneg.add(n.output[0])
            continue
        if n.input[0] not in nonneg:
            continue
        zp = G.init(n.input[2])
        bw = G.init(n.input[3])
        if a.get("narrow", 0) != 0 or zp is None or np.any(zp != 0) or bw is None or bw.size != 1:
            raise RuntimeError(f"{n.name}: unexpected quantiser form {a}, zp={zp}, bw={bw}")
        b = int(bw.item())
        prod = G.producer(n.input[0])
        new_bw_name = G.add_init(f"{n.name}/bitwidth_unsigned", float(b - 1))
        old_bw_name = n.input[3]
        n.input[3] = new_bw_name
        set_int_attr(n, "signed", 0)
        nonneg.add(n.output[0])
        log.append({"transform": "T2_signed_to_unsigned_nonneg_input", "quant": n.name,
                    "fed_by": prod.op_type if prod else "graph_input",
                    "before": {"signed": 1, "bitwidth": b, "bitwidth_initializer": old_bw_name},
                    "after": {"signed": 0, "bitwidth": b - 1, "bitwidth_initializer": new_bw_name},
                    "scale": float(G.init(n.input[1]).item()),
                    "levels": 2 ** (b - 1), "exact": True})


def t3_integer_input(G: Graph, log: list, mean, std, bits: int = 8) -> float:
    s_in = input_scale(mean, std, bits)
    inp = G.g.input[0].name
    deq = f"{inp}_dequant"
    for n in G.g.node:
        for k, name in enumerate(n.input):
            if name == inp:
                n.input[k] = deq
    sname = G.add_init("input_scale", np.float32(s_in))
    G.g.node.insert(0, helper.make_node("Mul", [inp, sname], [deq], name="/input_dequant/Mul"))
    set_finn_datatype(G.m, inp, f"INT{bits}")
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    log.append({"transform": "T3_integer_input", "graph_input": inp, "finn_datatype": f"INT{bits}",
                "input_bits": bits, "scale": s_in, "mean": list(mean), "std": list(std),
                "host_preprocessing": f"q = clip(round(((x/255) - mean) / std / scale), {lo}, {hi})",
                "exact": False})
    return s_in


def finalize(model: onnx.ModelProto) -> onnx.ModelProto:
    del model.graph.value_info[:]
    try:
        from qonnx.core.modelwrapper import ModelWrapper
        from qonnx.transformation.infer_shapes import InferShapes
        from qonnx.transformation.infer_datatypes import InferDataTypes
        w = ModelWrapper(model)
        w = w.transform(InferShapes())
        w = w.transform(InferDataTypes())
        model = w.model
    except ImportError:
        pass
    onnx.checker.check_model(model)
    return model


def precision_summary(model: onnx.ModelProto) -> list:
    G = Graph(model)
    rows = []
    for n in G.g.node:
        if n.op_type == "Quant":
            a = attrs(n)
            rows.append({"node": n.name, "kind": "activation" if G.is_act_quant(n) else "weight",
                         "bitwidth": int(G.init(n.input[3]).item()), "signed": int(a.get("signed", 1)),
                         "narrow": int(a.get("narrow", 0)), "fed_by": (G.producer(n.input[0]).op_type
                                                                      if G.producer(n.input[0]) else "graph_input")})
    return rows


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--mean", type=float, nargs=3, default=CIFAR_MEAN)
    ap.add_argument("--std", type=float, nargs=3, default=CIFAR_STD)
    ap.add_argument("--input-bits", type=int, default=8,
                    help="bit width of the integer graph input (T3); 8 = INT8")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.model.stem
    original = onnx.load(str(args.model))
    report = {"date": date.today().isoformat(), "source": str(args.model),
              "source_sha256": sha256(args.model), "precision_before": precision_summary(original),
              "edits": []}

    # exact model: T1 + T2
    m_exact = onnx.ModelProto()
    m_exact.CopyFrom(original)
    G = Graph(m_exact)
    t1_quant_before_maxpool(G, report["edits"])
    t2_unsigned_after_relu(G, report["edits"])
    m_exact = finalize(m_exact)
    p_exact = args.out_dir / f"{stem}_finn_exact.onnx"
    onnx.save(m_exact, str(p_exact))

    # ready model: + T3
    m_ready = onnx.ModelProto()
    m_ready.CopyFrom(m_exact)
    G = Graph(m_ready)
    s_in = t3_integer_input(G, report["edits"], args.mean, args.std, args.input_bits)
    toposort(G.g)
    m_ready = finalize(m_ready)
    p_ready = args.out_dir / f"{stem}_finn_ready.onnx"
    onnx.save(m_ready, str(p_ready))

    # sanity: weights' bit widths must be unchanged
    before_w = {r["node"]: r["bitwidth"] for r in report["precision_before"] if r["kind"] == "weight"}
    after = precision_summary(m_ready)
    after_w = {r["node"]: r["bitwidth"] for r in after if r["kind"] == "weight"}
    assert before_w == after_w, f"weight bit widths changed: {before_w} vs {after_w}"
    remaining_signed = [r for r in after if r["kind"] == "activation" and r["signed"]
                        and r["fed_by"] in ({"Relu"} | NONNEG_PRESERVING)]
    assert not remaining_signed, f"signed quantiser on a non-negative input remains: {remaining_signed}"
    dangling_relu = [n.name for n in m_ready.graph.node if n.op_type == "Relu"
                     and not any(c.op_type == "Quant" for c in Graph(m_ready).consumers(n.output[0]))]
    assert not dangling_relu, f"Relu not followed by Quant: {dangling_relu}"

    report.update({"precision_after": after, "input_scale": s_in, "input_bits": args.input_bits,
                   "outputs": {"exact": {"path": str(p_exact), "sha256": sha256(p_exact)},
                               "ready": {"path": str(p_ready), "sha256": sha256(p_ready)}},
                   "checks": {"weight_bitwidths_unchanged": True, "no_signed_quant_on_nonneg_input": True,
                              "every_relu_followed_by_quant": True, "onnx_checker": "valid"}})
    rp = args.out_dir / f"{stem}_patch_report.json"
    rp.write_text(json.dumps(report, indent=2))
    print(f"[ok] {p_exact.name}\n[ok] {p_ready.name}\n[ok] {rp.name}  (input INT{args.input_bits}, scale {s_in:.6f})")
    for e in report["edits"]:
        print("    ", e["transform"], e.get("quant", e.get("graph_input")),
              e.get("before", ""), "->" if "after" in e else "", e.get("after", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
