import hashlib, json, os, platform, sys, traceback, datetime
from collections import Counter
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.extract_conv_bias import ExtractBiasFromConv
from qonnx.transformation.gemm_to_matmul import GemmToMatMul
from qonnx.transformation.quant_constant_folding import FoldTransposeIntoQuantInit
from qonnx.transformation.remove import RemoveIdentityOps
from finn.transformation.qonnx.convert_qonnx_to_finn import ConvertQONNXtoFINN
from finn.transformation.qonnx.fold_quant_weights import FoldQuantWeights
from finn.transformation.qonnx.infer_quant_avg_pool_2d import AvgPoolAndTruncToQuantAvgPool
from finn.transformation.qonnx.quant_act_to_multithreshold import (
    ConvertQuantActToMultiThreshold, default_filter_function_generator)
try:
    from qonnx.util.cleanup import cleanup_model
except ImportError:
    cleanup_model = None

IN, OUT = "/artifacts/stage4b/inputs", "/artifacts/stage4b/finn_conversion"
MODELS = {  # tag: (file, sha256 recorded in Stage 4A)
    "int8":  ("simplecnn_int8.onnx", "663cbc0373c292f015748f1bdb2899e8b3573c6e3a893bc45d4691c6f7ed7a1e"),
    "mixed": ("simplecnn_mixed_conv4_int4.onnx", "483414a32be7af669d6b59f2286b4f19dc11bc6b28127045becf5a47408b0dc2"),
}
os.makedirs(OUT, exist_ok=True)

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def hist(m):
    return dict(Counter(n.op_type for n in m.graph.node))

def err(e):
    return {"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()}

def step(name, tf, m, log):
    try:
        m2 = m.transform(tf)
        log.append({"step": name, "ok": True, "hist": hist(m2)})
        return m2
    except Exception as e:
        log.append({"step": name, "ok": False, "error": err(e), "hist_before": hist(m)})
        return None

def table(m):
    rows = []
    for n in m.graph.node:
        r = {"name": n.name, "op": n.op_type,
             "inputs": [[i, m.get_tensor_datatype(i).name, m.get_tensor_shape(i)] for i in n.input if i],
             "outputs": [[o, m.get_tensor_datatype(o).name, m.get_tensor_shape(o)] for o in n.output]}
        if n.op_type == "MultiThreshold":
            inst = getCustomOp(n)
            r["multithreshold"] = {a: str(inst.get_nodeattr(a)) for a in ("out_dtype", "out_scale", "out_bias", "data_layout")}
            r["threshold_shape"] = list(m.get_initializer(n.input[1]).shape)
        rows.append(r)
    return rows

def stepwise(m, log):
    """Mirror ConvertQONNXtoFINN.apply() one transformation at a time."""
    pre = [("InferShapes", InferShapes()), ("InferDataTypes", InferDataTypes()),
           ("ExtractBiasFromConv", ExtractBiasFromConv()), ("GemmToMatMul", GemmToMatMul()),
           ("FoldTransposeIntoQuantInit", FoldTransposeIntoQuantInit()),
           ("InferDataTypes#2", InferDataTypes()), ("FoldQuantWeights", FoldQuantWeights())]
    for n, t in pre:
        m = step(n, t, m, log)
        if m is None:
            return None, None
    partial = m
    # per-node probe: convert ONE activation Quant at a time to find the exact failing node
    probes = []
    for node in m.graph.node:
        if node.op_type != "Quant":
            continue
        inst = getCustomOp(node)
        prod = m.find_producer(node.input[0])
        p = {"node": node.name, "predecessor": prod.op_type if prod else None,
             "bitwidth": float(m.get_initializer(node.input[3])),
             "signed": inst.get_nodeattr("signed"), "narrow": inst.get_nodeattr("narrow")}
        try:
            m.transform(ConvertQuantActToMultiThreshold(
                filter_function=lambda mdl, nd, t=node.name: nd.name == t))
            p["result"] = "converted"
        except Exception as e:
            p["result"], p["error"] = "failed", err(e)
        probes.append(p)
    post = [("ConvertQuantActToMultiThreshold", ConvertQuantActToMultiThreshold(
                filter_function=default_filter_function_generator(max_multithreshold_bit_width=8))),
            ("InferDataTypes#3", InferDataTypes()),
            ("AvgPoolAndTruncToQuantAvgPool", AvgPoolAndTruncToQuantAvgPool()),
            ("RemoveIdentityOps", RemoveIdentityOps())]
    for n, t in post:
        m = step(n, t, m, log)
        if m is None:
            return None, {"partial": partial, "probes": probes}
    return m, {"partial": partial, "probes": probes}

status = {"date": datetime.date.today().isoformat(), "python": platform.python_version(),
          "random_seeds": "none used", "models": {}}
for tag, (fn, expected) in MODELS.items():
    path = f"{IN}/{fn}"
    h = sha(path)
    if h != expected:
        sys.exit(f"ABORT: {fn} hash {h} != Stage 4A {expected}")
    s = status["models"][tag] = {"file": fn, "sha256": h}
    base = ModelWrapper(path)      # never saved
    s["original_hist"] = hist(base)

    log = []
    final, extra = stepwise(base, log)
    s["stepwise"] = {"ok": final is not None, "log": log,
                     "activation_quant_probes": extra["probes"] if extra else None}
    if extra:
        extra["partial"].save(f"{OUT}/partial_after_FoldQuantWeights_{tag}.onnx")  # intermediate, not the converted model
        s["weights_after_fold"] = table(extra["partial"])
    if final is not None:
        s["stepwise"]["final_table"] = table(final)

    mlog = []
    if cleanup_model is None:
        s["monolithic"] = {"ok": None, "note": "cleanup_model not importable; skipped"}
    else:
        try:
            m2 = cleanup_model(ModelWrapper(path))
            mlog.append({"step": "cleanup_model", "ok": True, "hist": hist(m2)})
            m3 = step("ConvertQONNXtoFINN", ConvertQONNXtoFINN(), m2, mlog)
        except Exception as e:
            m3 = None
            mlog.append({"step": "cleanup_model", "ok": False, "error": err(e)})
        s["monolithic"] = {"ok": m3 is not None, "log": mlog}
        if m3 is not None:
            m3.save(f"{OUT}/finn_conversion_{tag}.onnx")
            s["monolithic"]["final_table"] = table(m3)

    with open(f"{OUT}/conversion_log_{tag}.txt", "w") as f:
        for entry in log + mlog:
            f.write(f"{entry['step']}: {'OK' if entry['ok'] else 'FAILED'}\n")
            if not entry["ok"]:
                f.write(entry["error"]["traceback"] + "\n")
    print(tag, "stepwise ok:", s["stepwise"]["ok"], "| monolithic ok:", s["monolithic"]["ok"])
    for p in (extra["probes"] if extra else []):
        print("  ", p["node"].split("/")[1], "pred=", p["predecessor"], "bits=", p["bitwidth"],
              "signed=", p["signed"], "->", p["result"],
              p.get("error", {}).get("message", "")[:90])

json.dump(status, open(f"{OUT}/conversion_status.json", "w"), indent=2, default=str)
