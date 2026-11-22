import hashlib, json, os
import numpy as np
import onnx
from onnx import helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper

BASE = "/artifacts/finn_integration/stage4a"
MODELS = {
    "uniform_int8": f"{BASE}/inputs/simplecnn_int8.onnx",
    "mixed_precision": f"{BASE}/inputs/simplecnn_mixed_conv4_int4.onnx",
}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def clean(v):
    if isinstance(v, bytes): return v.decode(errors="replace")
    if isinstance(v, onnx.TensorProto): return numpy_helper.to_array(v).tolist()
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    return v if isinstance(v, (int, float, str)) else str(v)

def tensor_info(m, name, init_names):
    d = {"name": name, "shape": m.get_tensor_shape(name),
         "is_initializer": name in init_names,
         "finn_dtype": m.get_tensor_datatype(name).name}
    if name in init_names:
        a = m.get_initializer(name)
        d["init_shape"] = list(a.shape)
        d["init_min"], d["init_max"] = float(a.min()), float(a.max())
        if a.size <= 16: d["init_values"] = a.flatten().tolist()
    return d

def inspect(path):
    raw = onnx.load(path)
    try:
        onnx.checker.check_model(raw); valid, err = True, None
    except Exception as e:
        valid, err = False, str(e)
    m = ModelWrapper(path)
    g = m.graph
    init_names = {i.name for i in g.initializer}
    nodes = []
    for idx, n in enumerate(g.node):
        rec = {"index": idx, "name": n.name, "op_type": n.op_type, "domain": n.domain,
               "attrs": {a.name: clean(helper.get_attribute_value(a)) for a in n.attribute},
               "inputs": [tensor_info(m, i, init_names) for i in n.input if i],
               "outputs": [tensor_info(m, o, init_names) for o in n.output]}
        if n.op_type == "Quant":   # QONNX: x, scale, zeropt, bitwidth
            def ini(i): 
                a = m.get_initializer(n.input[i]); return None if a is None else a.tolist()
            rec["quant"] = {"scale": ini(1), "zeropt": ini(2), "bitwidth": ini(3)}
        nodes.append(rec)
    return {
        "path": os.path.abspath(path), "size_bytes": os.path.getsize(path),
        "sha256": sha256(path),
        "opset_imports": [(o.domain, o.version) for o in raw.opset_import],
        "onnx_checker_valid": valid, "onnx_checker_error": err,
        "inputs": [(i.name, m.get_tensor_shape(i.name)) for i in g.input if i.name not in init_names],
        "outputs": [(o.name, m.get_tensor_shape(o.name)) for o in g.output],
        "initializer_count": len(g.initializer), "node_count": len(g.node),
        "op_histogram": {k: sum(1 for n in g.node if n.op_type == k) for k in {n.op_type for n in g.node}},
        "nodes": nodes,
    }

reports = {k: inspect(p) for k, p in MODELS.items()}
json.dump(reports["uniform_int8"], open(f"{BASE}/uniform_int8_graph_report.json", "w"), indent=2)
json.dump(reports["mixed_precision"], open(f"{BASE}/mixed_precision_graph_report.json", "w"), indent=2)
json.dump({k: {x: v[x] for x in ("path","size_bytes","sha256","opset_imports","onnx_checker_valid",
           "onnx_checker_error","inputs","outputs","initializer_count","node_count")}
           for k, v in reports.items()},
          open(f"{BASE}/model_integrity_report.json", "w"), indent=2)

for k, r in reports.items():
    print(f"\n== {k} ==  valid={r['onnx_checker_valid']}  nodes={r['node_count']}  {r['op_histogram']}")
    for n in r["nodes"]:
        extra = n.get("quant", "")
        print(n["index"], n["op_type"], n["domain"] or "-", n["name"], extra)
