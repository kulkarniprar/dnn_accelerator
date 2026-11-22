import json, csv

B = "/artifacts/finn_integration/stage4a"
REPORTS = {"uniform_int8": f"{B}/uniform_int8_graph_report.json",
           "mixed_precision": f"{B}/mixed_precision_graph_report.json"}
EXPECTED_W = {"conv1": [32,3,3,3], "conv2": [64,32,3,3], "conv3": [128,64,3,3],
              "conv4": [128,128,1,1], "fc": [10,128]}
# Mapping by node-name convention. Pool/act-quant ownership is a judgement call.
SPEC = {
    "conv1": {"members": ["conv1", "relu1"], "in_q": None,          "post": ["pool1", "quant_pool1"]},
    "conv2": {"members": ["conv2", "relu2"], "in_q": "quant_pool1", "post": ["pool2", "quant_pool2"]},
    "conv3": {"members": ["conv3", "relu3"], "in_q": "quant_pool2", "post": ["quant_conv3"]},
    "conv4": {"members": ["conv4", "relu4"], "in_q": "quant_conv3", "post": ["quant_conv4"]},
    "fc":    {"members": ["fc"],             "in_q": "quant_gap",   "post": []},
}
UNASSIGNED = ["gap", "quant_gap", "Flatten"]
ORIGINALS = {  # fill in from: sha256sum ~/Downloads/simplecnn_*.onnx
    "uniform_int8": {"path": "/home/manohara/Downloads/simplecnn_int8.onnx", "sha256": "PASTE_HASH"},
    "mixed_precision": {"path": "/home/manohara/Downloads/simplecnn_mixed_conv4_int4.onnx", "sha256": "PASTE_HASH"},
}

def tok(n): return n["name"].strip("/").split("/")[0]
def nd(n): return {"index": n["index"], "name": n["name"], "op_type": n["op_type"]}

mapping, compat_rows, integrity = {}, [], {}
for model, path in REPORTS.items():
    r = json.load(open(path))
    by_tok = {}
    for n in r["nodes"]: by_tok.setdefault(tok(n), []).append(n)
    def qbits(t):
        if t is None: return "unquantized (float)"
        q = [n for n in by_tok.get(t, []) if n["op_type"] == "Quant"]
        return q[0]["quant"]["bitwidth"] if q else "not found"
    layers = {}
    for L, s in SPEC.items():
        mem = [n for t in s["members"] for n in by_tok.get(t, [])]
        post = [n for t in s["post"] for n in by_tok.get(t, [])]
        wq = next((n for n in by_tok.get(L, []) if n["op_type"] == "Quant"), None)
        core = next((n for n in by_tok.get(L, []) if n["op_type"] in ("Conv", "Gemm")), None)
        wdims = (wq["inputs"][0].get("init_shape") or wq["inputs"][0]["shape"]) if wq else None
        layers[L] = {
            "mapping_basis": "node-name convention (verify topology)",
            "core_nodes": [nd(n) for n in mem],
            "associated_post_nodes": [nd(n) for n in post],
            "post_node_ownership": "ambiguous: pool/act-quant sit between this layer and the next" if post else "n/a",
            "input_dims": core["inputs"][0]["shape"] if core else None,
            "output_dims": core["outputs"][0]["shape"] if core else None,
            "weight_dims": wdims,
            "weight_dims_match_expected": wdims == EXPECTED_W[L],
            "weight_bits": wq["quant"]["bitwidth"] if wq else None,
            "input_activation_bits": qbits(s["in_q"]),
            "output_activation_quant_bits": [qbits(t) for t in s["post"] if t.startswith("quant_")],
        }
    mapping[model] = {"layers": layers,
        "unassigned_intermediate_ops": [nd(n) for t in UNASSIGNED for n in by_tok.get(t, [])]}

    # compatibility: only facts we know are filled in; the rest stays "not yet checked"
    seen = {}
    for n in r["nodes"]: seen.setdefault((n["op_type"], n["domain"] or "ai.onnx"), 0); seen[(n["op_type"], n["domain"] or "ai.onnx")] += 1
    for (op, dom), cnt in seen.items():
        compat_rows.append([model, op, dom, cnt, r["onnx_checker_valid"], "loads in ModelWrapper",
                            "not yet checked", "not yet checked",
                            "expected to need transformation (unverified)" if op in
                            ("Quant","Conv","MaxPool","GlobalAveragePool","Gemm","Relu","Flatten") else ""])
    integrity[model] = {k: r[k] for k in ("path","size_bytes","sha256","opset_imports",
        "onnx_checker_valid","onnx_checker_error","inputs","outputs","initializer_count","node_count")}
    integrity[model]["original"] = ORIGINALS[model]
    integrity[model]["copy_matches_original"] = (r["sha256"] == ORIGINALS[model]["sha256"])

json.dump(mapping, open(f"{B}/layer_mapping.json", "w"), indent=2)
json.dump(integrity, open(f"{B}/model_integrity_report.json", "w"), indent=2)
with open(f"{B}/operator_compatibility.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model","op_type","domain","count","onnx_valid","finn_import_ok",
                "dataflow_conversion_status","hw_impl_status","notes"])
    w.writerows(compat_rows)
for m in mapping:
    for L, v in mapping[m]["layers"].items():
        print(m, L, v["weight_dims"], v["weight_dims_match_expected"], "w", v["weight_bits"], "in", v["input_activation_bits"])
