#!/usr/bin/env python3
"""
Stage 4B.4 - Verify the build numerically and extract the FINN hardware graph.

Inputs : an output dir of build_dataflow.py, the golden .npy files from validate_patch.py
Outputs (written into <build>/stage4b_analysis/):
  numerical_trace.json   per intermediate model: max |logit diff| and argmax agreement
                         against the patched QONNX model on the golden samples
  hw_nodes.csv           every HW node: op, folding attrs, datatypes, cycles, LUT/BRAM/DSP
  layer_to_hw.csv        original layer (conv1..fc) -> HW nodes, MW/MH checked
  folding_space.json     legal PE/SIMD values per node (input to Stage 6)
  hw_graph_report.json   all of the above + network performance estimate
  stage4b_build_summary.md

Usage (inside the FINN container started with hw/finn_shell.sh):
  python analyze_build.py --build $PROJ/artifacts/finn_integration/stage4b/build/int8_baseline \
      --golden-dir $PROJ/artifacts/finn_integration/stage4b/patched --stem simplecnn_int8
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper

EXPECTED = {  # from models/cnn.py: MW = K*K*Cin, MH = Cout
    "conv1": {"MW": 3 * 3 * 3, "MH": 32, "Cin": 3, "K": 3, "IFMDim": 32},
    "conv2": {"MW": 3 * 3 * 32, "MH": 64, "Cin": 32, "K": 3, "IFMDim": 16},
    "conv3": {"MW": 3 * 3 * 64, "MH": 128, "Cin": 64, "K": 3, "IFMDim": 8},
    "conv4": {"MW": 1 * 1 * 128, "MH": 128, "Cin": 128, "K": 1, "IFMDim": 8},
    "fc": {"MW": 128, "MH": 10, "Cin": 128, "K": 1, "IFMDim": 1},
}


def divisors(n: int) -> list:
    return [d for d in range(1, int(n) + 1) if n % d == 0]


def node_attrs(node) -> dict:
    out = {}
    for a in node.attribute:
        v = helper.get_attribute_value(a)
        if isinstance(v, bytes):
            v = v.decode()
        if isinstance(v, (int, float, str)) or (isinstance(v, list) and all(isinstance(x, (int, float)) for x in v)):
            out[a.name] = list(v) if isinstance(v, list) else v
    return out


def load_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------------- numerical trace
def despecialize(path: Path, out_dir: Path) -> Path:
    """HLS/RTL-specialised nodes (MVAU_hls, Thresholding_rtl, ...) only execute in
    cppsim/rtlsim, which need Vitis/Vivado. Map each back to its generic FINN HW op
    (same attributes, incl. minimised datatypes) so the python reference model runs.
    This checks the arithmetic of every step, not the generated HLS/RTL code."""
    m = onnx.load(str(path))
    changed = 0
    for n in m.graph.node:
        for suf in ("_hls", "_rtl"):
            if n.op_type.endswith(suf) and n.domain.endswith(suf.replace("_", ".")):
                n.op_type = n.op_type[: -len(suf)]
                n.domain = n.domain[: -len(suf)]
                changed += 1
    out = out_dir / f"{path.stem}__generic.onnx"
    onnx.save(m, str(out))
    return out if changed else path


def numerical_trace(build: Path, golden_in: np.ndarray, golden_ref: np.ndarray, work: Path) -> list:
    from finn.core.onnx_exec import execute_onnx
    from qonnx.core.modelwrapper import ModelWrapper
    im = build / "intermediate_models"
    order = [s["step"] for s in load_json(build / "stage4b_step_log.json")["steps"] if s["ok"]]
    parent_p = im / "dataflow_parent.onnx"
    rows = []
    partition_seen = False
    for step in order:
        p = im / f"{step}.onnx"
        if not p.exists():
            continue
        row = {"step": step, "model": p.name}
        try:
            if step == "step_create_dataflow_partition":
                partition_seen = True
            if partition_seen and parent_p.exists():
                # model after partitioning is the child; run it through the parent so
                # the software head/tail (if any) is included and outputs are logits
                parent = ModelWrapper(str(parent_p))
                sdp = [n for n in parent.graph.node if n.op_type == "StreamingDataflowPartition"]
                if len(sdp) != 1:
                    raise RuntimeError(f"{len(sdp)} dataflow partitions (expected 1)")
                child = despecialize(p, work)
                row["executed_as"] = "generic HW ops (python)" if child != p else "as built"
                for a in sdp[0].attribute:
                    if a.name == "model":
                        a.s = str(child).encode()
                model = parent
            else:
                model = ModelWrapper(str(p))
            iname, oname = model.graph.input[0].name, model.graph.output[0].name
            outs = []
            for i in range(len(golden_in)):
                outs.append(np.asarray(execute_onnx(model, {iname: golden_in[i:i + 1]})[oname]).reshape(1, -1))
            out = np.concatenate(outs)
            row.update({"executed": True, "max_abs_diff": float(np.abs(out - golden_ref).max()),
                        "argmax_agree": int((out.argmax(1) == golden_ref.argmax(1)).sum()),
                        "samples": len(golden_in)})
        except Exception as e:  # noqa: BLE001
            row.update({"executed": False, "reason": f"{type(e).__name__}: {str(e)[:300]}"})
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- hw graph
def legal_folding(op: str, at: dict) -> dict:
    base = op.split("_")[0] if op.endswith(("_hls", "_rtl")) else op
    if base.startswith("MVAU") or base == "MatrixVectorActivation":
        return {"PE": divisors(at["MH"]), "SIMD": divisors(at["MW"]),
                "rule": "MH % PE == 0 and MW % SIMD == 0; with a ConvInpGen producer SIMD must "
                        "also be supported by the SWG (SIMD | IFMChannels unless parallel_window)"}
    if base.startswith("ConvolutionInputGenerator"):
        return {"SIMD": divisors(at["IFMChannels"]), "rule": "IFMChannels % SIMD == 0; usually tied to consumer MVAU SIMD"}
    if base.startswith("FMPadding"):
        return {"SIMD": divisors(at["NumChannels"]), "rule": "NumChannels % SIMD == 0"}
    if base.startswith(("StreamingMaxPool", "Thresholding", "GlobalAccPool", "ChannelwiseOp", "LabelSelect")):
        ch = at.get("NumChannels", at.get("Labels"))
        return {"PE": divisors(ch), "rule": "NumChannels % PE == 0"}
    if base.startswith("StreamingDataWidthConverter") or base.startswith("StreamingFIFO"):
        return {"rule": "inserted automatically, not a folding knob"}
    return {"rule": "unknown op; inspect manually"}


def hw_graph(build: Path) -> dict:
    final = build / "intermediate_models" / "step_generate_estimate_reports.onnx"
    if not final.exists():
        cands = sorted((build / "intermediate_models").glob("*.onnx"), key=lambda p: p.stat().st_mtime)
        final = cands[-1]
    m = onnx.load(str(final))
    rep = build / "report"
    res = load_json(rep / "estimate_layer_resources.json") or {}
    cyc = load_json(rep / "estimate_layer_cycles.json") or {}
    perf = load_json(rep / "estimate_network_performance.json") or {}
    ops = load_json(rep / "op_and_param_counts.json") or {}
    nodes = []
    for n in m.graph.node:
        at = node_attrs(n)
        nodes.append({"name": n.name, "op_type": n.op_type, "attrs": at,
                      "cycles": cyc.get(n.name), "resources": res.get(n.name),
                      "legal_folding": legal_folding(n.op_type, at)})
    return {"model": str(final), "nodes": nodes, "network_performance": perf,
            "op_and_param_counts": ops, "total_resources": res.get("total")}


def map_layers(nodes: list) -> list:
    mvaus = [n for n in nodes if n["op_type"].startswith("MVAU") or n["op_type"].startswith("MatrixVectorActivation")]
    rows = []
    names = list(EXPECTED)
    for i, layer in enumerate(names):
        exp = EXPECTED[layer]
        if i >= len(mvaus):
            rows.append({"layer": layer, "mvau": None, "match": False, "note": "missing MVAU"})
            continue
        n = mvaus[i]
        mw, mh = n["attrs"].get("MW"), n["attrs"].get("MH")
        rows.append({"layer": layer, "mvau": n["name"], "MW": mw, "MH": mh,
                     "expected_MW": exp["MW"], "expected_MH": exp["MH"],
                     "match": (mw == exp["MW"] and mh == exp["MH"]),
                     "inputDataType": n["attrs"].get("inputDataType"),
                     "weightDataType": n["attrs"].get("weightDataType"),
                     "outputDataType": n["attrs"].get("outputDataType"),
                     "PE": n["attrs"].get("PE"), "SIMD": n["attrs"].get("SIMD"),
                     "has_thresholds": not bool(n["attrs"].get("noActivation", 0)),
                     "cycles": n["cycles"]})
    if len(mvaus) != len(names):
        rows.append({"layer": "WARNING", "note": f"{len(mvaus)} MVAUs found, expected {len(names)}"})
    return rows


def write_csv(p: Path, rows: list):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--golden-dir", type=Path)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--skip-numerics", action="store_true")
    a = ap.parse_args(argv)
    out = a.build / "stage4b_analysis"
    out.mkdir(exist_ok=True)

    trace = []
    if not a.skip_numerics and a.golden_dir:
        gi = np.load(a.golden_dir / f"{a.stem}_golden_input.npy")
        go = np.load(a.golden_dir / f"{a.stem}_golden_output.npy")
        trace = numerical_trace(a.build, gi, go, out)
        (out / "numerical_trace.json").write_text(json.dumps(trace, indent=2))

    hg = hw_graph(a.build)
    mapping = map_layers(hg["nodes"])
    flat = []
    for n in hg["nodes"]:
        r = {"name": n["name"], "op_type": n["op_type"], "cycles": n["cycles"]}
        for k in ("MW", "MH", "PE", "SIMD", "IFMChannels", "NumChannels", "ConvKernelDim", "IFMDim",
                  "OFMDim", "numInputVectors", "inputDataType", "weightDataType", "outputDataType",
                  "mem_mode", "ram_style", "resType", "noActivation"):
            if k in n["attrs"]:
                r[k] = n["attrs"][k]
        if n["resources"]:
            r.update({f"est_{k}": v for k, v in n["resources"].items()})
        flat.append(r)
    write_csv(out / "hw_nodes.csv", flat)
    write_csv(out / "layer_to_hw.csv", mapping)
    folding = {n["name"]: {"op_type": n["op_type"],
                           "current": {k: n["attrs"][k] for k in ("PE", "SIMD") if k in n["attrs"]},
                           **n["legal_folding"]} for n in hg["nodes"]}
    (out / "folding_space.json").write_text(json.dumps(folding, indent=2))
    report = {"hw_graph": hg, "layer_mapping": mapping, "numerical_trace": trace}
    (out / "hw_graph_report.json").write_text(json.dumps(report, indent=2, default=str))

    # markdown summary
    perf = hg["network_performance"]
    L = [f"# Stage 4B build summary: {a.stem}", "", f"Build dir: `{a.build}`", "",
         "## HW node histogram", ""]
    from collections import Counter
    for op, c in Counter(n["op_type"] for n in hg["nodes"]).items():
        L.append(f"- {op}: {c}")
    L += ["", "## Layer -> MVAU mapping", "", "| layer | MVAU | MW | MH | in | w | out | PE | SIMD | thresholds | cycles | ok |",
          "|---|---|---:|---:|---|---|---|---:|---:|---|---:|---|"]
    for r in mapping:
        if r.get("mvau"):
            L.append(f"| {r['layer']} | {r['mvau']} | {r['MW']} | {r['MH']} | {r['inputDataType']} | "
                     f"{r['weightDataType']} | {r['outputDataType']} | {r['PE']} | {r['SIMD']} | "
                     f"{r['has_thresholds']} | {r['cycles']} | {'yes' if r['match'] else 'NO'} |")
        else:
            L.append(f"| {r['layer']} | - | {r.get('note','')} |")
    L += ["", "## Network estimate", "", "```", json.dumps(perf, indent=2), "```",
          "", "## Total resource estimate", "", "```", json.dumps(hg["total_resources"], indent=2), "```"]
    if trace:
        L += ["", "## Numerical trace vs patched QONNX (golden samples)", "",
              "| step | executed | max abs diff | argmax agree |", "|---|---|---:|---:|"]
        for t in trace:
            if t.get("executed"):
                L.append(f"| {t['step']} | yes | {t['max_abs_diff']:.3g} | {t['argmax_agree']}/{t['samples']} |")
            else:
                L.append(f"| {t['step']} | no | {t['reason'][:80]} | |")
    (out / "stage4b_build_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    ok_map = all(r.get("match") for r in mapping if r.get("layer") in EXPECTED)
    return 0 if ok_map else 1


if __name__ == "__main__":
    raise SystemExit(main())
