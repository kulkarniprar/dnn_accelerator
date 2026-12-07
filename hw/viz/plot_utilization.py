#!/usr/bin/env python3
"""
Real (post-route) resources per layer vs FINN's estimates, from a Vivado
hierarchical utilization report (export_vivado.tcl) and the build's FINN report.

Usage:
  python hw/viz/plot_utilization.py \
      --util  artifacts/hw_builds/artix7/a_base/vivado/report_data/util_hier.rpt \
      --build artifacts/hw_builds/artix7/a_base \
      --model artifacts/hw_builds/artix7/a_base/intermediate_models/step_create_stitched_ip.onnx \
      --out artifacts/figures/a_base
Writes per_layer_resources.csv, real_vs_estimate_lut.png, real_vs_estimate_bram.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

NODE_RE = re.compile(r"^(?:StreamingDataflowPartition_\d+_)?((?:MVAU|ConvolutionInputGenerator|FMPadding|Pool|GlobalAccPool|Thresholding|"
                     r"ElementwiseMul|ElementwiseAdd|StreamingMaxPool|LabelSelect|StreamingFIFO|"
                     r"StreamingDataWidthConverter)_(?:hls|rtl)_\d+)$")


def parse_hier(path: Path):
    """-> (top_row, {node_name: row}) where row = {LUT, FF, BRAM_18K, DSP}."""
    header, rows = None, []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("|"):
            continue
        cells = line.split("|")[1:-1]
        if len(cells) < 3:          # report preamble lines such as "| Tool Version : ..."
            continue
        if header is None:
            if "Instance" in cells[0]:
                header = [c.strip() for c in cells]
            continue
        raw = cells[0]
        depth = (len(raw) - len(raw.lstrip(" "))) // 2
        rows.append((depth, raw.strip(), [c.strip() for c in cells]))
    if header is None:
        raise SystemExit(f"no table header found in {path}")

    def col(name_part):
        for i, h in enumerate(header):
            if name_part.lower() in h.lower():
                return i
        return None
    ci = {"LUT": col("Total LUTs"), "FF": col("FFs"), "RAMB36": col("RAMB36"), "RAMB18": col("RAMB18"),
          "DSP": col("DSP")}

    def num(cells, k):
        i = ci[k]
        if i is None:
            return 0.0
        try:
            return float(cells[i].replace(",", ""))
        except ValueError:
            return 0.0

    def to_row(cells):
        return {"LUT": num(cells, "LUT"), "FF": num(cells, "FF"),
                "BRAM_18K": 2 * num(cells, "RAMB36") + num(cells, "RAMB18"), "DSP": num(cells, "DSP")}
    top = to_row(rows[0][2])
    nodes = {}
    for depth, name, cells in rows:
        m = NODE_RE.match(name)
        if m and (m.group(1) not in nodes or depth < nodes[m.group(1)][0]):
            nodes[m.group(1)] = (depth, to_row(cells))
    return top, {k: v[1] for k, v in nodes.items()}


LAYER_NAMES = ["conv1", "conv2", "conv3", "conv4", "fc"]


def groups_from_model(path: Path):
    """Layer groups from the FINN graph order: FMPadding / window generators that feed an MVAU
    before any Pool belong to that MVAU's layer; everything else after an MVAU (Pool, Thresholding,
    GlobalAccPool, Elementwise) to the previous MVAU's layer. FIFOs/width converters: own group."""
    import onnx
    # the model saved after the bitstream step may not hold the layer nodes; use the first saved
    # model of the same build that does
    im = path.parent if path.is_file() else path
    cands = [path] + [im / f for f in ("step_create_stitched_ip.onnx", "step_set_fifo_depths.onnx",
                                       "step_hw_ipgen.onnx", "step_hw_codegen.onnx",
                                       "step_generate_estimate_reports.onnx", "step_minimize_bit_width.onnx")]
    nodes = []
    for c in cands:
        if c.exists():
            g = onnx.load(str(c)).graph
            if any(n.op_type.startswith("MVAU") for n in g.node):
                nodes = list(g.node)
                break
    if not nodes:
        raise SystemExit(f"no saved model with MVAU nodes in {im}")
    names = [n.name for n in nodes]
    skip = ("StreamingFIFO", "StreamingDataWidthConverter")
    mv = [i for i, n in enumerate(nodes) if n.op_type.startswith("MVAU")]
    lname = LAYER_NAMES if len(mv) == len(LAYER_NAMES) else [f"layer{k}" for k in range(len(mv))]
    groups = {k: [names[i]] for k, i in enumerate(mv)}
    for i, n in enumerate(nodes):
        if i in mv or n.op_type.startswith(skip):
            continue
        nxt = next((k for k, j in enumerate(mv) if j > i), None)
        prv = max((k for k, j in enumerate(mv) if j < i), default=None)
        input_side = n.op_type.startswith(("FMPadding", "ConvolutionInputGenerator")) and nxt is not None and \
            not any(nodes[j].op_type.startswith("Pool") for j in range(i + 1, mv[nxt]))
        k = nxt if (input_side or prv is None) else prv
        groups[k].append(names[i])
    return [(lname[k], groups[k]) for k in sorted(groups)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", required=True, type=Path)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--stage5", type=Path, help="Stage 5 report (node -> layer mapping)")
    ap.add_argument("--model", type=Path, help="FINN dataflow model of the build; layers taken from its node order")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    top, real = parse_hier(a.util)
    est = json.loads((a.build / "report" / "estimate_layer_resources.json").read_text())
    if a.model and a.model.exists():
        groups = groups_from_model(a.model)
    else:
        blocks = json.loads(a.stage5.read_text())["blocks"]
        groups = [(b["block"], [b["mvau"]] + b["in_nodes"] + b["out_nodes"]) for b in blocks]
    keys = ("LUT", "FF", "BRAM_18K", "DSP")
    table = []
    covered = set()
    for name, nodes in groups:
        r = {k: sum(real.get(n, {}).get(k, 0.0) for n in nodes) for k in keys}
        e = {k: sum(float(est.get(n, {}).get(k, 0.0)) for n in nodes if k != "FF") for k in keys}
        missing = [n for n in nodes if n not in real]
        covered.update(nodes)
        table.append({"group": name, **{f"real_{k}": r[k] for k in keys}, **{f"est_{k}": e[k] for k in keys if k != "FF"},
                      "nodes_not_found": " ".join(missing)})
    fifo = [n for n in real if n.startswith(("StreamingFIFO", "StreamingDataWidthConverter"))]
    other = [n for n in real if n not in covered and n not in fifo]
    for name, nodes in (("FIFOs + width converters", fifo), ("other FINN nodes", other)):
        if nodes:
            table.append({"group": name, **{f"real_{k}": sum(real[n][k] for n in nodes) for k in keys},
                          **{f"est_{k}": 0.0 for k in keys if k != "FF"}, "nodes_not_found": ""})
    accel = {k: sum(real[n][k] for n in real) for k in keys}
    table.append({"group": "rest of design (host interface: UART, buffer, displays)",
                  **{f"real_{k}": top[k] - accel[k] for k in keys}, **{f"est_{k}": 0.0 for k in keys if k != "FF"},
                  "nodes_not_found": ""})
    table.append({"group": "TOTAL", **{f"real_{k}": top[k] for k in keys},
                  **{f"est_{k}": float(est.get("total", {}).get(k, 0.0)) for k in keys if k != "FF"},
                  "nodes_not_found": ""})
    with (a.out / "per_layer_resources.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(f"{r['group']:<42} LUT real {r['real_LUT']:>8.0f} est {r.get('est_LUT', 0):>8.0f} | "
              f"BRAM18 real {r['real_BRAM_18K']:>5.0f} est {r.get('est_BRAM_18K', 0):>5.0f} | DSP real {r['real_DSP']:>4.0f}"
              + (f"   (not found: {r['nodes_not_found']})" if r["nodes_not_found"] else ""))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available: CSV only")
        return 0
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    rows = [r for r in table if r["group"] != "TOTAL"]
    labels = [r["group"].replace(" (host interface: UART, buffer, displays)", "\n(host interface)") for r in rows]
    for key, fname, ylab in (("LUT", "real_vs_estimate_lut.png", "LUTs"),
                             ("BRAM_18K", "real_vs_estimate_bram.png", "BRAM (18K blocks)")):
        x = np.arange(len(rows))
        fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=150)
        fig.patch.set_facecolor(surface)
        ax.set_facecolor(surface)
        ax.bar(x - 0.2, [r.get(f"est_{key}", 0) for r in rows], 0.38, color="#2a78d6", label="FINN estimate",
               edgecolor=surface, linewidth=2)
        ax.bar(x + 0.2, [r[f"real_{key}"] for r in rows], 0.38, color="#eb6834", label="Vivado post-route",
               edgecolor=surface, linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7, color=ink2)
        ax.set_ylabel(ylab, color=ink)
        ax.set_title((a.title + ": " if a.title else "") + f"{ylab} per layer, estimate vs real",
                     loc="left", fontsize=10, color=ink)
        ax.grid(True, axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(ink2)
        ax.tick_params(colors=ink2)
        ax.legend(frameon=False, fontsize=8, labelcolor=ink)
        fig.tight_layout()
        fig.savefig(a.out / fname, facecolor=surface)
        plt.close(fig)
    print(f"plots in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
