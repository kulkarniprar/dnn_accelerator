#!/usr/bin/env python3
"""
Stage 5 - Hardware graph analysis (FINN container).

From a Stage 4B build directory:
  1. groups the HW nodes into per-layer blocks (see finn_eval.py),
  2. re-computes FINN's per-node estimates with FINN's own estimator functions and
     checks they reproduce the builder's report (validates the evaluator),
  3. reports per-block cycles/resources, the bottleneck, the legal folding values
     and the size of the design space.

Usage:
  python hw/dse/stage5_analyze.py \
      --build $PROJ/artifacts/finn_integration/stage4b/build/simplecnn_int8_Artix7-50T_baseline \
      --board Artix7-50T --out $PROJ/artifacts/dse/stage5/simplecnn_int8_Artix7-50T
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finn_eval as fe  # noqa: E402


def find_model(build: Path) -> Path:
    im = build / "intermediate_models"
    for name in ("step_generate_estimate_reports.onnx", "step_minimize_bit_width.onnx"):
        if (im / name).exists():
            return im / name
    raise SystemExit(f"no final model in {im} (run Stage 4B first)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--board", default=fe.DEFAULT_BOARD, choices=list(fe.BOARDS))
    ap.add_argument("--clk-ns", type=float, default=10.0)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tol", type=float, default=0.5, help="allowed abs diff vs builder report per node")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    fpgapart = fe.BOARDS[a.board]["fpgapart"]

    model_p = find_model(a.build)
    model = fe.load_model(model_p)
    blocks = fe.discover_blocks(model)
    all_nodes = [n.name for n in model.graph.node]
    assigned = [x for b in blocks for x in [b["mvau"]] + b["in"] + b["out"]]
    unassigned = [x for x in all_nodes if x not in assigned]

    est = fe.evaluate_nodes(model, all_nodes, fpgapart)

    # --- check against the builder's own report
    rep = a.build / "report"
    rep_res = json.loads((rep / "estimate_layer_resources.json").read_text())
    rep_cyc = json.loads((rep / "estimate_layer_cycles.json").read_text())
    mism = []
    for n in all_nodes:
        if n in rep_cyc and abs(rep_cyc[n] - est[n]["cycles"]) > a.tol:
            mism.append({"node": n, "metric": "cycles", "report": rep_cyc[n], "evaluator": est[n]["cycles"]})
        for k in fe.RES_KEYS:
            if n in rep_res and abs(float(rep_res[n].get(k, 0)) - est[n][k]) > a.tol:
                mism.append({"node": n, "metric": k, "report": rep_res[n].get(k), "evaluator": est[n][k]})
    totals = {k: sum(est[n][k] for n in all_nodes) for k in fe.RES_KEYS}
    max_cyc = max(est[n]["cycles"] for n in all_nodes)

    # --- per block
    by_name = {n.name: n for n in model.graph.node}
    rows = []
    for b in blocks:
        names = [b["mvau"]] + b["in"] + b["out"]
        cfgs = fe.legal_configs(b)
        mi = fe.inst_of(by_name[b["mvau"]])
        pe0, simd0 = int(mi.get_nodeattr("PE")), int(mi.get_nodeattr("SIMD"))
        pe_max, simd_max = max(p for p, _ in cfgs), max(s for _, s in cfgs)
        rows.append({"block": b["name"], "mvau": b["mvau"], "MW": b["MW"], "MH": b["MH"], "Cin": b["Cin"],
                     "has_swg": bool(b["swg"]), "in_nodes": b["in"], "out_nodes": b["out"],
                     "cycles": max(est[n]["cycles"] for n in names),
                     "latency_cycles": sum(est[n]["cycles"] for n in names),
                     "bottleneck_node": max(names, key=lambda n: est[n]["cycles"]),
                     **{k: sum(est[n][k] for n in names) for k in fe.RES_KEYS},
                     "legal_PE": fe.divisors(b["MH"]),
                     "legal_SIMD": sorted({s for _, s in cfgs}),
                     "n_configs": len(cfgs),
                     # MVAU cycles scale as 1/(PE*SIMD): best case with maximum legal folding
                     "min_cycles_mvau": int(math.ceil(est[b["mvau"]]["cycles"] * pe0 * simd0 / (pe_max * simd_max)))})
    space = math.prod(r["n_configs"] for r in rows)
    fclk = 1e9 / a.clk_ns

    report = {"build": str(a.build), "model": str(model_p), "board": a.board, "fpgapart": fpgapart,
              "clk_ns": a.clk_ns, "blocks": rows, "unassigned_nodes": unassigned,
              "node_estimates": est, "totals": totals, "max_cycles": max_cyc,
              "throughput_fps": fclk / max_cyc,
              "evaluator_check": {"mismatches": mism, "report_total": rep_res.get("total"),
                                  "evaluator_total": totals, "ok": not mism},
              "design_space_size": space,
              "upper_bound_fps": fclk / max(r["min_cycles_mvau"] for r in rows)}
    (a.out / "stage5_report.json").write_text(json.dumps(report, indent=2))

    cap = fe.BOARDS[a.board]["capacity"]
    L = [f"# Stage 5: hardware graph analysis ({model_p.parent.parent.name}, {a.board})", "",
         f"Evaluator vs builder report: **{'MATCH' if not mism else f'{len(mism)} MISMATCHES'}**"
         f" (totals evaluator {totals}, report {rep_res.get('total')})", "",
         "## Blocks (baseline folding)", "",
         "| block | MVAU | MW×MH | Cin | nodes | cycles | share | LUT | BRAM_18K | DSP | legal PE | legal SIMD | configs |",
         "|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---:|"]
    for r in rows:
        nodes = ", ".join([x.split("_")[0] for x in r["in_nodes"]] + ["MVAU"] + [x.split("_")[0] for x in r["out_nodes"]])
        L.append(f"| {r['block']} | {r['mvau']} | {r['MW']}×{r['MH']} | {r['Cin']} | {nodes} | {r['cycles']:,} | "
                 f"{100*r['cycles']/max_cyc:.0f}% | {r['LUT']:.0f} | {r['BRAM_18K']:.0f} | {r['DSP']:.0f} | "
                 f"{r['legal_PE']} | {r['legal_SIMD']} | {r['n_configs']} |")
    L += ["", f"- Throughput {fclk/max_cyc:.1f} FPS at {1e3/a.clk_ns:.0f} MHz; bottleneck "
          f"{max(rows, key=lambda r: r['cycles'])['block']}.",
          f"- Totals: " + ", ".join(f"{k} {totals[k]:.0f} ({100*totals[k]/cap[k]:.1f}%)" if cap[k] else f"{k} {totals[k]:.0f}"
                                    for k in fe.RES_KEYS) + f" of {a.board}.",
          f"- Design space: {space:,} folding configurations (product of per-block counts).",
          f"- Upper bound with maximum folding on every MVAU: {report['upper_bound_fps']:.0f} FPS "
          "(ignoring resources and non-MVAU nodes).",
          f"- Unassigned nodes: {unassigned or 'none'}"]
    if mism:
        L += ["", "## Mismatches (evaluator vs builder report)", "", "```", json.dumps(mism[:20], indent=1), "```"]
    (a.out / "stage5_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0 if not mism else 1


if __name__ == "__main__":
    raise SystemExit(main())
