#!/usr/bin/env python3
"""
Stage 7c - Validate selected designs with real FINN builds (FINN container).

For each design in stage7/<model>_<board>/selected_designs.json, runs the
estimate-only FINN builder with that folding config and compares the builder's
report with the optimiser's prediction. Because both use FINN's estimators, they
should agree exactly; any difference means an evaluator assumption is wrong.

Usage:
  python hw/dse/stage7_validate.py \
      --stage7 $PROJ/artifacts/dse/stage7/simplecnn_int8_Artix7-50T \
      --model  $PROJ/artifacts/finn_integration/stage4b/patched/simplecnn_int8_finn_ready.onnx \
      --board Artix7-50T [--only min_lut_ge_1000fps max_fps_within_budget]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

RES = ("LUT", "BRAM_18K", "URAM", "DSP")
HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "stage4b" / "build_dataflow.py"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage7", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--board", default="Artix7-50T")
    ap.add_argument("--clk-ns", type=float, default=10.0)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--tol", type=float, default=0.5)
    a = ap.parse_args(argv)

    sel = json.loads((a.stage7 / "selected_designs.json").read_text())
    if a.only:
        sel = [d for d in sel if d["label"] in a.only]
    out_root = a.stage7 / "validation"
    out_root.mkdir(exist_ok=True)
    rows = []
    for d in sel:
        bdir = out_root / d["label"]
        cmd = [sys.executable, str(BUILD), "--model", str(a.model), "--out", str(bdir), "--force",
               "--board", a.board, "--clk-ns", str(a.clk_ns), "--folding-config", d["folding_config"]]
        print(f"--- {d['label']}: building")
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        row = {"label": d["label"], "build_rc": rc, "predicted": {k: d[k] for k in ("cycles",) + RES}}
        try:
            res = json.loads((bdir / "report" / "estimate_layer_resources.json").read_text())["total"]
            perf = json.loads((bdir / "report" / "estimate_network_performance.json").read_text())
            row["finn"] = {"cycles": perf["max_cycles"], **{k: float(res.get(k, 0)) for k in RES}}
            row["diff"] = {k: row["finn"][k] - row["predicted"][k] for k in row["finn"]}
            row["match"] = all(abs(v) <= a.tol for v in row["diff"].values())
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
            row["match"] = False
        print(f"    {'MATCH' if row['match'] else 'DIFF '} {row.get('diff', row.get('error'))}")
        rows.append(row)
    (out_root / "validation_summary.json").write_text(json.dumps(rows, indent=2))
    L = ["| design | predicted cycles | FINN cycles | predicted LUT | FINN LUT | predicted BRAM | FINN BRAM | match |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        f = r.get("finn", {})
        L.append(f"| {r['label']} | {r['predicted']['cycles']:,} | {f.get('cycles', '-')} | {r['predicted']['LUT']:.0f} | "
                 f"{f.get('LUT', '-')} | {r['predicted']['BRAM_18K']:.0f} | {f.get('BRAM_18K', '-')} | "
                 f"{'yes' if r['match'] else 'NO'} |")
    (out_root / "validation_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0 if all(r["match"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
