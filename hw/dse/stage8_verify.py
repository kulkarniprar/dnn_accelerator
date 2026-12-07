#!/usr/bin/env python3
"""
Stage 8D - Verify joint-optimum designs (FINN container).

For each design in stage8/joint_<board>/selected_joint.json:
  1. FINN estimate build of that design's FINN-ready model with its folding config;
     compare cycles/LUT/BRAM/DSP with the prediction (should match exactly).
  2. Accuracy of the FINN-ready QONNX model (INT input, patched graph, batch 1) on the
     validation split, once per distinct precision assignment. This is the
     hardware-equivalent accuracy; the joint optimiser used Brevitas accuracy (batch 128).

Usage:
  python hw/dse/stage8_verify.py --joint $PROJ/artifacts/stage8/joint_Artix7-50T --board Artix7-50T [--limit 1000]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

RES = ("LUT", "BRAM_18K", "URAM", "DSP")
HERE = Path(__file__).resolve().parent
K4 = HERE.parent / "stage4b"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", required=True, type=Path)
    ap.add_argument("--board", default="Artix7-50T")
    ap.add_argument("--clk-ns", type=float, default=10.0)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="validation images for the accuracy check (default all 5000)")
    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--tol", type=float, default=0.5)
    a = ap.parse_args(argv)
    proj = HERE.parent.parent
    s8 = proj / "artifacts" / "stage8"
    sel = json.loads((a.joint / "selected_joint.json").read_text())
    if a.only:
        sel = [d for d in sel if d["label"] in a.only]
    out = a.joint / "verification"
    out.mkdir(exist_ok=True)

    rows = []
    for d in sel:
        model = proj / d["finn_ready_model"]
        bdir = out / "builds" / d["label"]
        cmd = [sys.executable, str(K4 / "build_dataflow.py"), "--model", str(model), "--out", str(bdir), "--force",
               "--board", a.board, "--clk-ns", str(a.clk_ns), "--folding-config", d["folding_config"]]
        print(f"--- {d['label']} ({d['tag']}): FINN build")
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        row = {"label": d["label"], "tag": d["tag"], "build_rc": rc,
               "predicted": {"cycles": d["cycles"], **{k: d[k] for k in RES}}, "brevitas_accuracy": d["accuracy"]}
        try:
            res = json.loads((bdir / "report" / "estimate_layer_resources.json").read_text())["total"]
            perf = json.loads((bdir / "report" / "estimate_network_performance.json").read_text())
            row["finn"] = {"cycles": perf["max_cycles"], **{k: float(res.get(k, 0)) for k in RES}}
            row["match"] = all(abs(row["finn"][k] - row["predicted"][k]) <= a.tol for k in row["finn"])
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
            row["match"] = False
        print(f"    estimate {'MATCH' if row['match'] else 'DIFF'}")
        rows.append(row)

    acc = {}
    if not a.skip_accuracy:
        for t in sorted({r["tag"] for r in rows}):
            vout = out / f"{t}_finn_ready_accuracy.json"
            cmd = [sys.executable, str(K4 / "validate_patch.py"), "--original", str(s8 / "models" / f"{t}.onnx"),
                   "--patched-dir", str(s8 / "patched"), "--cifar-dir", str(proj / "data/cifar10/cifar-10-batches-py"),
                   "--manifest", str(proj / "artifacts/split_manifest.json"), "--out", str(vout), "--save-golden", "0"]
            if a.limit:
                cmd += ["--limit", str(a.limit)]
            print(f"--- {t}: accuracy of the FINN-ready model ({a.limit or 5000} images, batch 1)")
            subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            try:
                v = json.loads(vout.read_text())
                acc[t] = {"qonnx_original": v["accuracy"]["original"], "finn_ready": v["accuracy"]["ready"],
                          "examples": v["examples"], "mcnemar_p": v.get("mcnemar", {}).get("p_value")}
                print(f"    original QONNX {100*acc[t]['qonnx_original']:.2f}%  FINN-ready {100*acc[t]['finn_ready']:.2f}%")
            except Exception as e:  # noqa: BLE001
                acc[t] = {"error": f"{type(e).__name__}: {e}"}
    for r in rows:
        r["finn_ready_accuracy"] = acc.get(r["tag"], {}).get("finn_ready")

    (out / "verification.json").write_text(json.dumps({"designs": rows, "accuracy": acc}, indent=2))
    L = ["| design | assignment | Brevitas acc | FINN-ready acc | predicted FPS | FINN cycles = predicted | LUT | BRAM |",
         "|---|---|---:|---:|---:|---|---:|---:|"]
    fclk = 1e9 / a.clk_ns
    for r in rows:
        fa = r["finn_ready_accuracy"]
        L.append(f"| {r['label']} | {r['tag']} | {100*r['brevitas_accuracy']:.2f}% | "
                 f"{'-' if fa is None else f'{100*fa:.2f}%'} | {fclk/r['predicted']['cycles']:.0f} | "
                 f"{'yes' if r['match'] else 'NO'} | {r['predicted']['LUT']:.0f} | {r['predicted']['BRAM_18K']:.0f} |")
    (out / "verification.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0 if all(r["match"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
