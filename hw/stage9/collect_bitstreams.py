#!/usr/bin/env python3
"""
Collect the results of hw/stage9/build_bitstreams.sh into one table:
build status, FINN estimate (FPS, LUT, BRAM, DSP) and which Vivado reports exist.

Parsing the post-synthesis / post-route reports into estimate-vs-real numbers is
Stage 10; this script lists them so the right files can be read once we have seen
their exact format from the first build.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--clk-ns", type=float, default=10.0)
    a = ap.parse_args(argv)
    rows = []
    for bd in sorted(p for p in a.root.iterdir() if p.is_dir() and p.name not in ("logs", "folding")
                     and ((p / "stage4b_step_log.json").exists() or (p / "report").exists() or (p / "bitfile").exists())):
        r = {"name": bd.name, "bitfile": None, "status": "not built"}
        bits = list((bd / "bitfile").glob("*.bit")) if (bd / "bitfile").exists() else []
        if bits:
            r["bitfile"] = str(bits[0].relative_to(a.root))
            r["status"] = "OK"
        elif (bd / "stage4b_step_log.json").exists():
            s = json.loads((bd / "stage4b_step_log.json").read_text())
            r["status"] = s.get("status", "unknown")
        rep = bd / "report"
        try:
            res = json.loads((rep / "estimate_layer_resources.json").read_text())["total"]
            perf = json.loads((rep / "estimate_network_performance.json").read_text())
            r["est"] = {"fps": 1e9 / (a.clk_ns * perf["max_cycles"]), "LUT": res.get("LUT"),
                        "BRAM_18K": res.get("BRAM_18K"), "DSP": res.get("DSP")}
        except Exception:  # noqa: BLE001
            r["est"] = None
        try:
            fc = json.loads((rep / "fit_check.json").read_text())
            r["ooc"] = fc.get("ooc")
            r["fits"] = fc.get("fits")
        except Exception:  # noqa: BLE001
            r["ooc"], r["fits"] = None, None
        r["reports"] = sorted(p.name for p in rep.iterdir()) if rep.exists() else []
        rows.append(r)
    (a.root / "bitstreams_summary.json").write_text(json.dumps(rows, indent=2))
    L = ["| design | status | est. FPS | est. LUT | real LUT (OOC) | LUT real/est | est. BRAM_18K | real BRAM_18K (OOC) | fits | OOC fmax (MHz) |",
         "|---|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in rows:
        e = r["est"] or {}
        o = r["ooc"] or {}
        ratio = (o["LUT"] / e["LUT"]) if o.get("LUT") and e.get("LUT") else None
        f = lambda v, fmt="{:.0f}": "-" if v is None else fmt.format(v)  # noqa: E731
        L.append(f"| {r['name']} | {r['status']} | {f(e.get('fps'))} | {f(e.get('LUT'))} | {f(o.get('LUT'))} | "
                 f"{f(ratio, '{:.2f}x')} | {f(e.get('BRAM_18K'))} | {f(o.get('BRAM_18K'))} | "
                 f"{'-' if r['fits'] is None else ('yes' if r['fits'] else 'NO')} | {f(o.get('fmax_mhz'), '{:.0f}')} |")
    (a.root / "bitstreams_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
