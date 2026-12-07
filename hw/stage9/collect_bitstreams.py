#!/usr/bin/env python3
"""
Summarise the EDGE Artix-7 builds (hw/stage9/build_artix.sh) in one table: precision
model, FINN estimate (FPS, LUT, BRAM) next to Vivado's post-route numbers (LUT, FF,
BRAM, DSP, timing slack, power) for every build under artifacts/hw_builds/artix7/.

  python hw/stage9/collect_bitstreams.py --root artifacts/hw_builds/artix7
Writes <root>/bitstreams_summary.json and .md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEVICE = {"LUT": 32600, "FF": 65200, "BRAM_tiles": 75, "DSP": 120}   # XC7A50T


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    a = ap.parse_args(argv)
    rows = []
    for bd in sorted(p for p in a.root.iterdir() if p.is_dir() and (p / "artix_io.json").exists()):
        io = json.loads((bd / "artix_io.json").read_text())
        est = io.get("finn_estimate", {}) or {}
        est_res = io.get("finn_estimate_resources", {}) or {}
        r = {"name": bd.name, "model": io.get("model"), "clk_mhz": io.get("clk_mhz"),
             "est_fps": est.get("estimated_throughput_fps"), "est_LUT": est_res.get("LUT"),
             "est_BRAM_18K": est_res.get("BRAM_18K"),
             "bitfile": str((bd / "vivado" / f"{bd.name}.bit").relative_to(a.root))
             if (bd / "vivado" / f"{bd.name}.bit").exists() else None}
        sp = bd / "vivado" / "summary.json"
        try:
            s = json.loads(sp.read_text()) if sp.exists() else None
        except json.JSONDecodeError:
            s = None
        if s:
            r.update({"LUT": s["total"].get("LUT"), "FF": s["total"].get("FF"),
                      "BRAM_tiles": s["total"].get("BRAM_tiles"), "DSP": s["total"].get("DSP"),
                      "finn_LUT": s.get("finn", {}).get("LUT"), "wns_ns": s.get("wns_ns"),
                      "power_w": s.get("power_w_vivado_estimate", {}).get("total")})
        rows.append(r)
    (a.root / "bitstreams_summary.json").write_text(json.dumps(rows, indent=2))

    def f(v, fmt="{:,.0f}"):
        return "-" if v is None else fmt.format(v)

    def pct(r, k):
        return "-" if r.get(k) is None else f"{r[k]:,.0f} ({100 * r[k] / DEVICE[k]:.0f}%)"

    L = ["| design | model | bitstream | est. FPS | est. LUT | LUT (Vivado) | FF | BRAM tiles | DSP | "
         "est. BRAM18 | WNS (ns) | power (W) |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['name']} | {r['model'] or '-'} | {'yes' if r['bitfile'] else 'no'} | {f(r['est_fps'])} | "
                 f"{f(r['est_LUT'])} | {pct(r, 'LUT')} | {pct(r, 'FF')} | {pct(r, 'BRAM_tiles')} | {pct(r, 'DSP')} | "
                 f"{f(r['est_BRAM_18K'])} | {f(r.get('wns_ns'), '{:+.3f}')} | {f(r.get('power_w'), '{:.3f}')} |")
    L += ["", "Device: XC7A50T-1FTG256C (EDGE Artix-7). Vivado numbers are post-route and include the "
          "host interface (UART, image buffer, displays, ~1.7k LUT). est. = FINN analytical estimate "
          "(accelerator only, before FIFO sizing)."]
    (a.root / "bitstreams_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
