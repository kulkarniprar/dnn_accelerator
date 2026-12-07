#!/usr/bin/env python3
"""
Write a FINN folding config for a given per-layer folding, using a Stage 6/8 table
(which holds the node attributes for every legal (PE, SIMD) of every block, with the
auxiliary nodes folded FINN-style).

  python hw/stage9/make_folding.py --space artifacts/stage8/config_space/p88488_Artix7-50T.json \
      --fold 8x3,8x16,8x16,1x32,1x1 --out /tmp/fold.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, type=Path)
    ap.add_argument("--fold", required=True, help="PExSIMD per block, comma separated, conv1..fc")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    S = json.loads(a.space.read_text())
    folds = [tuple(int(v) for v in f.lower().split("x")) for f in a.fold.split(",")]
    if len(folds) != len(S["blocks"]):
        sys.exit(f"{len(folds)} foldings given, table has {len(S['blocks'])} blocks")
    cfg = {"Defaults": {}}
    est = {"cycles": 0, "LUT": 0.0, "BRAM_18K": 0.0, "DSP": 0.0}
    for b, (pe, simd) in zip(S["blocks"], folds):
        hit = [c for c in b["configs"] if c.get("PE") == pe and c.get("SIMD") == simd and "error" not in c]
        if not hit:
            legal = sorted({(c["PE"], c["SIMD"]) for c in b["configs"] if "error" not in c})
            sys.exit(f"{b['name']}: {pe}x{simd} is not legal; legal: {legal}")
        cfg.update(hit[0]["node_attrs"])
        est["cycles"] = max(est["cycles"], hit[0]["cycles"])
        for k in ("LUT", "BRAM_18K", "DSP"):
            est[k] += hit[0][k]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cfg, indent=2))
    fps = 1e9 / (S.get("clk_ns", 10.0) * est["cycles"])
    print(f"{a.out.name}: {a.fold} -> est {fps:.0f} FPS, LUT {est['LUT']:.0f} (LUT-multiplier estimate), "
          f"BRAM_18K {est['BRAM_18K']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
