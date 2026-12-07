#!/usr/bin/env python3
"""
Stage 6 - Hardware configuration space (FINN container).

Enumerates every legal (PE, SIMD) of every block and evaluates it once with
FINN's own estimators. Writes one JSON table per model x board, which is all the
Stage 7 optimizer needs (it runs without FINN).

Also checks separability: random full designs are applied to the whole graph and
evaluated node by node; the result must equal the combination of the block table
entries (max of cycles, sum of resources).

Usage:
  python hw/dse/stage6_config_space.py \
      --build $PROJ/artifacts/finn_integration/stage4b/build/simplecnn_int8_Artix7-50T_baseline \
      --board Artix7-50T --out $PROJ/artifacts/dse/config_space/simplecnn_int8_Artix7-50T.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finn_eval as fe  # noqa: E402
from stage5_analyze import find_model  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--board", default=fe.DEFAULT_BOARD, choices=list(fe.BOARDS))
    ap.add_argument("--clk-ns", type=float, default=10.0)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--allow-parallel-window", action="store_true",
                    help="also allow SIMD = MW using the RTL SWG parallel_window mode (untested)")
    ap.add_argument("--separability-samples", type=int, default=20)
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fpgapart = fe.BOARDS[a.board]["fpgapart"]

    model_p = find_model(a.build)
    model = fe.load_model(model_p)
    baseline = fe.current_folding(model)
    blocks = fe.discover_blocks(model)

    t0 = time.time()
    out_blocks = []
    for b in blocks:
        cfgs = []
        for pe, simd in fe.legal_configs(b, a.allow_parallel_window):
            try:
                cfgs.append(fe.evaluate_block(model, b, pe, simd, fpgapart))
            except Exception as e:  # noqa: BLE001 - record illegal combos instead of aborting
                cfgs.append({"PE": pe, "SIMD": simd, "error": f"{type(e).__name__}: {e}"})
        fe.apply_attrs(model, {k: v for k, v in baseline.items()})   # restore
        ok = [c for c in cfgs if "error" not in c]
        print(f"  {b['name']:<6} {len(ok):>3}/{len(cfgs)} configs  "
              f"cycles {min(c['cycles'] for c in ok):,} .. {max(c['cycles'] for c in ok):,}")
        out_blocks.append({k: v for k, v in b.items() if k != "op_types"} | {"op_types": b["op_types"],
                                                                          "configs": cfgs})
    t_eval = time.time() - t0

    # ---- separability check on random full designs
    rng = random.Random(0)
    sep = []
    all_names = [n.name for n in model.graph.node]
    for _ in range(a.separability_samples):
        pick = [rng.choice([c for c in b["configs"] if "error" not in c]) for b in out_blocks]
        attrs = {}
        for c in pick:
            attrs.update(c["node_attrs"])
        fe.apply_attrs(model, attrs)
        est = fe.evaluate_nodes(model, all_names, fpgapart)
        whole = {"cycles": max(r["cycles"] for r in est.values()),
                 **{k: sum(r[k] for r in est.values()) for k in fe.RES_KEYS}}
        comb = {"cycles": max(c["cycles"] for c in pick), **{k: sum(c[k] for c in pick) for k in fe.RES_KEYS}}
        sep.append({"choice": [(c["PE"], c["SIMD"]) for c in pick], "whole_graph": whole, "from_tables": comb,
                    "max_abs_diff": max(abs(whole[k] - comb[k]) for k in whole)})
    fe.apply_attrs(model, baseline)
    sep_ok = all(s["max_abs_diff"] < 1e-6 for s in sep)

    res = {"model": str(model_p), "build": str(a.build), "board": a.board, "fpgapart": fpgapart,
           "clk_ns": a.clk_ns, "capacity": fe.BOARDS[a.board]["capacity"],
           "allow_parallel_window": a.allow_parallel_window, "baseline_folding": baseline,
           "blocks": out_blocks, "evaluation_seconds": round(t_eval, 2),
           "separability": {"ok": sep_ok, "samples": sep}}
    a.out.write_text(json.dumps(res, indent=1))
    n = sum(len(b["configs"]) for b in out_blocks)
    print(f"[ok] {n} block configs evaluated in {t_eval:.1f}s; separability "
          f"{'OK' if sep_ok else 'FAILED'} on {len(sep)} random designs -> {a.out}")
    return 0 if sep_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
