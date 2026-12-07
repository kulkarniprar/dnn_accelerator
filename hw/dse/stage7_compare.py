#!/usr/bin/env python3
"""
Stage 7d - Compare the exact fronts of two models on the same board
(uniform INT8 vs mixed conv4-INT4): how much does lower precision save at equal
throughput? A preview of Stage 8 (joint precision + parallelism).

Usage:
  python hw/dse/stage7_compare.py --board Artix7-50T \
      --a $PROJ/artifacts/dse/stage7/simplecnn_int8_Artix7-50T --a-label "Uniform INT8" \
      --b $PROJ/artifacts/dse/stage7/simplecnn_mixed_conv4_int4_Artix7-50T --b-label "Mixed (conv4 INT4)" \
      --out $PROJ/artifacts/dse/stage7/compare_Artix7-50T
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pareto as px  # noqa: E402
from stage7_optimize import plot  # noqa: E402


def load_front(d: Path):
    rows = list(csv.DictReader((d / "pareto_front.csv").open()))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("fps", "cycles", "LUT", "BRAM_18K", "DSP")}


def min_at_fps(F, key, fps_target):
    ok = F["fps"] >= fps_target
    return float(F[key][ok].min()) if ok.any() else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--a-label", default="A")
    ap.add_argument("--b-label", default="B")
    ap.add_argument("--board", default="")
    ap.add_argument("--targets", type=float, nargs="*", default=[21, 100, 500, 1000, 2000, 5000])
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    A, B = load_front(a.a), load_front(a.b)

    L = [f"# INT8 vs mixed precision on {a.board}: minimum resources at equal throughput", "",
         f"| min FPS | {a.a_label} LUT | {a.b_label} LUT | LUT saving | {a.a_label} BRAM | {a.b_label} BRAM | BRAM saving |",
         "|---:|---:|---:|---:|---:|---:|---:|"]
    rows = []
    for t in a.targets:
        la, lb = min_at_fps(A, "LUT", t), min_at_fps(B, "LUT", t)
        ba, bb = min_at_fps(A, "BRAM_18K", t), min_at_fps(B, "BRAM_18K", t)
        r = {"fps": t, "lut_a": la, "lut_b": lb, "bram_a": ba, "bram_b": bb,
             "lut_saving_pct": 100 * (1 - lb / la) if la == la and lb == lb else None,
             "bram_saving_pct": 100 * (1 - bb / ba) if ba == ba and bb == bb and ba else None}
        rows.append(r)
        fmt = lambda v: "-" if v != v else f"{v:.0f}"  # noqa: E731
        pct = lambda v: "-" if v is None else f"{v:.1f}%"  # noqa: E731
        L.append(f"| {t:.0f} | {fmt(la)} | {fmt(lb)} | {pct(r['lut_saving_pct'])} | {fmt(ba)} | {fmt(bb)} | "
                 f"{pct(r['bram_saving_pct'])} |")
    L += ["", f"Max FPS within budget: {a.a_label} {A['fps'].max():.0f}, {a.b_label} {B['fps'].max():.0f}.",
          "Accuracy (Stage 4B, FINN-ready models): INT8 77.10 %, mixed 76.54 %."]
    (a.out / "compare.json").write_text(json.dumps(rows, indent=2))
    (a.out / "compare.md").write_text("\n".join(L) + "\n")
    for key, fname in (("LUT", "compare_fps_vs_lut.png"), ("BRAM_18K", "compare_fps_vs_bram.png")):
        series = []
        for F, lab, col in ((A, a.a_label, "#2a78d6"), (B, a.b_label, "#eb6834")):
            i = px.front_2d(F["cycles"], F[key])
            series.append({"x": F["fps"][i], "y": F[key][i], "label": lab, "color": col, "style": "-o", "ms": 4})
        plot(a.out / fname, f"{a.board}: exact fronts, throughput vs {key}", f"{key} (estimated)", series)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
