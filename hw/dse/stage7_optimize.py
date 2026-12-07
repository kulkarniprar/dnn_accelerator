#!/usr/bin/env python3
"""
Stage 7 - Automated hardware optimisation (plain Python: numpy, matplotlib optional).

Input : one Stage 6 config-space table (model x board).
Output: exact Pareto front, FINN-SetFolding-style baseline, NSGA-II comparison,
        selected designs with FINN folding configs, plots, summary.

Methods
  exact   : dynamic programming over blocks (exact because objectives are separable)
  finn    : emulation of FINN's SetFolding (per node: SIMD first while
            SIMD*wbits <= mvau_wwidth_max, then PE, until node cycles <= target)
  nsga2   : NSGA-II on the same tables (the method used in Stage 8, where accuracy
            makes the problem non-separable); scored against the exact front

Objectives (all minimised): cycles (= 1/throughput), LUT, BRAM_18K, DSP (+URAM if used).
Constraint: resources <= cap x board capacity (default caps LUT 0.70, BRAM 0.80, DSP 0.80;
the XC7A50T has no URAM). The headroom covers what the estimates leave out: inter-layer
FIFOs (23-38 BRAM18 in the Artix builds), width converters and the ~1.7k-LUT host
interface in hw/artix7/rtl.

Usage:
  python hw/dse/stage7_optimize.py \
      --space $PROJ/artifacts/dse/config_space/simplecnn_int8_Artix7-50T.json \
      --out   $PROJ/artifacts/dse/stage7/simplecnn_int8_Artix7-50T
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nsga2  # noqa: E402
import pareto as px  # noqa: E402

RES = ("LUT", "BRAM_18K", "URAM", "DSP")
DEFAULT_CAP = {"LUT": 0.70, "BRAM_18K": 0.80, "URAM": 0.80, "DSP": 0.80}


def load_space(path: Path):
    S = json.loads(path.read_text())
    blocks = []
    for b in S["blocks"]:
        ok = [c for c in b["configs"] if "error" not in c]
        if not ok:
            raise SystemExit(f"block {b['name']} has no valid configs")
        blocks.append(ok)
    return S, blocks


# ----------------------------------------------------------------------------- FINN-like heuristic
def finn_setfolding_emulated(S, blocks, target_cycles, mvau_wwidth_max=36):
    choice = []
    for b, cfgs in zip(S["blocks"], blocks):
        by = {(c["PE"], c["SIMD"]): i for i, c in enumerate(cfgs)}
        pes = sorted({c["PE"] for c in cfgs})
        simds = sorted({c["SIMD"] for c in cfgs})
        wb = b.get("wbits") or 8
        pe, simd = pes[0], simds[0]
        # SIMD first, limited by weight stream width
        for s in simds:
            if wb * s > mvau_wwidth_max:
                break
            if (pe, s) in by:
                simd = s
                if cfgs[by[(pe, s)]]["cycles"] <= target_cycles:
                    break
        # then PE
        if cfgs[by[(pe, simd)]]["cycles"] > target_cycles:
            for p in pes:
                if (p, simd) in by:
                    pe = p
                    if cfgs[by[(p, simd)]]["cycles"] <= target_cycles:
                        break
        choice.append(by[(pe, simd)])
    return choice


# ----------------------------------------------------------------------------- helpers
def design_record(S, blocks, choice, fclk):
    m = px.evaluate_choice(blocks, choice)
    rec = {"fps": fclk / m["cycles"], "cycles": int(m["cycles"]),
           "latency_ms": 1e3 * m["latency_cycles"] / fclk, **{k: m[k] for k in RES},
           "folding": [{"block": b["name"], "PE": blocks[i][int(c)]["PE"], "SIMD": blocks[i][int(c)]["SIMD"]}
                       for i, (b, c) in enumerate(zip(S["blocks"], choice))]}
    cap = S["capacity"]
    rec["util"] = {k: (rec[k] / cap[k] if cap.get(k) else 0.0) for k in RES}
    return rec


def folding_config(blocks, choice):
    cfg = {"Defaults": {}}
    for b, c in enumerate(choice):
        cfg.update(blocks[b][int(c)]["node_attrs"])
    return cfg


def plot(path, title, x_label, series, budget=None, budget_label=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    for s in series:
        ax.plot(s["x"], s["y"], s.get("style", "-o"), color=s["color"], lw=2, ms=s.get("ms", 5),
                label=s["label"], markeredgecolor=surface, markeredgewidth=1.0, zorder=s.get("z", 3))
    ymax = max(max(s["y"]) for s in series if len(s["y"]))
    sub = ""
    if budget is not None:
        if budget <= 1.6 * ymax:
            ax.axhline(budget, color=ink2, lw=1, ls="--", zorder=1)
            ax.annotate(budget_label, xy=(0.01, budget), xycoords=("axes fraction", "data"),
                        va="bottom", ha="left", color=ink2, fontsize=8)
            ymax = max(ymax, budget)
        else:
            sub = f"budget ({budget_label} = {budget:,.0f}) is off-scale: {100*ymax/budget:.0f}% used at most"
    ax.set_ylim(0, ymax * 1.12)
    ax.set_xscale("log")
    ax.set_xlabel("Throughput (FPS, log scale)", color=ink)
    ax.set_ylabel(x_label, color=ink)
    ax.set_title(title + (f"\n{sub}" if sub else ""), color=ink, fontsize=10, loc="left")
    ax.grid(True, color=grid, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(ink2)
    ax.tick_params(colors=ink2)
    ax.legend(frameon=False, fontsize=8, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    plt.close(fig)
    return True


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cap", nargs="*", default=[], help="e.g. LUT=0.7 BRAM_18K=0.8")
    ap.add_argument("--targets", type=float, nargs="*", default=[100, 250, 500, 680, 1000, 1350, 2000],
                    help="FPS targets for selected designs")
    ap.add_argument("--nsga-seeds", type=int, default=3)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--mvau-wwidth-max", type=int, default=36)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "folding").mkdir(exist_ok=True)

    S, blocks = load_space(a.space)
    fclk = 1e9 / S["clk_ns"]
    cap = dict(DEFAULT_CAP)
    for kv in a.cap:
        k, v = kv.split("=")
        cap[k] = float(v)
    capacity = S["capacity"]
    used = [k for k in RES if any(c[k] > 0 for cfgs in blocks for c in cfgs)]
    objectives = ["cycles"] + used
    budget = {k: cap[k] * capacity[k] for k in used if capacity.get(k)}
    for k in used:
        if not capacity.get(k):
            budget[k] = 0.0            # resource type absent on this device (URAM on 7-series)

    # ---------------- exact front
    t0 = time.time()
    F, CH = px.exact_front(blocks, objectives, budget)
    t_exact = time.time() - t0
    order = np.argsort(F[:, 0])
    F, CH = F[order], CH[order]
    designs = [design_record(S, blocks, ch, fclk) for ch in CH]
    with (a.out / "pareto_front.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "fps", "cycles", "latency_ms", *RES] + [f"{b['name']}_PE_SIMD" for b in S["blocks"]])
        for i, d in enumerate(designs):
            w.writerow([i, f"{d['fps']:.2f}", d["cycles"], f"{d['latency_ms']:.4f}", *[d[k] for k in RES]]
                       + [f"{x['PE']}x{x['SIMD']}" for x in d["folding"]])

    # ---------------- FINN-like baseline over a sweep of targets
    fps_lo, fps_hi = designs[-1]["fps"], designs[0]["fps"]
    sweep = np.unique(np.geomspace(max(fps_lo, 1.0), fps_hi, 40))
    finn_pts = []
    for fps_t in sweep:
        ch = finn_setfolding_emulated(S, blocks, fclk / fps_t, a.mvau_wwidth_max)
        d = design_record(S, blocks, ch, fclk)
        d["target_fps"] = float(fps_t)
        d["feasible"] = all(d[k] <= budget.get(k, math.inf) for k in used)
        # exact optimum for the same throughput
        okf = F[:, 0] <= d["cycles"]
        if okf.any():
            j = np.nonzero(okf)[0]
            j_lut = j[np.argmin(F[j, objectives.index("LUT")])]
            d["exact_min_LUT_same_fps"] = float(F[j_lut, objectives.index("LUT")])
            d["LUT_saving_pct"] = 100 * (1 - d["exact_min_LUT_same_fps"] / d["LUT"]) if d["LUT"] else 0.0
            if "BRAM_18K" in objectives:
                j_b = j[np.argmin(F[j, objectives.index("BRAM_18K")])]
                d["exact_min_BRAM_same_fps"] = float(F[j_b, objectives.index("BRAM_18K")])
        finn_pts.append(d)
    # de-duplicate identical designs
    seen, uniq = set(), []
    for d in finn_pts:
        key = tuple((x["PE"], x["SIMD"]) for x in d["folding"])
        if key not in seen:
            seen.add(key)
            uniq.append(d)
    finn_pts = uniq

    # ---------------- NSGA-II
    tables = [px.table(c, objectives) for c in blocks]
    is_max = np.array([o == "cycles" for o in objectives])
    bud_vec = np.array([budget.get(o, np.inf) for o in objectives])
    nsga_runs = []
    for seed in range(a.nsga_seeds):
        t0 = time.time()
        G, FN, hist = nsga2.run(tables, is_max, bud_vec, pop=a.pop, gens=a.gens, seed=seed)
        # exact-match count
        exact_set = {tuple(map(int, r)) for r in CH}
        hits = sum(tuple(map(int, g)) in exact_set for g in G)
        nsga_runs.append({"seed": seed, "seconds": round(time.time() - t0, 2), "front_size": len(G),
                          "exact_points_found": hits, "igd": px.igd(FN, F) if len(FN) else None,
                          "F": FN.tolist(), "G": G.tolist()})
    # 2-D hypervolume ratio (cycles vs LUT)
    li = objectives.index("LUT")
    ref = (F[:, 0].max() * 1.05, F[:, li].max() * 1.05)
    hv_exact = px.hypervolume_2d(F[:, 0], F[:, li], ref)
    for r in nsga_runs:
        FN = np.array(r["F"])
        r["hv2d_cycles_LUT_ratio"] = (px.hypervolume_2d(FN[:, 0], FN[:, li], ref) / hv_exact) if len(FN) else 0.0

    # ---------------- selected designs
    selected = []

    def pick(mask, label, key="LUT"):
        j = np.nonzero(mask)[0]
        if len(j) == 0:
            return
        kidx = objectives.index(key)
        best = j[np.lexsort((F[j, 0], F[j, kidx]))[0]]
        d = design_record(S, blocks, CH[best], fclk)
        d["label"] = label
        d["front_id"] = int(best)
        fn = a.out / "folding" / f"{label}.json"
        fn.write_text(json.dumps(folding_config(blocks, CH[best]), indent=2))
        d["folding_config"] = str(fn)
        selected.append(d)

    for t in a.targets:
        pick(F[:, 0] <= fclk / t, f"min_lut_ge_{int(t)}fps")
    jmax = np.argmin(F[:, 0])
    pick(F[:, 0] <= F[jmax, 0], "max_fps_within_budget")
    pick(np.ones(len(F), bool), "min_resources")
    (a.out / "selected_designs.json").write_text(json.dumps(selected, indent=2))

    # ---------------- plots
    fps = fclk / F[:, 0]
    for key, fname, ylabel in (("LUT", "fps_vs_lut.png", "LUT (estimated)"),
                               ("BRAM_18K", "fps_vs_bram.png", "BRAM_18K (estimated)")):
        if key not in objectives:
            continue
        k = objectives.index(key)
        i2 = px.front_2d(F[:, 0], F[:, k])
        series = [{"x": fps[i2], "y": F[i2, k], "label": "Exact Pareto front (DP)", "color": "#2a78d6",
                   "style": "-o", "ms": 4, "z": 3}]
        if nsga_runs and nsga_runs[0]["F"]:
            FN = np.array(nsga_runs[0]["F"])
            series.append({"x": fclk / FN[:, 0], "y": FN[:, k], "label": "NSGA-II (seed 0)",
                           "color": "#eb6834", "style": "o", "ms": 4, "z": 4})
        fp = sorted(finn_pts, key=lambda d: d["fps"])
        series.append({"x": [d["fps"] for d in fp], "y": [d[key] for d in fp],
                       "label": "FINN SetFolding (emulated)", "color": "#1baf7a", "style": "s", "ms": 6, "z": 5})
        plot(a.out / fname, f"{S['board']}: throughput vs {key}", ylabel, series,
             budget=budget.get(key), budget_label=f"{int(cap[key]*100)}% of {S['board']} {key}")

    # ---------------- summary
    savings = [d["LUT_saving_pct"] for d in finn_pts if "LUT_saving_pct" in d]
    summary = {"space": str(a.space), "board": S["board"], "objectives": objectives, "budget": budget,
               "cap": {k: cap[k] for k in used}, "exact": {"front_size": len(F), "seconds": round(t_exact, 3),
                                                            "max_fps": float(fps.max()), "min_fps": float(fps.min())},
               "finn_emulated": finn_pts, "nsga2": [{k: v for k, v in r.items() if k not in ("F", "G")}
                                                    for r in nsga_runs],
               "lut_saving_vs_finn_pct": {"mean": float(np.mean(savings)) if savings else None,
                                          "max": float(np.max(savings)) if savings else None},
               "selected": [d["label"] for d in selected]}
    (a.out / "stage7_results.json").write_text(json.dumps(summary, indent=2))

    space_size = math.prod(len(c) for c in blocks)
    L = [f"# Stage 7: hardware optimisation ({Path(S['build']).name}, {S['board']})", "",
         f"Design space: {space_size:,} folding configurations; objectives {objectives}; "
         f"budget {', '.join(f'{k} <= {v:.0f}' for k, v in budget.items())}.", "",
         f"**Exact Pareto front:** {len(F)} designs in {t_exact:.2f}s; "
         f"throughput {fps.min():.1f} to {fps.max():.0f} FPS within budget.", "",
         "## Selected designs", "",
         "| design | FPS | latency (ms) | LUT | BRAM_18K | DSP | folding (PE×SIMD) conv1, conv2, conv3, conv4, fc |",
         "|---|---:|---:|---:|---:|---:|---|"]
    for d in selected:
        L.append(f"| {d['label']} | {d['fps']:.0f} | {d['latency_ms']:.3f} | {d['LUT']:.0f} | {d['BRAM_18K']:.0f} | "
                 f"{d['DSP']:.0f} | " + ", ".join("%d×%d" % (x["PE"], x["SIMD"]) for x in d["folding"]) + " |")
    L += ["", "## Exact optimum vs FINN SetFolding (emulated), same throughput", "",
          "| target FPS | FINN-style FPS | FINN-style LUT | exact min LUT | LUT saving | FINN-style BRAM | exact min BRAM | fits budget |",
          "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for d in finn_pts[:: max(1, len(finn_pts) // 12)]:
        L.append(f"| {d['target_fps']:.0f} | {d['fps']:.0f} | {d['LUT']:.0f} | {d.get('exact_min_LUT_same_fps', float('nan')):.0f} | "
                 f"{d.get('LUT_saving_pct', float('nan')):.1f}% | {d['BRAM_18K']:.0f} | "
                 f"{d.get('exact_min_BRAM_same_fps', float('nan')):.0f} | {'yes' if d['feasible'] else 'NO'} |")
    if savings:
        L += ["", f"Mean LUT saving of the exact optimum over the FINN-style heuristic at equal throughput: "
              f"{np.mean(savings):.1f}% (max {np.max(savings):.1f}%)."]
    L += ["", "## NSGA-II vs exact front", "",
          "| seed | front size | exact points found | IGD (normalised) | HV ratio (cycles–LUT) | time (s) |",
          "|---:|---:|---:|---:|---:|---:|"]
    for r in nsga_runs:
        L.append(f"| {r['seed']} | {r['front_size']} | {r['exact_points_found']} | "
                 f"{r['igd']:.4f} | {r['hv2d_cycles_LUT_ratio']:.3f} | {r['seconds']} |")
    L += ["", "Plots: `fps_vs_lut.png`, `fps_vs_bram.png`. Folding configs for FINN: `folding/*.json`.",
          "All numbers are FINN analytical estimates (no FIFOs, width converters or host interface); "
          "validate selected designs with `stage7_validate.sh` and later with Vivado."]
    (a.out / "stage7_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
