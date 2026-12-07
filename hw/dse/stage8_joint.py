#!/usr/bin/env python3
"""
Stage 8C - Joint precision + parallelism optimisation (plain Python).

Inputs : artifacts/stage8/accuracy.json            (Stage 8A, accuracy per assignment)
         artifacts/stage8/config_space/<tag>_<board>.json   (Stage 8B, FINN tables)
Output : exact joint Pareto front (accuracy, throughput, LUT, BRAM[, DSP]),
         best accuracy per throughput tier, max throughput per accuracy floor,
         comparison with uniform INT8 and with the sequential Stage 2C choice
         (precision first, then folding), NSGA-II vs the exact joint front, plots,
         FINN folding configs for the selected designs.

Why exact is possible: accuracy depends only on the precision assignment, and for a
fixed assignment the hardware objectives are separable over layers (Stage 7). So the
exact joint front is the Pareto-filtered union of the exact hardware fronts of all
assignments: 32 assignments x 5.8e7 foldings = 1.85e9 designs, in seconds.

Usage:
  python hw/dse/stage8_joint.py --board Artix7-50T \
      --accuracy $PROJ/artifacts/stage8/accuracy.json \
      --spaces $PROJ/artifacts/stage8/config_space --out $PROJ/artifacts/stage8/joint_Artix7-50T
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
from stage7_optimize import DEFAULT_CAP, RES, folding_config, load_space, plot  # noqa: E402

LAYERS = ("conv1", "conv2", "conv3", "conv4", "fc")
INT8_TAG, STAGE2C_TAG = "p88888", "p88848"


def tag_bits(tag):
    return [int(c) for c in tag[1:]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="Artix7-50T")
    ap.add_argument("--accuracy", required=True, type=Path)
    ap.add_argument("--spaces", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cap", nargs="*", default=[])
    ap.add_argument("--tiers", type=float, nargs="*", default=[21, 100, 250, 500, 680, 1000, 1350, 2000])
    ap.add_argument("--acc-floors-pp", type=float, nargs="*", default=[0.0, 0.5, 1.0, 2.0, 5.0],
                    help="accuracy floors as drop vs uniform INT8 (pp)")
    ap.add_argument("--nsga-seeds", type=int, default=3)
    ap.add_argument("--pop", type=int, default=120)
    ap.add_argument("--gens", type=int, default=200)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "folding").mkdir(exist_ok=True)

    acc = json.loads(a.accuracy.read_text())
    tags = sorted(t for t in acc if (a.spaces / f"{t}_{a.board}.json").exists())
    if INT8_TAG not in tags:
        raise SystemExit(f"{INT8_TAG} table missing for {a.board}")
    spaces, blocks = {}, {}
    for t in tags:
        spaces[t], blocks[t] = load_space(a.spaces / f"{t}_{a.board}.json")
    S0 = spaces[INT8_TAG]
    fclk = 1e9 / S0["clk_ns"]
    capacity = S0["capacity"]
    cap = dict(DEFAULT_CAP)
    for kv in a.cap:
        k, v = kv.split("=")
        cap[k] = float(v)
    used = [k for k in RES if any(c[k] > 0 for t in tags for cfgs in blocks[t] for c in cfgs)]
    hw_obj = ["cycles"] + used
    budget = {k: (cap[k] * capacity[k] if capacity.get(k) else 0.0) for k in used}
    acc_int8 = acc[INT8_TAG]["accuracy"]

    # ---------------- exact per-assignment hardware fronts, then the joint front
    t0 = time.time()
    rows = []          # (tag, err, hw objective vector, choice)
    per_tag = {}
    for t in tags:
        F, CH = px.exact_front(blocks[t], hw_obj, budget)
        per_tag[t] = (F, CH)
        for f, ch in zip(F, CH):
            rows.append((t, 1.0 - acc[t]["accuracy"], f, ch))
    J = np.array([[r[1], *r[2]] for r in rows])
    jm = px.pareto_mask(J)
    joint = [rows[i] for i in np.nonzero(jm)[0]]
    joint.sort(key=lambda r: r[2][0])
    t_exact = time.time() - t0
    n_designs = sum(math.prod(len(c) for c in blocks[t]) for t in tags)

    def record(t, ch):
        m = px.evaluate_choice(blocks[t], ch)
        return {"tag": t, "bits": dict(zip(LAYERS, tag_bits(t))), "accuracy": acc[t]["accuracy"],
                "fps": fclk / m["cycles"], "cycles": int(m["cycles"]), "latency_ms": 1e3 * m["latency_cycles"] / fclk,
                **{k: m[k] for k in RES},
                "folding": [{"block": b["name"], "PE": blocks[t][i][int(c)]["PE"], "SIMD": blocks[t][i][int(c)]["SIMD"]}
                            for i, (b, c) in enumerate(zip(spaces[t]["blocks"], ch))]}

    with (a.out / "joint_front.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", *LAYERS, "accuracy_pct", "fps", "latency_ms", *RES, "folding_PExSIMD"])
        for t, err, fv, ch in joint:
            r = record(t, ch)
            w.writerow([t, *tag_bits(t), f"{100*r['accuracy']:.2f}", f"{r['fps']:.1f}", f"{r['latency_ms']:.4f}",
                        *[r[k] for k in RES], " ".join("%dx%d" % (x["PE"], x["SIMD"]) for x in r["folding"])])

    # ---------------- best accuracy per throughput tier, max throughput per accuracy floor
    def best_for_tier(fps_t, allowed=None):
        best = None
        for t, err, fv, ch in rows:
            if allowed and t not in allowed:
                continue
            if fclk / fv[0] >= fps_t * (1 - 1e-9):
                key = (err, fv[used.index("LUT") + 1] if "LUT" in used else 0)
                if best is None or key < best[0]:
                    best = (key, t, ch)
        return None if best is None else record(best[1], best[2])

    def max_fps_for_floor(acc_floor, allowed=None):
        best = None
        for t, err, fv, ch in rows:
            if allowed and t not in allowed:
                continue
            if 1 - err >= acc_floor - 1e-12:
                key = (fv[0], err, fv[used.index("LUT") + 1] if "LUT" in used else 0)
                if best is None or key < best[0]:
                    best = (key, t, ch)
        return None if best is None else record(best[1], best[2])

    tiers = []
    for fps_t in a.tiers:
        tiers.append({"fps_target": fps_t, "joint": best_for_tier(fps_t),
                      "int8": best_for_tier(fps_t, {INT8_TAG}),
                      "stage2c": best_for_tier(fps_t, {STAGE2C_TAG}) if STAGE2C_TAG in tags else None})
    floors = []
    for d in a.acc_floors_pp:
        fl = acc_int8 - d / 100
        floors.append({"drop_pp": d, "acc_floor": fl, "joint": max_fps_for_floor(fl),
                       "int8": max_fps_for_floor(fl, {INT8_TAG}),
                       "stage2c": max_fps_for_floor(fl, {STAGE2C_TAG}) if STAGE2C_TAG in tags else None})

    # ---------------- selected designs + folding configs
    selected = []

    def keep(rec, label):
        if rec is None:
            return
        t = rec["tag"]
        ch = [next(i for i, c in enumerate(blocks[t][b]) if c["PE"] == x["PE"] and c["SIMD"] == x["SIMD"])
              for b, x in enumerate(rec["folding"])]
        fn = a.out / "folding" / f"{label}.json"
        fn.write_text(json.dumps(folding_config(blocks[t], ch), indent=2))
        selected.append({**rec, "label": label, "folding_config": str(fn),
                         "onnx": acc[t].get("onnx"), "finn_ready_model": f"artifacts/stage8/patched/{t}_finn_ready.onnx"})

    for tr in tiers:
        keep(tr["joint"], f"best_acc_ge_{int(tr['fps_target'])}fps")
    for fl in floors:
        keep(fl["joint"], f"max_fps_drop_le_{fl['drop_pp']:g}pp".replace(".", "p"))
    (a.out / "selected_joint.json").write_text(json.dumps(selected, indent=2))

    # ---------------- NSGA-II on the joint space
    bit_opts = sorted({b for t in tags for b in tag_bits(t)}, reverse=True)
    keys = [[(c["PE"], c["SIMD"]) for c in cfgs] for cfgs in blocks[INT8_TAG]]
    idx_map = {t: [{(c["PE"], c["SIMD"]): i for i, c in enumerate(cfgs)} for cfgs in blocks[t]] for t in tags}
    tables = {t: [px.table(cfgs, hw_obj) for cfgs in blocks[t]] for t in tags}
    is_max = np.array([o == "cycles" for o in hw_obj])
    bud_vec = np.array([budget.get(o, np.inf) for o in hw_obj])
    n_obj = 1 + len(hw_obj)

    def evaluate(G):
        F = np.zeros((len(G), n_obj))
        V = np.zeros(len(G))
        for i, g in enumerate(G):
            t = "p" + "".join(str(bit_opts[x]) for x in g[:5])
            if t not in tables:
                F[i] = 1e18
                V[i] = 1e6
                continue
            rr = []
            for b in range(5):
                j = idx_map[t][b].get(keys[b][g[5 + b]])
                rr.append(tables[t][b][j])
            rr = np.stack(rr)
            hw = np.where(is_max, rr.max(0), rr.sum(0))
            F[i] = [1 - acc[t]["accuracy"], *hw]
            V[i] = np.clip((hw - bud_vec) / np.where(np.isfinite(bud_vec) & (bud_vec > 0), bud_vec, 1.0),
                           0, None).sum()
        return F, V

    sizes = [len(bit_opts)] * 5 + [len(k) for k in keys]
    orders = [np.arange(len(bit_opts))] * 5 + [np.argsort(tables[INT8_TAG][b][:, 0]) for b in range(5)]
    Jexact = np.array([[r[1], *r[2]] for r in joint])
    nsga = []
    for seed in range(a.nsga_seeds):
        t1 = time.time()
        G, FN, n_eval = nsga2.run_custom(evaluate, sizes, pop=a.pop, gens=a.gens, seed=seed, orders=orders)
        ex = {(r[0], tuple(int(v) for v in r[3])) for r in joint}
        hits = 0
        for g in G:
            t = "p" + "".join(str(bit_opts[x]) for x in g[:5])
            ch = tuple(idx_map[t][b][keys[b][g[5 + b]]] for b in range(5)) if t in idx_map else None
            hits += int((t, ch) in ex)
        ref = (Jexact[:, 0].max() * 1.05 + 1e-3, Jexact[:, 1].max() * 1.05)
        hv_e = px.hypervolume_2d(Jexact[:, 0], Jexact[:, 1], ref)
        hv_n = px.hypervolume_2d(FN[:, 0], FN[:, 1], ref) if len(FN) else 0.0
        nsga.append({"seed": seed, "evaluations": n_eval, "front_size": len(G), "exact_points_found": hits,
                     "igd": px.igd(FN, Jexact) if len(FN) else None,
                     "hv2d_err_cycles_ratio": hv_n / hv_e if hv_e else None, "seconds": round(time.time() - t1, 1),
                     "F": FN.tolist()})

    # ---------------- plots
    def step_curve(allowed):
        pts = sorted({(fv[0], err) for t, err, fv, ch in rows if not allowed or t in allowed})
        xs, ys, best = [], [], None
        for cyc, err in sorted(pts, key=lambda p: -p[0]):      # increasing FPS
            # best accuracy achievable at FPS >= fclk/cyc
            e = min(e2 for c2, e2 in pts if c2 <= cyc)
            xs.append(fclk / cyc)
            ys.append(100 * (1 - e))
        return xs, ys

    series = []
    for allowed, lab, col in (({INT8_TAG}, "Uniform INT8", "#eb6834"),
                              ({STAGE2C_TAG}, "Stage 2C mixed (conv4 INT4)", "#1baf7a"),
                              (None, "Joint precision + folding (exact)", "#2a78d6")):
        if allowed and not set(allowed) & set(tags):
            continue
        x, y = step_curve(allowed)
        series.append({"x": x, "y": y, "label": lab, "color": col, "style": "-o", "ms": 3})
    _plot_acc(a.out / "accuracy_vs_fps.png", f"{a.board}: best accuracy within budget vs throughput", series)

    # minimum LUT vs throughput under accuracy floors (what lower precision buys)
    if "LUT" in used:
        lut_series = []
        for d, col in ((0.0, "#eb6834"), (1.0, "#1baf7a"), (2.0, "#2a78d6")):
            ok = [r for r in rows if 1 - r[1] >= acc_int8 - d / 100 - 1e-12]
            if not ok:
                continue
            M = np.array([[r[2][0], r[2][used.index("LUT") + 1]] for r in ok])
            i2 = px.front_2d(M[:, 0], M[:, 1])
            lut_series.append({"x": fclk / M[i2, 0], "y": M[i2, 1],
                               "label": f"accuracy >= INT8 - {d:g} pp" if d else "accuracy >= INT8 (no loss)",
                               "color": col, "style": "-o", "ms": 3})
        plot(a.out / "lut_vs_fps_by_accuracy_floor.png",
             f"{a.board}: minimum LUT vs throughput under accuracy floors", "LUT (estimated)", lut_series,
             budget=budget.get("LUT"), budget_label=f"{int(cap['LUT']*100)}% of {a.board} LUT")

    if nsga and nsga[0]["F"]:
        FN = np.array(nsga[0]["F"])
        i2 = px.front_2d(Jexact[:, 1], Jexact[:, 0])
        _plot_acc(a.out / "nsga2_vs_exact.png", f"{a.board}: NSGA-II (seed 0) vs exact joint front",
                  [{"x": fclk / Jexact[i2, 1], "y": 100 * (1 - Jexact[i2, 0]), "label": "Exact joint front",
                    "color": "#2a78d6", "style": "-o", "ms": 3},
                   {"x": fclk / FN[:, 1], "y": 100 * (1 - FN[:, 0]), "label": "NSGA-II", "color": "#eb6834",
                    "style": "o", "ms": 4}])

    # ---------------- summary
    res = {"board": a.board, "tags": tags, "objectives": ["error"] + hw_obj, "budget": budget,
           "designs_covered": n_designs, "exact_seconds": round(t_exact, 2), "joint_front_size": len(joint),
           "tiers": tiers, "floors": floors, "nsga2": [{k: v for k, v in r.items() if k != "F"} for r in nsga],
           "selected": [s["label"] for s in selected]}
    (a.out / "stage8_results.json").write_text(json.dumps(res, indent=2))

    def cell(r, what="acc"):
        if r is None:
            return "not feasible"
        if what == "acc":
            return f"{100*r['accuracy']:.2f}% ({r['tag']}, {r['LUT']:.0f} LUT)"
        return f"{r['fps']:.0f} FPS ({r['tag']}, {r['LUT']:.0f} LUT)"

    L = [f"# Stage 8: joint precision + parallelism ({a.board})", "",
         f"{len(tags)} precision assignments × folding = {n_designs:.3g} designs; budget "
         + ", ".join(f"{k} <= {v:.0f}" for k, v in budget.items())
         + f". Exact joint front: {len(joint)} designs in {t_exact:.1f}s.",
         f"Uniform INT8 accuracy (Brevitas, Stage 8A): {100*acc_int8:.2f}%.", "",
         "## Best accuracy at each throughput tier", "",
         "| min FPS | joint optimum | uniform INT8 | Stage 2C (conv4 INT4) |", "|---:|---|---|---|"]
    for tr in tiers:
        L.append(f"| {tr['fps_target']:.0f} | {cell(tr['joint'])} | {cell(tr['int8'])} | {cell(tr['stage2c'])} |")
    L += ["", "## Maximum throughput at each accuracy floor", "",
          "| max drop vs INT8 | joint optimum | uniform INT8 | Stage 2C (conv4 INT4) |", "|---:|---|---|---|"]
    for fl in floors:
        L.append(f"| {fl['drop_pp']:g} pp | {cell(fl['joint'], 'fps')} | {cell(fl['int8'], 'fps')} | "
                 f"{cell(fl['stage2c'], 'fps')} |")
    L += ["", "## NSGA-II vs exact joint front", "",
          "| seed | evaluations | front size | exact points found | IGD | HV ratio (error–cycles) | time (s) |",
          "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in nsga:
        L.append(f"| {r['seed']} | {r['evaluations']:,} | {r['front_size']} | {r['exact_points_found']} | "
                 f"{r['igd']:.4f} | {r['hv2d_err_cycles_ratio']:.3f} | {r['seconds']} |")
    L += ["", f"NSGA-II evaluates {nsga[0]['evaluations']:,} designs per run, i.e. "
          f"{nsga[0]['evaluations']/n_designs:.2e} of the joint space." if nsga else "",
          "", "Accuracies are Brevitas PTQ on the 5000-image validation split (batch 128); verify selected designs "
          "on the FINN-ready QONNX model (`stage8_verify.sh`). Hardware numbers are FINN estimates.",
          "Plots: `accuracy_vs_fps.png`, `lut_vs_fps_by_accuracy_floor.png`, `nsga2_vs_exact.png`. "
          "Folding configs: `folding/*.json`."]
    (a.out / "stage8_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def _plot_acc(path, title, series):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    for s in series:
        ax.plot(s["x"], s["y"], s["style"], color=s["color"], lw=2, ms=s["ms"], label=s["label"],
                drawstyle="steps-pre" if s["style"].startswith("-") else "default",
                markeredgecolor=surface, markeredgewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Throughput (FPS, log scale)", color=ink)
    ax.set_ylabel("Validation accuracy (%)", color=ink)
    ax.set_title(title, color=ink, fontsize=10, loc="left")
    ax.grid(True, color=grid, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(ink2)
    ax.tick_params(colors=ink2)
    ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
