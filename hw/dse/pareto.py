"""
Exact multi-objective optimisation over separable block tables (no FINN needed).

A design picks one configuration per block. Its objectives are
    cycles    = max over blocks   (throughput = f_clk / cycles)
    resources = sum over blocks   (LUT, BRAM_18K, URAM, DSP)
    latency   = sum over blocks   (reported, optional objective)
All combination operators (max, +) are monotone, so a partial design that is
dominated after k blocks can never become non-dominated later. The exact Pareto
front is therefore obtained by dynamic programming: fold the blocks in one at a
time, keeping only non-dominated partial designs (and dropping partial designs
that already exceed the resource budget).
"""
from __future__ import annotations

import numpy as np

RES = ("LUT", "BRAM_18K", "URAM", "DSP")


def table(block_cfgs: list, objectives: list) -> np.ndarray:
    return np.array([[float(c[o]) for o in objectives] for c in block_cfgs], dtype=np.float64)


def pareto_mask(F: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows (all objectives minimised). Duplicates: keep first."""
    n = len(F)
    if n == 0:
        return np.zeros(0, bool)
    order = np.lexsort(F.T[::-1])            # lexicographic; a dominator always comes earlier
    keep = np.zeros(n, bool)
    front = np.empty((0, F.shape[1]))
    for i in order:
        f = F[i]
        if len(front):
            le = (front <= f).all(axis=1)
            if le.any():                     # dominated, or an exact duplicate
                continue
        keep[i] = True
        front = np.vstack([front, f])
    return keep


def exact_front(blocks: list, objectives: list, budget: dict | None = None,
                combine: dict | None = None, max_size: int = 200_000):
    """blocks: list of lists of config dicts. Returns (F, choice) where choice[i, b] is the
    index into blocks[b] of design i, and F the objective matrix (exact Pareto front)."""
    combine = combine or {o: ("max" if o == "cycles" else "sum") for o in objectives}
    is_max = np.array([combine[o] == "max" for o in objectives])
    bud = None
    if budget:
        bud = np.array([budget.get(o, np.inf) for o in objectives], dtype=np.float64)

    F = np.zeros((1, len(objectives)))
    choice = np.zeros((1, 0), dtype=np.int32)
    for b, cfgs in enumerate(blocks):
        T = table(cfgs, objectives)
        tm = pareto_mask(T)                  # block-level pruning
        idx = np.nonzero(tm)[0]
        T = T[idx]
        A = np.repeat(F, len(T), axis=0)
        B = np.tile(T, (len(F), 1))
        new = np.where(is_max, np.maximum(A, B), A + B)
        ch = np.hstack([np.repeat(choice, len(T), axis=0),
                        np.tile(idx, len(F))[:, None].astype(np.int32)])
        if bud is not None:
            ok = (new <= bud).all(axis=1)
            new, ch = new[ok], ch[ok]
        m = pareto_mask(new)
        F, choice = new[m], ch[m]
        if len(F) > max_size:
            raise RuntimeError(f"front grew to {len(F)} after block {b}; reduce objectives")
    return F, choice


def evaluate_choice(blocks: list, choice, keys=("cycles", "latency_cycles") + RES) -> dict:
    sel = [blocks[b][int(i)] for b, i in enumerate(choice)]
    out = {"cycles": max(c["cycles"] for c in sel)}
    for k in keys:
        if k != "cycles":
            out[k] = sum(float(c[k]) for c in sel)
    return out


def front_2d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Indices of the 2-D non-dominated subset (both minimised), sorted by x."""
    F = np.stack([x, y], 1)
    m = np.nonzero(pareto_mask(F))[0]
    return m[np.argsort(x[m])]


def hypervolume_2d(x: np.ndarray, y: np.ndarray, ref: tuple) -> float:
    idx = front_2d(x, y)
    hv, prev_y = 0.0, ref[1]
    for i in idx:
        if x[i] >= ref[0] or y[i] >= prev_y:
            continue
        hv += (ref[0] - x[i]) * (prev_y - y[i])
        prev_y = y[i]
    return hv


def igd(approx: np.ndarray, exact: np.ndarray) -> float:
    """Inverted generational distance in min-max normalised objective space."""
    lo, hi = exact.min(0), exact.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    E, A = (exact - lo) / span, (approx - lo) / span
    d = np.sqrt(((E[:, None, :] - A[None, :, :]) ** 2).sum(-1)).min(1)
    return float(d.mean())
