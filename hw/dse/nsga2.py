"""
NSGA-II (Deb et al. 2002) over block-configuration genomes, plain numpy.

Genome: one configuration index per block. Objectives come from the same
separable tables as the exact optimiser, so the two can be compared directly.
Budget violations use constrained domination (feasible beats infeasible; among
infeasible, smaller total violation wins).

The exact DP is only possible because the hardware objectives are separable.
Stage 8 adds accuracy, which is not separable across layers; NSGA-II is the
method that carries over. Comparing it to the exact front here measures how
close NSGA-II gets when the true optimum is known.
"""
from __future__ import annotations

import numpy as np


def _eval(G, tables, is_max):
    # tables[b]: (n_b, m) objective rows
    rows = np.stack([tables[b][G[:, b]] for b in range(G.shape[1])], 0)   # (B, P, m)
    return np.where(is_max, rows.max(0), rows.sum(0))


def _violation(F, budget):
    if budget is None:
        return np.zeros(len(F))
    return np.clip((F - budget) / np.where(np.isfinite(budget), budget, 1.0), 0, None).sum(1)


def dominance_matrix(F, V):
    """D[p, q] = True if p constrained-dominates q."""
    le = (F[:, None, :] <= F[None, :, :]).all(-1)
    lt = (F[:, None, :] < F[None, :, :]).any(-1)
    feas = V == 0
    D = feas[:, None] & feas[None, :] & le & lt
    D |= feas[:, None] & ~feas[None, :]
    D |= (~feas[:, None]) & (~feas[None, :]) & (V[:, None] < V[None, :])
    return D


def nondominated_sort(F, V):
    D = dominance_matrix(F, V)
    cnt = D.sum(0).astype(int)              # how many dominate each point
    fronts = []
    current = list(np.nonzero(cnt == 0)[0])
    removed = np.zeros(len(F), bool)
    while current:
        fronts.append(current)
        removed[current] = True
        cnt = cnt - D[current].sum(0)
        current = list(np.nonzero((cnt == 0) & ~removed)[0])
    return fronts


def crowding(F, idx):
    d = np.zeros(len(idx))
    if len(idx) <= 2:
        return np.full(len(idx), np.inf)
    sub = F[idx]
    for m in range(F.shape[1]):
        o = np.argsort(sub[:, m])
        d[o[0]] = d[o[-1]] = np.inf
        span = sub[o[-1], m] - sub[o[0], m]
        if span > 0:
            d[o[1:-1]] += (sub[o[2:], m] - sub[o[:-2], m]) / span
    return d


def run(tables, is_max, budget=None, pop=100, gens=150, p_mut=None, seed=0, init=None):
    rng = np.random.default_rng(seed)
    B = len(tables)
    sizes = np.array([len(t) for t in tables])
    # order each block's options by cycles so "neighbour" mutation is meaningful
    orders = [np.argsort(t[:, 0]) for t in tables]
    ranks = [np.argsort(o) for o in orders]
    p_mut = p_mut if p_mut is not None else 1.0 / B
    bud = None if budget is None else np.asarray(budget, float)

    G = rng.integers(0, sizes, size=(pop, B))
    if init is not None:
        G[: len(init)] = init[:pop]
    F = _eval(G, tables, is_max)
    V = _violation(F, bud)
    history = []
    for g in range(gens):
        # parent selection: binary tournament on (rank, crowding)
        fronts = nondominated_sort(F, V)
        rank = np.empty(pop, int)
        crowd = np.empty(pop)
        for r, fr in enumerate(fronts):
            rank[fr] = r
            crowd[fr] = crowding(F, np.array(fr))
        a, b = rng.integers(0, pop, (2, pop))
        better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
        parents = np.where(better, a, b)
        # uniform crossover
        P1, P2 = G[parents[0::2]], G[parents[1::2]]
        mask = rng.random(P1.shape) < 0.5
        C = np.vstack([np.where(mask, P1, P2), np.where(mask, P2, P1)])[:pop]
        # mutation: half random reset, half step to a neighbouring option (by cycles)
        mut = rng.random(C.shape) < p_mut
        for i, j in zip(*np.nonzero(mut)):
            if rng.random() < 0.5:
                C[i, j] = rng.integers(0, sizes[j])
            else:
                r = ranks[j][C[i, j]] + rng.choice([-1, 1])
                C[i, j] = orders[j][int(np.clip(r, 0, sizes[j] - 1))]
        FC = _eval(C, tables, is_max)
        VC = _violation(FC, bud)
        # environmental selection on parents + children
        GA, FA, VA = np.vstack([G, C]), np.vstack([F, FC]), np.concatenate([V, VC])
        # drop exact duplicate genomes
        _, uniq = np.unique(GA, axis=0, return_index=True)
        GA, FA, VA = GA[uniq], FA[uniq], VA[uniq]
        fronts = nondominated_sort(FA, VA)
        sel = []
        for fr in fronts:
            if len(sel) + len(fr) <= pop:
                sel += fr
            else:
                cd = crowding(FA, np.array(fr))
                sel += [fr[k] for k in np.argsort(-cd)[: pop - len(sel)]]
                break
        while len(sel) < pop:                 # population shrank through de-duplication
            sel.append(int(rng.integers(0, len(GA))))
        G, F, V = GA[sel], FA[sel], VA[sel]
        history.append(int((V == 0).sum()))
    fronts = nondominated_sort(F, V)
    best = [i for i in fronts[0] if V[i] == 0]
    return G[best], F[best], history


def run_custom(evaluate, sizes, pop=100, gens=150, seed=0, orders=None, p_mut=None):
    """NSGA-II with an arbitrary evaluator: evaluate(G) -> (F, V) for an int genome
    matrix G (pop x genes), F objectives (minimised), V constraint violation (0 = feasible).
    orders[j] (optional): option indices of gene j sorted by a meaningful key, used by
    the neighbour-step mutation."""
    rng = np.random.default_rng(seed)
    sizes = np.asarray(sizes)
    n_genes = len(sizes)
    orders = orders or [np.arange(s) for s in sizes]
    ranks = [np.argsort(o) for o in orders]
    p_mut = p_mut if p_mut is not None else 1.0 / n_genes
    G = rng.integers(0, sizes, size=(pop, n_genes))
    F, V = evaluate(G)
    n_eval = pop
    for _ in range(gens):
        fronts = nondominated_sort(F, V)
        rank = np.empty(pop, int)
        crowd = np.empty(pop)
        for r, fr in enumerate(fronts):
            rank[fr] = r
            crowd[fr] = crowding(F, np.array(fr))
        a, b = rng.integers(0, pop, (2, pop))
        parents = np.where((rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b])), a, b)
        P1, P2 = G[parents[0::2]], G[parents[1::2]]
        mask = rng.random(P1.shape) < 0.5
        C = np.vstack([np.where(mask, P1, P2), np.where(mask, P2, P1)])[:pop]
        for i, j in zip(*np.nonzero(rng.random(C.shape) < p_mut)):
            if rng.random() < 0.5 or sizes[j] <= 2:
                C[i, j] = rng.integers(0, sizes[j])
            else:
                r = ranks[j][C[i, j]] + rng.choice([-1, 1])
                C[i, j] = orders[j][int(np.clip(r, 0, sizes[j] - 1))]
        FC, VC = evaluate(C)
        n_eval += len(C)
        GA, FA, VA = np.vstack([G, C]), np.vstack([F, FC]), np.concatenate([V, VC])
        _, uniq = np.unique(GA, axis=0, return_index=True)
        GA, FA, VA = GA[uniq], FA[uniq], VA[uniq]
        fronts = nondominated_sort(FA, VA)
        sel = []
        for fr in fronts:
            if len(sel) + len(fr) <= pop:
                sel += fr
            else:
                cd = crowding(FA, np.array(fr))
                sel += [fr[k] for k in np.argsort(-cd)[: pop - len(sel)]]
                break
        while len(sel) < pop:
            sel.append(int(rng.integers(0, len(GA))))
        G, F, V = GA[sel], FA[sel], VA[sel]
    fronts = nondominated_sort(F, V)
    best = [i for i in fronts[0] if V[i] == 0]
    return G[best], F[best], n_eval
