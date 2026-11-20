"""Exact placement of one chain on any distances, with some switches unavailable, optional per-switch
prices and optional per-VNF switch costs: branch and bound over the VNFs in order, all partial
placements at once (NumPy). Used to re-place chains in ``vnfstroll.metaheuristics``, to price chains
exactly in the Lagrangian bound, and to solve TOM (the per-VNF costs are then the migration costs)."""

from __future__ import annotations

import math
import time

import numpy as np

from ..instance import ChainInstance, Solution


def place_chain(inst: ChainInstance, available=None, upper: float = math.inf, beam: int = 64, rng=None, price=None):
    """The cheapest placement of one chain on the ``available`` candidates, exact for any distances:
    (cost, candidate indices). Branch and bound over the VNFs in order, all partial placements at once:
    a partial placement is dropped when its cost plus the least cost to finish (revisits allowed) reaches
    the best known, and of partial placements with the same switches and the same last switch only the
    cheapest is kept. A first pass keeping the ``beam`` most promising gives the starting bound. With
    ``rng``, ties between placements of equal cost are broken at random (each switch gets a random extra
    cost of at most 1e-9 Lambda), which matters on unweighted links, where ties are common: which of
    the equally cheap placements a chain takes decides what the other chains can use. With ``price``
    (one value per candidate, possibly negative) it minimizes C(p) + sum_j price[p_j] instead.
    ``inst.node_cost[j, v]`` (the cost of VNF j on candidate v, infinite to forbid it) is part of the
    cost, so an instance from ``migration_instance`` is solved as TOM."""
    V = np.flatnonzero(np.ones(inst.m, dtype=bool) if available is None else np.asarray(available, dtype=bool))
    n = inst.n
    if len(V) < n:
        raise ValueError(f"only {len(V)} candidates available for {n} VNFs")
    lam = float(inst.total_rate)
    D = lam * inst.D[np.ix_(V, V)]
    A, B = inst.A[V].astype(float), inst.B[V].astype(float)
    k = len(V)
    if price is not None:
        price = np.asarray(price, dtype=float)[V]
        D = D + price[None, :]
        A = A + price
    if rng is not None:
        noise = 1e-9 * max(lam, 1.0) * rng.random(k)
        D = D + noise[None, :]
        A = A + noise
    extra = None if inst.node_cost is None else np.asarray(inst.node_cost, dtype=float)[:, V]  # (n, k)
    if extra is not None:
        A = A + extra[0]
    to_go = np.empty((n, k))  # least cost from VNF a on each switch to the exit, revisits allowed
    to_go[n - 1] = B
    step = D.copy()
    np.fill_diagonal(step, np.inf)
    for a in range(n - 2, -1, -1):
        onward = to_go[a + 1] if extra is None else to_go[a + 1] + extra[a + 1]
        to_go[a] = (step + onward[None, :]).min(axis=1)

    def search(width, bound):
        keep = A + to_go[0] < bound
        if not keep.any():
            return math.inf, None
        P, c = np.flatnonzero(keep)[:, None], A[keep]
        for a in range(1, n):
            new = c[:, None] + D[P[:, -1]]
            if extra is not None:
                new = new + extra[a][None, :]
            used = np.zeros(new.shape, dtype=bool)
            np.put_along_axis(used, P, True, axis=1)
            new[used] = np.inf
            rows, cols = np.nonzero(new + to_go[a][None, :] < bound)
            if len(rows) == 0:
                return math.inf, None
            P = np.concatenate([P[rows], cols[:, None]], axis=1)
            c = new[rows, cols]
            key = np.concatenate([np.sort(P[:, :-1], axis=1), P[:, -1:]], axis=1)
            order = np.lexsort((c, *key.T[::-1]))
            first = np.r_[True, (key[order][1:] != key[order][:-1]).any(axis=1)]
            P, c = P[order[first]], c[order[first]]
            if width is not None and len(P) > width:
                sel = np.argpartition(c + to_go[a][P[:, -1]], width)[:width]
                P, c = P[sel], c[sel]
        c = c + B[P[:, -1]]
        j = int(np.argmin(c))
        return float(c[j]), P[j]

    cost, best = search(beam, upper)
    # the full search only has to find something strictly cheaper than the first pass's placement
    exact, path = search(None, min(upper, cost - 1e-12 * abs(cost)) if best is not None else upper)
    if path is not None:
        cost, best = exact, path
    if best is None:
        raise ValueError("no placement cheaper than the given upper bound")
    if rng is not None:
        cost = inst.cost(V[best]) + (0.0 if price is None else float(price[best].sum()))
    return cost, V[best]


def solve_bnb(inst: ChainInstance, available=None, rng=None) -> Solution:
    """``place_chain`` as a solver: the exact optimum of TOP, or of TOM when ``inst`` carries migration
    costs, as a ``Solution``."""
    start = time.perf_counter()
    cost, idx = place_chain(inst, available, rng=rng)
    return Solution(cost, tuple(int(inst.candidates[x]) for x in idx), "branch and bound", True,
                    seconds=time.perf_counter() - start)
