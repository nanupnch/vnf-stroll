"""Exact placement of one chain on any distances, with optional per-VNF switch costs: branch and bound over
the VNFs in order, all partial placements at once (NumPy). Used to solve TOP and TOM on weighted or
unweighted graphs (the per-VNF costs are then the migration costs)."""

from __future__ import annotations

import math
import time

import numpy as np

from ..instance import ChainInstance, Solution


def place_chain(inst: ChainInstance, beam: int = 64):
    """The cheapest placement of one chain, exact for any distances: (cost, candidate indices). Branch and
    bound over the VNFs in order, all partial placements at once: a partial placement is dropped when its
    cost plus the least cost to finish (revisits allowed) reaches the best known, and of partial placements
    with the same switches and the same last switch only the cheapest is kept. A first pass keeping the
    ``beam`` most promising gives the starting bound. ``inst.node_cost[j, v]`` (the cost of VNF j on
    candidate v, infinite to forbid it) is part of the cost, so an instance from ``migration_instance`` is
    solved as TOM."""
    n, m = inst.n, inst.m
    if m < n:
        raise ValueError(f"only {m} candidates for {n} VNFs")
    hops = [rate * inst.D for rate in np.broadcast_to(np.asarray(inst.hop_rates, dtype=float), (max(n - 1, 0),))]
    extra = np.zeros((n, m)) if inst.node_cost is None else np.asarray(inst.node_cost, dtype=float)
    entry = inst.A + extra[0]
    to_go = np.empty((n, m))  # least cost from VNF a on each switch to the exit, revisits allowed
    to_go[n - 1] = inst.B
    diag = np.eye(m, dtype=bool)
    for a in range(n - 2, -1, -1):
        to_go[a] = (np.where(diag, np.inf, hops[a]) + (to_go[a + 1] + extra[a + 1])[None, :]).min(axis=1)

    def search(width, bound):
        keep = entry + to_go[0] < bound
        if not keep.any():
            return math.inf, None
        P, c = np.flatnonzero(keep)[:, None], entry[keep]
        for a in range(1, n):
            new = c[:, None] + hops[a - 1][P[:, -1]] + extra[a][None, :]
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
        c = c + inst.B[P[:, -1]]
        j = int(np.argmin(c))
        return float(c[j]), P[j]

    cost, best = search(beam, math.inf)
    # the full search only has to find something strictly cheaper than the first pass's placement
    exact, path = search(None, math.inf if best is None else cost - 1e-12 * abs(cost))
    if path is not None:
        cost, best = exact, path
    if best is None:
        raise ValueError("no placement avoids the forbidden candidates")
    return cost, best


def solve_bnb(inst: ChainInstance) -> Solution:
    """``place_chain`` as a solver: the exact optimum of TOP, or of TOM when ``inst`` carries migration
    costs, as a ``Solution``."""
    start = time.perf_counter()
    cost, idx = place_chain(inst)
    return Solution(cost, tuple(int(inst.candidates[x]) for x in idx), "branch and bound", True,
                    seconds=time.perf_counter() - start)
