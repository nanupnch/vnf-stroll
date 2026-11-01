"""Exact placement of one chain on any distances, with some switches unavailable and optional
per-switch prices: branch and bound over the VNFs in order, all partial placements at once (NumPy).
Used to re-place chains in ``vnfstroll.metaheuristics`` and to price chains exactly in the Lagrangian
bound."""

from __future__ import annotations

import math

import numpy as np

from ..instance import ChainInstance


def place_chain(inst: ChainInstance, available=None, upper: float = math.inf, beam: int = 64, rng=None, price=None):
    """The cheapest placement of one chain on the ``available`` candidates, exact for any distances:
    (cost, candidate indices). Branch and bound over the VNFs in order, all partial placements at once:
    a partial placement is dropped when its cost plus the least cost to finish (revisits allowed) reaches
    the best known, and of partial placements with the same switches and the same last switch only the
    cheapest is kept. A first pass keeping the ``beam`` most promising gives the starting bound. With
    ``rng``, ties between placements of equal cost are broken at random (each switch gets a random extra
    cost of at most 1e-9 Lambda), which matters on unweighted links, where ties are common: which of
    the equally cheap placements a chain takes decides what the other chains can use. With ``price``
    (one value per candidate, possibly negative) it minimizes C(p) + sum_j price[p_j] instead."""
    if inst.node_cost is not None:
        raise ValueError("place_chain solves TOP")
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
    to_go = np.empty((n, k))  # least cost from VNF a on each switch to the exit, revisits allowed
    to_go[n - 1] = B
    step = D.copy()
    np.fill_diagonal(step, np.inf)
    for a in range(n - 2, -1, -1):
        to_go[a] = (step + to_go[a + 1][None, :]).min(axis=1)

    def search(width, bound):
        keep = A + to_go[0] < bound
        P, c = np.flatnonzero(keep)[:, None], A[keep]
        for a in range(1, n):
            new = c[:, None] + D[P[:, -1]]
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
    exact, path = search(None, min(upper, cost * (1 + 1e-12)) if best is not None else upper)
    if path is not None:
        cost, best = exact, path
    if best is None:
        raise ValueError("no placement cheaper than the given upper bound")
    if rng is not None:
        cost = inst.cost(V[best]) + (0.0 if price is None else float(price[best].sum()))
    return cost, V[best]
