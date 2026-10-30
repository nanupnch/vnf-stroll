"""Exact TOP on unweighted graphs by best-first search over ingress/egress pairs.

    C(p) = A(p_1) + B(p_n) + Lambda * H(p_1, p_n),

where H(u, v) is the fewest hops from u to v through n - 2 distinct other available candidates. H(u, v)
is at least max(d(u, v), n - 1), rounded up to the parity of d(u, v) on bipartite graphs, so pairs are
examined in increasing order of A(u) + B(v) + Lambda * bound, solving H exactly by the n-stroll search,
until the bound of the next pair reaches the best cost found. Unlike the decomposition, this needs no
symmetry, so some candidates may be unavailable (for example, switches already full).
"""

from __future__ import annotations

import time

import numpy as np

from ..graph import Graph
from ..instance import ChainInstance, Solution
from .search import SearchBudgetExceeded, first_distinct, stroll_search


def solve_top_best_first(graph: Graph, inst: ChainInstance, available=None, max_expansions: int = 2_000_000) -> Solution:
    """``available`` masks the candidates that may host a VNF (default: all). A pair whose inner
    search exceeds ``max_expansions`` is skipped; the result is then not proven optimal."""
    if not graph.unweighted:
        raise ValueError("best-first search needs unit link weights; use the MILP on weighted graphs")
    if inst.node_cost is not None:
        raise ValueError("best-first search solves TOP")
    start = time.perf_counter()
    m, n, lam = inst.m, inst.n, inst.total_rate
    avail = np.ones(m, dtype=bool) if available is None else np.asarray(available, dtype=bool)
    if avail.sum() < n:
        raise ValueError(f"only {int(avail.sum())} candidates available for {n} VNFs")
    blocked = ~avail
    skipped, evaluated = 0, 0

    if n == 1:
        total = np.where(avail, inst.A + inst.B, np.inf)
        idx = [int(np.argmin(total))]
    else:
        D = inst.D
        if n == 2:
            bound = D
        else:
            bound = np.maximum(D, n - 1)
            if graph.bipartite:
                bound = bound + (bound - D) % 2
        priority = inst.A[:, None] + inst.B[None, :] + lam * bound
        priority[blocked, :] = np.inf
        priority[:, blocked] = np.inf
        np.fill_diagonal(priority, np.inf)
        if n == 2:
            u, v = (int(x) for x in np.unravel_index(np.argmin(priority), priority.shape))
            idx = [u, v]
        else:
            counted = np.zeros(graph.num_nodes, dtype=bool)
            counted[inst.candidates[avail]] = True
            best, best_pair, best_walk = np.inf, None, None
            for flat in np.argsort(priority, axis=None):
                u, v = divmod(int(flat), m)
                if not priority[u, v] < best:
                    break
                evaluated += 1
                try:
                    hops, walk = stroll_search(graph, int(inst.candidates[u]), int(inst.candidates[v]), n - 2,
                                               counted=counted, max_expansions=max_expansions)
                except SearchBudgetExceeded:
                    skipped += 1
                    continue
                total = inst.A[u] + inst.B[v] + lam * hops
                if total < best:
                    best, best_pair, best_walk = total, (u, v), walk
            if best_pair is None:
                raise RuntimeError("no pair could be solved within the search budget")
            u, v = best_pair
            middle = first_distinct(best_walk[1:-1], counted, n - 2, exclude=(best_walk[0], best_walk[-1]))
            idx = [u, *inst.index_of(middle), v]
    return Solution(
        cost=inst.cost(idx),
        placement=tuple(int(inst.candidates[i]) for i in idx),
        method="best-first",
        optimal=skipped == 0,
        seconds=time.perf_counter() - start,
        info={"pairs_evaluated": evaluated, "pairs_skipped": skipped},
    )
