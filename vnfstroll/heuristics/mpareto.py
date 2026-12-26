"""Algo. 5 of Tran, Sun, Tang and Pan (IPDPS 2022): VNF migration along parallel frontiers ("mPareto").

The chain sits at p and a new placement p' has been computed for the new traffic. Each VNF f_j may move
along a shortest path S_j from p(j) to p'(j). Algo. 5 looks only at the *parallel* frontiers: in
frontier i every VNF has advanced to the i-th switch of its path, or has arrived if its path is
shorter. It returns the frontier with the smallest migration plus communication cost (Eq. 8).

The pseudocode leaves two choices open: which shortest path to take when there are several, and what to do
with a frontier that puts two VNFs on one switch. Here the path follows SciPy's shortest-path predecessors
(deterministic), and such a frontier is skipped, as is one with a VNF on a node that is not a candidate; the
first and the last frontier, p and p', are always valid.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse.csgraph import shortest_path

from ..graph import Graph
from ..instance import ChainInstance, Solution


def migration_paths(graph: Graph, current, target) -> list[list[int]]:
    """A shortest path (node ids) from current[j] to target[j] for every VNF j."""
    current = [int(v) for v in current]
    target = [int(v) for v in target]
    _, pred = shortest_path(graph._csr, method="D", directed=False, unweighted=graph.unweighted,
                            indices=current, return_predecessors=True)
    paths = []
    for j, (a, b) in enumerate(zip(current, target)):
        path = [b]
        while path[-1] != a:
            path.append(int(pred[j, path[-1]]))
        paths.append(path[::-1])
    return paths


def mpareto(graph: Graph, inst: ChainInstance, current, target) -> Solution:
    """Algo. 5. ``inst`` is the TOM instance (``migration_instance`` for the new traffic, the current
    placement and mu); ``target`` is the new placement p' (Algo. 5 computes it with Algo. 3; any
    placement method can supply it)."""
    start = time.perf_counter()
    if inst.node_cost is None:
        raise ValueError("mpareto needs a migration instance")
    paths = migration_paths(graph, current, target)
    longest = max(len(p) for p in paths)
    cand_set = set(inst.candidates.tolist())
    best, best_frontier, skipped = np.inf, None, 0
    for i in range(longest):
        frontier = [p[min(i, len(p) - 1)] for p in paths]
        if len(set(frontier)) < len(frontier) or any(v not in cand_set for v in frontier):
            skipped += 1
            continue
        cost = inst.cost(inst.index_of(frontier))
        if cost < best:
            best, best_frontier = cost, frontier
    return Solution(best, tuple(best_frontier), "mpareto", False, seconds=time.perf_counter() - start,
                    info={"frontiers": longest, "skipped": skipped})
