"""DP-Stroll, Algo. 2 of Tran, Sun, Tang and Pan (IPDPS 2022), for TOP-1.

On the complete graph G'' of shortest-path costs, Algo. 2 computes, for a fixed end node t and every
start node u_i, the cheapest e-edge stroll from u_i to t for e = 1, 2, ..., keeping one successor per
(u_i, e):

    c(u_i, t, e) = min over u of c(u_i, u, 1) + c(u, t, e - 1),

over intermediate nodes u other than u_i and t, skipping any u whose stored (e - 1)-edge stroll goes
straight back to u_i ("no edge is traversed twice consecutively"). It traces the r-edge stroll from s,
starting at r = n + 1, and increases r until the stroll visits n distinct switches. f_1, ..., f_n go on
the first n of them, and the algorithm returns c(s, t, r), the cost of the whole stroll.

The pseudocode fixes u_1 = s and u_|V''| = t but leaves open the order of the other nodes, which decides
ties, and it has no bound on r. Both are parameters here. ``rule="no-revisit"`` is a stricter variant
that is not in the paper: it skips any u whose stored stroll contains u_i anywhere.
"""

from __future__ import annotations

import time

import numpy as np

from ..exact.search import first_distinct
from ..graph import Graph
from ..instance import Solution

RULES = ("no-backtrack", "no-revisit")
TIES = ("first", "last", "random")


class StrollTable:
    """Algo. 2's table toward end node ``t`` on the complete graph with costs ``W``.

    ``cost[e][u]`` is the cost of the stored e-edge stroll from u to t and ``succ[e][u]`` its second node
    (-1 if there is none). ``ties`` picks among equally cheap u: the first or last in node order, or one
    uniformly at random.
    """

    def __init__(self, W, t: int, ties: str = "first", rule: str = "no-backtrack", rng=None):
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        if ties not in TIES:
            raise ValueError(f"ties must be one of {TIES}")
        W = np.array(W, dtype=float)
        np.fill_diagonal(W, np.inf)
        self.W, self.t, self.ties, self.rule = W, t, ties, rule
        self.rng = rng if rng is not None else np.random.default_rng(0)
        size = len(W)
        cost = W[:, t].copy()
        cost[t] = np.inf
        succ = np.full(size, t, dtype=np.int64)
        succ[t] = -1
        self.cost = [None, cost]
        self.succ = [None, succ]
        if rule == "no-revisit":
            on = np.eye(size, dtype=bool)
            on[:, t] = True
            self.on = [None, on]

    @property
    def depth(self) -> int:
        return len(self.cost) - 1

    def extend(self, depth: int) -> None:
        rows = np.arange(len(self.W))
        while self.depth < depth:
            prev_cost, prev_succ = self.cost[-1], self.succ[-1]
            M = self.W + prev_cost[None, :]  # M[i, u] = c(u_i, u, 1) + c(u, t, e - 1)
            M[:, self.t] = np.inf
            if self.rule == "no-backtrack":
                valid = prev_succ >= 0
                M[prev_succ[valid], rows[valid]] = np.inf
            else:
                M[self.on[-1].T] = np.inf
            pick = self._choose(M)
            cost = M[rows, pick]
            cost[self.t] = np.inf
            pick = np.where(np.isfinite(cost), pick, -1)
            self.cost.append(cost)
            self.succ.append(pick)
            if self.rule == "no-revisit":
                on = np.zeros_like(self.on[-1])
                has = pick >= 0
                on[has] = self.on[-1][pick[has]]
                on[rows, rows] = True
                self.on.append(on)

    def _choose(self, M) -> np.ndarray:
        if self.ties == "first":
            return M.argmin(axis=1)
        if self.ties == "last":
            return M.shape[1] - 1 - M[:, ::-1].argmin(axis=1)
        low = M.min(axis=1, keepdims=True)
        tied = M <= low + 1e-9 * np.maximum(1.0, np.abs(low))
        return np.where(tied, self.rng.random(M.shape), np.inf).argmin(axis=1)

    def trace(self, s: int, r: int) -> list[int] | None:
        """The stored r-edge stroll from s to t, or None if there is none."""
        self.extend(r)
        walk = [s]
        u = s
        for e in range(r, 1, -1):
            u = int(self.succ[e][u])
            if u < 0:
                return None
            walk.append(u)
        if not np.isfinite(self.cost[r][s]):
            return None
        walk.append(self.t)
        return walk


def dp_stroll(
    graph: Graph,
    s: int,
    t: int,
    n: int,
    order=None,
    ties: str = "first",
    rule: str = "no-backtrack",
    rng=None,
    dist: np.ndarray | None = None,
    max_extra: int = 60,
) -> Solution:
    """Algo. 2 for one VM pair (unit rate) on G'' = {s, t} plus the candidate switches.

    ``order`` lists the switches in the order u_2, ..., u_{|V''|-1} (default: candidate order).
    r runs from n + 1 to n + 1 + ``max_extra``; if no stroll in that range visits n distinct switches,
    the result is a failure with infinite cost. ``cost`` is the Eq. 1 cost of the returned placement;
    ``info['stroll_cost']`` is c(s, t, r), the value Algo. 2 itself returns.
    """
    start = time.perf_counter()
    middle = np.asarray(graph.candidates if order is None else order, dtype=np.int64)
    middle = middle[(middle != s) & (middle != t)]
    nodes = np.concatenate([[s], middle, [t]])
    size = len(nodes)
    if dist is None:
        dist = graph.distances(graph.candidates)
    row = {int(v): i for i, v in enumerate(graph.candidates)}
    ends = graph.distances([s, t])
    W = np.empty((size, size))
    W[1:-1, 1:-1] = dist[[row[int(v)] for v in middle]][:, middle]
    W[0, :] = W[:, 0] = ends[0, nodes]
    W[-1, :] = W[:, -1] = ends[1, nodes]

    table = StrollTable(W, size - 1, ties, rule, rng)
    counted = np.ones(size, dtype=bool)
    counted[[0, size - 1]] = False
    for r in range(n + 1, n + 2 + max_extra):
        walk = table.trace(0, r)
        if walk is None:
            continue
        chosen = first_distinct(walk[1:-1], counted, n)
        if len(chosen) == n:
            path = [0, *chosen, size - 1]
            return Solution(
                cost=float(sum(W[a, b] for a, b in zip(path[:-1], path[1:]))),
                placement=tuple(int(nodes[i]) for i in chosen),
                method="dp-stroll",
                optimal=False,
                seconds=time.perf_counter() - start,
                info={"stroll_cost": float(table.cost[r][0]), "r": r, "walk": [int(nodes[i]) for i in walk]},
            )
    return Solution(
        cost=np.inf,
        placement=(),
        method="dp-stroll",
        optimal=False,
        seconds=time.perf_counter() - start,
        info={"failed": True, "max_r": n + 1 + max_extra},
    )
