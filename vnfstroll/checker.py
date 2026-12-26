"""Independent cost checker.

Recomputes the cost of a placement from the raw link list with its own Dijkstra, sharing no code
with the solvers or with the scipy shortest-path routine they use.
"""

from __future__ import annotations

import heapq

import numpy as np

from .graph import Graph
from .workload import Flows


class Checker:
    def __init__(self, graph: Graph):
        self.num_nodes = graph.num_nodes
        self.candidates = {int(v) for v in graph.candidates}
        self._adj = [[] for _ in range(graph.num_nodes)]
        for (u, v), w in zip(graph.links.tolist(), graph.weights.tolist()):
            self._adj[u].append((v, w))
            self._adj[v].append((u, w))
        self._cache = {}

    def dist_from(self, source: int) -> np.ndarray:
        source = int(source)
        if source not in self._cache:
            dist = [float("inf")] * self.num_nodes
            dist[source] = 0.0
            heap = [(0.0, source)]
            while heap:
                d, u = heapq.heappop(heap)
                if d > dist[u]:
                    continue
                for v, w in self._adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        heapq.heappush(heap, (nd, v))
            self._cache[source] = np.array(dist)
        return self._cache[source]

    def validate(self, placement) -> list[int]:
        placement = [int(v) for v in placement]
        if not placement:
            raise ValueError("empty placement")
        if len(set(placement)) != len(placement):
            raise ValueError(f"VNFs must be on distinct switches: {placement}")
        outside = [v for v in placement if v not in self.candidates]
        if outside:
            raise ValueError(f"not candidate switches: {outside}")
        return placement

    def cost(self, flows: Flows, placement, previous=None, mu=0.0, weights=None) -> float:
        """Eq. 1 cost of ``placement`` (node ids, in VNF order), plus moving cost from ``previous``
        when given (Eq. 8; scalar or per-function ``mu``), with optional volume profile ``weights``."""
        p = self.validate(placement)
        n = len(p)
        if weights is None:
            w = np.ones(n + 1, dtype=float)
        else:
            w = np.asarray(weights, dtype=float)
            if w.shape != (n + 1,) or (w < 0).any():
                raise ValueError("weights must be n + 1 nonnegative numbers (entry, n - 1 hops, exit)")
        entry = float(w[0] * (self.dist_from(p[0])[flows.src] @ flows.rate))
        exit_ = float(w[-1] * (self.dist_from(p[-1])[flows.dst] @ flows.rate))
        chain = sum(float(w[j + 1] * self.dist_from(a)[b]) for j, (a, b) in enumerate(zip(p[:-1], p[1:])))
        total = entry + exit_ + flows.total_rate * chain
        if previous is not None:
            prev = [int(v) for v in previous]
            if len(prev) != n:
                raise ValueError("previous placement has a different length")
            mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
            total += sum(float(mus[j] * self.dist_from(a)[b]) for j, (a, b) in enumerate(zip(prev, p)))
        return total

    def migration_distance(self, previous, placement) -> float:
        return sum(float(self.dist_from(int(a))[int(b)]) for a, b in zip(previous, placement))
