"""Traffic carried by each link.

Eq. 1 counts rate x distance and assumes every link has room. This module computes what a placement
puts on each link, so that assumption can be checked. A flow from u to v is split equally over the next
hops that lie on a shortest path, at every node (equal-cost multipath, the usual forwarding in a
fat-tree). The load of a link is the total rate crossing it, both directions together.
"""

from __future__ import annotations

import numpy as np

from .graph import Graph
from .workload import Flows


class LinkLoads:
    """Link loads on ``graph`` under equal-cost multipath routing."""

    def __init__(self, graph: Graph):
        self.graph = graph
        self.dist = graph.distances()  # all pairs
        self._next = {}  # destination -> per node, (neighbours on a shortest path, their link indices)
        self._adj = [[] for _ in range(graph.num_nodes)]
        for e, ((u, v), w) in enumerate(zip(graph.links.tolist(), graph.weights.tolist())):
            self._adj[u].append((v, w, e))
            self._adj[v].append((u, w, e))

    def _hops(self, dst: int):
        if dst not in self._next:
            d = self.dist[:, dst]
            table = []
            for u in range(self.graph.num_nodes):
                tol = 1e-9 * max(1.0, d[u])
                table.append([(v, e) for v, w, e in self._adj[u] if abs(d[v] + w - d[u]) <= tol])
            self._next[dst] = (np.argsort(-d, kind="stable"), table)
        return self._next[dst]

    def send(self, load: np.ndarray, sources, rates, dst: int) -> None:
        """Add to ``load`` the traffic of ``rates`` entering at ``sources``, all going to ``dst``."""
        amount = np.zeros(self.graph.num_nodes)
        np.add.at(amount, np.asarray(sources, dtype=np.int64), np.asarray(rates, dtype=float))
        order, table = self._hops(int(dst))
        for u in order.tolist():
            a = amount[u]
            if a == 0.0 or u == dst:
                continue
            nxt = table[u]
            if not nxt:
                raise ValueError(f"node {u} cannot reach node {dst}")
            share = a / len(nxt)
            for v, e in nxt:
                load[e] += share
                amount[v] += share

    def direct(self, flows: Flows) -> np.ndarray:
        """Loads when every VM pair talks directly, with no chain."""
        load = np.zeros(self.graph.num_links)
        for dst in np.unique(flows.dst).tolist():
            sel = flows.dst == dst
            self.send(load, flows.src[sel], flows.rate[sel], dst)
        return load

    def chain(self, flows: Flows, placement) -> np.ndarray:
        """Loads when every VM pair's traffic traverses the chain at ``placement`` (node ids)."""
        return self.chains(flows, [placement], np.zeros(len(flows), dtype=np.int64))

    def chains(self, flows: Flows, placements, assign) -> np.ndarray:
        """Loads with several chains: flow i uses ``placements[assign[i]]``."""
        load = np.zeros(self.graph.num_links)
        assign = np.asarray(assign, dtype=np.int64)
        for r, p in enumerate(placements):
            sel = assign == r
            if not sel.any():
                continue
            p = [int(v) for v in p]
            total = float(flows.rate[sel].sum())
            self.send(load, flows.src[sel], flows.rate[sel], p[0])
            for a, b in zip(p[:-1], p[1:]):
                self.send(load, [a], [total], b)
            out = np.bincount(flows.dst[sel], weights=flows.rate[sel], minlength=self.graph.num_nodes)
            for dst in np.flatnonzero(out).tolist():
                self.send(load, [p[-1]], [out[dst]], dst)
        return load

    def volume(self, load: np.ndarray) -> float:
        """Total rate x link weight: equals the Eq. 1 cost of the placement that produced ``load``."""
        return float(load @ self.graph.weights)
