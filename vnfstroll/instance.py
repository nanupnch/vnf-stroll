"""Placement and migration of one VNF chain, written on the metric closure of the network.

For flows (s_i, t_i, lambda_i) and a placement p = (p_1, ..., p_n) of the chain f_1 -> ... -> f_n on
distinct switches, Eq. 1 of the paper is

    C(p) = A(p_1) + B(p_n) + Lambda * sum_j c(p_j, p_{j+1}),

with A(v) = sum_i lambda_i c(s_i, v), B(v) = sum_i lambda_i c(v, t_i) and Lambda = sum_i lambda_i.
TOP-1 is the case of a single flow. TOM (Eq. 8) adds mu * c(p_j, m_j) for moving f_j from its
current switch p_j to m_j, which is a per-position node cost.

Weighted hops. Functions that change the traffic volume (a filter drops packets, a retriever expands a
query into passages) carry a fixed volume profile w = (w_0, w_1, ..., w_{n-1}, w_n): the entry carries
Lambda * w_0, the hop f_j -> f_{j+1} carries Lambda * w_j and the exit Lambda * w_n, so

    C(p) = w_0 A(p_1) + w_n B(p_n) + Lambda * sum_j w_j c(p_j, p_{j+1}).

``weighted_instance`` builds A and B already scaled by w_0 and w_n and stores w in ``weights``; Eq. 1 is
w = (1, ..., 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .graph import Graph
from .workload import Flows


@dataclass
class ChainInstance:
    D: np.ndarray  # (m, m) shortest-path costs between candidate switches
    A: np.ndarray  # (m,) entry cost of each candidate
    B: np.ndarray  # (m,) exit cost of each candidate
    total_rate: float  # Lambda
    n: int  # number of VNFs
    candidates: np.ndarray  # node id of each candidate
    node_cost: np.ndarray | None = None  # (n, m) extra cost of VNF j at candidate v
    weights: np.ndarray | None = None  # (n + 1,) volume profile (entry, hops, exit); None means all 1

    @property
    def m(self) -> int:
        return len(self.A)

    @property
    def hop_rates(self):
        """Traffic on each hop: Lambda (a scalar) for Eq. 1, Lambda * w_j (an (n - 1,) array) if weighted."""
        if self.weights is None:
            return self.total_rate
        return self.total_rate * np.asarray(self.weights, dtype=float)[1:-1]

    def cost(self, idx) -> float:
        """Cost of a placement given as candidate indices."""
        idx = np.asarray(idx, dtype=np.int64)
        total = self.A[idx[0]] + self.B[idx[-1]] + (self.hop_rates * self.D[idx[:-1], idx[1:]]).sum()
        if self.node_cost is not None:
            total += self.node_cost[np.arange(self.n), idx].sum()
        return float(total)

    def index_of(self, nodes) -> np.ndarray:
        position = {int(v): i for i, v in enumerate(self.candidates)}
        return np.array([position[int(v)] for v in nodes], dtype=np.int64)


@dataclass
class Solution:
    cost: float
    placement: tuple[int, ...]  # node ids of the switches hosting f_1, ..., f_n
    method: str
    optimal: bool
    bound: float | None = None  # proven lower bound on the optimum, if the solver gives one
    seconds: float = 0.0
    info: dict = field(default_factory=dict)


def chain_instance(graph: Graph, flows: Flows, n: int, dist: np.ndarray | None = None) -> ChainInstance:
    """Instance of TOP (TOP-1 for a single flow). ``dist`` may hold precomputed
    ``graph.distances(graph.candidates)`` to avoid recomputing shortest paths."""
    if n < 1:
        raise ValueError("need at least one VNF")
    if n > len(graph.candidates):
        raise ValueError("more VNFs than candidate switches")
    if dist is None:
        dist = graph.distances(graph.candidates)
    cand = graph.candidates
    return ChainInstance(
        D=dist[:, cand],
        A=dist[:, flows.src] @ flows.rate,
        B=dist[:, flows.dst] @ flows.rate,
        total_rate=flows.total_rate,
        n=n,
        candidates=cand,
    )


def weighted_instance(graph: Graph, flows: Flows, n: int, weights, dist: np.ndarray | None = None) -> ChainInstance:
    """Instance with the volume profile ``weights`` = (w_0, w_1, ..., w_{n-1}, w_n): entry costs scaled
    by w_0, exit costs by w_n, hop j carrying Lambda * w_j."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (n + 1,) or (w < 0).any():
        raise ValueError("weights must be n + 1 nonnegative numbers (entry, n - 1 hops, exit)")
    inst = chain_instance(graph, flows, n, dist)
    inst.A = w[0] * inst.A
    inst.B = w[n] * inst.B
    inst.weights = w
    return inst


def migration_instance(graph: Graph, flows: Flows, current, mu=0.0, dist: np.ndarray | None = None,
                       weights=None) -> ChainInstance:
    """Instance of TOM: the chain currently sits on ``current`` (node ids); moving f_j costs
    mu_j * c(current_j, new_j) (scalar or per-function ``mu``). With mu = 0 this is TOP."""
    n = len(current)
    inst = (chain_instance(graph, flows, n, dist) if weights is None
            else weighted_instance(graph, flows, n, weights, dist))
    pos = inst.index_of(current)
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,)).reshape(n, 1)
    inst.node_cost = mus * inst.D[pos, :]
    return inst
