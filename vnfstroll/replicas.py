"""Several copies of the chain.

The paper places one instance of every VNF, so all VM pairs share one chain, and names VNF replication
as future work. Here the chain has R copies (replicas), each a placement of the n VNFs on its own
switches, and every VM pair uses the copy that is cheapest for it:

    cost = sum_i lambda_i * min_r [ c(s_i, p^r_1) + sum_j c(p^r_j, p^r_(j+1)) + c(p^r_n, t_i) ].

With R = 1 this is TOP. For R > 1 it is a location problem of the p-median kind, solved here by a
heuristic built on the exact single-chain solver: copies are added one at a time, each placed exactly
for a group of VM pairs, keeping the addition that lowers the cost most; then VM pairs are re-assigned
and every copy re-placed exactly for the pairs it serves, until nothing changes. ``flowwise_bound`` is
a lower bound for any number of copies: every VM pair on the best chain it could have to itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .exact.chain_bnb import place_chain
from .exact.closed_form import top1_lower_bound
from .fattree import FatTree
from .graph import Graph
from .instance import chain_instance
from .workload import Flows


@dataclass
class ReplicaSolution:
    cost: float
    placements: list[tuple[int, ...]]  # node ids, one tuple per copy
    assign: np.ndarray  # copy used by each VM pair
    seconds: float = 0.0
    info: dict = field(default_factory=dict)


def pair_costs(dist: np.ndarray, flows: Flows, placements, candidates) -> np.ndarray:
    """Distance travelled by each VM pair through each copy: (pairs, copies). ``dist`` holds
    ``graph.distances(graph.candidates)``."""
    row = {int(v): i for i, v in enumerate(candidates)}
    out = np.empty((len(flows), len(placements)))
    for r, p in enumerate(placements):
        idx = [row[int(v)] for v in p]
        inner = sum(dist[a, int(candidates[b])] for a, b in zip(idx[:-1], idx[1:]))
        out[:, r] = dist[idx[0], flows.src] + inner + dist[idx[-1], flows.dst]
    return out


def evaluate(dist: np.ndarray, flows: Flows, placements, candidates) -> tuple[float, np.ndarray]:
    """Cost with every VM pair on its cheapest copy, and that assignment."""
    costs = pair_costs(dist, flows, placements, candidates)
    assign = costs.argmin(axis=1)
    return float(flows.rate @ costs[np.arange(len(flows)), assign]), assign


def flowwise_bound(graph: Graph, flows: Flows, n: int, dist: np.ndarray | None = None) -> float:
    """Sum over VM pairs of rate x the cheapest chain for that pair alone: no number of copies can cost
    less. On an unweighted fat-tree it uses the TOP-1 counting bound; otherwise it solves TOP-1 exactly
    for every distinct host pair."""
    if isinstance(graph, FatTree) and graph.unweighted:
        hops = np.array([top1_lower_bound(graph.pair_type(int(s), int(t)), n) for s, t in zip(flows.src, flows.dst)])
        return float(flows.rate @ hops)
    if dist is None:
        dist = graph.distances(graph.candidates)
    best = {}
    total = 0.0
    for s, t, rate in zip(flows.src.tolist(), flows.dst.tolist(), flows.rate.tolist()):
        if (s, t) not in best:
            best[s, t] = place_chain(chain_instance(graph, Flows.single(s, t), n, dist))[0]
        total += rate * best[s, t]
    return total


def default_groups(ft: FatTree, flows: Flows) -> list[np.ndarray]:
    """Groups of VM pairs a new copy may be aimed at: every pair, the pairs whose source is in one pod,
    and the pairs whose source is under one edge switch."""
    groups = [np.ones(len(flows), dtype=bool)]
    pod, rack = ft.pod[flows.src], ft.rack[flows.src]
    groups += [pod == p for p in range(ft.k)]
    groups += [rack == e for e in np.unique(rack)]
    return [g for g in groups if g.any()]


def place_replicas(graph: Graph, flows: Flows, n: int, copies: int, dist: np.ndarray | None = None,
                   groups=None, capacity: int = 1, max_rounds: int = 50) -> ReplicaSolution:
    """Place ``copies`` copies of a chain of n VNFs; at most ``capacity`` VNFs per switch over all
    copies. ``groups`` are boolean masks over the VM pairs (default: ``default_groups`` on a fat-tree,
    all pairs otherwise). The result for R copies is built on the result for R - 1, so costs never
    rise with R; ``info['history']`` lists the cost after each added copy and ``info['snapshots']``
    the placements and assignment at that point."""
    t0 = time.perf_counter()
    if dist is None:
        dist = graph.distances(graph.candidates)
    cand = graph.candidates
    m = len(cand)
    if copies * n > m * capacity:
        raise ValueError(f"{copies} copies of {n} VNFs need more than the {m * capacity} slots there are")
    if groups is None:
        groups = default_groups(graph, flows) if isinstance(graph, FatTree) else [np.ones(len(flows), dtype=bool)]
    row = {int(v): i for i, v in enumerate(cand)}
    left = np.full(m, capacity, dtype=np.int64)

    def best_chain(mask, free):
        sub = Flows(flows.src[mask], flows.dst[mask], flows.rate[mask])
        _, idx = place_chain(chain_instance(graph, sub, n, dist), free)
        return tuple(int(cand[x]) for x in idx)

    def take(p, sign):
        np.add.at(left, [row[v] for v in p], -sign)

    def settle(placements):
        """Re-assign the pairs and re-place every copy for its pairs, while the cost falls."""
        cost, assign = evaluate(dist, flows, placements, cand)
        for _ in range(max_rounds):
            changed = False
            for r in range(len(placements)):
                mask = assign == r
                if not mask.any():
                    continue
                take(placements[r], -1)
                trial = best_chain(mask, left > 0)
                new = placements[:r] + [trial] + placements[r + 1:]
                new_cost, new_assign = evaluate(dist, flows, new, cand)
                if new_cost < cost - 1e-12 * cost:
                    placements, cost, assign, changed = new, new_cost, new_assign, True
                take(placements[r], +1)
            if not changed:
                break
        return placements, cost, assign

    placements = [best_chain(np.ones(len(flows), dtype=bool), left > 0)]
    take(placements[0], +1)
    cost, assign = evaluate(dist, flows, placements, cand)
    history = [cost]
    snapshots = [(list(placements), assign.copy())]
    for _ in range(1, copies):
        best = None
        seen = set()
        for mask in groups:
            if (left > 0).sum() < n:
                break
            p = best_chain(mask, left > 0)
            if p in seen:
                continue
            seen.add(p)
            trial_cost, _ = evaluate(dist, flows, placements + [p], cand)
            if best is None or trial_cost < best[0]:
                best = (trial_cost, p)
        if best is None:
            break
        placements = placements + [best[1]]
        take(best[1], +1)
        placements, cost, assign = settle(placements)
        history.append(cost)
        snapshots.append((list(placements), assign.copy()))
    return ReplicaSolution(cost, placements, assign, time.perf_counter() - t0,
                           {"history": history, "snapshots": snapshots})
