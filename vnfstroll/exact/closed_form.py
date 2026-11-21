"""Closed forms on unweighted fat-trees.

TOP-1. Hosts and aggregation switches form one side of a bipartition, edge and core switches the
other, so every host-to-host walk has even length, and a walk through n distinct switches needs at
least n + 1 hops. When both hosts hang off the same edge switch the walk leaves and re-enters that
switch, which costs one more position. These give ``top1_lower_bound``; on fat-trees with k >= 8 the
optimum equals it (checked exhaustively in experiments/r1_top1.py), while k = 4 and 6 have a few
exceptions because their pods are too small.

TOP. Every host is exactly 3 hops from every core switch. If no pod holds more than half of the
traffic, the optimal chain starts and ends at core switches (odd n); ``top_spread_cost`` gives the
resulting cost per unit of traffic.

TOP for any traffic. Seen from a host, the switches are at the distances of a tree: the cores at 3, the
host's pod at 2, its rack at 1 (``tree_distance``). So the entry cost A and the exit cost B are the
objective of the 1-median problem on a tree, whose minimizer moves into a branch only when that branch
holds more than half of the weight (Goldman, Transportation Science 5, 1971): a core switch, unless one
pod holds more than half of the traffic, then an aggregation switch of that pod, unless one rack holds
more than half, then its edge switch. A chain of n switches between ends at distance d has at least
max(n - 1, d) hops, and its parity is that of d on a bipartite graph (``chain_length_bound``). Hence

    OPT >= min over u != v of A(u) + B(v) + Lambda * chain_length_bound(d(u, v), n),

and this is the optimum whenever the best pair of ends is joined by a chain of exactly that length
(``top_formula``). On fat-trees with k >= 8 that holds for every pair of switches and every n tried
(n <= 13 for k = 8..16, n <= 22 for k = 8; tests/test_theory.py).
"""

from __future__ import annotations

import numpy as np

from ..fattree import AGG, CORE, FatTree
from ..instance import ChainInstance
from ..workload import Flows, pod_shares

PAIR_DISTANCE = {"same-host": 0, "same-rack": 2, "same-pod": 4, "cross-pod": 6}


def parity_lower_bound(d: int, n: int) -> int:
    """max(d, n + 1), rounded up to the parity of d."""
    length = max(d, n + 1)
    return length + (length - d) % 2


def top1_lower_bound(pair_type: str, n: int) -> int:
    """Lower bound on the TOP-1 optimum (hops) for a host pair of the given type."""
    d = PAIR_DISTANCE[pair_type]
    bound = parity_lower_bound(d, n)
    if pair_type in ("same-host", "same-rack") and n >= 2:
        bound = max(bound, parity_lower_bound(d, n + 1))
    return bound


def top1_closed_form(k: int, pair_type: str, n: int) -> int:
    """TOP-1 optimum on an unweighted k-ary fat-tree with k >= 8."""
    if k < 8:
        raise ValueError("the closed form holds for k >= 8; k = 4 and 6 have exceptions")
    return top1_lower_bound(pair_type, n)


def top_spread_cost(ft: FatTree, flows: Flows, n: int) -> float | None:
    """TOP optimum divided by Lambda when no pod is the source of more than half of the traffic or the
    destination of more than half of it; None otherwise.

    Per unit of traffic, entering or leaving the chain at a core switch costs 3, at an aggregation
    switch of pod P 4 - 2 f(P), and at an edge switch 5 - 2 f(P) - 2 r, where f(P) and r are the shares
    of the traffic in that pod and rack. With every pod share at most 1/2, no switch beats a core.
    The chain needs at least n - 1 hops, and an even number of hops when both ends are on the same side
    of the bipartition (cores and edge switches on one side, aggregation switches on the other).
    Odd n: core to core, n + 5. Even n: one end on an aggregation switch of the busiest pod,
    n + 6 - 2 f_max.
    """
    f_src, f_dst = pod_shares(ft, flows)
    if f_src.max() > 0.5 or f_dst.max() > 0.5:
        return None
    if n == 1:
        return 6.0
    if n % 2:
        return n + 5.0
    return n + 6.0 - 2.0 * max(f_src.max(), f_dst.max())


def tree_distance(ft: FatTree, host: int, switch: int) -> int:
    """Hops from a host to a switch, read off the tree core - pod - rack - host: 3 to a core; 2 or 4 to
    an aggregation switch (own pod or another); 1, 3 or 5 to an edge switch (own rack, own pod, another
    pod). Equal to the shortest-path distance in the unweighted fat-tree."""
    layer = int(ft.layer[switch])
    if layer == CORE:
        return 3
    same_pod = ft.pod[switch] == ft.pod[host]
    if layer == AGG:
        return 2 if same_pod else 4
    if ft.rack[host] == switch:
        return 1
    return 3 if same_pod else 5


def chain_length_bound(d, n: int, bipartite: bool = True):
    """Fewest hops of a chain of n distinct switches whose first and last switch are d hops apart:
    at least max(n - 1, d), and of the parity of d on a bipartite graph. ``d`` may be an array."""
    d = np.asarray(d)
    length = np.maximum(d, n - 1)
    return length + (length - d) % 2 if bipartite else length


def top_formula(inst: ChainInstance, bipartite: bool = True) -> tuple[float, int, int]:
    """The lower bound min over u != v of A(u) + B(v) + Lambda * chain_length_bound(d(u, v), n) for an
    instance on unit link weights, with the candidate indices of a minimizing pair (ingress, egress).
    For n = 1 it is min A(v) + B(v), which is exact. It is the optimum whenever a chain of that length
    joins the pair, which holds on fat-trees with k >= 8 for n <= 22 (tests/test_theory.py)."""
    if inst.node_cost is not None:
        raise ValueError("the formula is for TOP")
    if inst.n == 1:
        v = int(np.argmin(inst.A + inst.B))
        return float(inst.A[v] + inst.B[v]), v, v
    total = inst.A[:, None] + inst.B[None, :] + inst.total_rate * chain_length_bound(inst.D, inst.n, bipartite)
    np.fill_diagonal(total, np.inf)
    u, v = (int(x) for x in np.unravel_index(int(np.argmin(total)), total.shape))
    return float(total[u, v]), u, v
