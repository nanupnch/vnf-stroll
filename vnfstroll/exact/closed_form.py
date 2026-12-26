"""Closed forms on fat-trees with links of length 1.

TOP-1 (R1). Hosts and aggregation switches form one side of a bipartition, edge and core switches the other, so every
host-to-host walk has even length, and a walk through n distinct switches needs at least n + 1 hops. When both hosts
hang off the same edge switch and n >= 2, the walk leaves and re-enters that switch, which costs one more position.
This gives ``top1_lower_bound``. For k >= 8 and n <= 2k - 1 the walks of ``constructions.top1_walk`` meet it (for two
VMs on one host, the walk of two hosts in one rack), so it is the optimum; k = 4 and 6 have a few exceptions because
their pods are too small (tests/test_exact.py).

TOP, spread traffic (R2). Every host is exactly 3 hops from every core switch. If no pod sources or receives more than
half of the traffic, an optimal chain goes from core to core for odd n and has one end on an aggregation switch of the
busiest pod for even n, for n up to the limit in ``top_spread_cost``, which gives its cost per unit of traffic.

TOP, any traffic (R2b). Seen from a host, the switches are at the distances of a tree: the cores at 3, the host's pod
at 2, its rack at 1 (``reduction.fattree_tree_distance``). So the entry cost A and the exit cost B are the objective
of the 1-median problem on a tree, whose minimizer moves into a branch only when that branch holds more than half of
the weight (Goldman, Transportation Science 5, 1971): a core switch, unless one pod holds more than half of the
weight, then an aggregation switch of that pod, unless one rack holds more than half, then its edge switch. A chain of
n switches between ends at distance d has at least max(n - 1, d) hops, and its parity is that of d on a bipartite
graph (``chain_length_bound``). Hence

    OPT >= min over u != v of A(u) + B(v) + Lambda * chain_length_bound(d(u, v), n),

and this is the optimum whenever the best pair of ends is joined by a chain of exactly that length
(``top_formula``). At k = 8 that holds for every pair of switches and n <= 22, and the 8-ary fat-tree
is a subgraph of every larger one with the same distances, so it holds for every k >= 8
(tests/test_theory.py). It fails for n near the number of switches: a chain of unit hops alternates between
the k^2 / 2 aggregation switches and the rest, so it has at most k^2 + 1 switches from core to core (odd n)
and k^2 from an aggregation switch to a core (even n).
"""

from __future__ import annotations

import numpy as np

from ..fattree import FatTree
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
    """TOP-1 optimum on a k-ary fat-tree with links of length 1, for k >= 8 and 1 <= n <= 2k - 1."""
    if k < 8 or not 1 <= n <= 2 * k - 1:
        raise ValueError("the closed form needs k >= 8 and 1 <= n <= 2k - 1")
    return top1_lower_bound(pair_type, n)


def max_core_chain(k: int) -> int:
    """Largest odd number of switches in ``constructions.core_chain``: 2h^2 + 2h - 3 for h = k / 2."""
    h = k // 2
    return 2 * h * h + 2 * h - 3


def top_spread_cost(ft: FatTree, flows: Flows, n: int) -> float | None:
    """TOP optimum divided by Lambda when no pod is the source of more than half of the traffic or the
    destination of more than half of it (and n is at most ``max_core_chain``, plus 1 for even n); None otherwise.

    Per unit of traffic, entering or leaving the chain at a core switch costs 3, at an aggregation
    switch of pod P 4 - 2 f(P), and at an edge switch 5 - 2 f(P) - 2 r, where f(P) and r are the shares
    of the traffic in that pod and rack. With every pod share at most 1/2, no switch beats a core.
    The chain needs at least n - 1 hops, and an even number of hops when both ends are on the same side
    of the bipartition (cores and edge switches on one side, aggregation switches on the other).
    Odd n: core to core, n + 5. Even n: one end on an aggregation switch of the busiest pod,
    n + 6 - 2 f_max. For k = 4 the limits are n = 9 (odd) and n = 10 (even).
    """
    if n < 1 or n > ft.num_switches:
        raise ValueError(f"n must be in 1..{ft.num_switches}")
    if n > max_core_chain(ft.k) + (n % 2 == 0):
        return None
    f_src, f_dst = pod_shares(ft, flows)
    if f_src.max() > 0.5 or f_dst.max() > 0.5:
        return None
    if n % 2:
        return n + 5.0
    return n + 6.0 - 2.0 * max(f_src.max(), f_dst.max())


def chain_length_bound(d, n: int):
    """Lower bound on the hops of a chain of n distinct switches whose first and last switch are d hops
    apart, on a bipartite graph: max(n - 1, d), raised to the parity of d. ``d`` may be an array."""
    d = np.asarray(d)
    length = np.maximum(d, n - 1)
    return length + (length - d) % 2


def top_formula(inst: ChainInstance) -> tuple[float, int, int]:
    """The lower bound min over u != v of A(u) + B(v) + Lambda * chain_length_bound(d(u, v), n) for an
    instance on a bipartite graph with links of length 1, with the candidate indices of a minimizing pair
    (ingress, egress).
    For n = 1 it is min A(v) + B(v), which is exact. It is the optimum whenever a chain of that length
    joins the pair, which holds on fat-trees with k >= 8 for n <= 22 (tests/test_theory.py)."""
    if inst.node_cost is not None:
        raise ValueError("the formula is for TOP")
    if inst.weights is not None and not np.allclose(inst.weights, 1.0):
        raise ValueError("weighted hops are not supported")
    if not np.array_equal(inst.D, np.round(inst.D)):
        raise ValueError("the formula counts hops: links must have length 1")
    if inst.n == 1:
        v = int(np.argmin(inst.A + inst.B))
        return float(inst.A[v] + inst.B[v]), v, v
    total = inst.A[:, None] + inst.B[None, :] + inst.total_rate * chain_length_bound(inst.D, inst.n)
    np.fill_diagonal(total, np.inf)
    u, v = (int(x) for x in np.unravel_index(int(np.argmin(total)), total.shape))
    return float(total[u, v]), u, v
