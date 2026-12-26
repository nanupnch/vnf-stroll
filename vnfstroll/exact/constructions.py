"""Explicit placements on fat-trees with links of length 1: the constructions behind R1 and R2.

``top1_construction`` and ``spread_placement`` meet the lower bounds behind ``top1_closed_form`` and
``top_spread_cost`` (``closed_form.py``), which proves that the two formulas give the optimum; the best of
``odd_candidates`` meets ``odd_lower_bound`` if no rho of ``concentration`` exceeds 1. The tests check these
placements with the independent checker and against the exact solvers.

Notation: h = k/2. Pod p has edge switches e(p, 0..h-1) and aggregation switches a(p, 0..h-1); core
group g has cores c(g, 0..h-1), each adjacent to a(p, g) for every pod p.
"""

from __future__ import annotations

import numpy as np

from ..fattree import FatTree
from ..workload import Flows, pod_shares
from .closed_form import top1_lower_bound


# ---------------------------------------------------------------------------------------------
# Paths inside one pod


def _zig_to_agg(ft: FatTree, p: int, edges: list[int], aggs: list[int]) -> list[int]:
    """Switches e(edges[0]), a(aggs[0]), e(edges[1]), a(aggs[1]), ..., a(aggs[-1]): a path in pod p
    from an edge switch to an aggregation switch with len(aggs) == len(edges)."""
    assert len(edges) == len(aggs)
    out = []
    for e, a in zip(edges, aggs):
        out += [ft.edge_id(p, e), ft.agg_id(p, a)]
    return out


def _agg_to_agg_in_pod(ft: FatTree, q: int, first: int, last: int, r: int) -> list[int]:
    """A path of length 2r in pod q from a(q, first) to a(q, last), first != last, 1 <= r <= h - 1."""
    h = ft.half
    middle = [j for j in range(h) if j not in (first, last)][: r - 1]
    aggs = [first, *middle, last]
    out = [ft.agg_id(q, first)]
    for i, a in enumerate(aggs[1:]):
        out += [ft.edge_id(q, i), ft.agg_id(q, a)]
    return out


def _excursion(ft: FatTree, p: int, e_start: int, e_end: int, length: int) -> list[int]:
    """A simple path of the given even length (8 <= length <= 4h) from edge switch e(p, e_start) to
    e(p, e_end) (the two may be equal: then the path is a cycle through it) that leaves pod p through
    core c(0, 0), crosses another pod and comes back through core c(1, 0).

    Its length is (2u + 1) + 2 + 2r + 2 + 1, with u <= h - 2 further edge switches of pod p on the way out and
    1 <= r <= h - 1 edge switches of the other pod."""
    h = ft.half
    r = min(h - 1, (length - 6) // 2)
    u = (length - 6) // 2 - r
    if length % 2 or r < 1 or u > h - 2:
        raise ValueError(f"no excursion of length {length} for k = {ft.k}")
    spare_edges = [e for e in range(h) if e not in (e_start, e_end)]
    path = _zig_to_agg(ft, p, [e_start, *spare_edges[:u]], [*range(2, 2 + u), 0])
    path += [ft.core_id(0, 0)] + _agg_to_agg_in_pod(ft, (p + 1) % ft.k, 0, 1, r) + [ft.core_id(1, 0)]
    path += [ft.agg_id(p, 1), ft.edge_id(p, e_end)]
    if e_start == e_end:
        path = path[:-1]  # a cycle: do not list the edge switch twice
    return path


# ---------------------------------------------------------------------------------------------
# TOP-1


def top1_walk(ft: FatTree, s: int, t: int, n: int) -> list[int]:
    """Distinct switches, in walk order, of an s-t walk whose length is the TOP-1 lower bound; the
    first n of them are an optimal placement. Valid for k >= 8 and 1 <= n <= 2k - 1."""
    ptype = ft.pair_type(s, t)
    if ptype == "same-host":
        raise ValueError("s and t must be distinct hosts")
    L = top1_lower_bound(ptype, n)
    h = ft.half
    p, q = int(ft.pod[s]), int(ft.pod[t])
    es, et = int(ft.index[ft.rack[s]]), int(ft.index[ft.rack[t]])

    if ptype == "cross-pod":
        ell = L - 2  # path length between the two edge switches
        extra = (ell - 4) // 2
        m = min(h - 1, extra)
        m2 = extra - m
        if m2 > h - 1:
            raise ValueError("n too large for this construction")
        side_p = _zig_to_agg(ft, p, [es, *[e for e in range(h) if e != es][:m]], [*range(m, 0, -1), 0])
        side_q = _zig_to_agg(ft, q, [et, *[e for e in range(h) if e != et][:m2]], [*range(m2, 0, -1), 0])[::-1]
        return side_p + [ft.core_id(0, 0)] + side_q

    if ptype == "same-pod":
        ell = L - 2
        if ell <= 2 * h - 2:
            m = ell // 2  # aggregation switches on the path
            middle = [e for e in range(h) if e not in (es, et)][: m - 1]
            path = [ft.edge_id(p, es)]
            for i, e in enumerate([*middle, et]):
                path += [ft.agg_id(p, i), ft.edge_id(p, e)]
            return path
        return _excursion(ft, p, es, et, ell)

    # same rack: s - e - (closed walk from e of length lam) - e - t
    if n == 1:
        return [ft.edge_id(p, es)]
    lam = L - 2
    if lam == 2:
        return [ft.edge_id(p, es), ft.agg_id(p, 0)]
    if lam <= 2 * h:
        m = lam // 2
        others = [e for e in range(h) if e != es][: m - 1]
        path = [ft.edge_id(p, es)]
        for i, e in enumerate(others):
            path += [ft.agg_id(p, i), ft.edge_id(p, e)]
        return path + [ft.agg_id(p, m - 1)]
    return _excursion(ft, p, es, es, lam)


def top1_construction(ft: FatTree, s: int, t: int, n: int) -> tuple[int, ...]:
    walk = top1_walk(ft, s, t, n)
    if len(walk) < n:
        raise ValueError("construction has too few switches")
    return tuple(walk[:n])


# ---------------------------------------------------------------------------------------------
# TOP: chains through the cores


def core_chain(ft: FatTree, m: int, pods: list[int], min_groups: int = 1) -> list[int]:
    """A simple path of m switches (m odd) that starts and ends at core switches.

    It walks core group 0, alternating its cores with aggregation switches a(pods[i], 0), then moves
    to group 1 through a(q, 0), e(q, 0), a(q, 1) for a further pod q, and so on. Group g uses t_g
    cores, so m = 2 sum(t_g) + 2G - 3 for G groups. ``pods`` lists at least 2h - 2 distinct pods it may use.
    The last core is in group G - 1 >= min_groups - 1."""
    h = ft.half
    if m % 2 == 0 or m < 1:
        raise ValueError("a core-to-core chain has an odd number of switches")
    if len(pods) < 2 * h - 2:
        raise ValueError("need 2h - 2 pods")
    half = (m + 3) // 2  # = T + G
    G = max(min_groups, -(-half // (h + 1)))
    T = half - G
    if not (G <= T <= G * h and G <= h):
        raise ValueError(f"no core chain of {m} switches with at least {min_groups} groups for k = {ft.k}")
    sizes = [h] * (T // h) + ([T % h] if T % h else [])
    while len(sizes) < G:  # spread so that every group has a core
        i = int(np.argmax(sizes))
        sizes[i] -= 1
        sizes.append(1)
    path = []
    for g, t in enumerate(sizes):
        for i in range(t):
            path.append(ft.core_id(g, i))
            if i < t - 1:
                path.append(ft.agg_id(pods[i], g))
        if g < len(sizes) - 1:
            link = pods[h - 1 + g]
            path += [ft.agg_id(link, g), ft.edge_id(link, 0), ft.agg_id(link, g + 1)]
    assert len(path) == m
    return path


def _last_group(ft: FatTree, path: list[int]) -> int:
    return int(ft.index[path[-1]])  # a core's index is its group


def spread_placement(ft: FatTree, flows: Flows, n: int) -> tuple[int, ...]:
    """Placement meeting ``top_spread_cost``: core to core for odd n; for even n an aggregation switch
    of the pod with the largest source (or destination) share, then a core chain."""
    f_src, f_dst = pod_shares(ft, flows)
    if n % 2:
        return tuple(core_chain(ft, n, list(range(ft.k))))
    P = int(np.argmax(f_src)) if f_src.max() >= f_dst.max() else int(np.argmax(f_dst))
    pods = [x for x in range(ft.k) if x != P]
    path = [ft.agg_id(P, 0)] + core_chain(ft, n - 1, pods)
    return tuple(path if f_src.max() >= f_dst.max() else path[::-1])


# ---------------------------------------------------------------------------------------------
# TOP, odd n, concentrated traffic


def rack_shares(ft: FatTree, flows: Flows) -> tuple[np.ndarray, np.ndarray]:
    """Share of the total rate whose source (resp. destination) host is under each edge switch,
    indexed by pod * h + edge index."""
    total = flows.total_rate
    def slot(nodes):
        return ft.pod[ft.rack[nodes]] * ft.half + ft.index[ft.rack[nodes]]
    r_src = np.bincount(slot(flows.src), weights=flows.rate, minlength=ft.k * ft.half) / total
    r_dst = np.bincount(slot(flows.dst), weights=flows.rate, minlength=ft.k * ft.half) / total
    return r_src, r_dst


def concentration(ft: FatTree, flows: Flows) -> dict:
    """The quantities of ``odd_lower_bound``: sigma (largest pod share) and rho (largest sum of a rack's
    share and its pod's share) for sources and destinations, with the pods and edge switches that
    attain them."""
    f_src, f_dst = pod_shares(ft, flows)
    r_src, r_dst = rack_shares(ft, flows)
    pod_of_slot = np.repeat(np.arange(ft.k), ft.half)
    rho_src, rho_dst = f_src[pod_of_slot] + r_src, f_dst[pod_of_slot] + r_dst
    return {
        "sigma_src": float(f_src.max()), "sigma_dst": float(f_dst.max()),
        "rho_src": float(rho_src.max()), "rho_dst": float(rho_dst.max()),
        "pod_src": int(np.argmax(f_src)), "pod_dst": int(np.argmax(f_dst)),
        "slot_src": int(np.argmax(rho_src)), "slot_dst": int(np.argmax(rho_dst)),
    }


def odd_lower_bound(ft: FatTree, flows: Flows, n: int) -> float:
    """Lower bound for odd n and any traffic: OPT / Lambda >= n + 5 - 2 max(D_A, D_E), with
    D_A = (sigma_src + sigma_dst - 1)^+ and D_E = (rho_src - 1)^+ + (rho_dst - 1)^+.

    Per unit of traffic the entry costs 3 at a core switch, 4 - 2f at an aggregation switch and
    5 - 2f - 2r at an edge switch, where f and r are the shares of its pod and rack; the exit likewise.
    Both ends on aggregation switches: at least n - 1 hops, so n - 1 + 8 - 2(f_src + f_dst) >= n + 5 - 2 D_A.
    Both ends on core or edge switches: at least n - 1 hops, so n - 1 + 6 - 2 D_E = n + 5 - 2 D_E.
    One end of each kind: an odd number of hops, at least n, so at least
    n + (4 - 2 sigma) + 3 - 2 D_E >= n + 5 - 2 D_E, since sigma <= 1."""
    if n % 2 == 0:
        raise ValueError("odd n only")
    c = concentration(ft, flows)
    d_a = max(0.0, c["sigma_src"] + c["sigma_dst"] - 1)
    d_e = max(0.0, c["rho_src"] - 1) + max(0.0, c["rho_dst"] - 1)
    return n + 5 - 2 * max(d_a, d_e)


def odd_candidates(ft: FatTree, flows: Flows, n: int) -> dict[str, tuple[int, ...]]:
    """Four placements for odd n >= 3: core to core; aggregation switch of the busiest source pod to one of
    the busiest destination pod; and an edge switch with the largest pod-plus-rack source (destination)
    share at the start (end) with a core at the other end. If rho <= 1 on both sides, the cheaper of the
    first two meets ``odd_lower_bound``. ValueError where ``core_chain`` has no chain of the length needed."""
    if n % 2 == 0 or n < 3:
        raise ValueError("odd n >= 3 only")
    h = ft.half
    c = concentration(ft, flows)
    P, Q = c["pod_src"], c["pod_dst"]
    out = {"core-core": tuple(core_chain(ft, n, list(range(ft.k))))}
    # aggregation to aggregation
    if P != Q:
        pods = [x for x in range(ft.k) if x not in (P, Q)]
        chain = core_chain(ft, n - 2, pods)
        out["agg-agg"] = (ft.agg_id(P, 0), *chain, ft.agg_id(Q, _last_group(ft, chain)))
    elif n <= 2 * h - 1:  # inside the pod: a, e, a, e, ..., a
        path = [ft.agg_id(P, 0)]
        for i in range((n - 1) // 2):
            path += [ft.edge_id(P, i), ft.agg_id(P, i + 1)]
        out["agg-agg"] = tuple(path)
    else:  # leave through group 0, come back through a later group
        chain = core_chain(ft, n - 2, [x for x in range(ft.k) if x != P][: 2 * h - 2], min_groups=2)
        out["agg-agg"] = (ft.agg_id(P, 0), *chain, ft.agg_id(P, _last_group(ft, chain)))
    # edge switch at one end, core at the other
    for side, slot in (("edge-core", c["slot_src"]), ("core-edge", c["slot_dst"])):
        pe, ie = divmod(slot, h)
        pods = [x for x in range(ft.k) if x != pe]
        path = [ft.edge_id(pe, ie), ft.agg_id(pe, 0), *core_chain(ft, n - 2, pods)]
        out[side] = tuple(path if side == "edge-core" else path[::-1])
    return out
