"""The constructions and bounds of the theory note (Theorems 1-3), checked with the independent checker and the exact solvers."""

import itertools

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, Flows, Graph, chain_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_top_decomposition, top1_lower_bound, top_spread_cost
from vnfstroll.exact.constructions import (
    concentration,
    core_chain,
    max_core_chain,
    odd_candidates,
    odd_lower_bound,
    spread_placement,
    top1_construction,
)
from vnfstroll.workload import FACEBOOK_LOCALITY, PAPER_LOCALITY, Locality, locality_workload, pod_to_pod_workload


@pytest.mark.parametrize("k", [8, 10, 12, 16])
def test_top1_construction_meets_bound(k):
    """Theorem 1: for k >= 8 and n <= 2k - 1 the lower bound is attained."""
    ft = FatTree(k)
    chk = Checker(ft)
    rng = np.random.default_rng(k)
    pairs = list(ft.representative_pairs().values())
    pairs += [tuple(int(x) for x in rng.choice(ft.hosts, 2, replace=False)) for _ in range(5)]
    for s, t in pairs:
        for n in range(1, 2 * k):
            placement = top1_construction(ft, s, t, n)
            assert chk.cost(Flows.single(s, t), placement) == top1_lower_bound(ft.pair_type(s, t), n)


@pytest.mark.parametrize("k", [4, 8, 12])
def test_core_chain_is_a_path_of_every_odd_length(k):
    ft = FatTree(k)
    adjacent = {(int(u), int(v)) for u, v in ft.links} | {(int(v), int(u)) for u, v in ft.links}
    for m in range(1, max_core_chain(k) + 1, 2):
        path = core_chain(ft, m, list(range(ft.k)))
        assert len(path) == m == len(set(path))
        assert ft.layer[path[0]] == ft.layer[path[-1]] == 0
        assert all((a, b) in adjacent for a, b in zip(path, path[1:]))


@pytest.fixture(scope="module")
def k8():
    ft = FatTree(8)
    return ft, Checker(ft), ft.distances(ft.candidates), InnerTable(ft, m_max=11)


def test_spread_placement_is_optimal(k8):
    """Theorem 2: with every pod share at most 1/2 the closed form is the optimum."""
    ft, chk, dist, table = k8
    for seed in range(3):
        flows = paper_workload(ft, 400, np.random.default_rng(seed))
        for n in range(1, 14):
            cost = chk.cost(flows, spread_placement(ft, flows, n)) / flows.total_rate
            opt = solve_top_decomposition(ft, chain_instance(ft, flows, n, dist), table).cost / flows.total_rate
            assert cost == pytest.approx(top_spread_cost(ft, flows, n), rel=1e-12)
            assert cost == pytest.approx(opt, rel=1e-12)


def _concentrated(ft, rng, i):
    if i % 7 == 0:
        return pod_to_pod_workload(ft, 300, rng, 0, 3)
    loc = [PAPER_LOCALITY, FACEBOOK_LOCALITY["all"], FACEBOOK_LOCALITY["database"], Locality(cross_pod=1.0)][i % 4]
    scope = ["pod", "rack", "datacenter"][i % 3]
    return locality_workload(ft, 300, rng, loc, scope=scope, scope_share=rng.uniform(0.3, 1.0))


def test_odd_n_bound_and_condition(k8):
    """Theorem 3: the lower bound holds, the optimum beats n + 5 exactly when the condition holds, and
    without a rack term the proof's placements are optimal."""
    ft, chk, dist, table = k8
    rng = np.random.default_rng(11)
    for i in range(30):
        flows = _concentrated(ft, rng, i)
        c = concentration(ft, flows)
        condition = c["sigma_src"] + c["sigma_dst"] > 1 or c["rho_src"] > 1 or c["rho_dst"] > 1
        no_rack_term = c["rho_src"] <= 1 and c["rho_dst"] <= 1
        for n in (3, 5, 9, 13):
            opt = solve_top_decomposition(ft, chain_instance(ft, flows, n, dist), table).cost / flows.total_rate
            assert opt >= odd_lower_bound(ft, flows, n) - 1e-9
            assert (opt < n + 5 - 1e-9) == condition
            best = min(chk.cost(flows, p) for p in odd_candidates(ft, flows, n).values()) / flows.total_rate
            assert best >= opt - 1e-9
            if no_rack_term:
                assert best == pytest.approx(odd_lower_bound(ft, flows, n), rel=1e-9)
                assert best == pytest.approx(opt, rel=1e-9)


def test_hosts_see_the_switches_at_tree_distances():
    """Host-to-switch hops are the distances of the tree core - pod - rack - host."""
    from vnfstroll.exact import tree_distance

    for k in (4, 8):
        ft = FatTree(k)
        for h in ft.hosts[:: max(1, k // 2)]:
            hops = ft.hop_distances(int(h))
            assert all(hops[v] == tree_distance(ft, int(h), int(v)) for v in ft.switches)


def test_entry_cost_follows_the_majority_rule(k8):
    """The switch with the least entry cost is a core switch unless one pod is the source of more than
    half of the traffic, then an aggregation switch of that pod unless one rack is, then its edge
    switch (the 1-median of a tree moves into a branch only when it holds over half of the weight)."""
    ft, _, dist, _ = k8
    rng = np.random.default_rng(1)
    for i in range(120):
        flows = _concentrated(ft, rng, i)
        entry = dist[:, flows.src] @ flows.rate
        pod_share = np.bincount(ft.pod[flows.src], weights=flows.rate, minlength=ft.k) / flows.total_rate
        rack_share = np.bincount(ft.rack[flows.src], weights=flows.rate, minlength=ft.num_nodes) / flows.total_rate
        if abs(pod_share.max() - 0.5) < 1e-6 or abs(rack_share.max() - 0.5) < 1e-6:
            continue
        expected = 0 if pod_share.max() < 0.5 else (2 if rack_share.max() > 0.5 else 1)
        assert ft.layer[int(np.argmin(entry))] == expected


@pytest.mark.parametrize("k,m_max", [(8, 20), (10, 11), (12, 11)])
def test_inner_strolls_meet_the_parity_bound(k, m_max):
    """For every class of switch pairs, the fewest hops through m other switches is max(m + 1, d)
    raised to the parity of d: the fact behind ``top_formula``. The k-ary fat-tree is a subgraph of
    every larger one with the same classes and distances, so k = 8 (chains of up to 22 VNFs) settles
    all k >= 8; k = 10 and 12 are repeated as a check."""
    from vnfstroll.exact import chain_length_bound

    ft = FatTree(k)
    table = InnerTable(ft, m_max=m_max, check="none")
    assert table.num_classes == 17
    for c in table.classes:
        u, v = table.representatives[c]
        d = ft.hop_distances(u)[v]
        for m in range(m_max + 1):
            assert table.values[c, m] == chain_length_bound(d, m + 2)


def test_the_optimal_placements_do_not_depend_on_the_traffic(k8):
    """n = 3 and traffic spread over the pods: the same 384 placements (core, aggregation, core of
    one core group) are optimal for different workloads."""
    ft, _, dist, _ = k8
    S = ft.num_switches
    P = np.array(list(itertools.permutations(range(S), 3)))
    D = dist[:, :S]
    sets = []
    for seed in (10, 11):
        flows = paper_workload(ft, 500, np.random.default_rng(seed))
        A, B = dist[:, flows.src] @ flows.rate, dist[:, flows.dst] @ flows.rate
        cost = A[P[:, 0]] + B[P[:, 2]] + flows.total_rate * (D[P[:, 0], P[:, 1]] + D[P[:, 1], P[:, 2]])
        best = P[np.isclose(cost, cost.min(), rtol=1e-12)]
        assert cost.min() == pytest.approx(8 * flows.total_rate, rel=1e-12)
        sets.append({tuple(p) for p in best.tolist()})
    assert len(sets[0]) == 384 and sets[0] == sets[1]


def _small_graphs(rng):
    """Rings, grids and random connected graphs on 7 to 12 nodes, all links of length 1."""
    for m in (8, 11):
        yield Graph(m, [(i, (i + 1) % m) for i in range(m)])
    for r, c in ((3, 3), (3, 4)):
        links = [(i * c + j, i * c + j + 1) for i in range(r) for j in range(c - 1)]
        links += [(i * c + j, (i + 1) * c + j) for i in range(r - 1) for j in range(c)]
        yield Graph(r * c, links)
    for _ in range(12):
        m = int(rng.integers(7, 12))
        links = {(int(rng.integers(v)), v) for v in range(1, m)}
        for _ in range(int(rng.integers(0, 4))):
            a, b = sorted(int(x) for x in rng.choice(m, 2, replace=False))
            links.add((a, b))
        yield Graph(m, sorted(links))


def test_some_optimal_chain_has_its_ends_within_n_minus_1_hops():
    """Compactness: A is Lambda-Lipschitz, so if the ends of a chain are more than n - 1 hops apart,
    the last n nodes of a shortest path between them form a chain that costs no more. Hence on unit
    links some optimal chain has its two ends at most n - 1 hops apart, whatever the traffic.
    Checked by enumerating every chain on small graphs."""
    rng = np.random.default_rng(5)
    for graph in _small_graphs(rng):
        D = graph.distances()
        m = graph.num_nodes
        for n in range(2, 5):
            P = np.array(list(itertools.permutations(range(m), n)))
            span = D[P[:, 0], P[:, -1]]
            for _ in range(8):
                size = int(rng.integers(1, 6))
                flows = Flows(rng.integers(0, m, size), rng.integers(0, m, size), rng.random(size) + 0.1)
                A, B = D[:, flows.src] @ flows.rate, D[:, flows.dst] @ flows.rate
                cost = A[P[:, 0]] + B[P[:, -1]] + flows.total_rate * D[P[:, :-1], P[:, 1:]].sum(axis=1)
                best = np.isclose(cost, cost.min(), rtol=1e-12, atol=1e-9)
                assert span[best].min() <= n - 1
