"""Placing one chain without moves (R1, R2, R2b, R2c): the constructions and bounds, checked with the independent
checker and the exact solvers."""

import itertools

import numpy as np
import pytest

from tests.helpers import concentrated_flows, small_graphs
from vnfstroll import Checker, FatTree, Flows, Graph, chain_instance, paper_workload
from vnfstroll.exact import (InnerTable, chain_length_bound, solve_top_decomposition, top1_lower_bound, top1_search,
                             top_spread_cost)
from vnfstroll.exact.closed_form import max_core_chain
from vnfstroll.exact.constructions import (
    concentration,
    core_chain,
    odd_candidates,
    odd_lower_bound,
    spread_placement,
    top1_construction,
    top1_walk,
)


@pytest.mark.parametrize("k", [8, 10, 12, 16])
def test_top1_construction_meets_bound(k):
    """R1: for k >= 8 and n <= 2k - 1 the lower bound is attained."""
    ft = FatTree(k)
    chk = Checker(ft)
    rng = np.random.default_rng(k)
    pairs = list(ft.representative_pairs().values())
    pairs += [tuple(int(x) for x in rng.choice(ft.hosts, 2, replace=False)) for _ in range(5)]
    for s, t in pairs:
        for n in range(1, 2 * k):
            placement = top1_construction(ft, s, t, n)
            assert chk.cost(Flows.single(s, t), placement) == top1_lower_bound(ft.pair_type(s, t), n)


def test_top1_walks_list_distinct_switches():
    """As the docstring of ``top1_walk`` says; the first n of them are the placement."""
    ft = FatTree(8)
    for pair in ("same-rack", "same-pod", "cross-pod"):
        s, t = ft.representative_pairs()[pair]
        for n in range(1, 16):
            walk = top1_walk(ft, s, t, n)
            assert len(walk) == len(set(walk)) >= n


def test_top1_between_vms_on_one_host():
    ft = FatTree(8)
    for n in range(1, 10):
        assert top1_search(ft, ft.host(1), ft.host(1), n).cost == top1_lower_bound("same-host", n)


@pytest.mark.parametrize("k", [4, 8, 12])
def test_core_chain_is_a_path_of_every_odd_length(k):
    ft = FatTree(k)
    adjacent = {(int(u), int(v)) for u, v in ft.links} | {(int(v), int(u)) for u, v in ft.links}
    for m in range(1, max_core_chain(k) + 1, 2):
        path = core_chain(ft, m, list(range(ft.k)))
        assert len(path) == m == len(set(path))
        assert ft.layer[path[0]] == ft.layer[path[-1]] == 0
        assert all((a, b) in adjacent for a, b in zip(path, path[1:]))


def test_the_core_chain_bound_is_where_core_chains_end():
    for k in (4, 8):
        ft, longest = FatTree(k), max_core_chain(k)
        assert len(core_chain(ft, longest, list(range(k)))) == longest
        with pytest.raises(ValueError, match="no core chain"):
            core_chain(ft, longest + 2, list(range(k)))
        flows = paper_workload(ft, 400, np.random.default_rng(0))
        assert [top_spread_cost(ft, flows, longest + i) is None for i in (0, 1, 2, 3)] == [False, False, True, True]
        with pytest.raises(ValueError):
            top_spread_cost(ft, flows, ft.num_switches + 1)


@pytest.fixture(scope="module")
def k8():
    ft = FatTree(8)
    return ft, Checker(ft), ft.distances(ft.candidates), InnerTable(ft, m_max=11)


def test_spread_placement_is_optimal(k8):
    """R2: with every pod share at most 1/2 the closed form is the optimum."""
    ft, chk, dist, table = k8
    for seed in range(3):
        flows = paper_workload(ft, 400, np.random.default_rng(seed))
        for n in range(1, 14):
            cost = chk.cost(flows, spread_placement(ft, flows, n)) / flows.total_rate
            opt = solve_top_decomposition(ft, chain_instance(ft, flows, n, dist), table).cost / flows.total_rate
            assert cost == pytest.approx(top_spread_cost(ft, flows, n), rel=1e-12)
            assert cost == pytest.approx(opt, rel=1e-12)


def test_spread_cost_and_placement_when_the_destinations_are_concentrated():
    """The busiest pod counts on either side: every pod sends 1/8 of the traffic and pod 3 receives ``share`` of it."""
    ft = FatTree(8)
    src, others = [ft.host_id(p, 0, 0) for p in range(8)], [ft.host_id(p, 1, 1) for p in (0, 1, 2, 4, 5, 6, 7, 0)]
    for share, n in itertools.product((0.4, 0.6), range(1, 9)):
        flows = Flows(src + src, [ft.host_id(3, 2, 2)] * 8 + others, [share] * 8 + [1 - share] * 8)
        back = Flows(flows.dst, flows.src, flows.rate)
        cost = top_spread_cost(ft, flows, n)
        assert cost == top_spread_cost(ft, back, n) and (cost is None) == (share > 0.5)
        if cost is not None:
            for f in (flows, back):
                assert Checker(ft).cost(f, spread_placement(ft, f, n)) == pytest.approx(cost * f.total_rate)


def test_odd_n_bound_and_condition(k8):
    """Odd n >= 3 and any traffic: ``odd_lower_bound`` holds, the optimum beats n + 5 exactly when
    sigma_src + sigma_dst or one of the two rho exceeds 1, and when neither rho does the best of
    ``odd_candidates`` meets the bound."""
    ft, chk, dist, table = k8
    rng = np.random.default_rng(11)
    seen = set()
    for _ in range(40):
        flows = concentrated_flows(ft, rng)
        c = concentration(ft, flows)
        condition = c["sigma_src"] + c["sigma_dst"] > 1 or c["rho_src"] > 1 or c["rho_dst"] > 1
        no_rack_term = c["rho_src"] <= 1 and c["rho_dst"] <= 1
        seen.add((condition, no_rack_term))
        for n in (3, 5, 9, 13):
            opt = solve_top_decomposition(ft, chain_instance(ft, flows, n, dist), table).cost / flows.total_rate
            assert opt >= odd_lower_bound(ft, flows, n) - 1e-9
            assert (opt < n + 5 - 1e-9) == condition
            best = min(chk.cost(flows, p) for p in odd_candidates(ft, flows, n).values()) / flows.total_rate
            assert best >= opt - 1e-9
            if no_rack_term:
                assert best == pytest.approx(odd_lower_bound(ft, flows, n), rel=1e-9)
                assert best == pytest.approx(opt, rel=1e-9)
    assert seen == {(False, True), (True, True), (True, False)}


def test_entry_cost_follows_the_majority_rule(k8):
    """The switch with the least entry cost is a core switch unless one pod is the source of more than
    half of the traffic, then an aggregation switch of that pod unless one rack is, then its edge
    switch (the 1-median of a tree moves into a branch only when it holds over half of the weight)."""
    ft, _, dist, _ = k8
    rng = np.random.default_rng(1)
    for _ in range(120):
        flows = concentrated_flows(ft, rng)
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
    one core group) are optimal for different workloads, so diurnal changes give no reason to move (R3)."""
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


def _hops_on_shortest_paths(graph, D):
    """Fewest hops of a path of least length, for every pair of nodes."""
    m = graph.num_nodes
    length = {(int(u), int(v)): w for (u, v), w in zip(graph.links, graph.weights)}
    length.update({(v, u): w for (u, v), w in length.items()})
    hops = np.zeros((m, m), dtype=int)
    for u in range(m):
        for v in sorted(range(m), key=lambda v: D[u, v]):
            if v != u:
                hops[u, v] = 1 + min(hops[u, x] for x in graph.adj[v] if np.isclose(D[u, x] + length[x, v], D[u, v]))
    return hops


@pytest.mark.parametrize("weighted", [False, True])
def test_some_optimal_chain_has_its_ends_within_n_minus_1_hops(weighted):
    """R2c. A is Lambda-Lipschitz, so if every shortest path between the ends of a chain has more than n - 1
    hops, the last n nodes of one form a chain that costs no more. Hence some optimal chain has ends joined by a
    shortest path of at most n - 1 hops, whatever the traffic and the link lengths, when all nodes are
    candidates. Checked by enumerating every chain on small graphs."""
    rng = np.random.default_rng(5)
    for base in small_graphs(rng, 12):
        lengths = rng.uniform(0.5, 2.5, base.num_links) if weighted else None
        graph = Graph(base.num_nodes, base.links, lengths)
        D, m = graph.distances(), graph.num_nodes
        hops = _hops_on_shortest_paths(graph, D)
        for n in (2, 3, 4) if m < 11 else (2, 3):
            P = np.array(list(itertools.permutations(range(m), n)))
            for _ in range(6):
                size = int(rng.integers(1, 6))
                flows = Flows(rng.integers(0, m, size), rng.integers(0, m, size), rng.random(size) + 0.1)
                A, B = D[:, flows.src] @ flows.rate, D[:, flows.dst] @ flows.rate
                cost = A[P[:, 0]] + B[P[:, -1]] + flows.total_rate * D[P[:, :-1], P[:, 1:]].sum(axis=1)
                best = P[np.isclose(cost, cost.min(), rtol=1e-12, atol=1e-9)]
                assert hops[best[:, 0], best[:, -1]].min() <= n - 1
