import itertools

import numpy as np
import pytest

from tests.helpers import concentrated_flows, path, random_graph, ring
from vnfstroll import (Checker, FatTree, Flows, Graph, chain_instance, migration_instance, paper_rates,
                       paper_workload, weighted_instance)
from vnfstroll.exact import (
    InnerTable,
    offline_optimum,
    place_chain,
    solve_bnb,
    solve_brute_force,
    solve_milp,
    solve_top_decomposition,
    stroll_search,
    top1_closed_form,
    top1_lower_bound,
    top1_search,
    top_formula,
    top_spread_cost,
)
from vnfstroll.exact import decomposition, milp as milp_module
from vnfstroll.heuristics import mpareto
from vnfstroll.workload import hot_pod_rates

# Cases where the TOP-1 optimum exceeds top1_lower_bound by 2 because the pods are small.
SMALL_K_EXCEPTIONS = {
    (4, "same-rack", 6): 10,
    (4, "same-pod", 5): 8,
    (4, "same-pod", 7): 10,
    (6, "same-pod", 7): 10,
}


@pytest.mark.parametrize("k", [4, 6, 8, 10, 12])
def test_top1_optimum_is_the_lower_bound_except_on_small_pods(k):
    ft = FatTree(k)
    for pair_type, (s, t) in ft.representative_pairs().items():
        for n in range(1, 14):
            expected = SMALL_K_EXCEPTIONS.get((k, pair_type, n), top1_lower_bound(pair_type, n))
            assert top1_search(ft, s, t, n).cost == expected, (k, pair_type, n)
            if k >= 8:
                assert top1_closed_form(k, pair_type, n) == expected
    with pytest.raises(ValueError):
        top1_closed_form(k, "cross-pod", 2 * k)


def test_top1_depends_only_on_pair_type_k4():
    ft = FatTree(4)
    for n in range(1, 9):
        seen = {}
        for s, t in itertools.permutations(ft.hosts.tolist(), 2):
            seen.setdefault(ft.pair_type(s, t), set()).add(top1_search(ft, s, t, n).cost)
        assert all(len(v) == 1 for v in seen.values()), (n, seen)


def test_search_milp_and_brute_force_agree_k4():
    ft = FatTree(4)
    checker = Checker(ft)
    for pair_type, (s, t) in ft.representative_pairs().items():
        flows = Flows.single(s, t)
        for n in range(1, 9):
            search = top1_search(ft, s, t, n)
            inst = chain_instance(ft, flows, n)
            milp = solve_milp(inst)
            assert milp.optimal
            assert milp.cost == pytest.approx(search.cost), (pair_type, n)
            assert checker.cost(flows, search.placement) == search.cost
            if n <= 4:
                assert solve_brute_force(inst).cost == pytest.approx(search.cost)


def test_milp_matches_brute_force_on_weighted_fat_tree():
    rng = np.random.default_rng(5)
    ft = FatTree.with_uniform_weights(4, rng)
    flows = paper_workload(ft, 30, rng)
    checker = Checker(ft)
    for n in (1, 2, 3, 4):
        inst = chain_instance(ft, flows, n)
        milp, brute = solve_milp(inst), solve_brute_force(inst)
        assert milp.cost == pytest.approx(brute.cost, rel=1e-9)
        assert checker.cost(flows, milp.placement) == pytest.approx(milp.cost, rel=1e-9)


def test_checker_matches_instance_cost():
    rng = np.random.default_rng(7)
    ft = FatTree.with_uniform_weights(4, rng)
    flows = paper_workload(ft, 25, rng)
    checker = Checker(ft)
    inst = chain_instance(ft, flows, 5)
    for _ in range(50):
        idx = rng.choice(inst.m, size=5, replace=False)
        assert checker.cost(flows, inst.candidates[idx]) == pytest.approx(inst.cost(idx), rel=1e-12)


@pytest.mark.parametrize("k", [4, 6])                  # k = 8, 10 and 12: test_theory.py
def test_inner_table_has_17_classes(k):
    table = InnerTable(FatTree(k), m_max=6, check="all" if k == 4 else "sample")
    assert table.num_classes == 17


def test_the_inner_table_notices_a_class_with_two_values(monkeypatch):
    """With check="all" every pair is compared with its class's first one; here the pair (1, 0) of cores is made to
    differ from (0, 1)."""
    def odd(ft, u, v, m, counted):
        length, walk = stroll_search(ft, u, v, m, counted=counted)
        return length + 2 * ((u, v) == (1, 0)), walk

    monkeypatch.setattr(decomposition, "stroll_search", odd)
    InnerTable(FatTree(4), 1, check="none")
    with pytest.raises(AssertionError, match="class value"):
        InnerTable(FatTree(4), 1, check="all")


def test_stroll_search_against_all_walks():
    """The fewest hops of an s-t walk through n other nodes, against a breadth-first search over (node, nodes
    visited)."""
    rng = np.random.default_rng(8)
    for graph in (ring(4), ring(5), path(5), *(random_graph(rng, 5, 7) for _ in range(8))):
        m = graph.num_nodes
        for s, t in itertools.product(range(m), repeat=2):
            reach, level, length = {}, {(s, frozenset())}, 0
            while level:
                reach.update(dict.fromkeys(level, length))
                level = {(w, seen | ({w} - {s, t})) for v, seen in level for w in graph.adj[v]} - reach.keys()
                length += 1
            for n in range(m - len({s, t}) + 1):
                least = min(hops for (v, seen), hops in reach.items() if v == t and len(seen) >= n)
                found, walk = stroll_search(graph, s, t, n)
                assert found == least == len(walk) - 1 and len(set(walk) - {s, t}) >= n


def test_top1_search_needs_ends_that_are_not_candidates():
    """On a ring with s and t among the candidates, the best placement is on s itself, which no walk counts."""
    with pytest.raises(ValueError, match="candidates"):
        top1_search(ring(4), 0, 1, 1)


def test_solvers_accept_zero_traffic_and_forbidden_switches():
    ft = FatTree(4)
    idle = chain_instance(ft, Flows.single(*ft.hosts[:2], 0.0), 4)
    assert solve_top_decomposition(ft, idle, InnerTable(ft, m_max=2)).cost == 0.0
    inst = chain_instance(ft, paper_workload(ft, 10, np.random.default_rng(1)), 2)
    inst.node_cost = np.zeros((2, inst.m))
    inst.node_cost[0, solve_brute_force(inst).placement[0]] = np.inf
    best = solve_brute_force(inst).cost
    assert solve_milp(inst).cost == pytest.approx(best) and solve_bnb(inst).cost == pytest.approx(best)


def test_decomposition_matches_milp_k4():
    ft = FatTree(4)
    table = InnerTable(ft, m_max=6)
    for seed in range(3):
        flows = paper_workload(ft, 60, np.random.default_rng(seed))
        for n in range(1, 9):
            inst = chain_instance(ft, flows, n)
            assert solve_top_decomposition(ft, inst, table).cost == pytest.approx(solve_milp(inst).cost, rel=1e-9)


def test_decomposition_matches_milp_k8():
    ft = FatTree(8)
    table = InnerTable(ft, m_max=6)
    flows = paper_workload(ft, 200, np.random.default_rng(11))
    checker = Checker(ft)
    for n in (2, 3, 7, 8):
        inst = chain_instance(ft, flows, n)
        dec = solve_top_decomposition(ft, inst, table)
        assert len(dec.placement) == n and dec.cost == pytest.approx(solve_milp(inst).cost, rel=1e-9)
        assert checker.cost(flows, dec.placement) == pytest.approx(dec.cost, rel=1e-9)


def test_the_top_solvers_place_every_function():
    for k in (4, 6):
        ft, rng = FatTree(k), np.random.default_rng(k)
        table = InnerTable(ft, 6, check="none")
        for n in range(1, 9):
            flows = paper_workload(ft, 40, rng)
            sol = solve_top_decomposition(ft, chain_instance(ft, flows, n), table)
            assert len(sol.placement) == n and Checker(ft).cost(flows, sol.placement) == pytest.approx(sol.cost)
            s, t = (int(h) for h in rng.choice(ft.hosts, 2, replace=False))
            assert len(top1_search(ft, s, t, n).placement) == n


def test_top_spread_cost_on_concentrated_traffic():
    """Where the closed form claims to apply it is exact; it declines when one pod holds over half."""
    ft = FatTree(8)
    table = InnerTable(ft, m_max=7)
    rng = np.random.default_rng(4)
    predicted = 0
    for pods in ([0], [0, 1], [0, 1, 2], [0, 1, 2, 3]):
        for _ in range(4):
            flows = paper_workload(ft, 300, rng, source_pods=pods)
            for n in range(1, 10):
                claim = top_spread_cost(ft, flows, n)
                if len(pods) == 1:
                    assert claim is None
                if claim is not None:
                    predicted += 1
                    exact = solve_top_decomposition(ft, chain_instance(ft, flows, n), table).cost
                    assert exact / flows.total_rate == pytest.approx(claim, rel=1e-12)
    assert predicted > 0


def test_branch_and_bound_solves_tom_like_the_milp():
    """place_chain with the migration costs of Eq. 8 (per-VNF switch costs) against the MILP."""
    for trial in range(24):
        rng = np.random.default_rng(trial)
        ft = FatTree.with_uniform_weights(4, rng) if trial % 2 else FatTree(4)
        dist = ft.distances(ft.candidates)
        flows = paper_workload(ft, 40, rng)
        n = int(rng.integers(2, 7))
        current = solve_bnb(chain_instance(ft, flows, n, dist)).placement
        later = flows.with_rates(paper_rates(rng, len(flows)))
        mu = float(rng.choice([0.0, 1e2, 1e4, 1e6]))
        inst = migration_instance(ft, later, current, mu, dist)
        sol = solve_bnb(inst)
        assert sol.cost == pytest.approx(solve_milp(inst).cost, rel=1e-9)
        assert Checker(ft).cost(later, sol.placement, previous=current, mu=mu) == pytest.approx(sol.cost, rel=1e-9)


def test_branch_and_bound_honours_forbidden_positions():
    """An infinite per-VNF cost forbids a switch for that VNF only."""
    ft = FatTree(4)
    rng = np.random.default_rng(1)
    for _ in range(10):
        inst = chain_instance(ft, paper_workload(ft, 30, rng), 3)
        cost = rng.uniform(0, 1, (3, inst.m)) * inst.total_rate
        cost[rng.random((3, inst.m)) < 0.3] = np.inf
        inst.node_cost = cost
        value, idx = place_chain(inst)
        assert value == pytest.approx(solve_brute_force(inst).cost, rel=1e-9)
        assert np.isfinite(cost[np.arange(3), idx]).all()


def test_place_chain_is_exact_whatever_its_first_pass_finds():
    """With a first pass of width 1 the starting bound is poor and only the full search is exact."""
    rng = np.random.default_rng(5)
    for _ in range(12):
        ft = FatTree.with_uniform_weights(4, rng)
        inst = chain_instance(ft, paper_workload(ft, 6, rng), 4)
        assert place_chain(inst, beam=1)[0] == pytest.approx(solve_brute_force(inst).cost, rel=1e-9)


def test_top_formula_is_the_optimum_k8():
    """min over ends of A(u) + B(v) + Lambda * (parity bound on the chain's length), any traffic."""
    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    table = InnerTable(ft, m_max=11)
    rng = np.random.default_rng(6)
    for _ in range(8):
        flows = concentrated_flows(ft, rng)
        for n in range(1, 14):
            inst = chain_instance(ft, flows, n, dist)
            assert top_formula(inst)[0] == pytest.approx(solve_top_decomposition(ft, inst, table).cost, rel=1e-12)
    weighted = FatTree.with_uniform_weights(4, rng)
    with pytest.raises(ValueError, match="length 1"):
        top_formula(chain_instance(weighted, paper_workload(weighted, 20, rng), 3))


def test_top_solvers_refuse_a_migration_instance():
    ft = FatTree(4)
    inst = migration_instance(ft, paper_workload(ft, 10, np.random.default_rng(0)), ft.switches[:2], mu=5.0)
    with pytest.raises(ValueError, match="TOM"):
        solve_top_decomposition(ft, inst, InnerTable(ft, 1, check="none"))
    with pytest.raises(ValueError, match="TOP"):
        top_formula(inst)


def test_a_milp_stopped_early_is_not_called_optimal(monkeypatch):
    real = milp_module.milp

    def stopped(*args, **options):
        res = real(*args, **options)
        res.status = 1                                                   # HiGHS: iteration or time limit
        return res

    inst = chain_instance(path(5), Flows.single(0, 4), 2)
    assert solve_milp(inst).optimal
    monkeypatch.setattr(milp_module, "milp", stopped)
    assert not solve_milp(inst).optimal


def test_an_infeasible_milp_is_not_called_optimal():
    inst = chain_instance(path(4), Flows.single(0, 3), 2)
    inst.node_cost = np.array([[np.inf] * 4, [0.0] * 4])                 # the first function may go nowhere
    sol = solve_milp(inst)
    assert (sol.cost, sol.placement, sol.optimal) == (np.inf, (), False)


def test_solvers_refuse_what_they_cannot_solve():
    rng = np.random.default_rng(0)
    ft, weighted = FatTree(4), FatTree.with_uniform_weights(4, rng)
    flows, table = paper_workload(ft, 10, rng), InnerTable(ft, 1, check="none")
    fewer = Graph(ft.num_nodes, ft.links, candidates=ft.switches[:-1])
    for wrong, what in ((lambda: stroll_search(weighted, *weighted.hosts[:2], 1), "unit link weights"),
                        (lambda: InnerTable(weighted, 1), "unit link weights"),
                        (lambda: solve_top_decomposition(ft, chain_instance(fewer, flows, 2), table), "switches"),
                        (lambda: solve_top_decomposition(ft, chain_instance(ft, flows, 4), table), "only covers"),
                        (lambda: stroll_search(ft, *ft.hosts[:2], 21), "available"),
                        (lambda: solve_brute_force(chain_instance(ft, flows, 8)), "exceed"),
                        (lambda: mpareto(ft, chain_instance(ft, flows, 2), (0, 1), (2, 3)), "migration instance"),
                        (lambda: hot_pod_rates(ft, flows, 0, 1.0), "between 0 and 1")):
        with pytest.raises(ValueError, match=what):
            wrong()


def _full_offline_program(epochs, start, mu):
    """The offline optimum by a dynamic program with the full matrix of moving costs between placements."""
    m, n = epochs[0].m, epochs[0].n
    P = np.array(list(itertools.permutations(range(m), n)))
    D = epochs[0].D
    move = mu * D[P[:, None, :], P[None, :, :]].sum(axis=2)
    value = mu * D[np.asarray(start)[None, :], P].sum(axis=1) + np.array([epochs[0].cost(p) for p in P])
    for inst in epochs[1:]:
        value = (value[:, None] + move).min(axis=0) + np.array([inst.cost(p) for p in P])
    return float(value.min())


def test_offline_optimum_matches_the_full_program_and_the_checker():
    """The coordinate-by-coordinate dynamic program of exact/offline.py against the full one, and its
    sequence of placements re-costed by the independent checker (moves included)."""
    rng = np.random.default_rng(9)
    cases = [(FatTree(4), 1), (FatTree(4), 2), (ring(7), 3)]
    for graph, n in cases:
        chk = Checker(graph)
        dist = graph.distances(graph.candidates)
        for trial in range(3):
            if isinstance(graph, FatTree):
                flows = [paper_workload(graph, 20, rng) for _ in range(5)]
            else:
                flows = [Flows(rng.integers(0, 7, 4), rng.integers(0, 7, 4), rng.random(4) + 0.1) for _ in range(5)]
            epochs = [chain_instance(graph, f, n, dist) for f in flows]
            start = rng.choice(epochs[0].m, n, replace=False)
            mu = [0.05, 0.5, 3.0][trial] * np.mean([f.total_rate for f in flows])
            value, path = offline_optimum(epochs, start, mu)
            assert value == pytest.approx(_full_offline_program(epochs, start, mu), rel=1e-9)
            cand = epochs[0].candidates
            total, previous = 0.0, cand[start]
            for f, idx in zip(flows, path):
                total += chk.cost(f, cand[list(idx)], previous=previous, mu=mu)
                previous = cand[list(idx)]
            assert total == pytest.approx(value, rel=1e-9)


def test_graph_rejects_self_loops_and_duplicate_links():
    with pytest.raises(ValueError, match="self-loops"):
        Graph(3, [(0, 0), (0, 1)])
    with pytest.raises(ValueError, match="duplicate"):
        Graph(3, [(0, 1), (1, 0), (1, 2)])


def test_invalid_inputs_are_refused():
    graph, flows = Graph(4, [(0, 1), (1, 2), (2, 3)], candidates=[0, 1, 2]), Flows.single(0, 3)
    checker = Checker(graph)
    for wrong in (dict(placement=(1, 1)), dict(placement=(0, 3)), dict(placement=()),
                  dict(placement=(0, 1), previous=(0,), mu=1.0), dict(placement=(0, 1), weights=[1.0, 1.0]),
                  dict(placement=(0, 1), weights=[1.0, -1.0, 1.0])):
        with pytest.raises(ValueError):
            checker.cost(flows, **wrong)
    for build in (lambda: chain_instance(graph, flows, 4), lambda: chain_instance(graph, flows, 0),
                  lambda: weighted_instance(graph, flows, 2, [1.0, 1.0]),
                  lambda: weighted_instance(graph, flows, 2, [1.0, -1.0, 1.0]),
                  lambda: Flows([0], [1], [-1.0]), lambda: Flows([0, 1], [1], [1.0]),
                  lambda: Graph(2, [(0, 1)], [0.0]), lambda: Graph(2, [(0, 2)]),
                  lambda: Graph(2, [(0, 1)], [1.0, 1.0])):
        with pytest.raises(ValueError):
            build()
