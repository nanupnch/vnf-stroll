import itertools

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, Flows, chain_instance, paper_workload
from vnfstroll.exact import (
    InnerTable,
    solve_brute_force,
    solve_milp,
    solve_top_decomposition,
    top1_closed_form,
    top1_lower_bound,
    top1_search,
    top_spread_cost,
)

# Cases where the TOP-1 optimum exceeds top1_lower_bound by 2 because the pods are small.
SMALL_K_EXCEPTIONS = {
    (4, "same-rack", 6): 10,
    (4, "same-pod", 5): 8,
    (4, "same-pod", 7): 10,
    (6, "same-pod", 7): 10,
}


@pytest.mark.parametrize("k", [4, 6, 8])
def test_top1_optimum_is_the_lower_bound_except_on_small_pods(k):
    ft = FatTree(k)
    for pair_type, (s, t) in ft.representative_pairs().items():
        for n in range(1, 14):
            expected = SMALL_K_EXCEPTIONS.get((k, pair_type, n), top1_lower_bound(pair_type, n))
            assert top1_search(ft, s, t, n).cost == expected, (k, pair_type, n)


@pytest.mark.parametrize("k", [8, 10, 12])
def test_top1_closed_form(k):
    ft = FatTree(k)
    for pair_type, (s, t) in ft.representative_pairs().items():
        for n in range(1, 14):
            assert top1_search(ft, s, t, n).cost == top1_closed_form(k, pair_type, n)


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


@pytest.mark.parametrize("k", [4, 6, 8])
def test_inner_table_has_17_classes(k):
    table = InnerTable(FatTree(k), m_max=6, check="all" if k == 4 else "sample")
    assert table.num_classes == 17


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
        assert dec.cost == pytest.approx(solve_milp(inst).cost, rel=1e-9)
        assert checker.cost(flows, dec.placement) == pytest.approx(dec.cost, rel=1e-9)


def test_top_spread_cost_k8():
    ft = FatTree(8)
    table = InnerTable(ft, m_max=11)
    flows = paper_workload(ft, 500, np.random.default_rng(2))
    for n in range(1, 14):
        inst = chain_instance(ft, flows, n)
        exact = solve_top_decomposition(ft, inst, table).cost / flows.total_rate
        assert exact == pytest.approx(top_spread_cost(ft, flows, n), rel=1e-12)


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
    from vnfstroll import migration_instance, paper_rates
    from vnfstroll.exact import solve_bnb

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
    from vnfstroll.exact import place_chain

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


def test_top_formula_is_the_optimum_k8():
    """min over ends of A(u) + B(v) + Lambda * (parity bound on the chain's length), any traffic."""
    from vnfstroll.exact import top_formula
    from vnfstroll.workload import pod_to_pod_workload

    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    table = InnerTable(ft, m_max=11)
    rng = np.random.default_rng(6)
    for i in range(8):
        if i % 4 == 0:
            flows = pod_to_pod_workload(ft, 200, rng, int(rng.integers(8)), int(rng.integers(8)))
        else:
            flows = paper_workload(ft, 200, rng, source_pods=None if i % 2 else [int(rng.integers(8))])
        for n in range(1, 14):
            inst = chain_instance(ft, flows, n, dist)
            assert top_formula(inst)[0] == pytest.approx(solve_top_decomposition(ft, inst, table).cost, rel=1e-12)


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
    from vnfstroll import Graph
    from vnfstroll.exact import offline_optimum

    rng = np.random.default_rng(9)
    ring = Graph(7, [(i, (i + 1) % 7) for i in range(7)])
    cases = [(FatTree(4), 1), (FatTree(4), 2), (ring, 3)]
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
