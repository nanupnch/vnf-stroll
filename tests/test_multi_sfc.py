"""Best-first exact TOP and several SFCs sharing switch capacity."""

import itertools

import numpy as np
import pytest

from vnfstroll import FatTree, Flows, chain_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_milp, solve_top_decomposition
from vnfstroll.exact.best_first import solve_top_best_first
from vnfstroll.exact.milp import solve_multi_milp
from vnfstroll.multi_sfc import chain_solver, greedy, improve, independent, loads, local_search, multi_start, restricted


def test_best_first_matches_the_decomposition_k8():
    ft = FatTree(8)
    table = InnerTable(ft, m_max=11)
    flows = paper_workload(ft, 300, np.random.default_rng(0))
    for n in range(1, 14):
        inst = chain_instance(ft, flows, n)
        sol = solve_top_best_first(ft, inst)
        assert sol.optimal
        assert sol.cost == pytest.approx(solve_top_decomposition(ft, inst, table).cost, rel=1e-12)


def test_best_first_with_blocked_switches_matches_the_milp():
    ft = FatTree(4)
    rng = np.random.default_rng(3)
    for _ in range(25):
        flows = paper_workload(ft, 40, rng)
        n = int(rng.integers(1, 7))
        inst = chain_instance(ft, flows, n)
        available = rng.random(inst.m) < 0.7
        if available.sum() < n + 1:
            continue
        sol = solve_top_best_first(ft, inst, available)
        assert available[inst.index_of(sol.placement)].all()
        assert sol.cost == pytest.approx(solve_milp(restricted(inst, available)).cost, rel=1e-9)


def test_joint_milp_with_ample_capacity_is_the_sum_of_independent_optima():
    ft = FatTree(4)
    rng = np.random.default_rng(1)
    chains = [chain_instance(ft, paper_workload(ft, 30, rng), 3) for _ in range(3)]
    joint = solve_multi_milp(chains, capacity=3)
    ind = independent(chains, chain_solver(ft))
    assert joint.optimal
    assert joint.cost == pytest.approx(ind.cost, rel=1e-9)


def test_joint_milp_matches_enumeration_on_a_tiny_network():
    """Two chains of two VNFs on the five switches of a k = 2 fat-tree, one VNF per switch."""
    ft = FatTree(2)
    h1, h2 = ft.host(1), ft.host(2)
    chains = [
        chain_instance(ft, Flows([h1, h2], [h1, h2], [5, 1]), 2),
        chain_instance(ft, Flows([h1, h2], [h2, h2], [2, 3]), 2),
    ]
    best = np.inf
    for p in itertools.permutations(range(5), 2):
        for q in itertools.permutations(range(5), 2):
            if not set(p) & set(q):
                best = min(best, chains[0].cost(p) + chains[1].cost(q))
    joint = solve_multi_milp(chains, capacity=1)
    assert joint.optimal and joint.cost == pytest.approx(best)
    assert loads(chains, joint.placements).max() == 1


def test_greedy_respects_capacity_and_is_bounded_by_the_joint_optimum():
    ft = FatTree(4)
    rng = np.random.default_rng(2)
    chains = [chain_instance(ft, paper_workload(ft, 30, rng), 3) for _ in range(5)]
    solver = chain_solver(ft)
    ind = independent(chains, solver)
    gr = greedy(chains, 1, solver)
    joint = solve_multi_milp(chains, capacity=1)
    assert loads(chains, gr.placements).max() <= 1
    assert loads(chains, joint.placements).max() <= 1
    assert ind.cost <= joint.cost + 1e-6 <= gr.cost + 2e-6
    assert sum(ch.cost(ch.index_of(p)) for ch, p in zip(chains, gr.placements)) == pytest.approx(gr.cost)


def test_local_search_never_worsens_and_respects_capacity():
    ft = FatTree(4)
    rng = np.random.default_rng(5)
    chains = [chain_instance(ft, paper_workload(ft, 30, rng), 3) for _ in range(6)]
    gr = greedy(chains, 1, chain_solver(ft))
    ls = local_search(chains, gr, 1)
    assert ls.cost <= gr.cost + 1e-9
    assert loads(chains, ls.placements).max() <= 1
    assert all(len(set(p)) == len(p) for p in ls.placements)
    assert sum(ch.cost(ch.index_of(p)) for ch, p in zip(chains, ls.placements)) == pytest.approx(ls.cost)
    assert ls.cost >= solve_multi_milp(chains, capacity=1).cost - 1e-6


def test_improvement_with_a_single_chain_keeps_its_optimum():
    ft = FatTree(4)
    chains = [chain_instance(ft, paper_workload(ft, 30, np.random.default_rng(6)), 3)]
    solver = chain_solver(ft)
    gr = greedy(chains, 1, solver)
    im = improve(chains, gr, 1, solver)
    assert im.cost == pytest.approx(gr.cost)
    assert im.cost == pytest.approx(solve_multi_milp(chains, 1).cost)


def test_multi_start_is_at_least_as_good_as_one_start():
    ft = FatTree(4)
    rng = np.random.default_rng(8)
    chains = [chain_instance(ft, paper_workload(ft, 30, rng), 3) for _ in range(6)]
    solver = chain_solver(ft)
    one = improve(chains, greedy(chains, 1, solver), 1, solver)
    many = multi_start(chains, 1, solver, starts=5, rng=np.random.default_rng(0))
    assert many.cost <= one.cost + 1e-9
    assert loads(chains, many.placements).max() <= 1


def test_weighted_chain_solver_uses_the_milp():
    rng = np.random.default_rng(4)
    ft = FatTree.with_uniform_weights(4, rng)
    inst = chain_instance(ft, paper_workload(ft, 20, rng), 3)
    available = np.ones(inst.m, dtype=bool)
    available[:5] = False
    sol = chain_solver(ft)(inst, available)
    assert available[inst.index_of(sol.placement)].all()


def test_can_place_matches_a_max_flow_check():
    """Chains fit on the free slots exactly when a flow from chains to switches saturates every chain."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow

    from vnfstroll.multi_sfc import can_place

    rng = np.random.default_rng(0)
    for _ in range(600):
        m, chains_count = int(rng.integers(2, 8)), int(rng.integers(1, 6))
        left, need = rng.integers(0, 4, m), rng.integers(1, m + 2, chains_count)
        size = chains_count + m + 2
        cap = np.zeros((size, size), dtype=np.int32)
        for r in range(chains_count):
            cap[0, 1 + r] = need[r]
            cap[1 + r, 1 + chains_count:1 + chains_count + m] = 1
        cap[1 + chains_count:1 + chains_count + m, size - 1] = left
        fits = maximum_flow(csr_matrix(cap), 0, size - 1).flow_value == need.sum()
        assert can_place(left, need) == fits


def test_greedy_fills_every_slot_with_two_per_switch():
    """k = 8, two VNFs per switch, 32 chains of 5: the cheapest placement of a chain can strand the
    last slots on fewer than 5 switches; greedy keeps room and uses all 160 slots."""
    from vnfstroll.metaheuristics import chain_lns, placement_solver

    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    for seed in range(3):
        rng = np.random.default_rng([seed, 99])
        chains = [chain_instance(ft, paper_workload(ft, 60, rng), 5, dist) for _ in range(32)]
        gr = greedy(chains, 2, placement_solver(None, rng=np.random.default_rng(seed)))
        assert loads(chains, gr.placements).tolist() == [2] * 80
        assert all(len(set(p)) == 5 for p in gr.placements)
        sol = chain_lns(chains, 2, gr, steps=40, seed=seed)
        assert sol.cost <= gr.cost * (1 + 1e-12)
        assert loads(chains, sol.placements).max() <= 2 and all(len(set(p)) == 5 for p in sol.placements)


def test_greedy_keeps_room_with_mixed_capacities():
    from vnfstroll.metaheuristics import placement_solver
    from vnfstroll.multi_sfc import can_place

    ft = FatTree(4)
    dist = ft.distances(ft.candidates)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        cap = rng.integers(1, 4, ft.num_switches)
        n = int(rng.integers(3, 7))
        count = int(cap.sum() // n)
        while count and not can_place(cap, [n] * count):
            count -= 1
        chains = [chain_instance(ft, paper_workload(ft, 20, rng), n, dist) for _ in range(count)]
        gr = greedy(chains, cap, placement_solver(None))
        assert (loads(chains, gr.placements) <= cap).all()
        assert all(len(set(p)) == n for p in gr.placements)


def test_greedy_says_when_the_chains_cannot_fit():
    ft = FatTree(4)
    chains = [chain_instance(ft, paper_workload(ft, 20, np.random.default_rng(i)), 5) for i in range(5)]
    with pytest.raises(ValueError, match="do not fit"):
        greedy(chains, 1, chain_solver(ft))  # 25 VNFs, 20 switches
