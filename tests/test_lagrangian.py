"""The Lagrangian bound for several chains: the priced chain solve and the bound's validity."""

import itertools

import numpy as np
import pytest

from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.exact.lagrangian import lagrangian_bound, priced_chain
from vnfstroll.exact.milp import solve_multi_milp


def test_priced_chain_matches_brute_force():
    ft = FatTree(4)
    dist = ft.distances(ft.candidates)
    rng = np.random.default_rng(0)
    for trial in range(12):
        flows = paper_workload(ft, 40, rng)
        n = (2, 3, 4)[trial % 3]
        inst = chain_instance(ft, flows, n, dist)
        price = rng.uniform(-1, 3, inst.m) * flows.total_rate
        value, p = priced_chain(inst, price)
        assert inst.cost(p) + price[p].sum() == pytest.approx(value)
        relaxed, exact = np.inf, np.inf
        for P in itertools.product(range(inst.m), repeat=n):
            if any(P[i] == P[i + 1] for i in range(n - 1)) or any(P[i] == P[i + 2] for i in range(n - 2)):
                continue
            c = inst.cost(list(P)) + price[list(P)].sum()
            relaxed = min(relaxed, c)
            if len(set(P)) == n:
                exact = min(exact, c)
        assert value == pytest.approx(relaxed)
        assert value <= exact + 1e-6
        if len(set(p.tolist())) == n:
            assert value == pytest.approx(exact)


@pytest.mark.parametrize("chains_count", [3, 4])
def test_bound_below_proven_optimum(chains_count):
    ft = FatTree(4)
    dist = ft.distances(ft.candidates)
    for seed in range(2):
        rng = np.random.default_rng([seed, chains_count])
        chains = [chain_instance(ft, paper_workload(ft, 40, rng), 5, dist) for _ in range(chains_count)]
        opt = solve_multi_milp(chains, 1, time_limit=120)
        assert opt.optimal
        result = lagrangian_bound(chains, 1, opt.cost, iterations=400)
        assert result.bound <= opt.cost * (1 + 1e-9)
        independent_sum = sum(priced_chain(ch, np.zeros(ch.m))[0] for ch in chains)
        assert result.bound >= independent_sum - 1e-6


@pytest.mark.parametrize("weighted", [False, True])
def test_column_generation_bound_and_restricted_master(weighted):
    """The bound never exceeds a proven optimum, is at least the subgradient bound, and the integer
    master over the generated columns is a feasible joint placement no cheaper than the bound."""
    from vnfstroll.exact.colgen import column_generation, restricted_master
    from vnfstroll.metaheuristics import placement_solver
    from vnfstroll.multi_sfc import greedy, loads

    for chains_count, capacity in ((3, 1), (4, 1), (8, 2)):
        rng = np.random.default_rng([chains_count, capacity, int(weighted)])
        ft = FatTree.with_uniform_weights(4, rng) if weighted else FatTree(4)
        dist = ft.distances(ft.candidates)
        chains = [chain_instance(ft, paper_workload(ft, 40, rng), 5, dist) for _ in range(chains_count)]
        start = greedy(chains, capacity, placement_solver(None))
        cg = column_generation(chains, capacity, start.placements)
        assert cg.converged and cg.lp_value == pytest.approx(cg.bound, rel=1e-6)
        assert cg.bound >= lagrangian_bound(chains, capacity, start.cost, iterations=300).bound * (1 - 1e-9)
        best = restricted_master(chains, capacity, cg.columns)
        assert cg.bound * (1 - 1e-9) <= best.cost <= start.cost * (1 + 1e-9)
        assert loads(chains, best.placements).max() <= capacity
        assert all(len(set(p)) == 5 for p in best.placements)
        if capacity == 1:  # small enough for the joint MILP to prove the optimum
            opt = solve_multi_milp(chains, capacity, time_limit=120)
            assert opt.optimal
            assert cg.bound <= opt.cost * (1 + 1e-9) <= best.cost * (1 + 2e-9)
            # on these instances the relaxation is tight and its columns contain an optimum
            assert cg.bound == pytest.approx(opt.cost, rel=1e-9)
            assert best.cost == pytest.approx(opt.cost, rel=1e-9)
