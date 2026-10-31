"""Simulated annealing and tabu search: feasible, never worse than their start, and near the optimum on small cases."""

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, chain_instance, paper_workload
from vnfstroll.exact.milp import solve_multi_milp
from vnfstroll.metaheuristics import simulated_annealing, tabu_search
from vnfstroll.multi_sfc import chain_solver, greedy, loads


def _instance(k, chains_count, seed, flows=40):
    ft = FatTree(k)
    dist = ft.distances(ft.candidates)
    rng = np.random.default_rng([seed, chains_count])
    workloads = [paper_workload(ft, flows, rng) for _ in range(chains_count)]
    return ft, workloads, [chain_instance(ft, f, 5, dist) for f in workloads]


@pytest.mark.parametrize("method", ["sa", "tabu"])
@pytest.mark.parametrize("capacity", [1, 2])
def test_feasible_and_no_worse_than_start(method, capacity):
    ft, workloads, chains = _instance(8, 12, 0)
    start = greedy(chains, capacity, chain_solver(ft))
    if method == "sa":
        sol = simulated_annealing(chains, capacity, start, moves=20_000)
    else:
        sol = tabu_search(chains, capacity, start, iterations=20)
    assert sol.cost <= start.cost + 1e-6
    assert loads(chains, sol.placements).max() <= capacity
    assert all(len(set(p)) == len(p) == 5 for p in sol.placements)
    chk = Checker(ft)
    assert sum(chk.cost(f, p) for f, p in zip(workloads, sol.placements)) == pytest.approx(sol.cost, rel=1e-12)


@pytest.mark.parametrize("chains_count", [3, 4])
def test_annealing_near_small_optimum(chains_count):
    """Not always optimal: on k = 4 with every switch full, 4 runs of 200k moves end within 2%."""
    ft, _, chains = _instance(4, chains_count, 1)
    opt = solve_multi_milp(chains, 1, time_limit=120)
    assert opt.optimal
    start = greedy(chains, 1, chain_solver(ft))
    best = min(simulated_annealing(chains, 1, start, moves=200_000, seed=s).cost for s in range(4))
    assert opt.cost * (1 - 1e-9) <= best <= opt.cost * 1.02
