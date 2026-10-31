"""Simulated annealing, tabu search and pair descent: feasible, never worse than their start, and near
the optimum on small cases; a pair re-solve is the exact optimum of the two chains on its switches."""

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, chain_instance, paper_workload
from vnfstroll.exact.milp import solve_multi_milp
from vnfstroll.metaheuristics import _State, pair_descent, pair_resolve, simulated_annealing, tabu_search
from vnfstroll.multi_sfc import chain_solver, greedy, loads, restricted


def _instance(k, chains_count, seed, flows=40):
    ft = FatTree(k)
    dist = ft.distances(ft.candidates)
    rng = np.random.default_rng([seed, chains_count])
    workloads = [paper_workload(ft, flows, rng) for _ in range(chains_count)]
    return ft, workloads, [chain_instance(ft, f, 5, dist) for f in workloads]


@pytest.mark.parametrize("method", ["sa", "tabu", "pairs"])
@pytest.mark.parametrize("capacity", [1, 2])
def test_feasible_and_no_worse_than_start(method, capacity):
    ft, workloads, chains = _instance(8, 12, 0)
    start = greedy(chains, capacity, chain_solver(ft))
    if method == "sa":
        sol = simulated_annealing(chains, capacity, start, moves=20_000)
    elif method == "tabu":
        sol = tabu_search(chains, capacity, start, iterations=20)
    else:
        sol = pair_descent(chains, capacity, start, extra=2, time_limit=20)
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


def test_pair_resolve_is_exact_on_its_switches():
    """k = 4, every switch full: re-solving two chains gives the joint optimum of those two chains on
    the ten switches they hold, as the joint MILP finds it."""
    ft, _, chains = _instance(4, 4, 2)
    start = greedy(chains, 1, chain_solver(ft))
    state = _State(chains, 1, start.placements)
    for i, j in [(0, 1), (1, 3)]:
        mine = np.zeros(chains[0].m, dtype=bool)
        mine[state.place[i] + state.place[j]] = True
        opt = solve_multi_milp([restricted(chains[i], mine), restricted(chains[j], mine)], 1)
        assert opt.optimal
        change = pair_resolve(state, i, j)
        before = state.cost[i] + state.cost[j]
        found = before if change is None else before + change[0]
        assert found == pytest.approx(opt.cost, rel=1e-9)
