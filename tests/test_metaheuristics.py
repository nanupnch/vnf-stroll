"""Simulated annealing, tabu search, pair descent and chain LNS: feasible, never worse than their start,
and near the optimum on small cases; a pair re-solve is the exact optimum of the two chains on its
switches; placing one chain matches brute force and the exact solvers."""

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, chain_instance, paper_workload
from vnfstroll.exact.brute_force import solve_brute_force
from vnfstroll.exact.milp import solve_milp, solve_multi_milp
from vnfstroll.metaheuristics import (_State, chain_lns, pair_descent, pair_resolve, place_chain, simulated_annealing,
                                      tabu_search)
from vnfstroll.multi_sfc import chain_solver, greedy, loads, restricted


def _instance(k, chains_count, seed, flows=40):
    ft = FatTree(k)
    dist = ft.distances(ft.candidates)
    rng = np.random.default_rng([seed, chains_count])
    workloads = [paper_workload(ft, flows, rng) for _ in range(chains_count)]
    return ft, workloads, [chain_instance(ft, f, 5, dist) for f in workloads]


@pytest.mark.parametrize("method", ["sa", "tabu", "pairs", "lns"])
@pytest.mark.parametrize("capacity", [1, 2])
def test_feasible_and_no_worse_than_start(method, capacity):
    ft, workloads, chains = _instance(8, 12, 0)
    start = greedy(chains, capacity, chain_solver(ft))
    if method == "sa":
        sol = simulated_annealing(chains, capacity, start, moves=20_000)
    elif method == "tabu":
        sol = tabu_search(chains, capacity, start, iterations=20)
    elif method == "pairs":
        sol = pair_descent(chains, capacity, start, extra=2, time_limit=20)
    else:
        sol = chain_lns(chains, capacity, start, solver=chain_solver(ft), steps=300)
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


@pytest.mark.parametrize("n", [3, 4])
def test_place_chain_matches_brute_force(n):
    ft = FatTree(4)
    dist = ft.distances(ft.candidates)
    rng = np.random.default_rng(n)
    for trial in range(10):
        inst = chain_instance(ft, paper_workload(ft, 20, rng), n, dist)
        avail = rng.random(inst.m) < 0.7
        avail[rng.choice(inst.m, n, replace=False)] = True
        cost, idx = place_chain(inst, avail)
        ref = solve_brute_force(restricted(inst, avail))
        assert avail[idx].all() and len(set(idx.tolist())) == n
        assert cost == pytest.approx(inst.cost(idx), rel=1e-12)
        assert cost == pytest.approx(ref.cost, rel=1e-9)


@pytest.mark.parametrize("weighted", [False, True])
def test_place_chain_matches_exact_solvers(weighted):
    """k = 8 with part of the switches taken: best-first search (unweighted) or the MILP (weighted)."""
    rng = np.random.default_rng(5)
    ft = FatTree.with_uniform_weights(8, rng) if weighted else FatTree(8)
    dist = ft.distances(ft.candidates)
    solver = chain_solver(ft)
    for trial in range(6):
        inst = chain_instance(ft, paper_workload(ft, 60, rng), 5, dist)
        avail = rng.random(inst.m) < rng.uniform(0.2, 0.9)
        avail[rng.choice(inst.m, 5, replace=False)] = True
        cost, idx = place_chain(inst, avail)
        ref = solve_milp(restricted(inst, avail)) if weighted else solver(inst, avail)
        assert avail[idx].all() and len(set(idx.tolist())) == 5
        assert cost == pytest.approx(ref.cost, rel=1e-9)


def test_chain_lns_reaches_small_optimum():
    """k = 4, 3 chains (some switches free): the joint MILP's optimum within 1%."""
    ft, _, chains = _instance(4, 3, 1)
    opt = solve_multi_milp(chains, 1, time_limit=120)
    assert opt.optimal
    start = greedy(chains, 1, chain_solver(ft))
    best = min(chain_lns(chains, 1, start, steps=500, seed=s).cost for s in range(3))
    assert opt.cost * (1 - 1e-9) <= best <= opt.cost * 1.01


@pytest.mark.parametrize("n,capacity", [(7, 1), (5, 2)])
def test_pair_resolve_is_exact_for_longer_chains_and_shared_switches(n, capacity):
    """k = 8: two chains of 7 VNFs, and two chains on switches with two slots each, re-solved on the
    switches they hold: the joint MILP's optimum."""
    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    rng = np.random.default_rng(n)
    chains = [chain_instance(ft, paper_workload(ft, 60, rng), n, dist) for _ in range(77 // n * capacity)]
    start = greedy(chains, capacity, chain_solver(ft))
    state = _State(chains, capacity, start.placements)
    for i, j in [(0, 1), (2, 5)]:
        own = sorted(set(state.place[i]) | set(state.place[j]))
        room = np.array([state.cap[v] - state.load[v] + (v in state.place[i]) + (v in state.place[j]) for v in own])
        mine = np.zeros(chains[0].m, dtype=bool)
        mine[own] = True
        opt = solve_multi_milp([restricted(chains[i], mine), restricted(chains[j], mine)], room)
        assert opt.optimal
        change = pair_resolve(state, i, j, extra=0)
        before = state.cost[i] + state.cost[j]
        found = before if change is None else before + change[0]
        assert found == pytest.approx(opt.cost, rel=1e-9)


def test_searches_reject_a_start_without_placements():
    from vnfstroll.instance import MultiSolution

    ft, _, chains = _instance(4, 3, 0)
    empty = MultiSolution(np.inf, [], "none", False)
    with pytest.raises(ValueError):
        chain_lns(chains, 1, empty, steps=5)
    with pytest.raises(ValueError):
        simulated_annealing(chains, 1, empty, moves=10)
