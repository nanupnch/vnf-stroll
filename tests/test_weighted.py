"""Weighted hops and per-function moving costs: the exact solvers, the lemmas and every step of Theorem 2 against
the exact offline optimum, on unit links and on arbitrary metrics, Theorem 1 on the two-group network, and
Theorem 3 (i) with weighted pulls (``vnfstroll/bounds.py``)."""

import itertools

import numpy as np
import pytest

from tests.helpers import (check_theorem_2, hop_cost, instances, intervals_on, mean_rate, random_placement, ring,
                           small_graphs)
from vnfstroll import Checker, FatTree, Flows, Graph, weighted_instance
from vnfstroll.bounds import (action_error, against_two_groups, best_beta, lower_bound_ratio,
                              lower_bound_ratio_weighted, potential, tune_pi, two_group_costs, two_groups,
                              weighted_constants, weighted_theta)
from vnfstroll.exact import offline_optimum, offline_optimum_pruned, place_chain, solve_milp
from vnfstroll.exact.brute_force import solve_brute_force
from vnfstroll.exact.closed_form import top_formula
from vnfstroll.exact.decomposition import InnerTable, solve_top_decomposition
from vnfstroll.instance import migration_instance
from vnfstroll.online import FollowPredictions, PhaseTom, best_placement, move_cost, run

PROFILES = {
    "uniform": lambda n: np.ones(n + 1),
    "filter": lambda n: np.linspace(1.0, 0.4, n + 1),            # every function drops traffic
    "expand": lambda n: np.linspace(0.5, 1.5, n + 1),            # every function adds traffic
    "light ends": lambda n: np.array([0.3] + [2.0] * (n - 1) + [0.6]),
    "light hop": lambda n: np.array([1.0, 0.2] + [1.0] * (n - 1)),
}


def _profiles(n):
    """Profile name -> weights; with n = 1 there are no hops, so the last two profiles are left out."""
    return {name: make(n) for name, make in PROFILES.items() if n > 1 or name not in ("light ends", "light hop")}


def _random_metric_graph(rng, m):
    """A complete graph with random link lengths (its distances are their shortest paths)."""
    pairs = list(itertools.combinations(range(m), 2))
    return Graph(m, pairs, weights=rng.uniform(0.4, 3.0, len(pairs)))


def test_one_epoch_solver_is_exact():
    rng = np.random.default_rng(7)
    for graph in small_graphs(rng, 2):
        for n in (1, 2, 3):
            for w in _profiles(n).values():
                inst = intervals_on(graph, graph.distances(), n, rng, 1, w)[0]
                mu, current = rng.random(n) + 0.1, random_placement(graph.num_nodes, n, rng)
                p = best_placement(inst.A, inst.B, inst.hop_rates, inst.D, n)
                assert inst.cost(p) == pytest.approx(solve_brute_force(inst).cost)
                q = best_placement(inst.A, inst.B, inst.hop_rates, inst.D, n, current, mu)
                brute = min(inst.cost(x) + move_cost(mu, inst.D, current, x)
                            for x in itertools.permutations(range(graph.num_nodes), n))
                assert inst.cost(q) + move_cost(mu, inst.D, current, q) == pytest.approx(brute)


def test_offline_optimum_matches_enumeration():
    rng = np.random.default_rng(11)
    five, four = Graph(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 3)]), Graph(4, [(0, 1), (1, 2), (2, 3), (1, 3)])
    for graph, n, w in ((five, 2, [1.0, 0.3, 0.8]), (four, 3, [0.4, 2.0, 1.0, 0.7])):
        epochs = intervals_on(graph, graph.distances(), n, rng, 3, w)
        mu, start, D = rng.random(n) + 0.2, tuple(range(n)), epochs[0].D
        value, best = offline_optimum(epochs, start, mu)

        def cost(sequence):
            return (sum(e.cost(x) for e, x in zip(epochs, sequence))
                    + sum(move_cost(mu, D, a, b) for a, b in zip([start, *sequence], sequence)))

        assert cost(best) == pytest.approx(value)
        assert (min(map(cost, itertools.product(itertools.permutations(range(len(D)), n), repeat=3)))
                == pytest.approx(value))


def test_checker_and_solvers_agree_on_weighted_hops():
    """The checker, the migration instance, both one-epoch solvers and both offline solvers."""
    graph = Graph(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 2), (3, 5)])
    D, rng, checker = graph.distances(), np.random.default_rng(12), Checker(graph)
    flows, w = Flows([0, 1], [5, 4], [1.2, 0.8]), np.array([0.4, 2.0, 0.25, 1.5])
    mu, previous = np.array([0.5, 1.2, 0.8]), (0, 2, 4)
    inst = weighted_instance(graph, flows, 3, w, D)
    moving = migration_instance(graph, flows, previous, mu=mu, dist=D, weights=w)
    for p in ((1, 2, 3), (0, 3, 5), (2, 4, 1)):
        cost = inst.cost(p) + move_cost(mu, D, previous, p)
        assert moving.cost(p) == pytest.approx(cost)
        assert checker.cost(flows, p, previous=previous, mu=mu, weights=w) == pytest.approx(cost)
    milp, (_, placement) = solve_milp(moving), place_chain(moving)
    assert milp.cost == pytest.approx(moving.cost(placement)) == pytest.approx(solve_brute_force(moving).cost)

    epochs = instances(graph, D,
                       [Flows.single(*rng.integers(6, size=2), rng.uniform(0.5, 2.0)) for _ in range(5)], 3, w)
    dense, pruned = offline_optimum(epochs, previous, mu), offline_optimum_pruned(epochs, previous, mu)
    assert pruned[0] == pytest.approx(dense[0])

    fat_tree = FatTree(4)
    host = fat_tree.num_switches
    inst = weighted_instance(fat_tree, Flows.single(host, host + 1), 3, w, fat_tree.distances(fat_tree.candidates))
    with pytest.raises(ValueError, match="weighted"):
        top_formula(inst)
    with pytest.raises(ValueError, match="weighted"):
        solve_top_decomposition(fat_tree, inst, InnerTable(fat_tree, 2))


def test_lemmas_of_theorem_2():
    """Lemmas (A)-(E), for the default shares and random ones, on unit links and on random metrics."""
    rng = np.random.default_rng(3)
    checked = 0
    for graph in [*small_graphs(rng, 2), _random_metric_graph(rng, 8)]:
        D, m = graph.distances(), graph.num_nodes
        for n in (1, 2, 3, 4):
            for w in _profiles(n).values():
                mu = rng.random(n) + 0.1
                for pi in (None, rng.random(n)):
                    c = weighted_constants(w, mu, pi)

                    def phi(a, b):
                        return potential(D, a, b, mu, c["pi"])

                    for inst in intervals_on(graph, D, n, rng, 3, w):
                        rate = inst.total_rate
                        for _ in range(10):
                            x, y, z = (random_placement(m, n, rng) for _ in range(3))
                            moved, near = move_cost(mu, D, x, y), inst.cost(y) + c["lam"] * hop_cost(inst, y) + 1e-9
                            assert moved <= phi(x, z) + phi(y, z) + 1e-9                                        # (A)
                            assert phi(x, y) <= phi(x, z) + move_cost(mu, D, z, y) + 1e-9                       # (B)
                            assert rate * phi(x, y) <= c["S"] * (inst.cost(x) + inst.cost(y)) + 1e-9           # (C)
                            assert inst.cost(x) <= near + rate * c["K"] * phi(x, y)                            # (D)
                            assert inst.cost(x) <= (near + 2 * c["zeta"] * hop_cost(inst, x)
                                                    + rate * c["K"] * moved)                                   # (E)
                            checked += 1
    assert checked > 5000


def test_theorem_2_steps_with_weights():
    """Theorems 2 and 2b, step by step, for several volume profiles and per-function moving costs, on unit links
    and on random metrics, at the default shares and at ``tune_pi``'s."""
    rng = np.random.default_rng(25)
    checked = 0
    for graph in [*small_graphs(rng, 2), _random_metric_graph(rng, 7), _random_metric_graph(rng, 8)]:
        D = graph.distances()
        for n in (1, 2, 3):
            for w in _profiles(n).values():
                intervals = intervals_on(graph, D, n, rng, 20, w)
                for rho, beta in ((0.3, 1.0), (2.0, 0.75), (1.0, 1.5)):
                    mu = rho * mean_rate(intervals) * (0.5 + rng.random(n))
                    c = tune_pi(w, mu, beta) if checked % 40 == 7 else weighted_constants(w, mu)
                    start = random_placement(graph.num_nodes, n, rng)
                    theta = weighted_theta(beta, c["K"])
                    check_theorem_2(PhaseTom(start, mu, D, n, theta=theta), intervals, c, beta, theta)
                    beta = max(beta, 0.7 * c["chi"])                  # weighing moves needs beta > chi / 2
                    theta = weighted_theta(beta, c["K"])
                    policy = PhaseTom(start, mu, D, n, theta=theta, weigh_moves=True)
                    check_theorem_2(policy, intervals, c, beta, theta, weigh=True)
                    checked += 1
    assert checked > 200


def test_tuned_shares():
    """``tune_pi`` is never worse than the default shares, and its bound stays bounded as one hop gets light
    but grows with the ratio between the heavy hops and the ends."""
    def bound(w, mu=1.0):
        c = tune_pi(w, mu)
        default = weighted_constants(w, mu)
        value = max(c["a"], c["b"])
        assert value <= best_beta(default["chi"], default["lam"], default["zeta"])[1] * (1 + 1e-9)
        return value

    assert bound([1, 1, 1, 1]) == pytest.approx(4 + 17 ** 0.5, rel=1e-6)
    assert bound([1, 0.95, 0.9, 0.9], [1, 3, 1]) == pytest.approx(8.445, abs=0.01)
    assert [bound([1, eps, 1]) for eps in (0.5, 0.1, 0.01)] == pytest.approx([11.18, 13.61, 14.15], abs=0.02)
    heavy = [bound([1, H, 0.01, 1]) for H in (4, 16)]
    assert heavy == pytest.approx([72.8, 290.1], rel=0.05)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_two_group_adversary_with_weights(n):
    """Theorem 1 with weights: every interval costs a policy at least b + u, each completed switch
    sum_j mu_j d, staying or following costs what the proof says, so the ratio is at least the proof's
    expression; with uniform weights the bound is Theorem 1's."""
    T, d, D, start = 80, 30, two_groups(n, 30), tuple(range(n))
    profiles = [np.ones(n + 1), np.linspace(1.0, 0.5, n + 1)]
    if n >= 2:
        profiles.append(np.array([1.0, 0.3] + [1.0] * (n - 1)))
    for w in profiles:
        b, u, u2 = two_group_costs(n, d, w)
        for rho in (0.1, 1.0):
            mu = rho * np.linspace(1.5, 0.5, n)
            M = float(mu.sum())
            for beta in (1.0, 2.0):
                out = against_two_groups(PhaseTom(start, mu, D, n, beta), n, 1.0, T, w)
                R = out["runs"]
                assert out["serve"] >= T * (b + u) - 1e-9 and out["move"] >= out["completed"] * M * d - 1e-9
                opt, _ = offline_optimum(out["intervals"], start, mu)
                ceiling = T * b + min(T * u2 / 2 + M * d / 2, R * M * d)
                assert opt <= ceiling + 1e-6
                assert (out["serve"] + out["move"]) / opt >= (T * (b + u) + (R - 1) * M * d) / ceiling - 1e-9
    for rho in (0.1, 1.0, 3.0):
        assert lower_bound_ratio_weighted(np.ones(n + 1), rho, d) == pytest.approx(lower_bound_ratio(n, d, rho))


def test_weighted_lower_bound_limit():
    """As d grows, the bound tends to 1 + r max(2, (w_0 + w_n) / M) with r = sigma / (w_0 + w_n)."""
    for w, mu in (([1.0, 0.3, 1.0], [2.0, 2.0]), ([0.5, 2.0, 2.0, 1.0], [1.0, 3.0, 1.0]), ([1.0, 1.0, 1.0], [0.2, 0.2]),
                  ([1.0, 1.0, 1.0], [0.1, 0.3]), ([1.0, 1.0, 3.0], [1.0, 1.0])):
        ends = w[0] + w[-1]
        limit = 1 + sum(sorted(w)[:2]) / ends * max(2.0, ends / sum(mu))
        assert lower_bound_ratio_weighted(w, mu, 1e5) == pytest.approx(limit, rel=1e-3)


def test_following_predictions_with_weighted_pulls():
    """Theorem 3 (i) with weighted hops."""
    rng = np.random.default_rng(31)
    for graph in (ring(8), *small_graphs(rng, 1)):
        for n in (2, 3):
            for name in ("filter", "light ends", "light hop"):
                intervals = intervals_on(graph, graph.distances(), n, rng, 12, PROFILES[name](n))
                D, mu, start = intervals[0].D, rng.random(n) + 0.2, tuple(range(n))
                value, best = offline_optimum(intervals, start, mu)
                for _ in range(5):
                    predicted = [o if rng.random() < 0.6 else random_placement(graph.num_nodes, n, rng) for o in best]
                    _, serve, move = run(FollowPredictions(start, mu, D, n, predicted), intervals)
                    assert serve + move <= value + action_error(predicted, best, intervals, mu, D, start) + 1e-7
