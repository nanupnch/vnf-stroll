"""The pruned exact offline optimum (``exact/pruned.py``) against the dense dynamic program."""

import itertools

import numpy as np
import pytest

from tests.helpers import (hotspot_flows, instances, intervals_on, mean_rate, path, random_graph, random_placement,
                           ring)
from vnfstroll import Checker, FatTree, Flows, Graph, chain_instance, paper_workload
from vnfstroll.exact import offline_optimum, offline_optimum_pruned
from vnfstroll.exact.pruned import _Problem, best_chain, chains_under
from vnfstroll.workload import hot_pod_rates


def test_chains_under_lists_every_distinct_placement():
    rng = np.random.default_rng(1)
    for _ in range(40):
        D = random_graph(rng, 6, 9).distances().astype(float)
        m = len(D)
        n = int(rng.integers(1, min(m, 6) + 1))
        W, lam = rng.random((n, m)) * 5, float(rng.random() * 2)
        allp = np.array(list(itertools.permutations(range(m), n)))
        cost = W[np.arange(n), allp].sum(axis=1)
        if n > 1:
            cost += lam * D[allp[:, :-1], allp[:, 1:]].sum(axis=1)
        assert best_chain(W, lam, D)[0] == pytest.approx(cost.min())
        threshold = cost.min() + rng.random() * 3
        P, _ = chains_under(W, lam, D, threshold)
        assert {tuple(p) for p in P.tolist()} == {tuple(p) for p in allp[cost <= threshold].tolist()}


def test_a_free_chain_is_placed_without_listing_every_placement(monkeypatch):
    """An interval without traffic on 2.9 billion placements: the first one, at once."""
    D = np.ones((80, 80)) - np.eye(80)
    monkeypatch.setattr("vnfstroll.exact.pruned.chains_under", None)
    cost, placement = best_chain(np.zeros((5, 80)), np.zeros(4), D)
    assert cost == 0 and placement.tolist() == [0, 1, 2, 3, 4]


def test_pruned_equals_dense_optimum():
    """At every scale of the traffic; the returned sequence is re-costed by the independent checker."""
    rng = np.random.default_rng(5)
    for trial in range(30):
        g = random_graph(rng, 6, 9)
        D, m, n = g.distances(), g.num_nodes, int(rng.integers(1, 5))
        scale = [1.0, 1e-13, 1e9][trial % 3]
        flows = [Flows(f.src, f.dst, scale * f.rate) for f in hotspot_flows(D, rng, int(rng.integers(4, 10)), 0.4)]
        epochs = instances(g, D, flows, n)
        extra = trial % 5 == 0  # a cost per function as well
        for inst in epochs if extra else ():
            inst.node_cost = scale * rng.random((n, m))
        mu = float(rng.choice([0.05, 0.3, 1.0, 3.0])) * mean_rate(epochs)
        start = random_placement(m, n, rng)
        dense, _ = offline_optimum(epochs, start, mu)
        value, found, info = offline_optimum_pruned(epochs, start, mu, iterations=200)
        assert value == pytest.approx(dense, rel=1e-9, abs=0.0)
        assert info["bound"] <= dense * (1 + 1e-9)
        if not extra:
            check = Checker(g)
            total = sum(check.cost(f, p, previous=q, mu=mu) for f, q, p in zip(flows, [start, *found], found))
            assert total == pytest.approx(value, rel=1e-9, abs=0.0)


def test_pruned_equals_dense_on_the_fat_tree():
    """n = 3 on the k = 8 fat-tree with a busy pod that changes (R13's setting, 10 epochs)."""
    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    flows = paper_workload(ft, 300, np.random.default_rng(4))
    pods = np.random.default_rng(9).integers(0, ft.k, 10)
    epochs = [chain_instance(ft, flows.with_rates(hot_pod_rates(ft, flows, int(p), 0.7)), 3, dist) for p in pods]
    start = (0, 20, 1)
    for rho in (0.02, 1.0):
        mu = rho * mean_rate(epochs)
        dense, _ = offline_optimum(epochs, start, mu)
        value, _, _ = offline_optimum_pruned(epochs, start, mu, iterations=200)
        assert value == pytest.approx(dense, rel=1e-9)


def test_rows_for_all_epochs_at_once():
    """The vectorized row minimum (with the enumeration fallback) equals best_chain epoch by epoch."""
    rng = np.random.default_rng(2)
    ft = FatTree(4)
    dist = ft.distances(ft.candidates)
    m = len(ft.candidates)
    for n in (1, 2, 3, 4, 5):
        epochs = [chain_instance(ft, paper_workload(ft, 10, rng), n, dist) for _ in range(6)]
        pb = _Problem(epochs, tuple(range(n)), 1.0)
        price = rng.normal(size=(6, n, m)) * pb.U.std()
        vals, xs = pb.rows(price)
        for t in range(6):
            assert vals[t] == pytest.approx(best_chain(pb.U[t] + price[t], epochs[t].total_rate, pb.D)[0])
            assert len(set(xs[t].tolist())) == n
        hint = np.array([rng.permutation(m)[:n] for _ in range(6)])
        assert pb.rows(price, hint)[0] == pytest.approx(vals)


def test_rows_of_weighted_chains():
    """The row minimum of all epochs at once equals ``best_chain`` epoch by epoch when every hop has its own rate."""
    graph, rng = ring(9), np.random.default_rng(3)
    for w in ([1.0, 0.2, 3.0, 1.0], [1.0, 3.0, 1.0, 0.2, 1.0]):
        n = len(w) - 1
        epochs = intervals_on(graph, graph.distances(), n, rng, 6, w)
        pb = _Problem(epochs, tuple(range(n)), 1.0)
        price = rng.normal(size=(6, n, 9)) * pb.U.std()
        expected = [best_chain(u + q, inst.hop_rates, pb.D)[0] for u, q, inst in zip(pb.U, price, epochs)]
        assert pb.rows(price)[0] == pytest.approx(expected)


def test_optimum_is_exact_where_the_bound_is_not_tight():
    """Integer costs, optimum 61 by enumeration of all sequences; the best prices only prove 59."""
    g = Graph(6, [(0, 1), (0, 4), (1, 2), (1, 3), (1, 5), (2, 3), (4, 5)])
    traffic = [[(2, 0, 2), (3, 5, 1)], [(4, 0, 1), (1, 4, 2)], [(0, 5, 3), (4, 2, 2)], [(4, 0, 1), (5, 5, 2)]]
    epochs, start, mu = instances(g, g.distances(), [Flows(*zip(*flows)) for flows in traffic], 3), (2, 3, 0), 2.0
    D, places = g.distances(), np.array(list(itertools.permutations(range(6), 3)))
    move = mu * D[places[:, None, :], places[None, :, :]].sum(axis=2)
    cost = mu * D[np.array(start), places].sum(axis=1)
    for t, inst in enumerate(epochs):
        cost = (cost if t == 0 else (cost[:, None] + move).min(axis=0)) + [inst.cost(p) for p in places]
    value, _, info = offline_optimum_pruned(epochs, start, mu, iterations=2000, stop=0.0)
    assert cost.min() == value == offline_optimum(epochs, start, mu)[0] == 61
    assert 58.9 < info["bound"] <= 59 + 1e-9


def test_pruned_edge_cases():
    graph = path(4)
    D = graph.distances()
    for finite in (0, 1):  # no candidate allowed, then only node 0 for three functions
        W = np.full((3, 4), np.inf)
        W[:, :finite] = 0.0
        with pytest.raises(ValueError, match="finite"):
            best_chain(W, 1.0, D)
    epochs = [chain_instance(graph, Flows([0], [1], [0.0]), 2, D) for _ in range(3)]
    value, found, _ = offline_optimum_pruned(epochs, (0, 1), 0.0, iterations=20)      # nothing costs anything
    assert value == 0.0 and len(found) == 3
    with pytest.raises(ValueError, match="one candidate"):
        offline_optimum_pruned(epochs, (1, 1), 1.0)


def test_pruned_optimum_raises_when_too_many_placements_survive():
    """It never returns a value that it has not proved."""
    graph = ring(8)
    epochs = intervals_on(graph, graph.distances(), 3, np.random.default_rng(3), 5)
    with pytest.raises(RuntimeError, match="survive"):
        offline_optimum_pruned(epochs, (0, 1, 2), 0.5 * epochs[0].total_rate, iterations=0, cap=1)
