"""Several copies of the chain: every VM pair uses the copy that is cheapest for it."""

import itertools

import numpy as np
import pytest

from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.exact import solve_bnb
from vnfstroll.replicas import evaluate, flowwise_bound, place_replicas


def test_one_copy_is_top_and_more_copies_never_cost_more():
    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    flows = paper_workload(ft, 300, np.random.default_rng(0))
    sol = place_replicas(ft, flows, 3, 8, dist)
    history = sol.info["history"]
    assert history[0] == pytest.approx(solve_bnb(chain_instance(ft, flows, 3, dist)).cost, rel=1e-12)
    assert all(b <= a * (1 + 1e-12) for a, b in zip(history, history[1:]))
    assert history[-1] == pytest.approx(sol.cost) and sol.cost >= flowwise_bound(ft, flows, 3) * (1 - 1e-12)
    used = [v for p in sol.placements for v in p]
    assert len(used) == len(set(used)) == 24  # copies on separate switches
    cost, assign = evaluate(dist, flows, sol.placements, ft.candidates)
    assert cost == pytest.approx(sol.cost) and (assign == sol.assign).all()
    assert history[-1] < 0.9 * history[0]  # with 80% of the pairs inside a rack, copies near the pods pay


def test_two_copies_against_every_pair_of_placements():
    """k = 4, chains of 2 VNFs: the heuristic against the best of all pairs of disjoint placements."""
    ft = FatTree(4)
    dist = ft.distances(ft.candidates)
    S = ft.num_switches
    P = np.array(list(itertools.permutations(range(S), 2)))
    D = dist[:, :S]
    gaps = []
    for seed in range(6):
        flows = paper_workload(ft, 30, np.random.default_rng(seed))
        # hops of every VM pair through every placement
        hops = dist[P[:, 0]][:, flows.src] + D[P[:, 0], P[:, 1]][:, None] + dist[P[:, 1]][:, flows.dst]
        best = np.inf
        for a in range(len(P)):
            disjoint = (P != P[a, 0]).all(axis=1) & (P != P[a, 1]).all(axis=1)
            both = np.minimum(hops[a][None, :], hops[disjoint]) @ flows.rate
            best = min(best, float(both.min()))
        sol = place_replicas(ft, flows, 2, 2, dist)
        assert sol.cost >= best * (1 - 1e-12)
        gaps.append(sol.cost / best - 1)
    assert max(gaps) < 0.05 and np.mean(gaps) < 0.02


def test_flowwise_bound_on_weighted_links():
    rng = np.random.default_rng(2)
    ft = FatTree.with_uniform_weights(4, rng)
    flows = paper_workload(ft, 25, rng)
    sol = place_replicas(ft, flows, 3, 3)
    assert flowwise_bound(ft, flows, 3) <= sol.cost * (1 + 1e-12)
