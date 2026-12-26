"""The paper's heuristic for TOM: Algo. 5 (mPareto)."""

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, Flows, Graph, chain_instance, migration_instance, paper_workload
from vnfstroll.exact import solve_bnb, solve_milp
from vnfstroll.heuristics import mpareto


def test_mpareto_on_the_papers_example_and_against_exact_tom():
    """Algo. 5 on Example 1 (410 -> 1004 -> 416), and never below the exact TOM optimum."""
    ft = FatTree(2)
    h1, h2 = ft.host(1), ft.host(2)
    flows = Flows([h1, h2], [h1, h2], [100, 1])
    current = solve_milp(chain_instance(ft, flows, 2)).placement
    later = flows.with_rates([1, 100])
    target = solve_milp(chain_instance(ft, later, 2)).placement
    sol = mpareto(ft, migration_instance(ft, later, current, mu=1.0), current, target)
    assert sol.cost == pytest.approx(416)

    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    rng = np.random.default_rng(0)
    for _ in range(12):
        flows = paper_workload(ft, 200, rng, source_pods=[int(rng.integers(8))])
        n = int(rng.integers(3, 8))
        current = solve_bnb(chain_instance(ft, flows, n, dist)).placement
        later = paper_workload(ft, 200, rng, source_pods=[int(rng.integers(8))])
        target = solve_bnb(chain_instance(ft, later, n, dist)).placement
        mu = float(rng.choice([1e3, 1e5, 1e6]))
        inst = migration_instance(ft, later, current, mu, dist)
        sol = mpareto(ft, inst, current, target)
        assert len(set(sol.placement)) == n
        assert Checker(ft).cost(later, sol.placement, previous=current, mu=mu) == pytest.approx(sol.cost, rel=1e-9)
        assert sol.cost >= solve_bnb(inst).cost * (1 - 1e-12)
        assert sol.cost <= inst.cost(inst.index_of(current)) * (1 + 1e-12)  # staying put is a frontier


def test_mpareto_skips_frontiers_through_non_candidate_nodes():
    # Shortest path from 0 to 2 goes through non-candidate 1; candidate path is 0-3-4-2.
    g = Graph(5, [(0, 1), (1, 2), (0, 3), (3, 4), (4, 2)], candidates=[0, 2, 3, 4])
    flows = Flows.single(1, 1, 10.0)
    inst = migration_instance(g, flows, (0, 3), mu=1.0)
    sol = mpareto(g, inst, (0, 3), (2, 4))
    assert len(set(sol.placement)) == 2
    assert set(sol.placement).issubset(set(g.candidates.tolist()))
    assert sol.info["skipped"] >= 1
