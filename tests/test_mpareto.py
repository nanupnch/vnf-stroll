"""The paper's heuristic for TOM: Algo. 5 (mPareto)."""

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, Flows, chain_instance, paper_workload
from vnfstroll.exact import solve_milp
from vnfstroll.workload import pod_to_pod_workload


def test_pod_to_pod_workload():
    ft = FatTree(8)
    flows = pod_to_pod_workload(ft, 500, np.random.default_rng(0), 7, 0)
    assert (ft.pod[flows.src] == 7).all() and (ft.pod[flows.dst] == 0).all()
    assert (ft.layer[flows.src] == 3).all() and (ft.layer[flows.dst] == 3).all()


def test_mpareto_on_the_papers_example_and_against_exact_tom():
    """Algo. 5 on Example 1 (410 -> 1004 -> 416), and never below the exact TOM optimum."""
    from vnfstroll import migration_instance, paper_rates
    from vnfstroll.exact import solve_bnb
    from vnfstroll.heuristics import mpareto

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
    for trial in range(12):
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
