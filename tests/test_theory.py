"""The constructions and bounds of the theory note (Theorems 1-3), checked with the independent checker and the exact solvers."""

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, Flows, chain_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_top_decomposition, top1_lower_bound, top_spread_cost
from vnfstroll.exact.constructions import (
    concentration,
    core_chain,
    max_core_chain,
    odd_candidates,
    odd_lower_bound,
    spread_placement,
    top1_construction,
)
from vnfstroll.workload import FACEBOOK_LOCALITY, PAPER_LOCALITY, Locality, locality_workload, pod_to_pod_workload


@pytest.mark.parametrize("k", [8, 10, 12, 16])
def test_top1_construction_meets_bound(k):
    """Theorem 1: for k >= 8 and n <= 2k - 1 the lower bound is attained."""
    ft = FatTree(k)
    chk = Checker(ft)
    rng = np.random.default_rng(k)
    pairs = list(ft.representative_pairs().values())
    pairs += [tuple(int(x) for x in rng.choice(ft.hosts, 2, replace=False)) for _ in range(5)]
    for s, t in pairs:
        for n in range(1, 2 * k):
            placement = top1_construction(ft, s, t, n)
            assert chk.cost(Flows.single(s, t), placement) == top1_lower_bound(ft.pair_type(s, t), n)


@pytest.mark.parametrize("k", [4, 8, 12])
def test_core_chain_is_a_path_of_every_odd_length(k):
    ft = FatTree(k)
    adjacent = {(int(u), int(v)) for u, v in ft.links} | {(int(v), int(u)) for u, v in ft.links}
    for m in range(1, max_core_chain(k) + 1, 2):
        path = core_chain(ft, m, list(range(ft.k)))
        assert len(path) == m == len(set(path))
        assert ft.layer[path[0]] == ft.layer[path[-1]] == 0
        assert all((a, b) in adjacent for a, b in zip(path, path[1:]))


@pytest.fixture(scope="module")
def k8():
    ft = FatTree(8)
    return ft, Checker(ft), ft.distances(ft.candidates), InnerTable(ft, m_max=11)


def test_spread_placement_is_optimal(k8):
    """Theorem 2: with every pod share at most 1/2 the closed form is the optimum."""
    ft, chk, dist, table = k8
    for seed in range(3):
        flows = paper_workload(ft, 400, np.random.default_rng(seed))
        for n in range(1, 14):
            cost = chk.cost(flows, spread_placement(ft, flows, n)) / flows.total_rate
            opt = solve_top_decomposition(ft, chain_instance(ft, flows, n, dist), table).cost / flows.total_rate
            assert cost == pytest.approx(top_spread_cost(ft, flows, n), rel=1e-12)
            assert cost == pytest.approx(opt, rel=1e-12)


def _concentrated(ft, rng, i):
    if i % 7 == 0:
        return pod_to_pod_workload(ft, 300, rng, 0, 3)
    loc = [PAPER_LOCALITY, FACEBOOK_LOCALITY["all"], FACEBOOK_LOCALITY["database"], Locality(cross_pod=1.0)][i % 4]
    scope = ["pod", "rack", "datacenter"][i % 3]
    return locality_workload(ft, 300, rng, loc, scope=scope, scope_share=rng.uniform(0.3, 1.0))


def test_odd_n_bound_and_condition(k8):
    """Theorem 3: the lower bound holds, the optimum beats n + 5 exactly when the condition holds, and
    without a rack term the proof's placements are optimal."""
    ft, chk, dist, table = k8
    rng = np.random.default_rng(11)
    for i in range(30):
        flows = _concentrated(ft, rng, i)
        c = concentration(ft, flows)
        condition = c["sigma_src"] + c["sigma_dst"] > 1 or c["rho_src"] > 1 or c["rho_dst"] > 1
        no_rack_term = c["rho_src"] <= 1 and c["rho_dst"] <= 1
        for n in (3, 5, 9, 13):
            opt = solve_top_decomposition(ft, chain_instance(ft, flows, n, dist), table).cost / flows.total_rate
            assert opt >= odd_lower_bound(ft, flows, n) - 1e-9
            assert (opt < n + 5 - 1e-9) == condition
            best = min(chk.cost(flows, p) for p in odd_candidates(ft, flows, n).values()) / flows.total_rate
            assert best >= opt - 1e-9
            if no_rack_term:
                assert best == pytest.approx(odd_lower_bound(ft, flows, n), rel=1e-9)
                assert best == pytest.approx(opt, rel=1e-9)
