"""The paper's DP heuristics: Algo. 2 (DP-Stroll) and Algo. 3."""

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, Flows, chain_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_milp, solve_top_decomposition, top1_search
from vnfstroll.heuristics import StrollTable, dp_stroll, top_dp
from vnfstroll.workload import pod_to_pod_workload

from test_examples import fig4a_graph

VARIANTS = [
    dict(ties="first"),
    dict(ties="last"),
    dict(ties="random", rng=np.random.default_rng(0)),
    dict(rule="no-revisit"),
]


def test_two_edge_strolls_are_cheapest_detours():
    rng = np.random.default_rng(1)
    W = rng.uniform(1, 5, size=(8, 8))
    W = (W + W.T) / 2
    t = 7
    table = StrollTable(W, t)
    table.extend(2)
    for i in range(7):
        expected = min(W[i, u] + W[u, t] for u in range(7) if u != i)
        assert table.cost[2][i] == pytest.approx(expected)


def test_example2_dp_stroll_on_the_complete_graph():
    """Fig. 4(b): Algo. 2 finds the 3-edge stroll s, D, C, t of cost 6."""
    g = fig4a_graph()
    sol = dp_stroll(g, 0, 5, 2)
    assert sol.cost == pytest.approx(6)
    assert sol.info["stroll_cost"] == pytest.approx(6)
    assert [g.names[v] for v in sol.info["walk"]] == ["s", "D", "C", "t"]


@pytest.mark.parametrize("order", ["core-agg-edge", "edge-agg-core"])
def test_example3_dp_stroll(order):
    ft = FatTree(4)
    sol = dp_stroll(ft, ft.host(4), ft.host(5), 7, order=ft.switch_order(order))
    assert sol.cost == 8 and len(set(sol.placement)) == 7


@pytest.mark.parametrize("variant", VARIANTS)
def test_dp_stroll_never_beats_the_optimum(variant):
    ft = FatTree(4)
    checker = Checker(ft)
    for s, t in ft.representative_pairs().values():
        for n in range(1, 11):
            sol = dp_stroll(ft, s, t, n, **variant)
            exact = top1_search(ft, s, t, n).cost
            if np.isfinite(sol.cost):
                assert sol.cost >= exact
                assert sol.cost <= sol.info["stroll_cost"] + 1e-9  # shortcutting never costs more
                assert checker.cost(Flows.single(s, t), sol.placement) == sol.cost


def test_no_revisit_rule_traces_simple_strolls():
    ft = FatTree(8)
    for s, t in ft.representative_pairs().values():
        for n in range(1, 14):
            sol = dp_stroll(ft, s, t, n, rule="no-revisit")
            walk = sol.info["walk"]
            assert len(set(walk)) == len(walk)


def test_dp_stroll_on_weighted_links_never_beats_the_optimum():
    ft = FatTree.with_uniform_weights(4, np.random.default_rng(3))
    s, t = ft.host(1), ft.host(2)
    sol = dp_stroll(ft, s, t, 3)
    assert np.isfinite(sol.cost)
    assert sol.cost >= solve_milp(chain_instance(ft, Flows.single(s, t), 3)).cost - 1e-9


def test_algo3_with_exact_inner_and_both_orientations_is_exact():
    ft = FatTree(4)
    table = InnerTable(ft, m_max=6)
    flows = paper_workload(ft, 60, np.random.default_rng(0))
    for n in range(1, 9):
        inst = chain_instance(ft, flows, n)
        exact = solve_top_decomposition(ft, inst, table).cost
        sol = top_dp(inst, orientations="both", inner="exact", inner_table=table)
        assert sol.cost == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("orientations", ["printed", "both"])
def test_algo3_never_beats_the_optimum(orientations):
    ft = FatTree(4)
    table = InnerTable(ft, m_max=6)
    checker = Checker(ft)
    rng = np.random.default_rng(2)
    for flows in (paper_workload(ft, 60, rng), pod_to_pod_workload(ft, 60, rng, 3, 0)):
        for n in range(1, 9):
            inst = chain_instance(ft, flows, n)
            exact = solve_top_decomposition(ft, inst, table).cost
            sol = top_dp(inst, orientations=orientations)
            assert sol.cost >= exact - 1e-6
            assert sol.cost <= sol.info.get("estimate", sol.cost) + 1e-6
            assert checker.cost(flows, sol.placement) == pytest.approx(sol.cost, rel=1e-12)
            if n <= 2:
                assert sol.cost == pytest.approx(exact, rel=1e-12)


def test_pod_to_pod_workload():
    ft = FatTree(8)
    flows = pod_to_pod_workload(ft, 500, np.random.default_rng(0), 7, 0)
    assert (ft.pod[flows.src] == 7).all() and (ft.pod[flows.dst] == 0).all()
    assert (ft.layer[flows.src] == 3).all() and (ft.layer[flows.dst] == 3).all()


def test_switch_order():
    ft = FatTree(4)
    order = ft.switch_order("edge-agg-core")
    assert sorted(order.tolist()) == ft.switches.tolist()
    assert ft.describe(order[:1]) == "e" and ft.describe(order[-1:]) == "c"


def test_algo3_tie_rule_between_pairs_does_not_change_the_cost():
    """Line 6 is printed with <=, which keeps the last pair of equal a + b; keeping the first gives
    the same cost here."""
    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    flows = paper_workload(ft, 300, np.random.default_rng(4))
    for n in (3, 4, 7, 9):
        inst = chain_instance(ft, flows, n, dist)
        assert top_dp(inst, pair_ties="last").cost == pytest.approx(top_dp(inst).cost, rel=1e-12)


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
