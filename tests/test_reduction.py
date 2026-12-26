"""The heavy-page reduction (R14), one function on a fat-tree and never moving (R15), and greedy TOM when the
interval is seen first (R16), checked against the exact offline optimum."""

import itertools

import numpy as np
import pytest

from tests.helpers import concentrated_flows, hotspot_flows, instances, mean_rate, path, random_placement, small_graphs
from vnfstroll import Checker, FatTree, Flows, Graph, chain_instance, weighted_instance
from vnfstroll.bounds import two_group_interval, two_groups
from vnfstroll.exact import offline_optimum, solve_bnb
from vnfstroll.exact.constructions import core_chain
from vnfstroll.reduction import (fattree_tree_distance, fattree_tree_node, floor_cost, lift, page_instances,
                                 sequence_cost, shape, shape_table)


def test_shapes_meet_lemma_2():
    rng = np.random.default_rng(3)
    for graph in small_graphs(rng, 8):
        D = graph.distances()
        for n in range(1, 7):
            for x in range(graph.num_nodes):
                S = shape(D, x, n)
                assert S[0] == x and len(set(S)) == n
                length = sum(D[a, b] for a, b in zip(S, S[1:]))
                assert length + D[x, S[-1]] <= 2 * (n - 1)
                assert sum(D[x, v] for v in S) <= n * (n - 1) / 2


def test_shape_refuses_candidates_that_do_not_preserve_distances():
    """On a ring of 6 with one node barred, the candidates at the ends are 2 apart but 4 candidates apart."""
    graph = Graph(6, [(i, (i + 1) % 6) for i in range(6)], candidates=range(5))
    D = graph.distances(graph.candidates)[:, graph.candidates]
    with pytest.raises(ValueError, match="preserve"):
        shape(D, 0, 5)
    with pytest.raises(ValueError, match="connect"):
        shape(two_groups(3, 50), 0, 4)
    with pytest.raises(ValueError, match="more functions"):
        shape(D, 0, 6)


def test_heavy_page_sandwich_and_lift():
    """Lemma 1 (the chain optimum is at least the page optimum from the best start p^0_j and at least
    L) and the reduction theorem (lifting the page optimum costs at most its serving cost + (2 - 1/n) times its
    moving cost + 4 L + the first move), on random instances; the lifted sequence is re-costed by the
    independent checker."""
    rng = np.random.default_rng(7)
    checked = 0
    for graph in small_graphs(rng, 8):
        D = graph.distances()
        chk = Checker(graph)
        for n in (2, 3):
            shapes = shape_table(D, n)
            for _ in range(3):
                flows = hotspot_flows(D, rng, int(rng.integers(4, 9)), jump=0.4)
                epochs = instances(graph, D, flows, n)
                mu = float(rng.choice([0.05, 0.3, 1.0, 3.0])) * mean_rate(epochs)
                start = random_placement(graph.num_nodes, n, rng)
                opt, _ = offline_optimum(epochs, start, mu)
                L = floor_cost(epochs)
                pages = page_instances(epochs)
                P_best = min(offline_optimum(pages, (start[j],), n * mu)[0] for j in range(n))
                assert L <= opt + 1e-9
                assert P_best <= opt + 1e-9

                P, page_path = offline_optimum(pages, (start[0],), n * mu)
                serve_page, move_page = sequence_cost(pages, page_path, (start[0],), n * mu)
                assert serve_page + move_page == pytest.approx(P)
                chain = lift(page_path, start[0], shapes, D)
                serve, move = sequence_cost(epochs, chain, start, mu)
                first = mu * D[list(start), shapes[start[0]]].sum()
                assert serve <= serve_page + 4 * L + 1e-9
                assert serve + move <= serve_page + (2 - 1 / n) * move_page + 4 * L + first + 1e-9
                assert serve + move >= opt - 1e-9

                total, previous = 0.0, list(start)
                for f, p in zip(flows, chain):
                    total += chk.cost(f, p, previous=previous, mu=mu)
                    previous = list(p)
                assert total == pytest.approx(serve + move)
                checked += 1
    assert checked >= 60


def test_lifted_anchor_jumps_at_distance_n():
    D = path(10).distances()
    assert [p[0] for p in lift([(2,), (3,), (5,), (6,)], 0, shape_table(D, 3), D)] == [0, 3, 3, 6]


def test_pages_and_floor_of_a_weighted_chain():
    inst = weighted_instance(path(6), Flows.single(1, 4, 2.0), 3, [1.0, 0.5, 2.0, 3.0])
    page, = page_instances([inst])
    assert [page.cost((v,)) for v in range(6)] == pytest.approx(inst.A + inst.B)
    assert floor_cost([inst, inst]) == 2 * (3 - 1) * 2.0


def test_orientation_defeats_any_page_that_stays():
    """Where the reduction is loose: sources at a and destinations at b, n - 1 hops apart on a path,
    swapped every tau intervals. Every fixed placement pays at least 2 Lambda (n - 1) per interval on
    average over the two phases, while the optimum flips the chain and pays about Lambda (n - 1). The
    heavy page sees the same cost on the whole segment a..b, so the lifted page optimum never moves."""
    for n in (2, 3, 4):
        N = n + 4
        graph = path(N)
        D = graph.distances()
        a, b = 2, 2 + n - 1
        phase = [chain_instance(graph, Flows.single(a, b), n, D), chain_instance(graph, Flows.single(b, a), n, D)]
        P = np.array(list(itertools.permutations(range(N), n)))
        fixed = np.array([phase[0].cost(p) + phase[1].cost(p) for p in P]) / 2
        assert fixed.min() >= 2 * (n - 1) - 1e-9

        tau, phases, mu = 25, 6, 0.05
        epochs = [phase[i % 2] for i in range(phases) for _ in range(tau)]
        start = tuple(range(a, b + 1))
        opt, _ = offline_optimum(epochs, start, mu)
        flip = mu * sum(abs(2 * j - (n - 1)) for j in range(n))
        assert opt <= len(epochs) * (n - 1) + phases * flip + 1e-9

        pages = page_instances(epochs)
        _, page_path = offline_optimum(pages, (a,), n * mu)
        chain = lift(page_path, a, shape_table(D, n), D)
        cost = sum(sequence_cost(epochs, chain, start, mu))
        assert len(set(chain)) == 1
        assert cost >= 1.9 * opt


@pytest.mark.parametrize("k", [4, 6, 8])
def test_fattree_switches_look_like_a_three_level_tree(k):
    """n = 1 on fat-trees: (i) hosts see every switch at its tree distance (plus the host's own link),
    (ii) moving between switches costs at least the tree distance, and (iii) from every switch the
    nearest switch of any tree node is at the tree distance. So page migration on the fat-tree is page
    migration on the tree, cost for cost."""
    ft = FatTree(k)
    sw = ft.switches
    D = ft.distances(sw)
    node = np.array([fattree_tree_node(ft, int(v)) for v in sw])
    nodes = sorted(set(node.tolist()))
    T = np.array([[fattree_tree_distance(ft, a, b) for b in nodes] for a in nodes])
    pos = {x: i for i, x in enumerate(nodes)}
    tree = T[np.ix_([pos[x] for x in node], [pos[x] for x in node])]
    assert (D[:, sw] >= tree).all()
    for u in sw:
        for x in nodes:
            members = sw[node == x]
            assert D[u, members].min() == T[pos[node[u]], pos[x]]
    for h in ft.hosts:
        e = int(ft.rack[h])
        hops = ft.hop_distances(int(h))
        assert all(hops[v] == 1 + T[pos[node[e]], pos[node[v]]] for v in sw)


@pytest.mark.parametrize("k", [4, 6])
def test_costs_behind_never_moving_on_a_fat_tree(k):
    """A chain of unit hops between core switches (odd n) costs exactly n + 5 per unit of traffic, one that starts
    at an aggregation switch and goes on along a core chain (even n) at most n + 6, and every chain at least n + 1
    (n + 2 for even n, as a walk between hosts has even length): so never moving from it is within
    (n + 5) / (n + 1) or (n + 6) / (n + 2) of the optimum. The core's cost 6 for n = 1 is 2 on the hosts' links and
    4 on the tree, which turns a ratio of 3 on the tree into (2 + 3 * 4) / (2 + 4) = 7/3 on the fat-tree."""
    ft, rng = FatTree(k), np.random.default_rng(15)
    dist = ft.distances(ft.candidates)
    for n in range(1, 8):
        chain = (core_chain(ft, n, list(range(k))) if n % 2 else
                 [ft.agg_id(0, 0), *core_chain(ft, n - 1, list(range(1, k)))])
        for _ in range(4):
            inst = chain_instance(ft, concentrated_flows(ft, rng, 20), n, dist)
            cost = inst.cost(chain) / inst.total_rate
            assert cost == pytest.approx(n + 5) if n % 2 else cost <= n + 6 + 1e-9
            assert solve_bnb(inst).cost / inst.total_rate >= n + 1 + (n % 2 == 0) - 1e-9


def test_greedy_tom_is_not_competitive_when_seeing_first():
    """R16: per-interval exact TOM (Eq. 8 with the interval's own traffic) stays put when a move costs more than
    one interval saves (n rho > 2 here), so with all traffic in the other group it pays Lambda (2 d + n - 1) per
    interval for ever, against about Lambda n for the optimum."""
    n, lam, rho, T = 3, 1.0, 1.0, 100
    mu, start = rho * lam, tuple(range(3))
    P = np.array(list(itertools.permutations(range(2 * n), n)))
    for d in (20, 50, 200):
        D = two_groups(n, d)
        inst = two_group_interval(D, n, 1, lam)
        costs, current, total = np.array([inst.cost(p) for p in P]), start, 0.0
        for _ in range(T):
            moves = mu * D[list(current), P].sum(axis=1)
            new = int(np.argmin(moves + costs))
            total, current = total + moves[new] + costs[new], tuple(P[new])
        assert total == pytest.approx(T * lam * (2 * d + n - 1))
        opt, _ = offline_optimum([inst] * T, start, mu)
        assert opt <= n * mu * d + T * lam * n + 1e-9
        assert total / opt >= (2 * d + n - 1) / (n + n * rho * d / T)
