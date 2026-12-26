"""Theorem 4 (one page), Theorem 5 (two pages) and Proposition 5k (several) of ``vnfstroll/bounds.py``: every step
of the proofs against the exact offline optimum, and the profiles on which the bounds must grow."""

import itertools

import numpy as np
import pytest

from tests.helpers import hotspot_flows, instances, mean_rate, path, random_placement, small_graphs
from vnfstroll import Flows, Graph, chain_instance, weighted_instance
from vnfstroll.bounds import (best_split, heavy_interior, lift_constants, lift_ratio, lift_shares, multi_split_bound,
                              multi_split_constants, multi_split_theta, page_lift_bound, page_theta, phase_constants,
                              split_constants, split_lift_bound, split_shares, split_theta)
from vnfstroll.exact import offline_optimum
from vnfstroll.online import MultiSplitLift, PageLift, SplitLift, move_cost, run
from vnfstroll.reduction import (multi_split_place, path_shape, path_shape_table, shape, shape_table, split_blocks,
                                 split_offsets, split_table)

ONE_PAGE = {
    "retrieval": ((0.5, 20.0, 5.5, 1.5), (15.0, 1.0, 1.0)),
    "expand-contract": ((0.5, 4.0, 4.0, 1.0), (1.0, 2.0, 1.0)),
    "two heavy": ((1.0, 3.0, 1.5), (1.0, 4.0)),
    "heavy, light hop": ((1.0, 8.0, 0.5, 1.0), (1.0, 1.0, 1.0)),      # not a heavy interior: R = 2
    "light hop": ((1.0, 0.3, 1.0), (1.0, 1.0)),                       # R = 1 / 0.3
}
TWO_PAGES = {
    "heavy, light middle, n = 4": ((1.0, 8.0, 0.1, 8.0, 1.0), (1.0, 1.0, 1.0, 1.0)),
    "heavy, light hop, n = 3": ((1.0, 8.0, 0.05, 1.0), (1.0, 2.0, 1.0)),
    "retrieval, light rerank": ((0.4, 16.0, 0.3, 1.2), (15.0, 1.0, 1.0)),
    "light hop": ((1.0, 0.3, 1.0), (1.0, 1.0)),
    "uniform": ((1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
}


def _case(graph, dist, w, rng, T=30):
    """Intervals of a chain with profile w, each with G_t = the sum over its flows of rate * c(s, t)."""
    flows = hotspot_flows(dist, rng, T)
    return instances(graph, dist, flows, len(w) - 1, w), [float(f.rate @ dist[f.src, f.dst]) for f in flows]


def _travel(D, stops):
    return float(sum(D[a, b] for a, b in zip(stops, stops[1:])))


def _optimum(intervals, start, mu):
    """The offline optimum, its placements and its serving cost."""
    value, best = offline_optimum(intervals, start, mu)
    return value, best, sum(inst.cost(o) for inst, o in zip(intervals, best))


def test_theorem_4_steps():
    """Lemma 1w for any profile, the page's phase bound against the page that follows each of OPT's functions, the
    serving and moving bounds of the lift, and the total, with breadth-first shapes and with paths of unit hops."""
    rng = np.random.default_rng(44)
    checked, moved = 0, 0
    for graph in small_graphs(rng, 2):
        dist, m = graph.distances(), graph.num_nodes
        for w, nu in ONE_PAGE.values():
            w, n, r = np.array(w), len(nu), lift_shares(w)
            assert heavy_interior(w) == bool(np.all(r == 1.0))
            intervals, _ = _case(graph, dist, w, rng)
            D, W = intervals[0].D, w[1:n].sum()
            for inst in intervals[:5]:
                p = np.array(random_placement(m, n, rng))
                assert np.all(inst.cost(p) >= r * (inst.A[p] + inst.B[p]) - 1e-9)
                assert inst.cost(p) >= inst.total_rate * W - 1e-9
            tables = shape_table(dist, n), path_shape_table(dist, n)
            for (rho, beta), shapes in itertools.product(((0.3, 2 ** -0.5), (2.0, 1.0), (1.0, 0.5)), tables):
                mu = rho * mean_rate(intervals) * np.array(nu) / np.mean(nu)
                M, c = float(mu.sum()), lift_constants(w, mu, shapes, D)
                theta = page_theta(w, mu, beta, c["ell"])
                kappa = 1 + max(inst.total_rate for inst in intervals) / theta
                a, b = phase_constants(beta, kappa, zeta=0.0)
                x0 = int(rng.integers(m))
                start = tuple(shapes[x0].tolist())
                policy = PageLift(start, mu, D, n, shapes=shapes, theta=theta)
                placed, serve, move = run(policy, intervals)
                page = [x0] * (policy.phases[0][1] + 1 if policy.phases else len(intervals))       # where the page is
                for (_, last, _), x, (_, until, _) in zip(policy.phases, policy.pages,
                                                          policy.phases[1:] + [(0, len(intervals) - 1, 0)]):
                    page += [x] * (until - last)
                served, travelled = 0.0, M * _travel(D, page)
                for inst, p, x in zip(intervals, placed, page):
                    assert D[x, p[0]] <= n - 1
                    offset = (w[0] * (n - 1) + w[n] * (n - 1 + D[p[0], p[-1]])
                              + sum(w[h] * D[p[h - 1], p[h]] for h in range(1, n)))
                    assert offset <= c["omega"] * W + 1e-9
                    assert inst.cost(p) <= inst.A[x] + inst.B[x] + inst.total_rate * offset + 1e-7
                    served += inst.A[x] + inst.B[x]
                assert move <= c["ell"] * travelled + 1e-7
                opt, best, opt_serve = _optimum(intervals, start, mu)
                followed = np.array([sum(inst.A[o[j]] + inst.B[o[j]] for inst, o in zip(intervals, best))
                                     for j in range(n)])
                for j in range(n):
                    distance = D[x0, start[j]] + _travel(D, [start[j]] + [o[j] for o in best])
                    assert served + c["ell"] * travelled <= a * followed[j] + c["ell"] * b * M * distance + 1e-7
                R = lift_ratio(w, mu)
                assert float(mu @ followed) / M <= R * opt_serve + 1e-7
                ratio = page_lift_bound(w, mu, shapes, D, beta, kappa)
                assert ratio == pytest.approx(max(a * R + c["omega"], c["ell"] * b))
                assert serve + move <= ratio * opt + c["ell"] * b * M * float(D[x0, list(start)].max()) + 1e-7
                checked += 1
                moved += move > 0
    assert checked >= 100 and moved >= 40


def test_theorem_5_steps():
    """The chains of the table, the serving bound per interval with the anchors' lag, the moving bound, each page's
    phase bound against the page that follows each of OPT's functions on its side, the followers and the total."""
    rng = np.random.default_rng(55)
    checked, moved = 0, 0
    for graph in small_graphs(rng, 2):
        dist, m = graph.distances(), graph.num_nodes
        for w, nu in TWO_PAGES.values():
            w, n = np.array(w), len(nu)
            if n == 4 and m > 9:
                continue
            intervals, G = _case(graph, dist, w, rng)
            D, W = intervals[0].D, w[1:n].sum()
            for rho, beta in ((0.3, 2 ** -0.5), (2.0, 1.0), (1.0, 0.5)):
                mu = rho * mean_rate(intervals) * np.array(nu) / np.mean(nu)
                found = best_split(w, mu, D)
                h, table = found["h"], found["table"]
                assert all(len(set(p)) == n for p in table.reshape(-1, n).tolist())
                for tau in {found["tau"], (h, n - h)}:
                    c = split_constants(w, mu, h, table, D, tau)
                    theta = split_theta(w, mu, h, beta, (c["ell_L"], c["ell_R"]))
                    kappa = tuple(1 + max(inst.total_rate for inst in intervals) / t for t in theta)
                    y0 = tuple(int(v) for v in rng.integers(m, size=2))
                    start = tuple(table[y0].tolist())
                    policy = SplitLift(start, mu, D, n, table, h, theta, tau, pages=y0)
                    placed, serve, move = run(policy, intervals)
                    for inst, p, g, (z, y) in zip(intervals, placed, G, policy.trace):
                        assert p == tuple(table[y].tolist())
                        assert D[y[0], z[0]] <= tau[0] - 1 and D[y[1], z[1]] <= tau[1] - 1
                        offset = (float(split_offsets(w, h, D, np.array(p), *y))
                                  + c["cL"] * w[0] * D[y[0], z[0]] + c["cR"] * w[n] * D[y[1], z[1]])
                        assert offset <= c["omega"] * W + 1e-7
                        pages = c["cL"] * inst.A[z[0]] + c["cR"] * inst.B[z[1]]
                        assert inst.cost(p) <= pages + w[h] * g + inst.total_rate * offset + 1e-7
                    opt, best, _ = _optimum(intervals, start, mu)
                    assert all(w[h] * g <= c["g"] * inst.cost(o) + 1e-7 for inst, o, g in zip(intervals, best, G))
                    first = [inst.A[o[0]] + inst.total_rate * sum(w[i] * D[o[i - 1], o[i]] for i in range(1, h))
                             for inst, o in zip(intervals, best)]
                    second = [inst.B[o[-1]] + inst.total_rate * sum(w[i] * D[o[i - 1], o[i]] for i in range(h + 1, n))
                              for inst, o in zip(intervals, best)]
                    assert all(x + y <= inst.cost(o) + 1e-9 for x, y, inst, o in zip(first, second, intervals, best))
                    travelled, const = 0.0, 0.0
                    for side, js, M, scale, ell, R, share, part in (
                            (0, range(h), c["M_L"], c["cL"], c["ell_L"], c["R_L"], split_shares(w, h)[0], first),
                            (1, range(h, n), c["M_R"], c["cR"], c["ell_R"], c["R_R"], split_shares(w, h)[1], second)):
                        a, b = phase_constants(beta, kappa[side], zeta=0.0)
                        own = [scale * (inst.B if side else inst.A) for inst in intervals]
                        stops = [z[side] for z, _ in policy.trace]
                        served, travel = sum(F[x] for F, x in zip(own, stops)), M * _travel(D, stops)
                        followed = 0.0
                        for j, r in zip(js, share):
                            assert all((inst.B if side else inst.A)[o[j]] <= x / r + 1e-7
                                       for inst, o, x in zip(intervals, best, part))
                            cost = sum(F[o[j]] for F, o in zip(own, best))
                            distance = D[y0[side], start[j]] + _travel(D, [start[j]] + [o[j] for o in best])
                            assert served + ell * travel <= a * cost + ell * b * M * distance + 1e-7
                            followed += mu[j] / M * cost
                        assert followed <= scale * R * sum(part) + 1e-7
                        travelled += ell * travel
                        const += ell * b * M * float(D[y0[side], [start[j] for j in js]].max())
                    assert move <= travelled + 1e-7
                    ratio = split_lift_bound(w, mu, h, table, D, beta, kappa, tau)
                    assert serve + move <= ratio * opt + const + 1e-7
                    checked += 1
                    moved += move > 0
    assert checked >= 60 and moved >= 30


@pytest.mark.parametrize("w, splits", [
    ((1.0, 4.0, 0.05, 0.05, 1.0), (2, 3)),
    ((1.0, 0.1, 0.2, 0.1, 1.0), (1, 2, 3)),
    ((1.0, 0.05, 0.5, 0.05, 1.0), (1, 3)),
])
def test_proposition_5k_steps(w, splits):
    """The serving bound per interval, the moving bound, each page's phase bound against the page that follows each of
    OPT's functions in its block, the followers' serving bounds and the total, for two and three light hops."""
    rng = np.random.default_rng(23)
    w, n = np.array(w), len(w) - 1
    checked, moved = 0, 0
    for graph in small_graphs(rng, 4):
        dist, m = graph.distances(), graph.num_nodes
        if m > 9:
            continue
        intervals, G = _case(graph, dist, w, rng)
        D, W = intervals[0].D, w[1:n].sum()
        for rho, beta in ((0.3, 0.7), (1.5, 1.0)):
            mu = rho * mean_rate(intervals) * np.array([1.0, 2.0, 0.5, 1.0])
            for tau in ((n,) * (len(splits) + 1), (2,) * (len(splits) + 1)):
                c = multi_split_constants(w, mu, splits, tau)
                theta = multi_split_theta(w, mu, splits, beta, c["ell"])
                kappa = [1 + max(inst.total_rate for inst in intervals) / t for t in theta]
                y0 = tuple(int(v) for v in rng.integers(m, size=len(theta)))
                start = multi_split_place(D, w, splits, mu, y0)
                policy = MultiSplitLift(start, mu, D, n, w, splits, theta, tau, pages=y0)
                placed, serve, move = run(policy, intervals)
                own = [policy.page_costs(inst) for inst in intervals]
                inner = sum(w[h] for h in splits[1:-1])
                for inst, p, g, F, (z, y) in zip(intervals, placed, G, own, policy.trace):
                    assert len(set(p)) == n and all(D[a, b] <= t - 1 for a, b, t in zip(y, z, tau))
                    pages = sum(cost[x] for cost, x in zip(F, z))
                    assert inst.cost(p) <= pages + inner * g + inst.total_rate * c["omega"] * W + 1e-7
                opt, best, opt_serve = _optimum(intervals, start, mu)
                assert all(inner * g <= c["g"] * inst.cost(o) + 1e-7 for inst, o, g in zip(intervals, best, G))
                travelled, const, followed = 0.0, 0.0, []
                for r, block in enumerate(c["blocks"]):
                    a, b = phase_constants(beta, kappa[r], zeta=0.0)
                    M, ell, stops = c["M"][r], c["ell"][r], [z[r] for z, _ in policy.trace]
                    served, travel = sum(F[r][x] for F, x in zip(own, stops)), M * _travel(D, stops)
                    cost = np.array([sum(F[r][o[j]] for F, o in zip(own, best)) for j in block])
                    for j, x in zip(block, cost):
                        distance = D[y0[r], start[j]] + _travel(D, [start[j]] + [o[j] for o in best])
                        assert served + ell * travel <= a * x + ell * b * M * distance + 1e-7
                    followed.append(float(mu[block] @ cost) / M)
                    assert followed[-1] <= c["R"][r] * opt_serve + 1e-7
                    travelled += ell * travel
                    const += ell * b * M * float(D[y0[r], [start[j] for j in block]].max())
                assert followed[0] / c["R"][0] + followed[-1] / c["R"][-1] <= opt_serve + 1e-7
                assert move <= travelled + 1e-7
                assert serve + move <= multi_split_bound(w, mu, splits, beta, kappa, tau) * opt + const + 1e-7
                checked += 1
                moved += move > 0
    assert checked >= 12 and moved >= 6


def test_two_light_hops_need_two_splits():
    """With two hops of weight eps between heavy pairs, Proposition 5k's bound stays put as eps -> 0 while one split
    leaves the other light hop inside a group, which costs a factor 1 / eps."""
    D, bounds = path(12).distances(), []
    for eps in (0.1, 0.01, 0.001):
        w = [1.0, 16.0, eps, 16.0, eps, 16.0, 1.0]
        bounds.append((multi_split_bound(w, 1.0, (2, 4), 0.7), best_split(w, 1.0, D)["bound"]))
    several, one = zip(*bounds)
    assert max(several) < 1.02 * min(several) < 40
    assert one[1] > 5 * one[0] and one[2] > 9 * one[1] and one[1] > 3 * several[1]


def test_where_the_lifts_lose_their_constants():
    """The conditions of Theorem 5 and Proposition 5k are needed: a heavy end beside a group of one function, and
    an inner light hop far heavier than the lightest weight. The first is shown by a run as well."""
    D, start = path(9).distances(), (0, 1, 2)
    flows = [Flows.single(4, 4)] * 400
    ratios, bounds = [], []
    for end in (10.0, 100.0):
        w, mu = np.array([end, 0.01, 1.0, 1.0]), np.full(3, 1.0)
        c = split_constants(w, mu, 1, split_table(D, w, 1, mu), D)
        bounds.append(split_lift_bound(w, mu, 1, split_table(D, w, 1, mu), D, 1.0, 1.0))
        intervals = instances(path(9), D, flows, 3, w)
        # the two pages meet at node 4; the first function keeps no path, so it is pushed off the traffic's node
        policy = SplitLift(start, mu, D, 3, split_table(D, w, 1, mu), 1,
                           split_theta(w, mu, 1, 1.0, (c["ell_L"], c["ell_R"])))
        _, serve, move = run(policy, intervals)
        ratios.append((serve + move) / offline_optimum(intervals, start, mu)[0])
    assert bounds[1] > 5 * bounds[0] and ratios[1] > 5 * ratios[0] > 10
    inner = [multi_split_constants([1.0, 1e-3, x, 1e-3, 1.0], 1.0, (1, 2, 3))["g"] for x in (1e-3, 1e-1)]
    assert inner == pytest.approx([1.0, 100.0])


def test_split_blocks():
    splits, blocks, weights = split_blocks([1.0, 0.2, 5.0, 0.3, 2.0], (3, 1))
    assert splits == (1, 3) and blocks == [[0], [1, 2], [3]]
    assert weights == [(1.2, 0.0), (0.2, 0.3), (0.0, 2.3)]
    for wrong in ((), (0,), (4,), (2, 2)):
        with pytest.raises(ValueError):
            split_blocks([1.0, 0.2, 5.0, 0.3, 2.0], wrong)


def test_split_lift_default_pages_are_the_ends_of_the_start():
    D, w = path(9).distances(), np.array([1.0, 0.1, 1.0])
    policy = SplitLift((2, 6), 1.0, D, 2, split_table(D, w, 1), 1, (5.0, 5.0))
    assert policy.pages == [2, 6] and policy.tau == (1, 1)
    assert move_cost(1.0, D, policy.chain((2, 6)), (2, 6)) == 0.0


def test_path_shape_is_a_path_of_unit_hops_whenever_there_is_one():
    """0-2-1-3 is found only after backing out of 0-1-2 and 0-1-3; a star has no path of 4 nodes, so its shape is
    used."""
    D = Graph(4, [(0, 1), (0, 2), (1, 2), (1, 3)]).distances()
    assert path_shape(D, 0, 4) == [0, 2, 1, 3]
    star = Graph(5, [(0, i) for i in range(1, 5)]).distances()
    assert path_shape(star, 1, 4) == shape(star, 1, 4) and len(set(path_shape(star, 1, 4))) == 4


@pytest.mark.parametrize("mu", [(3.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 3.0)])
def test_split_table_pushes_the_cheaper_group_to_its_best_free_nodes(mu):
    """The group that costs more to move sits on its path; the other has the least nu among all placements on free
    nodes within n - 1 of its anchor (by enumeration)."""
    D, w, left = path(7).distances(), np.array([1.0, 2.0, 0.3, 2.0, 1.5]), mu[0] > 1
    table, paths = split_table(D, w, 2, mu), path_shape_table(D, 2)
    keep, push = (slice(0, 2), slice(2, 4)) if left else (slice(2, 4), slice(0, 2))
    for a, b in itertools.product(range(7), repeat=2):
        p, anchor, kept = table[a, b], b if left else a, paths[a] if left else paths[b][::-1]
        assert p[keep].tolist() == kept.tolist()
        free = [v for v in range(7) if v not in kept and D[anchor, v] <= 3]
        costs = {}
        for q in itertools.permutations(free, 2):
            x = p.copy()
            x[push] = q
            costs[q] = float(split_offsets(w, 2, D, x, a, b))
        assert costs[tuple(p[push].tolist())] <= min(costs.values()) + 1e-4


def test_the_heaviest_block_keeps_its_path():
    """All anchors on node 3: whichever block costs most to move is placed first; the last block ends at its anchor."""
    D, w = path(8).distances(), [1.0, 0.1, 1.0, 0.1, 1.0, 1.0]
    for mu, block, nodes in (((9, 1, 1, 1, 1), slice(0, 1), [3]), ((1, 5, 5, 1, 1), slice(1, 3), path_shape(D, 3, 2)),
                             ((1, 1, 1, 5, 5), slice(3, 5), path_shape(D, 3, 2)[::-1])):
        p = multi_split_place(D, w, (1, 3), mu, (3, 3, 3))
        assert list(p[block]) == nodes and len(set(p)) == 5


def test_split_lift_pages_follow_their_own_traffic():
    """The left page follows the entry traffic with a phase every interval, the right one the exit traffic with a phase
    every three; finished phases are forgotten; the anchors wait until their pages are tau = (3, 2) away."""
    graph, seen = path(12), []
    D = graph.distances()
    split = SplitLift((4, 5), 1.0, D, 2, split_table(D, np.ones(3), 1), 1, (1.0, 3.0), (3, 2), pages=(4, 5))
    for s, t in ((6, 11), (7, 11), (7, 11), (0, 1), (0, 1), (0, 1)):
        split.observe(chain_instance(graph, Flows.single(s, t), 2))
        seen.append((tuple(split.pages), tuple(split.anchors)))
    assert seen == [((6, 5), (4, 5)), ((7, 5), (7, 5)), ((7, 11), (7, 11)), ((0, 11), (0, 11)), ((0, 11), (0, 11)),
                    ((0, 1), (0, 1))]


def test_multi_split_lift_defaults_and_page_costs():
    """Pages start at the blocks' first functions (the last block's: its last) with thresholds n, and pay the entry and
    exit weights of their own block."""
    graph, w = path(8), [1.0, 0.2, 0.3, 4.0, 2.0]
    D = graph.distances()
    policy = MultiSplitLift((3, 4, 5, 6), 1.0, D, 4, w, (1, 2), (9.0, 9.0, 9.0))
    assert policy.pages == [3, 4, 6] and policy.tau == (4, 4, 4)
    costs = policy.page_costs(weighted_instance(graph, Flows.single(0, 7, 2.0), 4, w))
    for cost, expected in zip(costs, (1.2 * D[0], 0.2 * D[0] + 0.3 * D[7], 2.3 * D[7])):
        assert cost == pytest.approx(2.0 * expected)
