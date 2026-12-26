"""Online chain migration when the placement is fixed before the interval's traffic is seen (model (a)):
Theorem 1's lower bound, every step of Theorems 2 and 2b for Eq. 1 against the exact offline optimum
(``vnfstroll/bounds.py``), and the behaviour of each policy of ``vnfstroll/online.py``."""

import numpy as np
import pytest

from tests.helpers import (check_theorem_2, groups_apart, instances, intervals_on, mean_rate, mesh, path,
                           random_placement, ring, small_graphs, traffic_at)
from vnfstroll import Flows, Graph, chain_instance, weighted_instance
from vnfstroll.bounds import (against_two_groups, best_beta, lower_bound_ratio, phase_constants, two_group_interval,
                              two_groups, weighted_constants, weighted_theta)
from vnfstroll.exact import offline_optimum, solve_brute_force
from vnfstroll.online import (Guarded, Lazy, NeverMove, Nom, PageLift, PhaseTom, ShapePhase, TomLast, adjacency,
                              best_placement, run)
from vnfstroll.reduction import sequence_cost, shape_table


def _policies(start, mu, D, n):
    yield NeverMove(start, mu, D, n)
    yield TomLast(start, mu, D, n)
    yield Lazy(start, mu, D, n)
    yield Lazy(start, mu, D, n, 2.0)
    yield Nom(start, mu, D, n)
    for beta in (0.5, 1.0, 2.0):
        yield PhaseTom(start, mu, D, n, beta)
    yield ShapePhase(start, mu, D, n, 1.0)
    yield PageLift(start, mu, D, n, 1.0)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_two_group_adversary(n):
    """Theorem 1, step by step: the policy pays at least b + u every interval and n mu d per completed switch;
    staying in either group or following every switch costs what the proof says; so the ratio is at
    least the proof's expression for these N and R."""
    lam, T = 1.0, 80
    for d, rho in ((30, 0.1), (30, 1.0), (100, 3.0)):
        D = two_groups(n, d)
        mu = rho * lam
        b, u, u2 = (n, 2 * (d - 1), 2 * d - 1) if n >= 2 else (0.0, 2.0 * d, 2.0 * d)
        start = tuple(range(n))
        for policy in _policies(start, mu, D, n):
            out = against_two_groups(policy, n, lam, T)
            N, R = T, out["runs"]
            assert out["serve"] >= N * (b + u) * lam - 1e-9
            assert out["move"] >= out["completed"] * n * mu * d - 1e-9
            assert out["completed"] == R - 1
            epochs = out["intervals"]
            k1 = sum(inst.A[n] == 0 for inst in epochs)   # traffic in group 1
            k0 = N - k1
            stay0 = sequence_cost(epochs, [start] * N, start, mu)
            other = tuple(range(n, 2 * n))
            stay1 = sequence_cost(epochs, [other] * N, start, mu)
            follow = [start if inst.A[0] == 0 else other for inst in epochs]
            assert sum(stay0) == pytest.approx(lam * (N * b + k1 * u2))
            assert sum(stay1) == pytest.approx(lam * (N * b + k0 * u2) + n * mu * d)
            assert sum(sequence_cost(epochs, follow, start, mu)) == pytest.approx(lam * N * b + R * n * mu * d)
            opt, _ = offline_optimum(epochs, start, mu)
            alg = out["serve"] + out["move"]
            assert opt <= min(sum(stay0), sum(stay1)) + 1e-9
            floor = lam * N * (b + u) + (R - 1) * n * mu * d
            ceiling = lam * N * b + min(lam * N * u2 / 2 + n * mu * d / 2, R * n * mu * d)
            assert alg / opt >= floor / ceiling - 1e-9


def test_theorem_1_adversary_waits_for_the_whole_chain():
    """The traffic changes group only once every function is in its group, not when the first one is."""
    n, d = 2, 50
    out = against_two_groups(NeverMove((0, n), 1.0, two_groups(n, d), n), n, 1.0, 20)      # one function per group
    assert (out["runs"], out["completed"]) == (1, 0)


def test_lower_bound_tends_to_three_or_one_plus_two_over_n_rho():
    assert lower_bound_ratio(2, 1e9, 1.0) == pytest.approx(3.0, rel=1e-6)
    assert lower_bound_ratio(3, 1e9, 0.1) == pytest.approx(1 + 2 / 0.3, rel=1e-6)
    assert lower_bound_ratio(1, 1e9, 4.0) == pytest.approx(3.0)


def test_phase_tom_meets_the_lower_bound_on_two_groups():
    """With beta = 1 phase TOM pays about 3 times the optimum against Theorem 1's adversary when
    n rho >= 1, and about 1 + 2 / (n rho) when n rho is small; TOM on the last interval never moves
    once a move costs more than one interval saves, and the ratio grows with d."""
    lam, T = 1.0, 600
    for n, rho in ((2, 1.0), (2, 2.0), (3, 0.1)):
        for d in (100, 400):
            D = two_groups(n, d)
            start = tuple(range(n))
            out = against_two_groups(PhaseTom(start, rho * lam, D, n, 1.0), n, lam, T)
            opt, _ = offline_optimum(out["intervals"], start, rho * lam)
            ratio = (out["serve"] + out["move"]) / opt
            assert ratio >= lower_bound_ratio(n, d, rho) * 0.97
            assert ratio <= max(3.0, 1 + 2 / (n * rho)) * 1.08
    n, rho, d = 2, 3.0, 200
    D = two_groups(n, d)
    out = against_two_groups(TomLast(tuple(range(n)), rho * lam, D, n), n, lam, 200)
    opt, _ = offline_optimum(out["intervals"], tuple(range(n)), rho * lam)
    assert out["move"] == 0 and (out["serve"] + out["move"]) / opt > 50


def test_theorem_2_constants_for_eq_1():
    for n in (1, 2, 3, 5):
        c = weighted_constants(np.ones(n + 1), 0.7)
        zeta = 1.0 if n > 1 else 0.0
        assert (c["K"], c["chi"], c["lam"], c["zeta"]) == pytest.approx((2 / (n * 0.7), 1.0, 0.0, zeta))
        assert weighted_theta(1.5, c["K"]) == pytest.approx(1.5 * n * 0.7)
        for beta, kappa in ((0.5, 1.0), (1.0, 1.5), (2.0, 3.0)):
            a = 1 + 4 * kappa + 4 / beta if n > 1 else 1 + 2 * kappa + 2 / beta
            assert phase_constants(beta, kappa, zeta=zeta) == pytest.approx((a, 3 + 4 * beta * kappa))
    assert best_beta() == pytest.approx(((1 + 17 ** 0.5) / 4, 4 + 17 ** 0.5))
    assert best_beta(zeta=0.0) == pytest.approx((2 ** -0.5, 3 + 2 * 2 ** 0.5))
    assert best_beta(load=0.5) == pytest.approx((1.2247, 9.899), abs=1e-3)               # n rho = 2
    assert best_beta(zeta=0.0, load=0.5) == pytest.approx((0.6514, 7.606), abs=1e-3)
    assert phase_constants(1.0, 1.0, weigh_moves=True) == pytest.approx((21.0, 19.0))
    assert best_beta(weigh_moves=True) == pytest.approx((1.5607, 16.4853), abs=1e-3)


def test_theorem_2_steps():
    """Theorems 2 and 2b for Eq. 1, step by step, for phase TOM with and without its moves weighed and for
    the shape phase, which has the same constants."""
    rng = np.random.default_rng(18)
    checked = 0
    for graph in small_graphs(rng, 6):
        dist = graph.distances()
        for n in (1, 2, 3):
            intervals = intervals_on(graph, dist, n, rng, 24)
            for rho, beta in ((0.3, 1.0), (2.0, 0.75), (1.0, 1.5), (0.5, 0.5)):
                mu = rho * mean_rate(intervals)
                args = (random_placement(graph.num_nodes, n, rng), mu, intervals[0].D, n, beta)
                c, theta = weighted_constants(np.ones(n + 1), mu), beta * n * mu
                check_theorem_2(PhaseTom(*args), intervals, c, beta, theta)
                check_theorem_2(ShapePhase(*args), intervals, c, beta, theta)
                if beta > 0.5:
                    check_theorem_2(PhaseTom(*args, weigh_moves=True), intervals, c, beta, theta, weigh=True)
                checked += 1
    assert checked == 120


def test_weighed_moves_need_long_phases():
    """For beta <= 1/2, phase TOM with its moves weighed can stay on the wrong side for ever."""
    with pytest.raises(ValueError):
        phase_constants(0.5, 1.0, weigh_moves=True)
    n, mu = 2, 1.0
    D = two_groups(n, 1000)
    start = tuple(range(n))
    intervals = [two_group_interval(D, n, 1, 1.0)] * 200
    opt, _ = offline_optimum(intervals, start, mu)
    for beta in (0.49, 0.5):
        _, serve, move = run(PhaseTom(start, mu, D, n, beta, weigh_moves=True), intervals)
        assert move == 0.0 and serve / opt > 100.0
    _, serve, move = run(PhaseTom(start, mu, D, n, 0.51, weigh_moves=True), intervals)
    assert move > 0.0 and (serve + move) / opt < 3.0


def test_default_phase_length_sums_the_moving_costs():
    assert PhaseTom((0, 1), [1.0, 3.0], path(5).distances(), 2, 1.5).theta == 1.5 * (1.0 + 3.0)


@pytest.mark.parametrize("n, beta", [(1, 0.5), (1, 1.0), (2, 1.0), (3, 1.2)])
def test_what_phase_tom_can_be_forced_to(n, beta):
    """The two adversaries of ``bounds.py`` on three groups along a line reach 3 + 2 / beta (the optimum waits in the
    middle) and 3 beta + 1 (it follows the traffic), so no phase length has a ratio below 2 + sqrt(7)."""
    D, mu, parts, rounds = groups_apart(n, 1000.0 * np.abs(np.subtract.outer(range(3), range(3)))), 1.0 / n, 20, 60
    home = [tuple(range(g * n, (g + 1) * n)) for g in range(3)]
    unit = beta / (2 * parts)                                  # n mu = 1, so a phase is 2 parts intervals

    def ratio(sequence, comparator):
        intervals = [traffic_at(D, g * n, n, rate * unit) for g, rate in sequence]
        cost = sum(run(PhaseTom(home[0], mu, D, n, beta), intervals)[1:])
        return cost / sum(sequence_cost(intervals, [home[g] for g in comparator], home[0], mu))

    waits = []
    for k in range(rounds):
        waits += [(1, 1.0)] * parts + [(2 if k % 2 == 0 else 0, 1.0)] * (parts - 1) + [(2 if k % 2 == 0 else 0, 1.01)]
    follows = [0] * (parts + 1) + [1 - k % 2 for k in range(rounds) for _ in range(4 * parts)]
    assert ratio(waits, [1] * len(waits)) == pytest.approx(3 + 2 / beta, rel=0.05)
    assert ratio([(g, 1.0) for g in follows], follows) == pytest.approx(3 * beta + 1, rel=0.05)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_no_constant_bounds_the_lazy_rule(n):
    """Three groups of n nodes far apart; the optimum stays in the first. Its traffic stays there until the lazy
    chain, in another group, is about to come, then spends one interval in the third group, so that is where the
    chain goes. Each round costs the chain two crossings and the optimum one interval, so the ratio grows like
    n rho; a guard around phase TOM keeps it bounded."""
    D, ratios, guarded = groups_apart(n, 2000.0 * (1 - np.eye(3))), [], []
    start = tuple(range(n, 2 * n))
    for n_rho in (4.0, 8.0, 16.0):
        mu, intervals = n_rho / n, []
        lazy = Lazy(start, mu, D, n)
        for _ in range(12):                                   # rounds
            while True:
                here = lazy.place()[0] // n
                probe = Lazy(lazy.cur, mu, D, n)
                probe.lost = lazy.lost
                probe.observe(traffic_at(D, 0, n))
                comes = probe.cur != lazy.cur
                intervals.append(traffic_at(D, (3 - here if comes else 0) * n, n))
                lazy.observe(intervals[-1])
                if comes:
                    break
        stay = sum(sequence_cost(intervals, [tuple(range(n))] * len(intervals), start, mu))
        ratios.append(sum(run(Lazy(start, mu, D, n), intervals)[1:]) / stay)
        guard = Guarded(Lazy(start, mu, D, n), PhaseTom(start, mu, D, n), 1.0)
        guarded.append(sum(run(guard, intervals)[1:]) / stay)
    assert ratios[0] > 2.5 and ratios[1] > 1.5 * ratios[0] and ratios[2] > 1.5 * ratios[1]
    assert ratios[2] > 8 and guarded[2] < 0.6 * ratios[2]


def test_page_lift_moves_at_phase_ends_along_its_table():
    rng = np.random.default_rng(3)
    graph = mesh(3, 4)
    intervals = intervals_on(graph, graph.distances(), 3, rng, 30)
    policy = PageLift((0, 1, 2), 0.5, intervals[0].D, 3, 1.0)
    placed, _, move = run(policy, intervals)
    ends = {last + 1 for _, last, _ in policy.phases}
    assert move > 0
    for t in range(1, len(placed)):
        if placed[t] != placed[t - 1]:
            assert t in ends and placed[t] in {tuple(s) for s in policy.shapes.tolist()}


def test_page_lift_moves_its_page_and_then_its_anchor():
    """The page stays on ties, minimizes entry plus exit cost, and the anchor jumps once the page is n = 3 away."""
    D, n = path(12).distances(), 3
    lift = PageLift((4, 5, 6), 1.0, D, n, theta=0.5)
    for flows, page, anchor in ((Flows.single(0, 11), 4, 4), (Flows.single(6, 6), 6, 4), (Flows.single(7, 7), 7, 7),
                                (Flows([0, 9], [9, 9], [1, 1]), 9, 7), (Flows.single(10, 10), 10, 10)):
        lift.observe(chain_instance(path(12), flows, n))
        assert (lift.page, lift.anchor) == (page, anchor) and lift.cur == tuple(shape_table(D, n)[anchor])


def test_shape_phase_takes_the_cheapest_shape_or_stays():
    rng, stayed = np.random.default_rng(4), 0
    for graph in (ring(8), mesh(3, 4)):
        D = graph.distances()
        shapes = [tuple(s) for S in shape_table(D, 4).tolist() for s in (S, S[::-1])]
        for k, inst in enumerate(intervals_on(graph, D, 4, rng, 20)):
            start = solve_brute_force(inst).placement if k % 2 else random_placement(len(D), 4, rng)
            policy = ShapePhase(start, 1.0, D, 4, theta=1e-9)
            policy.observe(inst)
            least, here = min(inst.cost(s) for s in shapes), inst.cost(start)
            assert inst.cost(policy.cur) == pytest.approx(min(least, here))
            assert policy.cur == start if here <= least * (1 + 1e-9) else policy.cur in shapes
            stayed += policy.cur == start
    assert 20 <= stayed < 40


def test_best_placement_keeps_the_current_one_on_ties():
    graph = path(6)
    inst = chain_instance(graph, Flows.single(0, 5), 2, graph.distances())        # every forward pair costs 5
    for current in ((0, 1), (2, 3), (3, 4)):
        assert best_placement(inst.A, inst.B, inst.total_rate, inst.D, 2, current) == current


def test_adjacency_recovers_the_links():
    rng = np.random.default_rng(5)
    for graph in small_graphs(rng):
        adj = adjacency(graph.distances())
        for v in range(graph.num_nodes):
            assert sorted(int(u) for u in adj[v]) == sorted(int(u) for u in graph.adj[v])
    assert all(len(a) == 5 for a in adjacency(two_groups(3, 50)))


def test_tom_on_the_last_interval_pays_the_whole_move():
    """From node 0 to the traffic at node 4 a move costs 4 mu and saves 8 per interval: worth it below mu = 2 only. The
    decision depends on where the chain is, also when the same traffic comes again."""
    D = path(5).distances()
    for mu, to in ((1.9, 4), (2.1, 0)):
        assert run(TomLast((0,), mu, D, 1), [traffic_at(D, 4, 1)] * 2)[0] == [(0,), (to,)]
    policy = TomLast((0,), 2.1, D, 1)
    for cur in (0, 4, 2):
        policy.cur = (cur,)
        policy.observe(traffic_at(D, 4, 1))
        assert policy.cur == (cur,)


def test_nom_walks_towards_lasting_traffic_and_keeps_functions_apart():
    """A hotspot at one end of a path, with all or 70% of the traffic: NOM moves one link at a time, never puts
    two functions on one node, ends at the hotspot, and is unchanged when all lengths are scaled."""
    graph = path(12)
    dist = graph.distances()
    both = Flows([11, 0], [11, 0], [0.7, 0.3])
    for n in (1, 2, 3, 4, 5):
        inst = chain_instance(graph, Flows.single(11, 11), n, dist)
        start = tuple(range(n))
        placed, serve, move = run(Nom(start, 10.0, inst.D, n), [inst] * 400)
        assert all(len(set(p)) == n for p in placed)
        assert all(inst.D[np.array(a), np.array(b)].max() <= 1 for a, b in zip(placed, placed[1:]))
        assert 11 in placed[-1]
        assert serve + move < sum(run(NeverMove(start, 10.0, inst.D, n), [inst] * 400)[1:])
    for n in (2, 3):
        inst = chain_instance(graph, both, n, dist)
        placed, _, move = run(Nom(tuple(range(n)), 5.0, inst.D, n), [inst] * 400)
        assert move > 0 and 11 in placed[-1]
    scaled = Graph(12, [(i, i + 1) for i in range(11)], weights=np.full(11, 10.0))
    one, ten = chain_instance(graph, both, 3, dist), chain_instance(scaled, both, 3, scaled.distances())
    assert run(Nom((0, 1, 2), 10.0, one.D, 3), [one] * 200)[0] == run(Nom((0, 1, 2), 10.0, ten.D, 3), [ten] * 200)[0]


def test_nom_steps_at_twice_the_price_and_restarts_its_counters():
    """A step costs mu = 5. With all traffic ahead it saves 2 per interval, so there is a step every 5 intervals. With
    60% ahead and 40% behind it saves 0.4 and needs 25, but the counters restart after 3.5 mu = 17.5 of traffic."""
    D = path(5).distances()
    placed = run(Nom((0,), 5.0, D, 1), [traffic_at(D, 4, 1)] * 12)[0]
    assert placed == [(0,)] * 5 + [(1,)] * 5 + [(2,)] * 2
    split = chain_instance(path(5), Flows([4, 0], [4, 0], [0.6, 0.4]), 1)
    assert set(run(Nom((0,), 5.0, D, 1), [split] * 60)[0]) == {(0,)}


def test_nom_takes_the_best_gain_per_cost():
    """Both functions may step outwards over the light hop and save the same; only the first is cheap to move."""
    inst = weighted_instance(path(8), Flows.single(0, 7, 100.0), 2, [1.0, 0.2, 1.0])
    assert run(Nom((3, 4), [1.0, 4.0], inst.D, 2), [inst] * 2)[0] == [(3, 4), (2, 4)]


def test_lazy_moves_once_its_loss_reaches_the_price():
    """An interval loses 18 - 2 and a move costs 3 * 16 = 48, so the chain moves after 3, 6 and 12 intervals, and the
    count starts again after a move."""
    graph = path(10)
    there, back = instances(graph, graph.distances(), [Flows.single(9, 9), Flows.single(0, 0)], 2)
    for tolerance in (1, 2, 4):
        k = 3 * tolerance
        placed = run(Lazy((0, 1), 3.0, there.D, 2, tolerance), [there] * k + [back] * (k + 1))[0]
        assert [t for t in range(1, len(placed)) if placed[t] != placed[t - 1]] == [k, 2 * k]


def test_rounded_sums_still_reach_their_thresholds():
    """Eight losses of 0.1 pay a move that costs 0.8, and ten intervals with traffic 0.1 end a phase of length 1 and
    restart NOM's counters, although in floating point both sums stay just below."""
    D = path(2).distances()
    assert run(Lazy((0,), 0.8, D, 1), [traffic_at(D, 1, 1, 0.05)] * 9)[0] == [(0,)] * 8 + [(1,)]
    for policy in (PhaseTom((1,), 1.0, D, 1), Nom((1,), 1.0 / 3.5, D, 1)):
        run(policy, [traffic_at(D, 1, 1, 0.1)] * 9)
        assert policy.T == pytest.approx(0.9)
        policy.observe(traffic_at(D, 1, 1, 0.1))
        assert policy.T == 0
