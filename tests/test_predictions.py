"""Theorem 3 (``vnfstroll/bounds.py``): following predicted placements costs at most OPT + eta, and the guard
stays within both of its bounds; checked against the exact offline optimum. The experiments' forecasts
(``experiments/forecasts.py``) use nothing but the past."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.forecasts import (DayAhead, OnlineEwmaDwell, Planned, ewma_dwell_forecast, persistence_forecast,
                                   rolling_plan)
from tests.helpers import (instances, intervals_on, mean_rate, mesh, path, random_placement, ring, small_graphs,
                           traffic_at)
from vnfstroll import Flows, chain_instance, weighted_instance
from vnfstroll.bounds import action_error, against_two_groups, guard_bounds, round_bound, two_groups
from vnfstroll.exact import offline_optimum, solve_brute_force
from vnfstroll.online import FollowPredictions, Guarded, NeverMove, PhaseTom, chain_cost, run


def _noisy(placements, q, m, n, rng):
    """The placements, each replaced by a random one with probability q."""
    return [random_placement(m, n, rng) if rng.random() < q else tuple(p) for p in placements]


def _cases(seed, T=20):
    rng = np.random.default_rng(seed)
    for graph in small_graphs(rng, 6):
        dist, m = graph.distances(), graph.num_nodes
        for n in (1, 2, 3):
            intervals = intervals_on(graph, dist, n, rng, T)
            start = random_placement(m, n, rng)
            for rho in (0.3, 2.0):
                yield rng, intervals, dist, n, m, start, rho * mean_rate(intervals)


def _largest(intervals, D, n, mu):
    """Bounds c' on what one interval adds to a policy's cost and Delta on one move."""
    diameter = float(D.max())
    delta = mu * n * diameter
    return max(float(i.A.max() + i.B.max()) + i.total_rate * (n - 1) * diameter for i in intervals) + delta, delta


def test_chain_cost_is_two_lambda_lipschitz_in_moves():
    for rng, intervals, D, n, m, _, _ in _cases(31):
        inst = intervals[0]
        for _ in range(20):
            p, q = (rng.choice(m, n, replace=False) for _ in range(2))
            gap = chain_cost(inst.A, inst.B, inst.total_rate, D, p) - chain_cost(inst.A, inst.B, inst.total_rate, D, q)
            assert gap <= 2 * inst.total_rate * D[p, q].sum() + 1e-9


def test_following_predictions_costs_at_most_opt_plus_eta():
    """Theorem 3 (i), with exact, noisy and random predictions."""
    checked = 0
    for rng, intervals, D, n, m, start, mu in _cases(32):
        opt, best = offline_optimum(intervals, start, mu)
        for q in (0.0, 0.2, 1.0):
            predicted = _noisy(best, q, m, n, rng)
            _, serve, move = run(FollowPredictions(start, mu, D, n, predicted), intervals)
            eta = action_error(predicted, best, intervals, mu, D, start)
            assert serve + move <= opt + eta + 1e-9 * max(1.0, opt)
            if q == 0.0:
                assert eta == 0.0 and serve + move == pytest.approx(opt)
            checked += 1
    assert checked >= 100


def test_eta_does_not_depend_on_how_epochs_are_split():
    rng = np.random.default_rng(35)
    graph = mesh(3, 4)
    epochs = intervals_on(graph, graph.distances(), 3, rng, 12)
    D, start, mu = epochs[0].D, (0, 1, 2), 1.5 * mean_rate(epochs)
    _, best = offline_optimum(epochs, start, mu)
    predicted = _noisy(best, 0.4, 12, 3, rng)
    eta = action_error(predicted, best, epochs, mu, D, start)
    for s in (4, 16):
        parts = [replace(e, A=e.A / s, B=e.B / s, total_rate=e.total_rate / s) for e in epochs for _ in range(s)]
        repeated = [[p for p in placements for _ in range(s)] for placements in (predicted, best)]
        assert action_error(*repeated, parts, mu, D, start) == pytest.approx(eta)
    serve_only = sum(2 * e.total_rate * float(D[np.array(start), np.array(o)].sum()) for e, o in zip(epochs, best))
    assert action_error([start] * 12, best, epochs, mu, D, start) == pytest.approx(serve_only)


def test_guard_stays_within_both_bounds():
    """Theorem 3 (ii), with raw costs (floor "none") and floor-subtracted ones ("min"), and gamma given or set
    from the first interval."""
    switched = 0
    for rng, intervals, D, n, m, start, mu in _cases(33):
        _, best = offline_optimum(intervals, start, mu)
        c, delta = _largest(intervals, D, n, mu)
        for q in (0.0, 0.5, 1.0):
            predicted = _noisy(best, q, m, n, rng)
            alone = [sum(run(policy, intervals)[1:]) for policy in
                     (FollowPredictions(start, mu, D, n, predicted), PhaseTom(start, mu, D, n))]
            for floor in ("none", "min"):
                for eps, gamma in ((0.25, 0.1 * (c + 2 * delta)), (1.0, c + 2 * delta), (0.5, None),
                                   (1.0, 0.5 * delta)):
                    guard = Guarded(FollowPredictions(start, mu, D, n, predicted), PhaseTom(start, mu, D, n),
                                    eps, gamma, floor=floor)
                    _, serve, move = run(guard, intervals)
                    assert guard.costs == pytest.approx(alone)
                    for bound in guard_bounds(eps, guard.gamma, c, delta, *guard.excess_costs):
                        assert serve + move <= guard.floor_total + bound + 1e-9 * max(1.0, *alone)
                    switched += guard.switches > 0
    assert switched >= 100


def _two_fixed_policies(rates, eps, gamma, d=5.0, mu=1.0, rounds=None):
    """A guard over F, always at node 0, and R, always at node 1, d apart. A positive rate is traffic at node 1, a
    negative one at node 0. Returns the guard, its cost and Theorem 3 (ii)'s two bounds."""
    D, T = two_groups(1, d), len(rates)
    fixed = [FollowPredictions((v,), mu, D, 1, [(v,)] * T) for v in (0, 1)]
    guard = Guarded(*fixed, eps, gamma, floor="none", rounds=rounds)
    cost = sum(run(guard, [traffic_at(D, int(r > 0), 1, abs(r)) for r in rates])[1:])
    return guard, cost, guard_bounds(eps, gamma, 2 * d * max(map(abs, rates)), mu * d, *guard.costs)


def test_the_constants_of_theorem_3_are_needed():
    """R free: the guard pays gamma, one more interval (c') and one move (Delta), which is the bound. F' just above
    gamma: the guard pays F', a move and a whole interval on R, more than any bound without c'."""
    guard, cost, (_, to_R) = _two_fixed_policies([1.0, 2.0, 2.0], 1.0, 10.0)
    assert guard.costs == [50.0, 0.0] and cost == pytest.approx(to_R) == 10 + 20 + 5
    guard, cost, (to_F, _) = _two_fixed_policies([1.1, -3.0], 0.5, 10.0)
    assert guard.costs == pytest.approx([11.0, 30.0]) and to_F - 30 < cost <= to_F


@pytest.mark.parametrize("eps", [0.25, 1.0])
def test_the_factors_of_theorem_3_are_attained(eps):
    """The traffic is always where the guard is not: with gamma = 10 moves the cost comes within 10% of both bounds."""
    d, mu, T = 50.0, 1.0, 6000
    D = two_groups(1, d)
    guard = Guarded(*(FollowPredictions((v,), mu, D, 1, [(v,)] * T) for v in (0, 1)), eps, 10 * mu * d, floor="none")
    out = against_two_groups(guard, 1, 0.01, T)
    for bound in guard_bounds(eps, guard.gamma, 2 * d * 0.01, mu * d, *guard.costs):
        assert 0.9 * bound <= out["serve"] + out["move"] <= bound


def test_guard_never_leaves_a_good_forecast():
    """Theorem 3 (iii): with eps <= 1 and gamma >= Delta + eta the guard follows F throughout and pays at most
    OPT + eta; with gamma = Delta / 2 it can keep leaving the exact optimum."""
    for rng, intervals, D, n, m, start, mu in _cases(36):
        opt, best = offline_optimum(intervals, start, mu)
        _, delta = _largest(intervals, D, n, mu)
        for q in (0.0, 0.1):
            predicted = _noisy(best, q, m, n, rng)
            eta = action_error(predicted, best, intervals, mu, D, start)
            for eps in (0.25, 1.0):
                guard = Guarded(FollowPredictions(start, mu, D, n, predicted), PhaseTom(start, mu, D, n), eps,
                                delta + eta)
                _, serve, move = run(guard, intervals)
                assert guard.switches == 0 and serve + move <= opt + eta + 1e-9 * max(1.0, opt)
    mu, D = 16.0, path(2).distances()       # half a period in, then alternating as fast as moving pays for itself
    where = [0] * 8 + ([1] * 16 + [0] * 16) * 30
    ends = instances(path(2), D, [Flows.single(v, v) for v in (0, 1)], 1)
    intervals, best = [ends[v] for v in where], [(v,) for v in where]
    opt = offline_optimum(intervals, (0,), mu)[0]
    assert sum(run(FollowPredictions((0,), mu, D, 1, best), intervals)[1:]) == pytest.approx(opt)
    for gamma, ratio in ((mu, 1.0), (mu / 2, 2.4)):
        guard = Guarded(FollowPredictions((0,), mu, D, 1, best), PhaseTom((0,), mu, D, 1), 1.0, gamma)
        assert sum(run(guard, intervals)[1:]) / opt == pytest.approx(ratio, abs=0.05)


def test_guard_with_restarts_stays_within_the_round_bound():
    """Theorem 3 (iv): each round is within the smaller of (ii)'s bounds and each restart costs Delta at most."""
    restarted = 0
    for rng, intervals, D, n, m, start, mu in _cases(34):
        opt, best = offline_optimum(intervals, start, mu)
        c, delta = _largest(intervals, D, n, mu)
        for q in (0.0, 0.5, 1.0):
            predicted = _noisy(best, q, m, n, rng)
            for floor in ("none", "min"):
                for eps, gamma, K in ((1.0, 0.05 * opt, 1.0), (0.5, 0.02 * opt, 2.0), (1.0, None, 0.5)):
                    guard = Guarded(FollowPredictions(start, mu, D, n, predicted), PhaseTom(start, mu, D, n),
                                    eps, gamma, rounds=K, floor=floor)
                    _, serve, move = run(guard, intervals)
                    rounds = guard.round_log + [tuple(guard.round_costs)]
                    assert np.sum(rounds, axis=0) == pytest.approx(guard.excess_costs)
                    assert all(min(r) >= K * guard.gamma - 1e-9 for r in guard.round_log)
                    bound, tol = round_bound(eps, guard.gamma, c, delta, rounds), 1e-9 * max(1.0, *guard.costs)
                    assert serve + move <= guard.floor_total + bound + tol
                    restarted += guard.restarts > 0
    assert restarted >= 20


def test_round_bound_takes_the_better_bound_of_each_round_and_a_move_per_restart():
    assert round_bound(1.0, 10.0, 3.0, 5.0, [(0.0, 0.0)] * 3) == 2 * 5.0
    assert round_bound(1.0, 10.0, 3.0, 5.0, [(20.0, 0.0), (0.0, 20.0)]) == (10 + 3 + 5) + 0 + 5


def test_a_new_round_starts_on_the_forecast():
    """F costs 20 and the guard leaves it; R then costs 15, so both have cost more than gamma = 10 and the round
    ends."""
    guard, _, _ = _two_fixed_policies([2.0, -1.5, 0.1], 1.0, 10.0, rounds=1.0)
    assert guard.followed == [0, 1, 0] and guard.round_log == [(20.0, 15.0)] and guard.switches == 2


@pytest.mark.parametrize("eps", [0.25, 0.5, 1.0])
def test_guard_trade_off(eps):
    """F stays in one group, R in the other, and the traffic is always where the guard is not. The guard's cost over
    F's and over R's tends to 1 + eps and 1 + 1 / eps when gamma is large against a move, the best trade-off between
    two such policies; with the default gamma the 2 Delta / gamma terms add up to 2/3 and 2 / (3 eps)."""
    n, d = 1, 50.0
    D = two_groups(n, d)
    for mu, gamma, extra, T in ((0.01, 4000.0 * d, 0.0, 40000), (50.0, None, 2 / 3, 12000)):
        policies = [FollowPredictions((v,), mu, D, n, [(v,)] * T) for v in (0, 1)]
        guard = Guarded(*policies, eps, gamma, floor="none")
        out = against_two_groups(guard, n, 1.0, T)
        total = out["serve"] + out["move"]
        assert guard.switches >= 4
        assert total / guard.costs[0] == pytest.approx(1 + eps + extra, rel=0.05)
        assert total / guard.costs[1] == pytest.approx(1 + (1 + extra) / eps, rel=0.05)


def test_floor_lets_the_guard_act_sooner():
    """At eps < 1, subtracting min_p C_t(p) makes a wrong forecast show earlier; an exact one is still followed."""
    graph = mesh(4, 4)
    D, rng = graph.distances(), np.random.default_rng(7)
    ends = [(0, 15) if (t // 12) % 2 else (15, 0) for t in range(48)]
    epochs = instances(graph, D, [Flows.single(*e) for e in ends], 3)
    start, mu = (0, 1, 2), 0.3
    opt, best = offline_optimum(epochs, start, mu)
    wrong = [random_placement(16, 3, rng) for _ in epochs]
    parts = [replace(e, A=e.A / 4, B=e.B / 4, total_rate=e.total_rate / 4) for e in epochs for _ in range(4)]

    def play(predicted, floor):
        guard = Guarded(FollowPredictions(start, mu, D, 3, [p for p in predicted for _ in range(4)]),
                        PhaseTom(start, mu, D, 3), 0.5, floor=floor)
        return guard, sum(run(guard, parts)[1:])

    (_, raw), (floored, cost), (exact, same) = play(wrong, "none"), play(wrong, "min"), play(best, "min")
    assert floored.switches >= 1 and cost - floored.floor_total < 0.7 * (raw - floored.floor_total)
    assert exact.switches == 0 and same == pytest.approx(opt)


def test_the_guards_floor_is_each_intervals_optimum():
    graph = ring(8)
    intervals = intervals_on(graph, graph.distances(), 2, np.random.default_rng(6), 6)
    policies = [NeverMove((0, 1), 1.0, intervals[0].D, 2) for _ in range(2)]
    guard = Guarded(*policies, 1.0)
    run(guard, intervals)
    assert guard.floor_total == pytest.approx(sum(solve_brute_force(inst).cost for inst in intervals))
    with pytest.raises(ValueError, match="floor"):
        Guarded(*policies, 1.0, floor="Min")


def test_guard_waits_for_traffic_before_setting_gamma():
    graph = path(5)
    silent, busy = instances(graph, graph.distances(), [Flows.single(0, 4, 0.0), Flows.single(4, 4, 2.0)], 2)
    guard = Guarded(FollowPredictions((0, 1), 0.5, busy.D, 2, [(0, 1)] * 5), PhaseTom((0, 1), 0.5, busy.D, 2), 0.5)
    for inst, known in ((silent, False), (silent, False), (busy, True)):
        guard.place()
        guard.observe(inst)
        assert (guard.gamma is not None) == known
    assert guard.gamma == pytest.approx((8 + 8 + 2 * 3) + 3 * 0.5 * 2 * 4)         # span_0 + 3 Delta


def test_default_gamma_is_scaled():
    """span_0 + 3 Delta = 22 + 12 for traffic 2 at the end of a path of 5, times ``gamma_scale``."""
    inst = chain_instance(path(5), Flows.single(4, 4, 2.0), 2)
    for scale in (1.0, 0.1):
        guard = Guarded(*(NeverMove((0, 1), 0.5, inst.D, 2) for _ in range(2)), 1.0, gamma_scale=scale)
        run(guard, [inst])
        assert guard.gamma == pytest.approx(34.0 * scale)


def test_the_guard_with_weighted_hops():
    """Its floor is the weighted chain's own optimum, and gamma counts every hop with its weight: span_0 is
    2 * 4 + 4 * 4 + 2 * 3.1 * (4 - 1) and 3 Delta is 3 * 0.5 * 3 * 4."""
    inst = weighted_instance(path(5), Flows.single(4, 4, 2.0), 3, [1.0, 0.1, 3.0, 2.0])
    guard = Guarded(*(NeverMove((0, 1, 2), 0.5, inst.D, 3) for _ in range(2)), 1.0)
    run(guard, [inst])
    assert guard.floor_total == pytest.approx(solve_brute_force(inst).cost)
    assert guard.gamma == pytest.approx(8 + 16 + 18.6 + 18)


def test_forecasts_use_only_the_past():
    """Changing the traffic from interval k on changes no placement up to and including interval k."""
    rng = np.random.default_rng(8)
    graph = path(8)
    dist = graph.distances()
    one, two = (intervals_on(graph, dist, 2, rng, 40) for _ in range(2))
    args = ((0, 1), 0.1 * mean_rate(one), dist, 2)
    minutes = [60 * t for t in range(40)]                                          # one interval per hour
    play = {
        "persistence": lambda ivs: rolling_plan(persistence_forecast(ivs, 4), len(ivs), *args[:2]),
        "ewma-dwell": lambda ivs: rolling_plan(ewma_dwell_forecast(ivs), len(ivs), *args[:2]),
        "online ewma-dwell": lambda ivs: run(OnlineEwmaDwell(*args), ivs)[0],
        "day ahead": lambda ivs: run(DayAhead(*args, minutes, 60), ivs)[0],
    }
    for name, placements in play.items():
        whole, changed = placements(one), 0
        for k in (0, 1, 7, 24, 31):
            other = placements(one[:k] + two[k:])
            assert other[:k + 1] == whole[:k + 1], name
            changed += other != whole
        assert changed >= 3, name


def test_ewma_dwell_forecast_can_be_asked_again():
    """The forecast for an epoch is the same after later epochs were asked for."""
    graph = path(8)
    epochs = intervals_on(graph, graph.distances(), 2, np.random.default_rng(4), 20)
    forecast = ewma_dwell_forecast(epochs)
    first = {e: forecast(e) for e in range(20)}
    for e in (15, 3, 9, 0, 19):
        again = forecast(e)
        assert len(again) == len(first[e])
        for a, b in zip(again, first[e]):
            assert np.array_equal(a.A, b.A) and np.array_equal(a.B, b.B) and a.total_rate == b.total_rate


def test_online_ewma_dwell_follows_a_change():
    graph = path(6)
    near, far = instances(graph, graph.distances(), [Flows.single(0, 1), Flows.single(4, 5, 2.0)], 2)
    intervals = [near] * 10 + [far] * 12
    placed, serve, move = run(OnlineEwmaDwell((0, 1), 0.5, near.D, 2), intervals)
    assert placed[:11] == [(0, 1)] * 11 and placed[11:] == [(4, 5)] * 11
    assert serve + move <= 1.6 * offline_optimum(intervals, (0, 1), 0.5)[0]


def test_day_ahead_matches_traffic_by_time_of_day():
    """The first day lacks its last four hours; the second day's plan is still aligned with the clock. The third day
    follows the second one, not the first."""
    graph = path(6)
    morning, afternoon = instances(graph, graph.distances(), [Flows.single(0, 0), Flows.single(5, 5)], 2)
    minutes = [60 * h for h in range(20)] + [24 * 60 + 60 * h for h in range(24)]
    intervals = [morning if m % (24 * 60) < 600 else afternoon for m in minutes]
    placed, _, _ = run(DayAhead((0, 1), 0.2, morning.D, 2, minutes, 60), intervals)
    assert placed[20] in ((0, 1), (1, 0)) and placed[32] in ((4, 5), (5, 4))
    halves = [traffic_at(morning.D, v, 1) for v in (5, 5, 0, 0, 5, 5)]
    placed, _, _ = run(DayAhead((0,), 0.1, morning.D, 1, [720 * t for t in range(6)], 720), halves)
    assert placed == [(0,), (5,), (5,), (5,), (0,), (0,)]


def test_planned_follows_the_optimum_of_its_forecast():
    rng = np.random.default_rng(12)
    graph = mesh(3, 3)
    intervals = intervals_on(graph, graph.distances(), 2, rng, 24)
    mu, start = 0.4 * mean_rate(intervals), (0, 1)
    _, serve, move = run(Planned(start, mu, intervals[0].D, 2, intervals, [60 * t for t in range(24)]), intervals)
    assert serve + move == pytest.approx(offline_optimum(intervals, start, mu)[0])
