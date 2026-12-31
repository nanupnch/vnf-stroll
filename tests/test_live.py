"""One live session with moves whose price does not follow distance (``vnfstroll/live.py``): the presence bookkeeping,
the exact optimum, rules that see only the past, and statements (A) to (C). The forecast that the experiments give to
the plan (``experiments/live_demand.py``) uses nothing but the earlier log and who is present."""

import itertools
import math

import numpy as np
import pytest

from experiments.live_demand import AGES, BLOCKS, _class, _present, busy_periods, forecast, live_session, still_there
from tests.helpers import small_graphs
from vnfstroll.live import (Session, best_fixed, daily_plan, first_joiner, follow, follower, lazy, loss_phases, optimum,
                            payback, plan_ahead, presence, spending_limit)

RULES = {"first joiner": first_joiner, "follow": follow, "payback": lambda s: payback(s, 3), "lazy": lazy,
         "lazy, tolerance 2": lambda s: lazy(s, 2.0), "follower": follower, "loss phases": loss_phases}


def _users(rng, minutes, places, count):
    start = rng.uniform(0, minutes, count)
    return list(zip(start, start + rng.exponential(minutes / 8, count), rng.integers(places, size=count)))


def _session(rng, steps=60, places=4):
    """Random users on random sites; a move stops everyone present or has a fixed price."""
    xy = rng.random((places, 2))
    rtt = 100 * np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    minutes, present, first = presence(_users(rng, steps, places, int(rng.integers(2, 25))), steps, 1.0, places)
    pause, fixed = (rng.exponential(300), 0.0) if rng.random() < 0.5 else (0.0, rng.exponential(600))
    return Session(minutes @ rtt, pause * present + fixed * (present > 0), first)


def test_presence_counts_minutes_people_and_first_arrivals():
    rng = np.random.default_rng(1)
    for _ in range(60):
        places, steps, step = 3, 20, float(rng.choice([1.0, 2.5]))
        users = _users(rng, steps * step, places, int(rng.integers(0, 9)))
        minutes, present, first = presence(users, steps, step, places)
        for t in range(steps):
            a, b = t * step, (t + 1) * step
            for p in range(places):
                want = sum(max(0.0, min(e, b) - max(s, a)) for s, e, q in users if q == p)
                assert minutes[t, p] == pytest.approx(want, abs=1e-9)
            here = [u for u in users if u[0] < a < u[1]]
            assert present[t] == len(here)
            came = [u for u in users if a <= u[0] < b]
            assert first[t] == (min(came)[2] if came and not here else -1)


def test_optimum_equals_enumeration():
    rng = np.random.default_rng(2)
    for _ in range(80):
        s = Session(rng.integers(0, 9, (6, 3)).astype(float), rng.integers(0, 7, 6).astype(float), np.full(6, -1))
        value, path = optimum(s)
        assert value == min(s.total(p) for p in itertools.product(range(3), repeat=6)) == s.total(path)


def test_rules_see_only_the_past():
    rng = np.random.default_rng(3)
    for _ in range(40):
        s = _session(rng)
        t = int(rng.integers(1, len(s.cost)))
        cost, price, first = s.cost.copy(), s.price.copy(), s.first.copy()
        cost[t:] = rng.exponential(200, cost[t:].shape)
        price[t + 1:] = rng.exponential(500, len(price) - t - 1)
        first[t + 1:] = -1
        other = Session(cost, price, first)
        for rule in RULES.values():
            assert rule(s)[:t + 1] == rule(other)[:t + 1]
        a, b = (spending_limit(x, lazy(x), first_joiner(x), 0.1, 900.0, 900.0)[0] for x in (s, other))
        assert a[:t + 1] == b[:t + 1]


def test_rules_start_next_to_the_first_user_and_the_first_joiner_never_moves_a_busy_session():
    rng = np.random.default_rng(4)
    for _ in range(40):
        s = _session(rng)
        for rule in RULES.values():
            path = np.array(rule(s))
            assert (path[s.first >= 0] == s.first[s.first >= 0]).all()
        assert s.moving(first_joiner(s)).sum() == 0
        assert optimum(s)[0] <= min(s.total(rule(s)) for rule in RULES.values()) + 1e-6
        assert optimum(s)[0] <= s.total([best_fixed(s)] * len(s.cost)) + 1e-6


def test_the_first_joiners_choice_is_corrected_once():
    cost = np.array([[1, 5, 9], [9, 5, 1], [9, 5, 1], [9, 1, 5], [9, 1, 5], [2, 1, 3], [7, 0, 9]], dtype=float)
    s = Session(cost, np.ones(7), np.array([0, -1, -1, -1, -1, 0, -1]))
    assert first_joiner(s) == [0] * 7
    assert first_joiner(s, correct_after=3) == [0, 0, 0, 2, 2, 0, 0]            # 11 against 15 and 19 in three steps
    assert first_joiner(s, correct_after=1) == [0, 0, 0, 0, 0, 0, 1]


def test_lazy_stays_within_2r_minus_1():
    """Statement (A), with compute time in every step and prices that vary at will."""
    rng = np.random.default_rng(5)
    for _ in range(300):
        steps, places = int(rng.integers(5, 60)), int(rng.integers(2, 5))
        cost = rng.uniform(0.05, 1) + rng.random((steps, places)) ** int(rng.integers(1, 4))
        s = Session(cost, rng.exponential(rng.uniform(0.1, 5), steps), np.full(steps, -1))
        path = lazy(s)
        ratio = (s.cost.max(axis=1) / s.low).max()
        assert s.total(path) <= (2 * s.serving(path) - s.low).sum() + 1e-9
        assert s.total(path) <= (2 * ratio - 1) * optimum(s)[0] + 1e-9


def test_loss_phases_stay_within_their_logarithmic_bound():
    """Statement (B) for chains of one to three functions under a constant price."""
    rng = np.random.default_rng(6)
    for graph in small_graphs(rng, 8):
        c = graph.distances().astype(float)
        m = len(c)
        for n in (1, 2, 3):
            chains = np.array(list(itertools.permutations(range(m), n)))
            chains = chains[rng.permutation(len(chains))[:40]]
            hops = sum((c[chains[:, j], chains[:, j + 1]] for j in range(n - 1)), np.zeros(len(chains)))
            loops = c[:, chains[:, 0]] + hops + c[:, chains[:, -1]]
            ends = c[np.ix_(chains[:, 0], chains[:, 0])] + c[np.ix_(chains[:, -1], chains[:, -1])]
            apart = ends + hops[:, None] + hops
            off = ~np.eye(len(chains), dtype=bool)
            for q in (3.5, 5.0, 9.0):
                k = max(1, math.ceil(math.log(apart[off].max() / apart[off].min()) / math.log((q - 1) / 2) - 1e-12))
                price = apart.max() * rng.uniform(1, 12)
                users = rng.integers(m, size=300) if rng.random() < 0.5 else np.repeat(rng.integers(m, size=30), 10)
                s = Session(loops[users], np.full(300, price), np.full(300, -1))
                start = int(rng.integers(len(chains)))
                dearest = s.cost.max()
                bound = q * ((k + 1) * (1 + dearest / price) + k)
                last = (k + 1) * (price + dearest) + k * price
                assert s.total(loss_phases(s, q, start)) <= bound * optimum(s)[0] + last


def test_spending_limit_holds_at_every_moment():
    """Statement (C): for any two rules, against today's cost so far, also when the followed rule is a bad one and the
    reserve only covers this step and the next move."""
    rng = np.random.default_rng(7)
    returned = tight = 0
    for _ in range(400):
        s = _session(rng)
        steps, places = s.cost.shape
        today = first_joiner(s) if rng.random() < 0.7 else lazy(s)
        followed = [lazy(s), follow(s), rng.integers(places, size=steps).tolist()][int(rng.integers(3))]
        eps = float(rng.choice([0.0, 0.05, 0.5]))
        over = np.maximum(s.cost - s.cost[np.arange(steps), today][:, None], 0).max(axis=1)
        reserve = over + np.append(s.price[1:], 0.0)
        allowance = float(rng.choice([0.0, 1.0, 5.0])) * reserve.max()
        path, changes = spending_limit(s, followed, today, eps, reserve, allowance)
        own = np.cumsum(s.serving(path) + s.moving(path))
        other = np.cumsum(s.serving(today) + s.moving(today))
        assert (own <= (1 + eps) * other + allowance + 1e-6).all()
        returned += changes > 1
        tight += (own > (1 + eps) * other + 0.5 * allowance).any()
    assert returned > 50 and tight > 20


def test_spending_limit_keeps_a_rule_that_is_never_dearer():
    rng = np.random.default_rng(8)
    for _ in range(50):
        s = _session(rng)
        today, best = first_joiner(s), s.cost.argmin(axis=1).tolist()
        free = Session(s.cost, np.zeros(len(s.price)), s.first)
        reserve = (s.cost.max(axis=1) - s.low).max()
        assert spending_limit(free, best, today, 0.0, reserve, reserve) == (best, 0)


def test_daily_plan_follows_a_day_that_repeats():
    day = np.array([[0.0, 9.0]] * 6 + [[9.0, 0.0]] * 6)
    assert daily_plan(np.tile(day, (3, 1)), np.ones(36), 12).tolist() == [0] * 6 + [1] * 6
    assert len(set(daily_plan(np.tile(day, (3, 1)), np.full(36, 1000.0), 12).tolist())) == 1


def _perfect(s):
    """The true costs and prices of the rest of the session as the forecast before every step."""
    steps, places = s.cost.shape
    cost, price = np.zeros((steps, steps, places)), np.zeros((steps, steps))
    for t in range(steps):
        cost[t, :steps - t], price[t, :steps - t] = s.cost[t:], s.price[t:]
    return np.ones(steps), cost, price


def test_the_plan_with_a_perfect_forecast_is_the_optimum():
    rng = np.random.default_rng(9)
    for _ in range(60):
        s = _session(rng)
        s.first[0] = 0                                                   # the session opens in the first step
        path = plan_ahead(s, *_perfect(s))
        assert s.total(path) == pytest.approx(optimum(s)[0], abs=1e-6)
        opening = plan_ahead(s, *_perfect(s), move=False)
        assert s.moving(opening).sum() == 0                              # it only chooses where a busy period opens


def test_the_plan_never_moves_for_a_gain_below_the_price():
    """Two sites, one user who will stay for ten more steps and saves 5 per step: the plan moves at a price below 50."""
    cost = np.tile([5.0, 0.0], (12, 1))
    for price, moves in ((49.0, True), (51.0, False)):
        s = Session(cost, np.full(12, price), np.full(12, -1))
        ahead = np.zeros((12, 10, 2))
        ahead[:, :, 0] = 5.0
        assert (1 in plan_ahead(s, np.ones(10), ahead, np.full((12, 10), price))) == moves


def test_present_users_and_their_ages():
    rng = np.random.default_rng(10)
    for _ in range(40):
        places, steps, step = 3, 25, float(rng.choice([1.0, 5.0]))
        start = float(rng.integers(0, 40))
        users = _users(rng, start + steps * step, places, int(rng.integers(1, 12)))
        if not any(b > start for _, b, _ in users):
            continue
        got = _present(users, start, steps, step, places)
        for t in range(steps):
            now, want = start + t * step, np.zeros((places, len(AGES) - 1))
            for a, b, p in users:
                if a < now < b:
                    want[p, _class(now - a)] += 1
            if not want.any():
                came = [u for u in users if now <= u[0] < now + step and u[1] > start]
                if came:
                    want[min(came)[2], 0] = 1
            assert (got[t] == want).all()


def test_leaving_rates_of_exponential_stays():
    """Whoever stays an exponential time leaves at the same rate at every age; stays still going on do not bias it."""
    rng = np.random.default_rng(11)
    length, cut = rng.exponential(30, 60000), rng.uniform(0, 200, 60000)
    chance = still_there(np.minimum(length, cut), length <= cut, np.array([5.0, 30.0, 60.0]))
    assert chance[:7] == pytest.approx(np.tile(np.exp(-np.array([5, 30, 60]) / 30), (7, 1)), rel=0.05)
    assert (np.diff(chance, axis=1) < 0).all() and (chance > 0).all()


def test_busy_periods():
    assert busy_periods([0, 2, 1, 0, 0, 3, 0], 5.0) == ([10.0, 5.0], [True, True])
    assert busy_periods([1, 0, 1, 1], 1.0) == ([1.0, 2.0], [True, False])


def test_the_forecast_sees_only_the_past():
    """Who comes after a moment, and when those present leave, changes nothing in the forecasts up to that moment."""
    rng = np.random.default_rng(12)
    day, places = 1440, 4
    rtt = rng.uniform(10, 200, (places, 3))
    users = sorted((a, a + rng.exponential(90), int(rng.integers(places))) for a in rng.uniform(0, 3 * day, 150))
    now = 2 * day + 700
    later = [(a, b if b < now else now + rng.exponential(300), p) for a, b, p in users if a < now]
    later += [(a, a + 50, 0) for a in rng.uniform(now, 3 * day, 40)]
    for step in BLOCKS:
        one, two = (forecast(x, x, 2 * day, day, rtt, step) for x in (users, sorted(later)))
        until = int(700 / step)                                          # the step that begins at ``now``
        for a, b in zip(one[1:], two[1:]):
            assert np.allclose(a[:until], b[:until]) and not np.allclose(a[until + 1:], b[until + 1:])


def test_the_forecast_knows_rents_the_farthest_user_and_worlds_that_persist():
    rng = np.random.default_rng(12)
    rtt = rng.uniform(5, 300, (4, 3))
    users = [(a, a + rng.exponential(40), int(rng.integers(4))) for a in rng.uniform(0, 4000, 60)]
    _, cost, people, going_on = forecast(users, users, 2000, 1500, rtt)
    rent = np.array([10.0, 0.0, 70.0])
    _, dearer, same, _ = forecast(users, users, 2000, 1500, rtt, site_cost=rent)
    assert np.allclose(dearer - cost, going_on[:, :, None] * rent) and np.array_equal(same, people)
    _, _, more, always = forecast(users, users, 2000, 1500, rtt, persists=True)
    assert (always == 1).all() and (more >= people - 1e-9).all()
    here = _present(users, 2000, 1500, 1.0, 4).sum(axis=1)                              # by place
    _, waiting, *_ = forecast([u for u in users if u[1] < 2000], users, 2000, 1500, rtt, slowest=True)
    _, everyone, *_ = forecast([u for u in users if u[1] < 2000], users, 2000, 1500, rtt)
    alone = np.flatnonzero((here > 0).sum(axis=1) == 1)
    assert len(alone) and (waiting[:, 0] >= everyone[:, 0] - 1e-6).all()
    now, soon = live_session(users, 2000, 1500, rtt, slowest=True), waiting[:, 0]
    still = np.flatnonzero((here.sum(axis=1) > 1) & (now.arrivals == 0) & (now.people == here.sum(axis=1)))
    assert len(still) and (np.abs(soon[still] / now.cost[still] - 1) < 0.35).all()


def test_a_session_that_goes_on_has_no_first_user():
    rtt = np.array([[0.0, 100.0], [100.0, 0.0]])
    users = [(0.0, 30.0, 1), (12.0, 20.0, 0), (40.0, 45.0, 0)]
    s = live_session(users, 10.0, 50, rtt)
    assert s.first[0] == -1 and s.first[30] == 0 and (s.first[1:30] == -1).all()
    assert s.cost[0].tolist() == [100.0, 0.0] and s.cost[2].tolist() == [100.0, 100.0]
    assert s.people.sum() == 20 + 8 + 5 and s.arrivals[2] == 1
    assert s.at(3.0, 7.0).price[:3].tolist() == [0.0, 10.0, 10.0] and s.at(3.0, 7.0).price[3] == 13.0
    slow = live_session(users, 10.0, 50, rtt, slowest=True)
    assert slow.cost[2].tolist() == [200.0, 200.0]
