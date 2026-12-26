"""The numbers that the experiments build and print themselves: nothing that a policy plans on looks ahead, and the
traffic, the forecasts, the measures and the tables are what their docstrings say. No data file is needed."""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from experiments import r11_migration, r13_offline, r21_hotspot_forecast, r27_milan
from experiments.common import guard_summary, policy_table
from experiments.forecasts import OnlineEwmaDwell, Regime, forecast_rows, noisy_path, persistence_forecast
from experiments.games import family
from experiments.measured import add_detour, evaluate, guarded
from experiments.scenarios import (adversary_rows, excess_pct, fat_tree_run, grid, grid_epochs, grid_run, measure,
                                   move_share, normalized, pod_sequence, wan_epochs, wan_graph)
from experiments.sndlib import MONDAY, matrix_run, surge_week, weeks
from tests.helpers import path, traffic_at
from vnfstroll import Flows, chain_instance
from vnfstroll.exact import placement_table
from vnfstroll.online import FollowPredictions, Guarded, NeverMove, PhaseTom, TomLast, run as play


def test_levels_and_the_week_ahead_forecast_come_from_the_past():
    """R27's last-day level is the percentile of the 24 hours before the interval, R29's level and forecast are those of
    the week before, and a week counts with 95% of its matrices."""
    rng, day = np.random.default_rng(0), r27_milan.DAY
    zones = rng.random((3, day + 9))
    traffic, first = r27_milan.overflow(zones, "surge 90, last day")
    assert first == day and traffic.shape == (3, 9)
    for t in range(9):
        level = np.percentile(zones[:, t:day + t], 90, axis=1)
        assert traffic[:, t] == pytest.approx(np.maximum(zones[:, day + t] - level, 0))
    minutes = MONDAY + 15 * np.arange(4 * 672)                                      # four weeks of GEANT
    matrices = rng.random((len(minutes), 2, 2))
    overflow, forecast, everything = surge_week("geant", matrices, minutes, 2, 75.0)
    before, now = matrices[672:1344], matrices[1344:2016]
    level = np.percentile(before, 75, axis=0)
    assert (overflow == np.maximum(now - level, 0)).all() and (forecast == np.maximum(before - level, 0)).all()
    assert (everything == now).all()
    for missing, found in ((33, [0, 1, 2, 3]), (34, [1, 2, 3])):                  # a week needs 95% of its 672 matrices
        assert list(weeks("geant", minutes[missing:])) == found
    squares = np.zeros((100, 100, 1))                                               # Milan: the central 96 x 96 squares
    squares[2, 2], squares[18, 40], squares[97, 97], squares[1], squares[:, 98] = 1, 3, 2, 5, 5
    assert r27_milan.zone_traffic(squares.reshape(10000, 1), 6).ravel().tolist() == [1] + [0] * 7 + [3] + [0] * 26 + [2]


def test_the_hotspot_model_uses_only_the_epochs_before():
    """Changing the traffic from epoch e on does not change forecast(e); the longer the traffic has stayed, the more it
    is expected to stay."""
    run, other = (grid_run(seed, "jump", 2, 6) for seed in (0, 1))
    for e, jump in itertools.product(range(1, 6), (False, True)):
        mixed = run.flows[:e] + other.flows[e:], run.epochs[:e] + other.epochs[e:]
        a, b = (r21_hotspot_forecast.hotspot_forecast(run.D, *traffic, 4, jump)(e)
                for traffic in ((run.flows, run.epochs), mixed))
        assert len(a) == len(b) == 4
        assert all((x.A == y.A).all() and (x.B == y.B).all() and x.total_rate == y.total_rate for x, y in zip(a, b))
    flows = Flows(*(np.flatnonzero(run.D[h] <= 1) for h in (27, 36)), np.ones(5))  # traffic that the model can describe
    now = chain_instance(grid(8), flows, 2, run.D)
    first, ninth = (r21_hotspot_forecast.hotspot_forecast(run.D, [flows] * 9, [now] * 9, 1, False)(e)[0]
                    for e in (1, 9))
    assert ninth.A - now.A == pytest.approx(1.5 / 17.5 * (first.A - now.A))       # 16 stays seen, a prior of 1.5 in all
    assert ninth.total_rate == pytest.approx(flows.total_rate)


def test_r11_decides_on_the_last_epoch():
    """Two epochs, moves nearly free: every rule stays for the first one and then goes where the last epoch (the
    forecast: the next pod in turn) puts it."""
    run = fat_tree_run(0, "cyclic", 3, 2)
    world, (a, b), mu = run.world, run.seq, 1e-6 * run.lam
    out = r11_migration.simulate(world, [a, b], mu, "cyclic")
    for policy, p in (("lazy", world.best[a]), ("TOM, last epoch", world.tom(a, world.start, mu)),
                      ("TOM, forecast", world.tom(b, world.start, mu))):
        cost = world.cost(a, world.start) + mu * world.hops(world.start, p) + world.cost(b, p)
        assert out[policy][0] == pytest.approx(cost, rel=1e-9)


def test_r13_agrees_with_the_general_policies():
    """R13 replays the busy pods in a loop of its own, R18 runs ``online``'s policies on the intervals: same costs."""
    run = fat_tree_run(0, "cyclic", 3, 6)
    mu = 0.02 * run.lam
    opt = run.optimum(mu)[0]
    loop = {(r["policy"], r["s"]): r["above"] for r in r13_offline.task(0, "cyclic", 3, 6, [0.02], [1, 4])}
    rows = measure(run, opt, lambda s: [policy(run.start, mu, run.D, 3) for policy in (NeverMove, TomLast)], [1, 4])
    assert [r["above"] for r in rows] == pytest.approx(
        [loop[p, s] for s in (1, 4) for p in ("never move", "TOM, last epoch")], abs=1e-3)
    assert all(r["hops_per_epoch"] > 0 for r in rows if r["policy"] != "never move")


def test_the_measures():
    """% above the optimum after subtracting the floor and in the detour, the share of moves, how long a guard
    follows its first policy, and which runs beat the best fixed placement."""
    assert excess_pct(13, 12, 10) == pytest.approx(50)
    row, = add_detour([dict(opt=10.0, above=50.0)], 6.0)
    assert (row["above_detour"], row["detour_share"]) == (125, 40)
    run = fat_tree_run(0, "random", 3, 4)                                           # two hops and two host links
    assert run.floor == pytest.approx(4 * sum(f.total_rate for f in run.flows))
    matrices = np.zeros((8, 9, 9))                                              # most traffic at node 0, then at node 8
    matrices[:, 0, 8], matrices[:3, 0, 0], matrices[3:, 8, 8] = 1.0, 3.0, 3.0
    g, w = grid(3), np.array([1.0, 0.5, 1.0])
    run, unavoidable = matrix_run(g, g.distances(), matrices, w, {})
    assert unavoidable == pytest.approx(8 * 0.5 * 4)                                # four links, at half the volume
    mu = 0.3 * run.lam * np.ones(2)
    opt, plan = run.optimum(mu)
    assert 0 < move_share(run, mu, opt, plan) == pytest.approx(100 * mu[0] * run.moved(plan) / opt, abs=0.01)
    corner = FollowPredictions(run.start, mu, run.D, 2, [(6, 7)] * 32)
    guard = guarded(corner, PhaseTom(run.start, mu, run.D, 2), "guard")
    row, = measure(run, opt, lambda s: [guard], [4])
    assert row["switches"] == guard.switches == 1 and 0 < row["on_first"] < 0.5
    assert row["on_first"] == pytest.approx(guard.followed.count(0) / 32, abs=1e-4)
    rows = {r["policy"]: r for r in evaluate(run, np.ones(2), [0.3], 15 * np.arange(8), 15)}
    assert all(r["opt_moves"] == sum(p != q for p, q in zip([run.start, *plan], plan)) for r in rows.values())
    placed = play(TomLast(run.start, mu, run.D, 2), run.epochs)[0]
    assert rows["TOM, last interval"]["moves"] == sum(p != q for p, q in zip([run.start, *placed], placed)) > 0
    assert (rows["guarded lazy"]["switches"], rows["guarded lazy"]["on_first"]) == (0, 1)
    fixed = rows["best fixed placement"]["above"]
    assert all(r["beats_fixed"] == (r["above"] < fixed) for r in rows.values())
    assert rows["lazy"]["above"] < fixed < rows["never move"]["above"]


def test_forecasts():
    """q is the chance that an epoch is wrong, a wrong epoch is never the right one, persistence repeats the last epoch,
    and the learned forecast fades from the regime's recent traffic into the average of everything seen."""
    run, rng = grid_run(2, "jump", 2, 8), np.random.default_rng(0)
    mu = 0.3 * run.lam
    assert noisy_path(run, 0.0, mu, rng) == run.optimum(mu)[1]
    for r in (run, fat_tree_run(0, "random", 3, 4)):
        assert all(r.wrong_epoch(e, rng) is not r.epochs[e] for e in range(4) for _ in range(30))
    busy = fat_tree_run(0, "cyclic", 2, 500)                                    # moves nearly free: a placement per pod
    right, noisy = busy.optimum(1e-6 * busy.lam)[1], noisy_path(busy, 0.3, 1e-6 * busy.lam, rng)
    assert np.mean([p != q for p, q in zip(right, noisy)]) == pytest.approx(0.3, abs=0.1)
    assert persistence_forecast(run.epochs, 3)(0) == []
    assert [id(x) for x in persistence_forecast(run.epochs, 3)(5)] == [id(run.epochs[4])] * 3
    a = run.epochs[0]
    b, more = (replace(a, A=x * a.A[::-1], B=x * a.B[::-1], total_rate=x * a.total_rate) for x in (1.0, 2.0))
    regime = Regime()
    assert [regime.add(inst) for inst in (a, a, b, b, more)] == [True, False, True, False, False]
    for k, ahead in enumerate(regime.expected(a, 3, 3), 1):                         # it stayed 3 times out of 4
        keep = (3.5 / 5) ** k
        for part in ("A", "B", "total_rate"):
            old, new = getattr(a, part), getattr(b, part)
            assert getattr(ahead, part) == pytest.approx(keep * 1.5 * new + (1 - keep) * (2 * old + 4 * new) / 5)


def test_a_guarded_forecast_is_theorem_3_s_guard():
    """``forecast_rows`` and ``guarded`` guard with eps = 1 and the default gamma, for every split; here eps = 1/2 or 2
    would cost something else. (At eps = 1 the floor cancels.)"""
    nodes, matrices = [0, 8, 8, 8] * 12, np.zeros((48, 9, 9))                       # the forecast stays near node 0
    matrices[np.arange(48), nodes, nodes] = 1.0
    run, _ = matrix_run(grid(3), grid(3).distances(), matrices, np.ones(3), {})
    mu, stay = run.lam, [run.start] * 48
    opt, plan = run.optimum(mu)
    above = {(r["policy"], r["s"]): r["above"] for r in forecast_rows(run, mu, opt, plan, {"stay": stay}, [1, 4])}
    for s in (1, 4):
        def cost(guard, option):
            policy = guard(FollowPredictions(run.start, mu, run.D, 2, stay * s), PhaseTom(run.start, mu, run.D, 2),
                           option)
            return 100 * (sum(play(policy, run.intervals(s))[1:]) / opt - 1)
        one = cost(Guarded, 1.0)
        assert [above["guarded stay", s], cost(guarded, "")] == pytest.approx([one, one], abs=1e-3)
        assert min(abs(cost(Guarded, eps) - one) for eps in (0.5, 2.0)) > 5
        assert above["phase TOM", s] < above["guarded stay", s] < above["follow stay", s]


def test_the_online_forecast_moves_once_the_traffic_has_lasted():
    """A link costs 20 and saves 2 per interval. Traffic seen k times running is expected to last 2 k intervals more, so
    it does not move at once, but it plans again although nothing changes, and then goes all the way."""
    D = path(5).distances()
    placed = play(OnlineEwmaDwell((0,), 20.0, D, 1), [traffic_at(D, 4, 1)] * 40)[0]
    assert placed == [(0,)] * 9 + [(4,)] * 31                                    # plans at k = 1, 2, 3, 5 (a tie) and 9


def test_traffic_and_starts():
    """How often the busy pod, the hotspots and the busy cluster stay; the WAN's shape; the fat-tree's run starts at the
    best placement for the mean traffic; and n rho of Theorem 1's network."""
    seq = pod_sequence("sticky", 4000, 8, np.random.default_rng(0))
    assert np.mean(np.diff(seq) == 0) == pytest.approx(0.9, abs=0.02)
    regional = wan_epochs(2000, 30, np.random.default_rng(0))
    clusters = [np.bincount(f.src // 6, minlength=6).argmax() for f in regional]
    assert np.mean(np.diff(clusters) == 0) == pytest.approx(0.85, abs=0.03)
    assert np.mean([f.src // 6 == f.dst // 6 for f in regional]) == pytest.approx(0.85 + 0.15 / 6, abs=0.01)
    g = grid(8)
    for process, stay in (("drift", 0.7), ("jump", 0.9 + 0.1 / 64)):                # a jump may end where it starts
        flows = grid_epochs(g, g.distances(), process, 1000, 400, np.random.default_rng(0))
        spots = r21_hotspot_forecast.hotspots(g.distances(), flows)
        assert (np.mean([a[h] == b[h] for a, b in zip(spots, spots[1:]) for h in range(2)])
                == pytest.approx(stay, abs=0.05))
    D = wan_graph().distances()                                                     # a ring of six clusters and a chord
    apart = [[D[6 * a:6 * a + 6, 6 * b:6 * b + 6].min() for b in range(6)] for a in range(6)]
    assert len(D) == 59 and D.max() == 20 and apart[0] == [0, 4, 10, 6, 10, 4] and apart[1] == [4, 0, 4, 10, 16, 10]
    flows = grid_epochs(g, g.distances(), "jump", 20, 20000, np.random.default_rng(0))
    near = [np.mean(g.distances()[h, x] <= 1)
            for f, hot in zip(flows, r21_hotspot_forecast.hotspots(g.distances(), flows))
            for h, x in zip(hot, (f.src, f.dst))]
    assert np.mean(near) == pytest.approx(0.8 + 0.2 * 4.5 / 64, abs=0.02)           # four in five near a hotspot
    w, nu = normalized((1, 16, 0.1, 4), (3, 1, 1))
    assert w == pytest.approx([0.4, 6.4, 0.04, 1.6]) and nu == pytest.approx([1.8, 0.6, 0.6])
    run = fat_tree_run(0, "random", 3, 4)
    pods = run.world.inst
    everything = replace(pods[0], **{k: sum(getattr(i, k) for i in pods) for k in ("A", "B", "total_rate")})
    assert everything.cost(run.start) == pytest.approx(placement_table(everything).min())
    rows = adversary_rows(lambda *args: [PhaseTom(*args)], (1, 2), (1000,), (0.25, 2.0), intervals=100)
    bounds = [r["bound"] for r in rows]                                             # max(3, 1 + 2 / (n rho)), Theorem 1
    assert (bounds == pytest.approx([9, 3, 9, 3], rel=0.01)
            and [r["ratio"] for r in rows] == pytest.approx(bounds, rel=0.01))


def test_request_types_of_the_games():
    assert family("ends + flips", 5)[1] == [(0, 0), (4, 4), (0, 1), (1, 0), (4, 3), (3, 4)]
    assert family("quarters", 12)[1] == [(v, v) for v in (0, 3, 6, 9)]
    assert family("thirds", 12)[1] == [(v, v) for v in (0, 6, 8)]


def test_the_tables_show_their_rows():
    rows = [dict(network=net, policy=p, above=scale * x, switches=s, on_first=f) for net, scale in (("a", 1), ("b", 10))
            for p, x, s, f in (("lazy", 1.0, "", ""), ("lazy", 3.0, "", ""), ("guard", 2.0, 0, 1.0),
                               ("guard", 6.0, 4, 0.5), ("guard", 7.0, 1, 0.9))]
    assert policy_table(rows, ("network",), ("guard", "lazy")).splitlines()[2:] == [
        "| a | +5.0 (+7.0) | +2.0 (+3.0) |", "| b | +50.0 (+70.0) | +20.0 (+30.0) |"]
    assert guard_summary(rows).splitlines()[2:] == ["| guard | 4 of 6 | 4 | 80.0% |"]
