"""Every experiment script still runs: its smallest jobs, and its report from their rows. The numbers are the
experiments' business; here that the pieces fit together, that the two references are what they say (the best fixed
placement, a forecast's placements), that no policy beats the exact optimum, and a few values with a known answer."""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from experiments import (r3_tom, r11_migration, r13_offline, r14_heavy_page, r18_online, r19_predictions, r20_baselines,
                         r21_hotspot_forecast, r22_guard_margin, r23_wan, r24_diagnostics, r25_weighted, r26_game,
                         r27_milan, r28_backbone, r29_surge, r30_phase_game, r31_heavy, r32_lazy, r33_chain_game,
                         r34_potential, r35_split, r36_live, r37_teams, r38_prototype, r39_load)
from experiments.common import DATA, select
from experiments.forecasts import forecast_rows
from experiments.live_demand import LIVE, SITES, round_trips
from experiments.measured import backbone_report
from experiments.scenarios import (adversary_rows, best_fixed, fixed_rows, grid_run, normalized,
                                   weighted_traffic)
from experiments.sndlib import backbone, surge_week, weeks
from vnfstroll.bounds import (best_split, lift_constants, multi_split_bound, page_lift_bound, page_theta,
                              phase_constants, split_lift_bound, split_theta)
from vnfstroll.online import move_cost
from vnfstroll.reduction import path_shape_table

needs_data = pytest.mark.skipif(not all((DATA / name).is_file() for name in ("milan-week.npz", "sndlib/geant.npz")),
                                reason="the public traffic data are not in data/")
needs_live = pytest.mark.skipif(not all((LIVE / name).is_file() for name in ("chat_hours.json", "rtt.csv",
                                                                             "teams.jsonl")),
                                reason="the logs of live sessions are not in data/live/")


def _table(text: str) -> None:
    """The report has tables, and every line of a table has as many cells as its header."""
    lines = text.splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith("|---")]
    assert heads
    for i in heads:
        width, j = lines[i - 1].count("|"), i + 1
        assert j < len(lines) and lines[j].startswith("|")
        while j < len(lines) and lines[j].startswith("|"):
            assert lines[j].count("|") == width
            j += 1


def test_the_best_fixed_placement_is_the_best_of_all():
    run = replace(grid_run(2, "jump", 2, 4), start=(0, 7))                          # here the start counts
    mu, opt = 2.0 * run.lam, run.optimum(2.0 * run.lam)[0]
    costs = {p: sum(e.cost(p) for e in run.epochs) + move_cost(mu, run.D, run.start, p)
             for p in itertools.permutations(range(64), 2)}
    placement, cost = best_fixed(run, mu)
    assert placement != run.start and cost == pytest.approx(costs[placement]) == pytest.approx(min(costs.values()))
    rows = fixed_rows(run, mu, opt, [1, 4])
    assert [(r["s"], r["above"]) for r in rows] == [(s, pytest.approx(100 * (cost / opt - 1), abs=1e-4))
                                                    for s in (1, 4)]


def test_forecasts_per_epoch_and_per_interval():
    """The same placements, given once per epoch or as a function of s, cost the same, and the optimum's cost 0%
    more."""
    run = grid_run(2, "drift", 2, 16)
    mu = 0.03 * run.lam
    opt, path = run.optimum(mu)
    late = [run.start, *path[:-1]]
    plans = {"optimum": path, "late": late, "late, per interval": lambda s: [p for p in late for _ in range(s)]}
    above = {(r["policy"], r["s"]): r["above"] for r in forecast_rows(run, mu, opt, path, plans, [1, 4])}
    for s in (1, 4):
        assert above["follow optimum", s] == pytest.approx(0, abs=1e-6)
        assert above["follow late", s] == above["follow late, per interval", s] > 0
        assert above["guarded late", s] == above["guarded late, per interval", s]


def test_r3():
    rows = r3_tom.snapshot_task("hot spot moves pod 0 → pod 1 (q = 0.8)", 0, [3])
    assert all(0 < r["saving_pct"] < r["saving_if_migration_free_pct"] for r in rows)
    _table(r3_tom.report(rows, r3_tom.day_task(True, 0, [3], range(6, 8))))


def test_r11_and_r13():
    _table(r11_migration.report(r11_migration.task(0, 3, 3, [0.1])))
    rows = r13_offline.task(0, "sticky", 3, 3, [0.1], [1, 2])
    assert all(r["above"] >= -1e-6 for r in rows if r["policy"] != "free bound")
    assert max(r["above"] for r in rows if r["policy"] == "free bound") <= 1e-6
    _table(r13_offline.report(rows))


def test_r14():
    rows = r14_heavy_page.task("grid", "drift", 3, 4, 4, (0.3,))
    assert all(r["above_max"] >= 0 and r["lift_above"] >= 0 for r in rows)
    run = grid_run(4, "drift", 3, 4)                               # P: a page of weight n = 3, the best of three starts
    price = 3 * 0.3 * run.lam * run.D
    cost = price[list(run.start)].min(axis=0)
    for e in run.epochs:
        cost = (cost[:, None] + price).min(axis=0) + e.A + e.B
    assert rows[0]["P"] == pytest.approx(cost.min())
    assert rows[0]["L"] == pytest.approx(2 * sum(f.total_rate for f in run.flows))              # two hops
    _table(r14_heavy_page.report(rows))


def test_r18_r19_r20():
    rows = r18_online.task("grid", 2, "drift", 0, 4, [0.3], [1, 4])
    assert all(r["above"] >= -1e-6 for r in rows)
    _table(r18_online.report(rows, adversary_rows(r18_online.policies, ns=(1, 2), distances=(1000,), intervals=40)))
    rows = r20_baselines.task("grid", 2, "jump", 0, 4, [0.3], [1])
    _table(r20_baselines.report(rows, adversary_rows(r20_baselines.policies, ns=(1,), distances=(1000,), intervals=40)))
    qs = [0.0, 1.0]
    rows = [r for network, process in (("grid", "drift"), ("fat-tree", "sticky"))
            for r in r19_predictions.task(network, 2, process, 0, [0.3], [1], qs, 4)]
    assert max(abs(r["above"]) for r in rows if r["policy"].endswith("forecast, q = 0")) <= 1e-6
    _table(r19_predictions.report(rows,
                                  adversary_rows(r19_predictions.misled, ns=(1,), distances=(1000,), intervals=40), qs))
    _table(r19_predictions.sweep_report(r19_predictions.sweep_task("grid", 2, "jump", 0, [0.3], [1], qs)))


def test_r21_r22_r23():
    _table(r21_hotspot_forecast.report(r21_hotspot_forecast.task(2, "jump", 0, [0.3], [1], 4)))
    rows = r22_guard_margin.task("grid", 2, "jump", 0, [0.3], [1])
    assert {("restarts" in r["policy"]) for r in rows if r["restarts"]} == {True}
    _table(r22_guard_margin.report(rows))
    _table(r23_wan.report(r23_wan.task(2, 0, [1.5], [1], 4)))


def test_r24():
    climbs = r24_diagnostics.climb_task("star-7", 1, 8, 1, 3)
    for r in climbs:                                                  # Theorems 2 and 2b for a page
        proven = max(phase_constants(1.0, 1.0 + 1.0 / r["n_rho"], zeta=0.0, weigh_moves="weighed" in r["policy"]))
        assert 1 <= r["worst_ratio"] <= proven
    _table(r24_diagnostics.report(climbs, r24_diagnostics.pruned_diagnostics(("sticky",), 3)))


def test_r25_r31():
    _table(r25_weighted.report(r25_weighted.task("grid", 0, 3, [3.0], [1], 1.0)))
    rows = r31_heavy.task("wan", 9, 3, [3.0], [1, 4], 1.0)
    rates = [f.total_rate for f in next(iter(weighted_traffic("wan", 9, 3)))[2]]               # the volumes differ here
    proven = [r["proven"] for r in select(rows, profile="uniform", policy="phase TOM, theta_w")]
    kappa = [1 + max(rates) / s / (3 * 3.0 * np.mean(rates)) for s in (1, 4)]
    assert proven == pytest.approx([5 + 4 * k for k in kappa], abs=0.01)                      # Theorem 2 at beta = 1
    _table(r31_heavy.report(rows, r31_heavy.limit_rows()))


def test_r35():
    limits = r35_split.bound_task("light hop", "") + r35_split.bound_task("heavy, light hop (n = 3)", 0.1)
    multi, (w, nu) = r35_split.multi_task(0.1), normalized((1, 16, 0.1, 16, 0.1, 16, 1), np.ones(6))
    assert multi[0]["prop5k"] <= min(multi_split_bound(w, nu, (2, 4), b) for b in np.geomspace(0.1, 10, 100)) + 1e-3
    stress = r35_split.stress_rows()                                                  # here the guard acts, and it pays
    assert stress[-1]["switches"] > 0 and stress[-1]["ratio"] < 1.05 < stress[0]["ratio"]
    rows, name = r35_split.task("wan", 0, 3, [3.0], [4], 1.0), "retrieval, light rerank (n = 3)"
    (_, D, flows, _), (w, nu) = next(iter(weighted_traffic("wan", 0, 3))), r35_split.family(name, 0.1)
    rates, shapes, beta = [f.total_rate for f in flows], path_shape_table(D, 3), r35_split.BETA_LIFT
    mu, load = 3.0 * np.mean(rates) * nu, max(rates) / 4                              # traffic of the busiest interval
    theta = page_theta(w, mu, beta, lift_constants(w, mu, shapes, D)["ell"])
    best = best_split(w, mu, D)
    sides = split_theta(w, mu, best["h"], best["beta"], [best["constants"][k] for k in ("ell_L", "ell_R")])
    kappa = tuple(1 + load / x for x in sides)
    proven = {r["policy"]: r["proven"] for r in select(rows, family=name, eps=0.1)}
    assert proven["page lift"] == pytest.approx(page_lift_bound(w, mu, shapes, D, beta, 1 + load / theta), abs=0.01)
    assert proven["split lift"] == pytest.approx(
        split_lift_bound(w, mu, best["h"], best["table"], D, best["beta"], kappa, best["tau"]), abs=0.01)
    _table(r35_split.report(limits, multi, stress, rows))


def test_r26_r30_r33_r34():
    _table(r26_game.report(r26_game.task("ends", 2, 1.0, 8)))
    rows = r30_phase_game.task("star3", 1, 2.0)
    assert all(r["best"] <= r["phase_tom"] + 1e-3 and r["phase_tom"] <= r["phase_tom_bound"] + 1e-9 for r in rows)
    assert (r30_phase_game.bound(1, 0.5), r30_phase_game.bound(2, 1.0)) == pytest.approx((7, 9))
    _table(r30_phase_game.report(rows))
    _table(r33_chain_game.report(r33_chain_game.task("ends", 2, 8, 2.0)))
    rows = r34_potential.task("cycle6", 1, 2.0, 2)
    assert rows[0]["exact"] <= rows[0]["own"] + 1e-6 <= rows[0]["bound"] + 1e-3
    chain, = r34_potential.task("path4", 2, 2.0, 2)
    assert (chain["exact"], chain["own"], chain["bound"]) == pytest.approx((2.6, 3.0, 9.0), abs=1e-3)
    _table(r34_potential.report([*rows, chain]))


def test_r32():
    rows = r32_lazy.measured_task("wan", 0, 4, (3.0,), (1,))
    decoys, stock = r32_lazy.decoy_task(1, 8.0), r32_lazy.stockpile_task(16)
    assert decoys[0]["lazy"] > 7 and max(decoys[0]["phase_tom"], decoys[0]["guarded"]) < 1.5
    assert stock[0]["lazy_summed"] > 2 * max(stock[0]["lazy"], stock[0]["phase_tom"])
    _table(r32_lazy.report(r32_lazy.exact_task("star3", 1, 2.0), decoys, stock, rows))


@needs_data
def test_r27_r28_r29():
    _table(r27_milan.report(r27_milan.task("12 x 12", "surge 90, last day", "uniform", (3.0,), 2)))
    _, _, matrices, minutes = backbone("geant")
    k = sorted(weeks("geant", minutes, r29_surge.COVERAGE))[0]
    actual, forecast, everything = surge_week("geant", matrices, minutes, k, 90.0)
    for module in (r28_backbone, r29_surge):
        rows = module.task("geant", k, "surge 90", "uniform", (3.0,))
        if module is r29_surge:                         # the overflow's share, the five largest pairs', the forecast's
            five = np.partition(actual.sum(axis=0).ravel(), -5)[-5:].sum()
            met = sum(min(a, f) for a, f in zip(actual.flat, forecast.flat))
            assert [rows[0][key] for key in ("share", "five_pairs", "forecast_share", "forecast_met")] == pytest.approx(
                [actual.sum() / everything.sum(), five / actual.sum(), forecast.sum() / actual.sum(),
                 met / actual.sum()],
                abs=1e-4)
        _table(backbone_report(rows, module.POLICIES))


@needs_live
def test_r36():
    jobs = [("strangers, 4", r36_live.PLAIN, ["pause 0.5", "fixed 100"]),
            ("friends, 50% in one home, 4", "nine sites, full rent gaps", ["pause 0.5", "fixed 100"])]
    rows = [r for scenario, variant, prices in jobs for r in r36_live.one_run("A", 0, scenario, variant, prices)]
    for scenario, variant, prices in jobs:
        for price in prices:
            part = select(rows, scenario=scenario, variant=variant, price=price)
            total = {r["rule"]: r["total"] for r in part}
            assert all(total["optimum"] <= x + 1e-6 for rule, x in total.items() if "breaks" not in rule)
            assert all(r["moving"] == 0 for r in part if r["rule"] in r36_live.STATIC)
            assert all(r["total"] == pytest.approx(r["serving"] + r["moving"]) for r in part)
    assert (select(rows, rule="follow", price="pause 0.5", scenario="strangers, 4")[0]["serving"]
            < select(rows, rule="lazy", price="pause 0.5", scenario="strangers, 4")[0]["serving"])
    _table(r36_live.report(rows, 1, "A"))


@needs_live
def test_r37():
    projects = r37_teams.chosen(round_trips()[0])
    spread = [p for p in projects if p[1] == r37_teams.SPREAD]
    assert spread and all(top <= 0.6 for *_, top in spread)
    rows = r37_teams.one_team(spread[0][0], spread[0][1], projects[0][0], "as measured", ["pause 0.5"])
    total = {r["rule"]: r["total"] for r in rows}
    assert min(total, key=total.get) == "optimum"
    _table(r37_teams.report(rows))


@needs_live
def test_r38():
    rows = r38_prototype.cost_of_moves((40,), 1)
    assert all(r["same_bits"] and r["same_words"] for r in rows if r["way"] != "recompute")
    assert all(r["difference"] < 1e-3 for r in rows)
    project = next(name for name, group, _ in r37_teams.chosen(round_trips()[0]) if group == r37_teams.SPREAD)
    rows += r38_prototype.working_day(project, 20, 100.0)
    assert all(r["measured"] >= r["round_trip"] + r["computing"] > 0 for r in select(rows, part="day"))
    _table(r38_prototype.report(rows))


@needs_live
def test_r39():
    names, near, D = r39_load.metric()
    assert np.allclose(D, D.T) and (D[:, None] <= D[:, :, None] + D[None] + 1e-9).all() and not D.diagonal().any()
    assert np.allclose(near[[names.index(x) for x in SITES]], D)
    rng = np.random.default_rng(3)
    blocks, cost = np.array([1, 2, 1]), rng.uniform(0, 9, (3, 4, 5))
    xy = rng.random((5, 2))
    near = 8 * np.abs(xy[:, None] - xy[None]).sum(-1)
    ahead = blocks, np.stack([cost[:, :1].repeat(3, axis=1)[t] for t in range(3)])
    path = r39_load.planned(ahead, near, 0.0, 0)                           # free moves: the best site of the step
    assert path == [(int(x),) for x in cost[:, 0].argmin(axis=1)]
    assert r39_load.planned(ahead, near, 1e6, 2) == [(2,)] * 3             # moves too dear: none
    rows = r39_load.one_group("A", 0, "friends, two homes, 2")
    for size in r39_load.SIZES:
        total = {r["rule"]: r["total"] for r in select(rows, price=size)}
        assert all(total["optimum"] <= x + 1e-6 for x in total.values())
        assert total["best site, hindsight"] <= total["first user's site"] + 1e-6
    _table(r39_load.report(rows))
