"""R39. The same live sessions in the project's own cost model: network load, i.e. traffic times distance.

Every user present exchanges a stream with the site, and moving the session's state costs its size times the distance
between the two sites. That is TOM for a chain that moves as one (n = 1), so the project's policies and its proven ratio
apply as they stand. The one parameter is how many minutes of one user's stream are as large as the state. At 10 Mbit/s
per user, 3 minutes stand for a state of 225 MB, 22 for one of 1.65 GB and 90 for one of 6.75 GB; a speech model's cache
of 3.5 GB is as large as five days of sound at 64 kbit/s.

Distances are the measured round trips, made symmetric and shortened by detours, so that they form a metric. The session
is a persistent world: its state is kept when nobody is there, and it never moves for free. It begins at the site next
to its very first user, where a service that never moves it leaves it. The groups are those of R36 and R37; the week (or
the 18 weeks) after the log that the forecast learns from is judged.

    python -m experiments.r39_load --workers 5
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.sparse.csgraph import shortest_path

from experiments.common import md_table, run_tasks, save, select
from experiments.live_demand import SITES, forecast, hourly_mix, live_session, round_trips, teams, working_hours
from experiments.r36_live import SCENARIOS, WEEK, by_cell, groups, population
from experiments.r37_teams import SPREAD, TEST, TRAIN, chosen
from vnfstroll.bounds import best_beta
from vnfstroll.exact.offline import offline_optimum
from vnfstroll.instance import ChainInstance
from vnfstroll.online import FollowPredictions, Guarded, Lazy, PhaseTom, TomLast, run

SIZES = {"3 minutes": 3.0, "22 minutes": 22.0, "90 minutes": 90.0, "five days": 7200.0}
FEW = ("strangers, 4", "friends, two homes, 2", "friends, 0% in one home, 4", "friends, 50% in one home, 2",
       "friends, 75% in one home, 4")
NEVER, LAST, BEST = "first user's site", "last week's site", "best site, hindsight"


def metric() -> tuple[list[str], np.ndarray, np.ndarray]:
    """The regions, the distances from each to every site, and those between the sites: a metric."""
    names, rtt = round_trips(round_trips()[0])
    D = shortest_path((rtt + rtt.T) / 2, method="FW")
    here = [names.index(x) for x in SITES]
    return names, D[:, here], D[np.ix_(here, here)]


def planned(ahead, D: np.ndarray, size: float, start: int) -> list[tuple]:
    """Before every step the optimum of the forecast from there on, moves priced by distance, and its first move."""
    blocks, cost, *_ = ahead
    value = np.zeros((len(cost), len(D)))
    for k in reversed(range(len(blocks))):
        value = value + blocks[k] * cost[:, k]
        if k:                                                            # from x: the best y to be in from block k on
            value = np.stack([(value + size * row).min(axis=1) for row in D], axis=1)
    path, x = [], start
    for now in value:
        total = now + size * D[x]
        x = int(total.argmin()) if total.min() < total[x] - 1e-9 else x
        path.append((x,))
    return path


def loads(before, now, ahead, D: np.ndarray, start: int, **key) -> list[dict]:
    """Every policy's load per user-minute, for every size of the state."""
    steps, rows = [ChainInstance(D, cost / 2, cost / 2, float(n) / 2, 1, np.arange(len(D)))
                   for cost, n in zip(now.cost, now.people)], []
    total, used = now.cost.sum(axis=0), now.people.sum()
    for name, size in SIZES.items():
        beta, proven = best_beta(zeta=0.0, load=now.people.max() / (2 * size))
        base, floors = ((start,), size, D, 1), {}
        plan = planned(ahead, D, size, start)
        fixed = {NEVER: start, LAST: int(before.cost.sum(axis=0).argmin()),
                 BEST: int((total + size * D[start]).argmin())}
        cost = {rule: total[x] + size * D[start, x] for rule, x in fixed.items()}
        for policy in (TomLast(*base), Lazy(*base), PhaseTom(*base, beta),
                       Guarded(Lazy(*base), PhaseTom(*base, beta), 1.0, name="lazy, guarded", floor_cache=floors),
                       FollowPredictions(*base, plan),
                       Guarded(FollowPredictions(*base, plan), PhaseTom(*base, beta), 1.0, name="plan, guarded",
                               floor_cache=floors)):
            cost[policy.name] = sum(run(policy, steps)[1:])
        cost["plan"] = cost.pop(FollowPredictions.name)
        cost["phase TOM"] = cost.pop(next(k for k in cost if k.startswith("phase TOM")))
        cost["optimum"], path = offline_optimum(steps, (start,), size)
        assert cost["phase TOM"] <= proven * cost["optimum"] + 1e-6 * used       # Theorem 2, with constant 0 for n = 1
        rows += [key | dict(rule=rule, price=name, total=x / used, proven=proven,
                            moved=sum(a != b for a, b in zip([(start,), *path], path))) for rule, x in cost.items()]
    return rows


def one_group(period, seed, scenario) -> list[dict]:
    names, near, D = metric()
    users = population(scenario, hourly_mix(period, names), np.random.default_rng([seed, "AC".index(period),
                                                                                  list(SCENARIOS).index(scenario)]))
    before, now = (live_session(users, k * WEEK, WEEK, near) for k in (0, 1))
    ahead = forecast(users, users, WEEK, WEEK, near, persists=True)
    return loads(before, now, ahead, D, int(near[users[0][2]].argmin()), group=scenario, run=f"{period}{seed}")


def one_team(project) -> list[dict]:
    names, near, D = metric()
    users = working_hours(dict(teams())[project], names)
    before, now = live_session(users, 0, TRAIN, near, step=5.0), live_session(users, TRAIN, TEST, near, step=5.0)
    ahead = forecast(users, users, TRAIN, TEST, near, 5.0, cycle=168, persists=True)
    return loads(before, now, ahead, D, int(near[users[0][2]].argmin()), group="measured teams", run=project)


def one(kind, *args) -> list[dict]:
    return one_team(*args) if kind == "team" else one_group(*args)


def report(rows) -> str:
    sizes, rules = groups(rows, "price"), groups(rows, "rule")
    cell = by_cell(rows, "group")
    parts = []
    for size in sizes:
        body = []
        for x in groups(rows, "group"):
            best = cell["optimum", x, size]
            body.append([x, len(best), f"{best.mean():.0f}"]
                        + [f"{100 * (cell[r, x, size].mean() / best.mean() - 1):.0f}%" for r in rules if r != "optimum"]
                        + [f"{np.mean([r['proven'] for r in select(rows, group=x, price=size)]):.1f}"])
        parts.append(f"**The state is as large as {size} of one user's stream.**\n\n" + md_table(
            ["group", "runs", "optimum, ms", *(r for r in rules if r != "optimum"), "proven for phase TOM"], body))
    return """Network load: traffic times distance, per user and minute present, the moves of the state included.
"Optimum, ms": how far the average bit travels in the best plan with everything known. The rules: load above that
optimum. "Proven": phase TOM's worst ratio to the optimum for any traffic with at most as many users at once as this
one has at its peak (Theorem 2).

""" + "\n\n".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    jobs = [("group", p, seed, x) for p in "AC" for seed in range(args.seeds) for x in FEW]
    jobs += [("team", name) for name, group, _ in chosen(round_trips()[0]) if group == SPREAD]
    rows = run_tasks(one, jobs, args.workers)
    save("r39_load", "R39. The network load of live sessions", report(rows), rows, started,
         **{"worker processes": args.workers})


if __name__ == "__main__":
    main()
