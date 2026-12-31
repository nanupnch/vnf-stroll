"""R36. One live model session shared by a few people: when does moving its attention cache pay, and which rule does it
need?

The state sits at one of 15 cloud regions. Every user present pays the measured round trip to it, minute by minute.
Moving it while somebody is present costs a pause for all of them or a fixed amount (accelerator time), whatever the
distance. The unit is a delay of 100 ms for one user for one minute: "pause 5" is a pause that is worth 5 of them to
each user present, "fixed 100" a move that costs 100 of them in all.

Who is present: ``strangers`` join an open world with the hourly mix of places of a public chat log; ``friends`` are a
fixed group in which a share lives in one region or in two. What a rule must know in advance it takes from the first
week; the second week is judged. Compared: three rules that never move a running session (next to the first user, as
services do today; last week's best site; the site that a forecast favours when the session opens), the first of them
with one correction after five minutes, a timetable, following at once, payback rules, the known rule with a guarantee
for fixed prices (Follower), the rules of ``vnfstroll/live.py``, breaks at which moving is free, and the optimum. To see
what the spending limit is for, the plan also runs on the forecast of a wrong group.

    python -m experiments.r36_live --workers 5
"""

from __future__ import annotations

import argparse
import collections
import time

import numpy as np

from experiments.common import md_table, run_tasks, save, select
from experiments.live_demand import (SITES, THREE, Live, forecast, friends, hourly_mix, live_session, round_trips,
                                     strangers)
from vnfstroll import live
from vnfstroll.live import Session

WEEK = 7 * 1440
UNIT = 100.0                                                              # ms x minutes of one user
PRICES = {"pause 0.05": (0.05, 0), "pause 0.5": (0.5, 0), "pause 5": (5, 0), "pause 45": (45, 0),
          "fixed 10": (0, 10), "fixed 100": (0, 100), "fixed 1000": (0, 1000)}
FEW = ["pause 0.5", "pause 5", "fixed 100"]
HORIZONS = (5, 15, 60, 240, 960)
EPS = 0.05                                                                # the spending limit over today's rule
STATIC = ("first joiner", "last week's site", "planned opening")
OFFLINE = ("optimum", "best site, hindsight", "free breaks, 15", "free breaks, 60")
WRONG = ("plan, wrong group", "plan, wrong group, limited")

# scenario -> (kind, mean number present, mean stay in minutes, share of the members in the home regions, home regions)
SCENARIOS = {f"strangers, {n}": ("strangers", n, 15, 0.0, 1) for n in (1, 2, 4, 8, 16, 64)}
SCENARIOS |= {f"friends, two homes, {n}": ("friends", n, 60, 1.0, 2) for n in (1, 2, 4)}
SCENARIOS |= {f"friends, {share:.0%} in one home, {n}": ("friends", n, 60, share, 1)
              for share in (0.0, 0.5, 0.75, 0.9) for n in (1, 2, 4)}

# On-demand price of one H100 by region (US dollars per hour; the source is in PLAN.md) and what a dollar per hour is
# worth in ms x users if a user-hour brings in 2 dollars and 100 ms take 11% off its worth
RENT = {"us-east-1": 6.88, "us-west-2": 6.88, "eu-north-1": 7.36, "ap-south-1": 8.26, "eu-central-1": 8.60,
        "ap-northeast-1": 8.60, "eu-west-2": 8.94, "ap-southeast-2": 8.94, "sa-east-1": 11.56}
PER_DOLLAR = 100 / (0.11 * 2)
PLAIN = "as above"
VARIANTS = {
    PLAIN: {}, "stays of 60 instead of 15 min, and the reverse": {"swap": True},
    "heavy-tailed stays": {"law": "lognormal"}, "three sites": {"sites": THREE},
    "all wait for the farthest user": {"slowest": True},
    "nine sites, equal rents": {"sites": list(RENT)},
    "nine sites, a quarter of the rent gaps": {"sites": list(RENT), "rent": 0.25},
    "nine sites, full rent gaps": {"sites": list(RENT), "rent": 1.0}}


def population(scenario, mix, rng, law="exponential", swap=False) -> list[tuple]:
    """The users of a fortnight."""
    kind, present, stay, share, homes = SCENARIOS[scenario]
    stay = 75 - stay if swap else stay
    if kind == "strangers":
        return strangers(mix, present, stay, max(8, 4 * present), rng, law)
    return friends(mix, present, stay, 4 * present, share, homes, rng, law)[0]


def at_breaks(s: Session, every: int, start: int = 0) -> tuple[Session, np.ndarray]:
    """Moving is free every ``every`` steps (the end of a round, a change of scene) and never happens in between."""
    path, x = [], start
    for t, f in enumerate(s.first.tolist()):
        if f >= 0:
            x = f
        elif t and t % every == 0 and s.low[t - 1] < s.cost[t - 1, x]:
            x = int(s.best[t - 1])
        path.append(x)
    free = np.where(np.arange(len(s.price)) % every == 0, 0.0, s.price)
    return Session(s.cost, free, s.first), np.array(path)


def all_rules(now: Live, before: Live, ahead, wrong, pause: float, fixed: float, farthest: float, day: int,
              step: float = 1.0, site_cost: float = 0.0) -> dict:
    """Rule -> (session, placements). What a rule must know in advance comes from the earlier session and from the
    forecasts ``ahead`` and ``wrong``. Horizons are in minutes, ``day`` is the timetable's cycle in steps.

    The spending limit: a step costs at most ``farthest`` per user and minute plus ``site_cost`` over today's rule, and
    the service lets in at most as many users per step as ever came in one; the allowance is two moves and one step at
    the earlier session's peak."""
    s, earlier = now.at(pause, fixed), before.at(pause, fixed)
    steps, start = len(s.cost), live.best_fixed(earlier)
    burst, peak = max(now.arrivals.max(), before.arrivals.max()), max(before.present.max(), 1.0)
    reserve = (pause + step * farthest) * (now.present + burst) + fixed + step * site_cost
    allowance = 2 * (pause * peak + fixed) + step * (farthest * peak + site_cost)

    def planned(forecast, move=True):
        blocks, cost, people, going_on = forecast
        return live.plan_ahead(s, blocks, cost, pause * people + fixed * going_on, start, move)

    def limited(path):
        path = live.spending_limit(s, path, today, EPS, reserve, allowance)[0]
        assert s.total(path) <= (1 + EPS) * s.total(today) + allowance + 1e-3                  # statement (C)
        return path

    today, plan, misled = live.first_joiner(s, start), planned(ahead), planned(wrong)
    tuned = min(HORIZONS, key=lambda h: earlier.total(live.payback(earlier, h / step, start)))
    paths = {"optimum": live.optimum(s)[1], "best site, hindsight": np.full(steps, live.best_fixed(s)),
             "first joiner": today, "first joiner, corrected": live.first_joiner(s, start, round(5 / step)),
             "last week's site": np.full(steps, start),
             "planned opening": planned(ahead, move=False),
             "last week's timetable": np.resize(live.daily_plan(earlier.cost, earlier.price, day), steps),
             "follow": live.follow(s, start)}
    paths |= {f"payback {h}": live.payback(s, h / step, start) for h in HORIZONS}
    paths |= {"payback, tuned": live.payback(s, tuned / step, start), "Follower": live.follower(s, start),
              "loss phases": live.loss_phases(s, start=start), "lazy": live.lazy(s, start=start), "plan": plan,
              "plan, limited": limited(plan), WRONG[0]: misled, WRONG[1]: limited(misled)}
    return {rule: (s, np.asarray(path)) for rule, path in paths.items()}


def measured(rules: dict, people: np.ndarray, days: float, **key) -> list[dict]:
    """One row per rule: ms per user and minute present, split into distance and moves, and the moves per day."""
    n, rows = people.sum(), []
    for rule, (s, path) in rules.items():
        serving, moving = s.serving(path).sum() / n, s.moving(path)
        rows.append(key | dict(rule=rule, total=serving + moving.sum() / n, serving=serving, moving=moving.sum() / n,
                               moves=int((moving > 0).sum()) / days))
    return rows


def one_run(period, seed, scenario, variant, prices) -> list[dict]:
    how = VARIANTS[variant]
    places, rtt = round_trips(how.get("sites", SITES))
    mix, law, swap = hourly_mix(period, places), how.get("law", "exponential"), how.get("swap", False)
    key = ["AC".index(period), list(SCENARIOS).index(scenario)]
    users, others = (population(scenario, mix, np.random.default_rng([k + seed, *key]), law, swap) for k in (0, 1000))
    rent = np.array(list(RENT.values()))
    site_cost = how["rent"] * PER_DOLLAR * (rent - rent.min()) if "rent" in how else None
    slowest = how.get("slowest", False)
    before, now = (live_session(users, k * WEEK, WEEK, rtt, site_cost, slowest) for k in (0, 1))
    ahead, wrong = (forecast(log, users, WEEK, WEEK, rtt, site_cost=site_cost, slowest=slowest)
                    for log in (users, others))
    start, rows = live.best_fixed(before.at(0, 0)), []
    for name in prices:
        pause, fixed = UNIT * PRICES[name][0], UNIT * PRICES[name][1]
        rules = all_rules(now, before, ahead, wrong, pause, fixed, rtt.max(), 1440,
                          site_cost=0.0 if site_cost is None else site_cost.max())
        rules |= {f"free breaks, {e}": at_breaks(now.at(pause, fixed), e, start) for e in (15, 60)}
        part = measured(rules, now.people, 7, period=period, seed=seed, scenario=scenario, variant=variant, price=name)
        for row, (_, path) in zip(part, rules.values()):
            row["farthest"] = (now.farthest[np.arange(WEEK), path] * now.people).sum() / now.people.sum()
            row["present"] = now.people.mean()
        rows += part
    return rows


def by_cell(rows, by, column="total") -> dict:
    """(rule, group, price) -> the values of ``column``, one per run."""
    out = collections.defaultdict(list)
    for r in rows:
        out[r["rule"], r[by], r["price"]].append(r[column])
    return {key: np.array(x) for key, x in out.items()}


def groups(rows, by) -> list:
    return list(dict.fromkeys(r[by] for r in rows))


def static_rule(cell, x, price) -> str:
    """The best of the three rules that never move a running session, in group x."""
    return min(STATIC, key=lambda rule: cell[rule, x, price].mean())


def gain_table(rows, by, prices, rule="plan, limited") -> str:
    """What ``rule`` saves against the best of the three rules that never move a running session, ± one standard error
    over the runs."""
    cell, body = by_cell(rows, by), []
    for x in groups(rows, by):
        best = static_rule(cell, x, prices[0])
        saved = [cell[best, x, p] - cell[rule, x, p] for p in prices]
        body.append([x] + [f"{cell[r, x, prices[0]].mean():.0f}" for r in STATIC]
                    + [f"{d.mean():+z.0f}" + (f" ± {d.std(ddof=1) / len(d) ** 0.5:.0f}" if len(d) > 1 else "")
                       for d in saved])
    return md_table([by, *STATIC, *prices], body)


def side_by_side(rows, by, prices, rules, column="total") -> list[list]:
    """One line per group: the mean of every rule at every price."""
    cell = by_cell(rows, by, column)
    return [[x] + [" / ".join(f"{cell[r, x, p].mean():.0f}" for r in rules) for p in prices] for x in groups(rows, by)]


def total_table(rows, by, prices, rules=("lazy", "plan, limited", "optimum")) -> str:
    return md_table([by, *prices], side_by_side(rows, by, prices, rules))


def rule_table(rows, by, prices) -> str:
    """Mean above the optimum over the groups (the worst group), and the most a rule loses in any cell against the best
    online rule of that cell."""
    rules, xs = groups(rows, "rule"), groups(rows, by)
    cell = {key: x.mean() for key, x in by_cell(rows, by).items()}
    online = [r for r in rules if r not in OFFLINE and r not in WRONG]
    best = {(x, p): min(cell[r, x, p] for r in online) for x in xs for p in prices}
    body = []
    for rule in rules[1:]:
        gaps = [[cell[rule, x, p] - cell["optimum", x, p] for x in xs] for p in prices]
        regret = max(cell[rule, x, p] - best[x, p] for x in xs for p in prices)
        body.append([rule] + [f"{np.mean(g):.1f} ({max(g):.0f})" for g in gaps]
                    + ["" if rule in OFFLINE else f"{regret:.0f}"])
    return md_table(["rule", *prices, "largest loss to the best online rule"], body)


def share_table(rows, by, prices,
                rules=("follow", "payback, tuned", "Follower", "lazy", "plan", "plan, limited")) -> str:
    """How much of what the optimum saves over the best rule that never moves a running session a rule saves too, over
    all groups together."""
    xs = groups(rows, by)
    cell = {key: x.mean() for key, x in by_cell(rows, by).items()}

    def saved(rule, p):
        return sum(min(cell[r, x, p] for r in STATIC) - cell[rule, x, p] for x in xs)

    body = [["possible gain in ms, mean"] + [f"{saved('optimum', p) / len(xs):.1f}" for p in prices]]
    body += [[rule] + [f"{100 * saved(rule, p) / saved('optimum', p):.0f}%" for p in prices] for rule in rules]
    return md_table(["rule", *prices], body)


def crowd(period: str) -> list[float]:
    """The whole log as one crowd, a round trip per conversation: the mean to one copy at the best site, to one copy
    that is at the best site of every hour (hindsight, free moves), and to a copy at every site."""
    names, rtt = round_trips()
    mix = hourly_mix(period, names)
    cost = mix @ rtt
    return [x / mix.sum() for x in (cost.sum(axis=0).min(), cost.min(axis=1).sum(), (mix @ rtt.min(axis=1)).sum())]


def report(rows, seeds: int, periods: str) -> str:
    base = select(rows, variant=PLAIN)
    prices = [p for p in PRICES if select(base, price=p)]
    few = [p for p in FEW if p in prices]
    five = ("first joiner", "planned opening", "lazy", "plan, limited", "optimum")
    names, scenarios = " / ".join(five), groups(base, "scenario")
    count = by_cell(base, "scenario", "moves")
    moves = [[x] + [f"{count['plan, limited', x, p].mean():.1f}" for p in prices] for x in scenarios]
    changed = groups([r for r in rows if r["variant"] != PLAIN], "scenario")
    others = [[v, *line] for v in groups(rows, "variant")
              for line in side_by_side([r for r in select(rows, variant=v) if r["scenario"] in changed], "scenario",
                                       few, five)]
    draws = f"{len(periods)} fortnights of the chat log x {seeds} draws of the users"
    return f"""Mean round trip per user present in ms, with the moves counted as delay; "strangers, 4": 4 users
present on average. {draws}; the second week is judged. "Limited": with the
spending limit of {EPS:.0%} over today's rule, "first joiner".

**Many users instead of few.** All conversations of the log, one round trip each, in ms: moves cannot do more than the
second number.

{md_table(["fortnight", "one copy that stays", "one copy, every hour at the best site", "a copy at every site"],
          [[p, *(f"{x:.0f}" for x in crowd(p))] for p in periods])}

**What moving is worth.** The three rules that never move a running session, and how much less the limited plan costs
than the best one of them (± one standard error over the draws).

{gain_table(base, "scenario", prices)}

**The totals behind it**: lazy / plan, limited / optimum.

{total_table(base, "scenario", prices)}

**Which rule is needed.** Mean above the optimum in ms over the {len(scenarios)} scenarios (the worst scenario).

{rule_table(base, "scenario", prices)}

**How much of the possible gain a rule keeps**: the optimum's saving over the best rule that never moves is 100%.

{share_table(base, "scenario", prices)}

**Moves per day** of the limited plan while somebody is present.

{md_table(["scenario", *prices], moves)}

**Round trip of the farthest user present** at {few[0]}: {names}.

{md_table(["scenario", "ms"], side_by_side(select(base, price=few[0]), "scenario", few[:1], five, "farthest"))}

**Variants**: {names}.

{md_table(["variant", "scenario", *few], others) if changed else ""}
"""


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--periods", default="AC")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    draws = [(p, seed) for p in args.periods for seed in range(args.seeds)]
    jobs = [(*d, scenario, PLAIN, list(PRICES)) for d in draws for scenario in SCENARIOS]
    jobs += [(*d, scenario, variant, FEW) for d in draws for scenario in ("strangers, 4", "friends, 50% in one home, 4")
             for variant in list(VARIANTS)[1:]]
    rows = run_tasks(one_run, jobs, args.workers)
    save("r36_live", "R36. One live session shared by a few people", report(rows, args.seeds, args.periods), rows,
         started, **{"worker processes": args.workers})


if __name__ == "__main__":
    main()
