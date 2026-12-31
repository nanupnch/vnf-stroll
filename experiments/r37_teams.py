"""R37. The rules of R36 on measured teams: who works when and where in public software projects, over half a year.

Every project gets one live session that its people share while they work. A working period runs from an hour before the
first commit to the last one, as long as at most four hours lie between two; people live where the clock of their
commits says. The first 8 weeks give last week's site, the timetable, the payback horizon and the forecast (by the hour
of the week); the next 18 weeks are judged, in steps of five minutes. "Spread": no part of the world (Americas; Europe,
Africa and Middle East; Asia and Pacific) has more than 60% of the working time in the first 8 weeks. Every project is
one independent measurement. Commits show only part of the time that people work, so sessions are emptier than in life;
two variants assume more.

    python -m experiments.r37_teams --workers 5
"""

from __future__ import annotations

import argparse
import collections
import time

import numpy as np

from experiments.common import md_table, run_tasks, save, select
from experiments.live_demand import forecast, homes, live_session, round_trips, teams, working_hours
from experiments.r36_live import (FEW, PRICES, UNIT, all_rules, gain_table, measured, rule_table, share_table,
                                  side_by_side, total_table)

WEEK, STEP = 7 * 1440, 5.0
TRAIN, TEST = 8 * WEEK, 18 * WEEK
SPREAD, SETTLED = "spread over the world", "mostly in one part"
VARIANTS = {"as measured": dict(gap=240, before=60),
            "from two hours before, gaps up to eight": dict(gap=480, before=120),
            "from four hours before, gaps up to twelve": dict(gap=720, before=240)}


def part_of_world(region: str) -> str:
    """The part of the world of a cloud region."""
    kind = region.split("-")[0]
    return ("Asia and Pacific" if kind == "ap" else "Americas" if kind in ("us", "ca", "mx", "sa")
            else "Europe and Africa")


def largest_part(users, places) -> float:
    """The largest share of the first weeks' working time in one part of the world."""
    time_in = collections.Counter()
    for a, b, p in users:
        if a < TRAIN:
            time_in[part_of_world(places[p])] += min(b, TRAIN) - a
    return max(time_in.values()) / sum(time_in.values()) if time_in else 1.0


def chosen(places) -> list[tuple]:
    """(project, group, largest part's share) of every project whose log was not cut."""
    out = []
    for project, commits in teams():
        top = largest_part(working_hours(commits, places), places)
        out.append((project, SPREAD if top <= 0.6 else SETTLED, top))
    return out


def one_team(project, group, stranger, variant, prices) -> list[dict]:
    places, rtt = round_trips()
    log = dict(teams())
    users, others = (working_hours(log[p], places, **VARIANTS[variant]) for p in (project, stranger))
    before, now = live_session(users, 0, TRAIN, rtt, step=STEP), live_session(users, TRAIN, TEST, rtt, step=STEP)
    if not before.people.any() or not now.people.any():
        return []
    ahead, wrong = (forecast(x, users, TRAIN, TEST, rtt, STEP, cycle=168) for x in (users, others))
    rows = []
    for name in prices:
        pause, fixed = UNIT * PRICES[name][0], UNIT * PRICES[name][1]
        rules = all_rules(now, before, ahead, wrong, pause, fixed, rtt.max(), int(WEEK / STEP), STEP)
        rows += measured(rules, now.people, TEST / 1440, project=project, group=group, variant=variant, price=name,
                         authors=len(homes(log[project])), present=now.people.sum() / TEST,
                         busy=float((now.people > 0).mean()))
    return rows


def report(rows) -> str:
    base = select(rows, variant="as measured")
    prices = [p for p in PRICES if select(base, price=p)]
    few = [p for p in FEW if p in prices]
    six = ("first joiner", "last week's site", "planned opening", "lazy", "plan, limited", "optimum")
    size = lambda x: len({r["project"] for r in select(base, group=x)})
    groups = [g for g in (SPREAD, SETTLED) if size(g)]
    about = [[g, size(g)] + [f"{np.median([r[k] for r in select(base, group=g, rule='lazy', price=prices[0])]):.2g}"
                             for k in ("authors", "present", "busy")] for g in groups]
    present = {r["project"]: r["present"] for r in base}
    single = [[x.split("/")[-1], f"{present[x]:.2f}", *line]
              for x, *line in side_by_side(select(base, group=groups[0]), "project", few, six)]
    other = [[v, *line] for v in dict.fromkeys(r["variant"] for r in rows)
             for line in side_by_side(select(rows, variant=v), "group", few, six)]
    about = md_table(["projects", "number", "people with a known place (median)", "present on average",
                      "share of the time in use"], about)
    return f"""Mean round trip per person present in ms, with the moves counted as delay; every project counts the same.
"Limited": with the spending limit over today's rule, "first joiner".

{about}

**What moving is worth.** The three rules that never move a running session, and how much less the limited plan costs
than the best one of them (± one standard error over the projects).

{gain_table(base, "group", prices)}

**The totals behind it**: lazy / plan, limited / optimum.

{total_table(base, "group", prices)}

**Which rule is needed.** Mean above the optimum in ms over the two groups of projects (the worse group).

{rule_table(base, "group", prices)}

**How much of the possible gain a rule keeps** in the projects that are {SPREAD}.

{share_table(select(base, group=groups[0]), "group", prices)}

**Project by project** ({groups[0]}): {" / ".join(six)}.

{md_table(["project", "present on average", *few], single)}

**More time at work than the commits show**: {" / ".join(six)}.

{md_table(["working period", "projects", *few], other)}
"""


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    projects = chosen(round_trips()[0])
    jobs = [(name, group, projects[(i + 1) % len(projects)][0], variant,
             list(PRICES) if variant == "as measured" else FEW)
            for variant in VARIANTS for i, (name, group, _) in enumerate(projects)]
    rows = run_tasks(one_team, jobs, args.workers)
    save("r37_teams", "R37. One live session per measured team", report(rows), rows, started,
         **{"worker processes": args.workers})


if __name__ == "__main__":
    main()
