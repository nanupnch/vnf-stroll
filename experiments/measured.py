"""Every policy on one run of measured traffic (R27's Milan week, R28's and R29's backbone weeks), against the
exact offline optimum, and the report of the backbone runs."""

from __future__ import annotations

import numpy as np

from experiments.common import guard_summary, mean_of, policy_table, select, share
from experiments.forecasts import DayAhead
from experiments.scenarios import BEST_FIXED, Run, best_fixed, excess_pct
from vnfstroll.bounds import tune_pi, weighted_theta
from vnfstroll.online import (Guarded, Lazy, NeverMove, Nom, PhaseTom, TomLast, adjacency, best_placement, chain_cost,
                              move_cost, run as play)

POLICIES = (BEST_FIXED, "never move", "TOM, last interval", "lazy", "NOM", "phase TOM",
            "phase TOM, moves weighed", "guarded lazy", "day-ahead forecast", "guarded day-ahead")


def guarded(first, second, name: str) -> Guarded:
    """The guard of Theorem 3 (ii) with eps = 1, the floor "min" and gamma set on the first interval."""
    return Guarded(first, second, 1.0, floor="min", name=name)


def evaluate(run: Run, nu, rhos, minutes, step: int, extra=()) -> list[dict]:
    """The POLICIES for each rho (moving costs rho * mean Lambda * nu_j), one row each. ``minutes`` gives the
    wall-clock start of every interval and ``step`` their spacing, for the day-ahead forecast. ``extra``
    adds policies, each made by a callable (start, mu, D, n, theta) -> Policy.

    ``beats_fixed`` says whether a policy costs less than the best fixed placement of the whole run
    (``best_fixed``), and ``opt_over_floor`` how far the optimum is above the floor, which here is the cost of
    serving every interval at its best placement; ``above_floor`` is a policy's cost in % above the optimum after
    subtracting that floor from both (``excess_pct``)."""
    intervals, start, D, n = run.epochs, run.start, run.D, run.n
    adj = adjacency(D)
    floor = 0.0
    for e in intervals:
        floor += chain_cost(e.A, e.B, e.hop_rates, D, best_placement(e.A, e.B, e.hop_rates, D, n))
    w = intervals[0].weights
    rows = []
    for rho in rhos:
        mu = rho * run.lam * nu
        theta = None if np.allclose(w, 1.0) else weighted_theta(1.0, tune_pi(w, mu, 1.0)["K"])
        opt, path = run.optimum(mu)
        moves = [move_cost(mu, D, a, b) for a, b in zip([start, *path], path)]
        common = dict(run.base, n=n, rho=rho, opt=opt, opt_over_floor=round(100.0 * (opt / floor - 1.0), 4),
                      opt_move_share=round(100.0 * sum(moves) / opt, 2), opt_moves=sum(m > 0 for m in moves))

        def add(name, cost, moved, **guard):
            rows.append(dict(common, policy=name, above=round(100.0 * (cost / opt - 1.0), 4),
                             above_floor=round(excess_pct(cost, opt, floor), 4), moves=moved,
                             beats_fixed=int(cost < fixed_cost * (1.0 - 1e-12)),
                             **{**dict(switches="", on_first=""), **guard}))

        def phase(**kw):
            return PhaseTom(start, mu, D, n, 1.0, theta=theta, **kw)

        fixed, fixed_cost = best_fixed(run, mu)
        add(BEST_FIXED, fixed_cost, int(fixed != start))
        policies = [NeverMove(start, mu, D, n), TomLast(start, mu, D, n), Lazy(start, mu, D, n),
                    Nom(start, mu, D, n, adj=adj), phase(), phase(weigh_moves=True),
                    guarded(Lazy(start, mu, D, n), phase(), "guarded lazy"),
                    DayAhead(start, mu, D, n, minutes, step),
                    guarded(DayAhead(start, mu, D, n, minutes, step), phase(), "guarded day-ahead")]
        for policy in policies + [make(start, mu, D, n, theta) for make in extra]:
            placed, serve, move = play(policy, intervals)
            guard = {}
            if isinstance(policy, Guarded):
                guard = dict(switches=policy.switches, on_first=round(1.0 - float(np.mean(policy.followed)), 4))
            add(policy.name, serve + move, sum(a != b for a, b in zip([start, *placed], placed)), **guard)
    return rows


def add_detour(rows: list[dict], unavoidable: float) -> list[dict]:
    """Adds ``above_detour``, the % above the optimum in the cost that the chain adds to ``unavoidable`` (what
    the flows cost on their shortest paths at the chain's smallest volume, ``matrix_run``), and the share of
    the optimum that it makes up."""
    for r in rows:
        cost = r["opt"] * (1.0 + r["above"] / 100.0)
        r["above_detour"] = round(100.0 * ((cost - unavoidable) / (r["opt"] - unavoidable) - 1.0), 4)
        r["detour_share"] = round(100.0 * (r["opt"] - unavoidable) / r["opt"], 2)
    return rows


def backbone_report(rows: list[dict], policies, extra=()) -> str:
    """The tables of R28 and R29. ``extra`` adds columns to the first table of each network (``policy_table``)."""
    opt = [("OPT moves", mean_of("opt_moves", "{:.0f}")), ("OPT move %", mean_of("opt_move_share")),
           ("detour % of OPT", mean_of("detour_share"))]
    out = ["% above the exact offline optimum of each week, in the cost the chain adds to the flows' shortest paths at "
           "its smallest volume: mean over runs (worst run in parentheses). The rest of the cost no placement avoids. "
           "`best fixed placement` is the best single placement for the week in hindsight.", ""]
    for network in dict.fromkeys(r["network"] for r in rows):
        sel = select(rows, network=network)
        out += [f"## {network} ({len({r['week'] for r in sel})} weeks)", "",
                policy_table(sel, ("workload",), policies, "above_detour", extra=[*extra, *opt]), "",
                policy_table(sel, ("workload", "rho"), policies, "above_detour"), "",
                policy_table(sel, ("profile", "workload", "rho"), policies, "above_detour"), ""]
    out += ["## Total cost, % above the optimum", "", policy_table(rows, ("network", "workload"), policies), "",
            "## Share of the runs in which a policy costs less than the best fixed placement", "",
            policy_table(rows, ("network", "workload", "rho"), policies, "beats_fixed", cell=share), "",
            "## The guards", "", guard_summary(rows)]
    return "\n".join(out)
