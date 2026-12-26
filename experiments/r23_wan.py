"""R23: a wide-area network of clusters, where the optimum moves often.

On the k = 8 fat-tree (diameter 6) never moving is 8.1% above OPT in its worst run (R13), and in R14's runs
on the 8 x 8 grid (diameter 14) OPT spends at most 11.5% of its cost on migration. Here the network is
``wan_graph``: 59 nodes, six 2x3 metro clusters linked in a ring by 4-hop transit paths plus one 6-hop chord
(diameter 20), with demand that lives in one cluster and shifts to another with probability 0.15 per epoch, so
that OPT spends 11 to 44% of its cost on moving.

Policies evaluated against the exact offline optimum (% above OPT, and the same after subtracting the
placement-independent floor from both): never move, TOM on the last interval, lazy, NOM, page lift, shape
phase, phase TOM, phase TOM with moves weighed, and R19's learned forecast, told when epochs begin or not
(online), each followed and guarded by phase TOM (Theorem 3 (ii), eps = 1, floor = "min", gamma set on the
first interval). The best fixed placement in hindsight is a reference.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import policy_table, run_tasks, save, select, values
from experiments.forecasts import forecast_rows, learned_plans
from experiments.scenarios import BEST_FIXED, measure, move_share, wan_run
from vnfstroll.online import Lazy, Nom, PageLift, PhaseTom, ShapePhase, TomLast, adjacency
from vnfstroll.reduction import shape_table

POLICIES = (BEST_FIXED, "never move", "TOM, last interval", "lazy", "NOM", "page lift", "shape phase", "phase TOM",
            "phase TOM, moves weighed", "follow learned forecast", "guarded learned forecast",
            "follow online learned forecast", "guarded online learned forecast")


def task(n, seed, rhos, splits, w):
    run = wan_run(seed, n)
    start, D, rows = run.start, run.D, []
    adj, shapes = adjacency(D), shape_table(D, n)
    for rho in rhos:
        mu = rho * run.lam
        opt, opt_path = run.optimum(mu)

        def make(s):
            return [TomLast(start, mu, D, n), Lazy(start, mu, D, n), Nom(start, mu, D, n, adj=adj),
                    PageLift(start, mu, D, n, 1.0, shapes), ShapePhase(start, mu, D, n, 1.0, shapes=shapes),
                    PhaseTom(start, mu, D, n, 1.0, weigh_moves=True)]
        columns = dict(rho=rho, opt_move_share=move_share(run, mu, opt, opt_path))
        rows += forecast_rows(run, mu, opt, opt_path, learned_plans(run, mu, w), splits, **columns)
        rows += [dict(r, eta="") for r in measure(run, opt, make, splits, **columns)]
    return rows


def report(rows) -> str:
    share = values(select(rows, policy="never move", s=min(r["s"] for r in rows)), "opt_move_share")
    out = [f"59-node unit-link WAN (diameter 20). OPT spends {np.mean(share):.1f}% "
           f"({min(share):.1f}–{max(share):.1f}%) of its cost on moving.",
           "% above the exact offline optimum: mean over runs (worst run in parentheses).", ""]
    moves = [("OPT move %", lambda part: f"{np.mean(values(part, 'opt_move_share')):.1f}%")]
    for n in dict.fromkeys(r["n"] for r in rows):
        out += [f"## n = {n}", "", policy_table(select(rows, n=n), ("rho", "s"), POLICIES, extra=moves), ""]
    out += ["## Over all runs: total % above OPT", "", policy_table(rows, ("n",), POLICIES), "",
            policy_table(rows, ("network",), POLICIES), "",
            "## Over all runs: % above OPT after subtracting the floor from both", "",
            policy_table(rows, ("network",), POLICIES, "above_floor")]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.5, 1.5, 3.0])
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = [(n, seed, args.rho, args.splits, args.window) for n in (2, 3) for seed in range(args.seeds)]
    rows = run_tasks(task, jobs, args.workers)
    save("r23_wan", "R23: a wide-area network of clusters", report(rows), rows, started, **{
        "network": "59-node unit-link multi-cluster WAN, diameter 20, 30 VM pairs, 48 epochs",
        "runs": f"n = 2 and 3, {args.seeds} seeds, rho = {args.rho}, splits = {args.splits}"})


if __name__ == "__main__":
    main()
