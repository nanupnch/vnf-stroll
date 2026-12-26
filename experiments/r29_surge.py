"""R29: the surge chain of R28 with levels set from the previous week, and a week-ahead forecast.

R28 defines the overflow of a week as each router pair's traffic above its q-th percentile over that
same week, which uses the week's own traffic. Here the level of week k is the q-th percentile of each
pair's traffic over the seven days before week k starts, so the workload is known as it arrives:
    overflow_t = max(traffic_t - level_k, 0),   level_k = percentile_q(traffic over the previous week).
Weeks are those of R28 whose previous seven days hold at least 70% of their matrices (Abilene 18,
GEANT 11).

The reports also give the share of the overflow that comes from the week's five largest router pairs, and how
much of it the week-ahead forecast below predicts: in total, and at the right router pair and interval.

Besides R28's policies: a week-ahead forecast, which at the start of each day plans the offline optimum,
from its current placement, of the same day of the previous week, i.e. of max(traffic_{t - 1 week} -
level_k, 0), and follows it; the same guarded by phase TOM; and the lazy rule guarded by phase TOM with
moves weighed. The forecast and the levels use only traffic observed before week k.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import mean_of, run_tasks, save
from experiments.forecasts import Planned
from experiments.measured import POLICIES as BASE
from experiments.measured import add_detour, backbone_report, evaluate, guarded
from experiments.scenarios import profile
from experiments.sndlib import STEP, backbone, matrix_run, surge_week, week_label, weeks
from vnfstroll.online import Lazy, PhaseTom

WORKLOADS = ("surge 50", "surge 75", "surge 90")
POLICIES = BASE + ("guarded lazy, moves weighed", "week-ahead forecast", "guarded week-ahead")
COVERAGE = 0.7                                   # of the previous week's matrices


def task(network, k, workload, name, rhos):
    g, D, traffic, minutes = backbone(network)
    clock = minutes[weeks(network, minutes)[k]]
    actual, forecast, everything = surge_week(network, traffic, minutes, k, float(workload.split()[1]))
    w, nu = profile(name)
    pairs = np.sort(actual.sum(axis=0), axis=None)
    base = dict(network=network, week=week_label(k), workload=workload, profile=name,
                share=round(float(actual.sum() / everything.sum()), 4),
                five_pairs=round(float(pairs[-5:].sum() / pairs.sum()), 4),
                forecast_share=round(float(forecast.sum() / actual.sum()), 4),
                forecast_met=round(float(np.minimum(forecast, actual).sum() / actual.sum()), 4))
    run, unavoidable = matrix_run(g, D, actual, w, base)
    predicted = matrix_run(g, D, forecast, w, {})[0].epochs

    def lazy(start, mu, D, n, theta):
        return guarded(Lazy(start, mu, D, n), PhaseTom(start, mu, D, n, 1.0, weigh_moves=True, theta=theta),
                       POLICIES[-3])

    def week_ahead(start, mu, D, n, theta):
        return Planned(start, mu, D, n, predicted, clock, POLICIES[-2])

    def guarded_week_ahead(start, mu, D, n, theta):
        return guarded(week_ahead(start, mu, D, n, theta), PhaseTom(start, mu, D, n, 1.0, theta=theta), POLICIES[-1])

    rows = evaluate(run, nu, rhos, clock, STEP[network], extra=(lazy, week_ahead, guarded_week_ahead))
    return add_detour(rows, unavoidable)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.03, 0.3, 3.0])
    ap.add_argument("--max-weeks", type=int, help="only the first weeks of each network")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    found = {network: sorted(weeks(network, backbone(network)[3], COVERAGE))[:args.max_weeks] for network in STEP}
    jobs = [(network, k, workload, name, args.rho) for network, ks in found.items() for k in ks
            for workload in WORKLOADS for name in ("uniform", "NFV")]
    rows = run_tasks(task, jobs, args.workers)
    extra = [("% of the traffic", lambda part: f"{100 * np.mean([r['share'] for r in part]):.0f}"),
             ("% of the overflow from the five largest router pairs",
              lambda part: f"{100 * np.mean([r['five_pairs'] for r in part]):.0f}"),
             ("forecast / actual overflow", mean_of("forecast_share", "{:.2f}")),
             ("% of the overflow forecast at its router pair and interval",
              lambda part: f"{100 * np.mean([r['forecast_met'] for r in part]):.0f}")]
    save("r29_surge", "R29: the surge chain with levels from the previous week",
         backbone_report(rows, POLICIES, extra), rows, started, **{
             "traffic": "SNDlib dynamic demand matrices: Abilene (5 min, Mar-Sep 2004), GEANT (15 min, May-Aug 2005)",
             "runs": f"n = 3, rho = {args.rho}, levels from the previous week, "
                     f"weeks per network {({k: len(v) for k, v in found.items()})}"})


if __name__ == "__main__":
    main()
