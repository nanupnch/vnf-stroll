"""R27: online chain migration on a 5G/edge network driven by the Milan mobile traffic.

Traffic: one week (Monday 4 to Sunday 10 November 2013) of the Telecom Italia Milan internet activity,
1,008 ten-minute intervals, condensed by ``experiments.milan`` from the public data (ODbL). The central
96 x 96 squares (97% of the activity) are grouped into zones, one edge site per zone, and the sites
form a grid with unit links:

- 6 x 6 sites (zones of 16 x 16 squares, about 3.8 km), a chain of n = 3 functions, Eq. 1's uniform volume
  or R25's NFV profile;
- 12 x 12 sites (zones of 8 x 8 squares, about 1.9 km), a chain of n = 2, uniform volume.

Each zone's traffic enters at its site, passes through the chain and returns (an edge service: s = t).
Workloads:

- city: all the activity;
- surge q: the activity above each zone's q-th percentile over the week (q = 50, 75, 90): the load that a
  provisioned base deployment does not absorb, served by one extra chain. The levels use the week itself;
- surge 90, last day: the same with the level of each interval taken from the 24 hours before it, so that
  nothing of the workload uses later traffic; it starts on the second day.

Moving costs mu_j = rho * mean Lambda * nu_j for rho = 0.03, 0.3, 3, where Lambda is the traffic of one
interval. The chain starts at the best placement for the first interval with traffic. Policies: those of
``experiments.measured``.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import DATA, guard_summary, mean_of, policy_table, run_tasks, save, share
from experiments.measured import POLICIES, evaluate
from experiments.scenarios import Run, busy_start, grid, profile
from vnfstroll import Flows, weighted_instance

STEP = 10                                        # minutes per interval
DAY = 24 * 60 // STEP
NETWORKS = {"6 x 6": (6, 3, ("uniform", "NFV")), "12 x 12": (12, 2, ("uniform",))}      # side, n, profiles
WORKLOADS = ("city", "surge 50", "surge 75", "surge 90", "surge 90, last day")


def zone_traffic(internet: np.ndarray, side: int) -> np.ndarray:
    """(side * side zones, intervals) traffic of the central 96 x 96 squares."""
    x = internet.reshape(100, 100, -1)[2:98, 2:98].astype(float)
    k = 96 // side
    return x.reshape(side, k, side, k, -1).sum(axis=(1, 3)).reshape(side * side, -1)


def overflow(zones: np.ndarray, workload: str) -> tuple[np.ndarray, int]:
    """The workload's traffic and the interval of the week at which it starts."""
    if workload == "city":
        return zones, 0
    q = float(workload.split(",")[0].split()[1])
    if not workload.endswith("last day"):
        return np.maximum(zones - np.percentile(zones, q, axis=1, keepdims=True), 0.0), 0
    level = np.stack([np.percentile(zones[:, t - DAY:t], q, axis=1) for t in range(DAY, zones.shape[1])], axis=1)
    return np.maximum(zones[:, DAY:] - level, 0.0), DAY


def task(network, workload, name, rhos, days):
    side, n, _ = NETWORKS[network]
    with np.load(DATA / "milan-week.npz") as z:
        zones = zone_traffic(z["internet"][:, :days * DAY], side)
    traffic, first = overflow(zones, workload)
    w, nu = profile(name) if name != "uniform" else (np.ones(n + 1), np.ones(n))
    g = grid(side)
    D, sites = g.distances(), np.arange(side * side)
    flows = [Flows(sites, sites, rate) for rate in traffic.T]
    epochs = [weighted_instance(g, f, n, w, D) for f in flows]
    base = dict(network=network, profile=name, workload=workload,
                share=round(float(traffic.sum() / zones[:, first:].sum()), 4))
    return evaluate(Run(g, flows, epochs, busy_start(epochs), base), nu, rhos,
                    STEP * (first + np.arange(len(epochs))), STEP)


def report(rows) -> str:
    def moves(part, _):
        return f"{part[0]['above']:+z.1f} ({part[0]['moves']})"
    opt = [("% of the traffic", lambda part: f"{100 * part[0]['share']:.1f}"),
           ("OPT moves", mean_of("opt_moves", "{:.0f}")),
           ("OPT move %", mean_of("opt_move_share")), ("OPT above floor", mean_of("opt_over_floor"))]
    surges = [r for r in rows if r["workload"] != "city"]
    return "\n".join([
        "% above the exact offline optimum over the week (ten-minute intervals), and in parentheses the number of "
        "intervals at which the policy moves. `OPT above floor`: % above serving every interval at its best placement "
        "with free moves. `best fixed placement` is the best single placement for the week in hindsight.", "",
        policy_table(rows, ("network", "profile", "workload", "rho"), POLICIES, extra=opt, cell=moves), "",
        "## Mean (worst) over networks and profiles", "", policy_table(rows, ("workload", "rho"), POLICIES), "",
        policy_table(rows, ("workload",), POLICIES), "",
        "## Share of the surge runs in which a policy costs less than the best fixed placement", "",
        policy_table(surges, ("rho",), POLICIES, "beats_fixed", cell=share), "",
        "## The guards", "", guard_summary(rows)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.03, 0.3, 3.0])
    ap.add_argument("--days", type=int, default=7, choices=range(2, 8),
                    help="only the first days of the week ('surge 90, last day' starts on the second)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = [(network, workload, name, args.rho, args.days) for network, (_, _, names) in NETWORKS.items()
            for name in names for workload in WORKLOADS]
    rows = run_tasks(task, jobs, args.workers)
    save("r27_milan", "R27: 5G/edge chain migration on the Milan traffic", report(rows), rows, started, **{
        "traffic": f"Telecom Italia Milan internet activity, {args.days} days from Monday 4 Nov 2013, ten-minute "
                   "intervals (ODbL)",
        "networks": "6 x 6 edge sites (n = 3) and 12 x 12 edge sites (n = 2), unit-link grids",
        "runs": f"rho = {args.rho}"})


if __name__ == "__main__":
    main()
