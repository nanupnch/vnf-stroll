"""R28: online chain migration on two wide-area research backbones with measured traffic.

Traffic: SNDlib's dynamic demand matrices, condensed by ``experiments.sndlib`` from the public data:
- Abilene (US, 12 routers, 15 links, four time zones): every 5 minutes, March to September 2004;
- GEANT (Europe, 22 routers, 36 links, two of them to New York): every 15 minutes, May to August 2005.
Each calendar week (Monday to Sunday) with at least 95% of its matrices is one run, its matrices in time
order being the decision intervals.

Every flow s -> t of a matrix passes through one chain of n = 3 functions on the routers (a WAN service
chain, e.g. firewall -> IDS -> WAN optimizer), with Eq. 1's uniform volume or R25's NFV profile.
Workloads, as in R27: all the traffic, or the traffic of each router pair above its q-th percentile over
the same week (q = 50, 75, 90; the load a provisioned base deployment leaves to one extra chain). R29
takes the levels from the week before instead.
Distances are shortest paths over the links' great-circle lengths, in units of the mean link length.
Moving costs mu_j = rho * mean Lambda * nu_j per unit of distance, rho = 0.03, 0.3, 3, where Lambda is
the traffic of one interval.

Policies: those of ``experiments.measured``. Besides the % above the optimum, ``above_detour`` measures it
in the cost that the chain adds to what no placement avoids: every flow on its shortest path, at the
chain's smallest volume.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import run_tasks, save
from experiments.measured import POLICIES, add_detour, backbone_report, evaluate
from experiments.scenarios import profile
from experiments.sndlib import STEP, backbone, matrix_run, week_label, weeks

WORKLOADS = ("all", "surge 50", "surge 75", "surge 90")


def task(network, k, workload, name, rhos):
    g, D, traffic, minutes = backbone(network)
    now = weeks(network, minutes)[k]
    matrices = traffic[now]
    if workload != "all":
        level = np.percentile(matrices, float(workload.split()[1]), axis=0)
        matrices = np.maximum(matrices - level, 0.0)
    w, nu = profile(name)
    base = dict(network=network, week=week_label(k), workload=workload, profile=name,
                share=round(float(matrices.sum() / traffic[now].sum()), 4))
    run, unavoidable = matrix_run(g, D, matrices, w, base)
    return add_detour(evaluate(run, nu, rhos, minutes[now], STEP[network]), unavoidable)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.03, 0.3, 3.0])
    ap.add_argument("--max-weeks", type=int, help="only the first weeks of each network")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    found = {network: sorted(weeks(network, backbone(network)[3]))[:args.max_weeks] for network in STEP}
    jobs = [(network, k, workload, name, args.rho) for network, ks in found.items() for k in ks
            for workload in WORKLOADS for name in ("uniform", "NFV")]
    rows = run_tasks(task, jobs, args.workers)
    share = [("% of the traffic", lambda part: f"{100 * np.mean([r['share'] for r in part]):.0f}")]
    save("r28_backbone", "R28: chain migration on wide-area backbones with measured traffic",
         backbone_report(rows, POLICIES, share), rows, started, **{
             "traffic": "SNDlib dynamic demand matrices: Abilene (5 min, Mar-Sep 2004), GEANT (15 min, May-Aug 2005)",
             "runs": f"n = 3, rho = {args.rho}, weeks per network {({k: len(v) for k, v in found.items()})}"})


if __name__ == "__main__":
    main()
