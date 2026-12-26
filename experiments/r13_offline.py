"""R13: the exact offline optimum for R11, and how often to decide.

R11 compares its policies with the best sequence over nine placements (the optimum for the mean
traffic and for each busy pod). Here the reference is the exact offline optimum: the best sequence over
every placement of the chain with the traffic of every epoch known in advance, by dynamic programming
over all injective placements (``exact/offline.py``, n = 3 on the k = 8 fat-tree). For n = 5, whose table
would need 80^5 entries, the same dynamic program runs on the placements that a lower bound cannot rule
out (``exact/pruned.py``). The optimal sequence is re-costed by the independent checker.

Second, R11's policies decide once per epoch and the busy pod changes at epoch boundaries, so a policy
that only uses the traffic it has seen is one epoch late after every change. Here each epoch is split
into s equal decision intervals and those policies (TOM on the last interval, the lazy rule) decide at
every interval. The traffic still changes only at epoch boundaries, so the offline optimum is the same
for every s: moving within an epoch never helps.

Same workloads, busy-pod processes and values of rho as R11.
"""

from __future__ import annotations

import argparse
import time

from experiments.common import policy_table, run_tasks, save, select
from experiments.r11_migration import POLICIES, hops_cell, simulate
from experiments.scenarios import PROCESSES, fat_tree_run

REACTIVE = ("TOM, last epoch", "lazy", "never move")     # the policies that are defined per interval


def task(seed, process, n, n_epochs, rhos, splits):
    rows, run = [], fat_tree_run(seed, process, n, n_epochs)
    for rho in rhos:
        mu = rho * run.lam
        opt, path = run.optimum(mu)
        rows.append(dict(process=process, seed=seed, rho=rho, s=1, policy="offline optimum", above=0.0,
                         hops_per_epoch=round(run.moved(path) / n_epochs, 4)))
        for s in splits:
            for policy, (cost, moved) in simulate(run.world, [pod for pod in run.seq for _ in range(s)],
                                                  mu * s, process).items():
                if s == 1 or policy in REACTIVE:
                    rows.append(dict(process=process, seed=seed, rho=rho, s=s, policy=policy,
                                     above=round(100.0 * (cost / s / opt - 1.0), 6),
                                     hops_per_epoch="" if moved == "" else round(moved / n_epochs, 4)))
    return rows


def report(rows) -> str:
    once = select(rows, s=1)
    return "\n".join([
        "% above the exact offline optimum of the same run. Costs are totals over the epochs, communication plus "
        "migration; ρ = μ / Λ as in R11. s is the number of decision intervals per epoch; s = 1 is R11. In the last "
        "table an epoch in a policy's name is one interval.", "",
        "## One decision per epoch: mean (worst) over workloads and busy-pod processes", "",
        policy_table(once, ("rho",), POLICIES), "",
        "## One decision per epoch: mean over workloads (hops moved per epoch)", "",
        policy_table(once, ("process", "rho"), ("offline optimum",) + POLICIES, cell=hops_cell), "",
        "## s decisions per epoch, without knowledge of the coming traffic: mean (worst) over workloads", "",
        policy_table(rows, ("process", "rho", "s"), REACTIVE)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.002, 0.02, 0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = [(seed, process, args.n, args.epochs, args.rho, args.splits) for process in PROCESSES
            for seed in range(args.seeds)]
    rows = run_tasks(task, jobs, args.workers)
    save("r13_offline" if args.n == 3 else f"r13_offline_n{args.n}",
         "R13: the exact offline optimum for R11, and how often to decide", report(rows), rows, started, **{
             "fat-tree": f"k = 8, unweighted, 1000 VM pairs, busy-pod share q = 0.7, n = {args.n}",
             "epochs": f"{args.epochs} per run, {args.seeds} workloads; decision intervals per epoch: {args.splits}"})


if __name__ == "__main__":
    main()
