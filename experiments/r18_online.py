"""R18: online migration of one chain when each placement is fixed before its interval's traffic is seen.

Policies (``vnfstroll/online.py``), each against the exact offline optimum of the same run:
never move; TOM on the last interval; the lazy rule; the page lift (the heavy page moves to its optimum
for each phase, the chain follows with a fixed shape); the shape phase (the best fixed shape around one
anchor for each phase's traffic); phase TOM (the chain moves to the exact optimum for each phase's traffic,
Theorem 2); phase TOM with moves weighed (Eq. 8 for the phase's traffic). A phase ends once its traffic
reaches beta n mu (beta = 1, and 4 for a variant). The best fixed placement in hindsight is a reference.

1. Theorem 1's network: two groups of n nodes, d apart, against the adversary that keeps the traffic
   in one group until the chain lies wholly in it.
2. The k = 8 fat-tree with R11's workloads and busy-pod processes, each epoch split into s decision
   intervals (n = 3, and n = 5 for the first workload).
3. The 8 x 8 grid with R14's drifting or jumping hotspots (n = 2, 3), split the same way.
ρ = μ / Λ is given per epoch; an interval carries 1/s of its epoch's traffic, so nρ per interval is
n ρ s.
"""

from __future__ import annotations

import argparse
import time

from experiments.common import RESULTS, md_table, policy_table, run_tasks, save, select, values, write_csv
from experiments.scenarios import (BEST_FIXED, GRID_PROCESSES, PROCESSES, adversary_rows, adversary_table, fat_tree_run,
                                   fixed_rows, grid_run, measure)
from vnfstroll.online import Lazy, NeverMove, PageLift, PhaseTom, ShapePhase, TomLast
from vnfstroll.reduction import shape_table

POLICIES = ("never move", "TOM, last interval", "lazy", "page lift", "shape phase", "phase TOM",
            "phase TOM, beta = 4", "phase TOM, moves weighed")


def policies(start, mu, D, n, shapes=None):
    shapes = shape_table(D, n) if shapes is None else shapes
    return [NeverMove(start, mu, D, n), TomLast(start, mu, D, n), Lazy(start, mu, D, n),
            PageLift(start, mu, D, n, 1.0, shapes), ShapePhase(start, mu, D, n, 1.0, shapes=shapes),
            PhaseTom(start, mu, D, n, 1.0), PhaseTom(start, mu, D, n, 4.0),
            PhaseTom(start, mu, D, n, 1.0, weigh_moves=True)]


def task(network, n, process, seed, n_epochs, rhos, splits):
    run = (fat_tree_run if network == "fat-tree" else grid_run)(seed, process, n, n_epochs)
    shapes = shape_table(run.D, n)
    rows = []
    for rho in rhos:
        mu = rho * run.lam
        opt = run.optimum(mu)[0]
        rows += fixed_rows(run, mu, opt, splits, rho=rho)
        rows += measure(run, opt, lambda s: policies(run.start, mu, run.D, n, shapes), splits, rho=rho)
    return rows


def network_tables(rows, names) -> list[str]:
    """Mean (worst) of every policy per network and chain length, by ρ and s."""
    out = []
    for network, n in dict.fromkeys((r["network"], r["n"]) for r in rows):
        sel = select(rows, network=network, n=n)
        out += [f"## {network}, n = {n}", "",
                policy_table(sel, ("rho", "s"), names,
                             extra=[("nρ per interval", lambda part: f"{n * part[0]['rho'] * part[0]['s']:g}")]), ""]
    return out


def report(rows, adversary) -> str:
    out = ["Ratios against the exact offline optimum; for the fat-tree and the grid, % above it, mean over",
           "workloads and processes (worst run in parentheses). ρ is per epoch; s decision intervals per epoch.", "",
           "## Theorem 1's network", "",
           "Cost over the optimum against the adversary, d = 1000, and Theorem 1's bound:", "",
           adversary_table(adversary, POLICIES), ""]
    names = (BEST_FIXED, *POLICIES)
    out += network_tables(rows, names)
    out += ["## Over all runs of a network, and the worst run of each policy", "",
            policy_table(rows, ("network", "n"), names), "",
            md_table(["network", *names],
                     [[net] + [f"{max(values(select(rows, network=net, policy=p), 'above')):+.1f}" for p in names]
                      for net in dict.fromkeys(r["network"] for r in rows)])]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--fattree-seeds", type=int, default=5)
    ap.add_argument("--n5-seeds", type=int, default=1)
    ap.add_argument("--fattree-rho", type=float, nargs="+", default=[0.002, 0.02, 0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--grid-seeds", type=int, default=5)
    ap.add_argument("--grid-rho", type=float, nargs="+", default=[0.03, 0.3, 3.0])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    adversary = adversary_rows(policies)
    # One job per value of ρ on the fat-tree, whose optimum for n = 5 takes minutes.
    jobs = [("fat-tree", n, process, seed, args.epochs, [rho], args.splits)
            for n, seeds in ((3, args.fattree_seeds), (5, args.n5_seeds))
            for process in PROCESSES for seed in range(seeds) for rho in args.fattree_rho]
    jobs += [("grid", n, process, seed, args.epochs, args.grid_rho, args.splits)
             for n in (2, 3) for process in GRID_PROCESSES for seed in range(args.grid_seeds)]
    rows = run_tasks(task, jobs, args.workers)
    write_csv(RESULTS / "r18_two_groups.csv", adversary)
    save("r18_online", "R18: online chain migration, placement fixed before the traffic is seen",
         report(rows, adversary), rows, started, **{
             "two groups": "n = 1 to 4, d = 100 and 1000, 400 intervals against Theorem 1's adversary",
             "fat-tree": f"k = 8, R11's workloads (1000 VM pairs, q = 0.7): n = 3 for {args.fattree_seeds} workloads, "
                         f"n = 5 for {args.n5_seeds}",
             "grid": f"8 x 8, R14's hotspots, 40 VM pairs, {args.grid_seeds} seeds per process, n = 2 and 3",
             "epochs": f"{args.epochs} per run, split into {args.splits} decision intervals"})


if __name__ == "__main__":
    main()
