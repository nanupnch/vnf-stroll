"""R14: how close is migrating a chain to migrating one heavy page?

For each run, with the traffic of every epoch known in advance:
- OPT, the exact offline optimum of the chain, re-costed by the independent checker;
- P, the offline optimum of the heavy page: one point that pays A + B per epoch and n mu per hop moved,
  from the best function's start (Lemma 1 of ``reduction.py``: OPT >= P);
- L = (n - 1) * sum_t Lambda_t, a floor that every chain pays (Lemma 1: OPT >= L);
- the chain that follows the page's optimum from the first function's start with a fixed shape (the Reduction
  theorem's lift), whose cost is at most (2 - 1/n) times that optimum + 4 L plus the first move, re-costed by
  the checker.

Networks:
- an 8 x 8 grid (diameter 14), n = 2 and 3. Each epoch most VM pairs have their source near one
  hotspot and their destination near another; the rest are uniform. The hotspots either drift (to a
  random neighbour with probability 0.3 per epoch) or jump (to a random node with probability 0.1).
- the k = 8 fat-tree of R11 (n = 3, busy pod cyclic, sticky or random).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import md_table, run_tasks, save, select, values
from experiments.scenarios import GRID_PROCESSES, PROCESSES, fat_tree_run, grid_run, move_share, recost
from vnfstroll import Checker
from vnfstroll.exact import offline_optimum
from vnfstroll.reduction import floor_cost, lift, page_instances, shape_table


def task(network, process, n, seed, n_epochs, rhos):
    run = (grid_run if network == "grid" else fat_tree_run)(seed, process, n, n_epochs)
    shapes, checker, pages, rows = shape_table(run.D, n), Checker(run.graph), page_instances(run.epochs), []
    for rho in rhos:
        mu = rho * run.lam
        opt, path = run.optimum(mu)
        P = min(offline_optimum(pages, (v,), n * mu)[0] for v in run.start)
        _, page = offline_optimum(pages, run.start[:1], n * mu)
        chain = lift(page, run.start[0], shapes, run.D)
        followed = recost(checker, run.flows, run.epochs[0].candidates, chain, run.start, mu)
        L = floor_cost(run.epochs)
        rows.append(dict(run.base, rho=rho, opt=opt, P=P, L=L, lift=followed,
                         opt_move_share=move_share(run, mu, opt, path),
                         above_max=100 * (opt / max(P, L) - 1), above_sum=100 * (opt / (P + L) - 1),
                         lift_above=100 * (followed / opt - 1)))
    return rows


def report(rows) -> str:
    body, by = [], ("network", "n", "process", "rho")
    for line in dict.fromkeys(tuple(r[k] for k in by) for r in rows):
        part = select(rows, **dict(zip(by, line)))
        mean = {k: np.mean(values(part, k)) for k in ("above_max", "above_sum", "lift_above", "opt_move_share")}
        worst = max(values(part, "lift_above"))
        body.append([*line[:3], f"{line[3]:g}", *(f"{mean[k]:+z.1f}" for k in ("above_max", "above_sum", "lift_above")),
                     f"{worst:+z.1f}", f"{mean['opt_move_share']:.1f}"])
    return "\n".join([
        "OPT is the exact offline optimum of the chain, P the heavy page's offline optimum (weight n, best start), L = "
        "(n − 1) Σ Λ the floor, lift the chain that follows the page's optimum from the first function's start with a "
        "fixed shape. Means over seeds; ρ = μ / Λ per epoch.", "",
        md_table(["network", "n", "process", "ρ", "OPT vs max(P, L) %", "OPT vs P + L %", "lift vs OPT %",
                  "lift vs OPT, worst %",
                  "moves in OPT %"], body)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--seeds", type=int, default=5, help="on the grid")
    ap.add_argument("--fattree-seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = [("grid", process, n, seed, args.epochs, (0.03, 0.3, 3.0)) for n in (2, 3) for process in GRID_PROCESSES
            for seed in range(args.seeds)]
    jobs += [("fat-tree", process, 3, seed, args.epochs, (0.002, 0.1, 1.0)) for process in PROCESSES
             for seed in range(args.fattree_seeds)]
    rows = run_tasks(task, jobs, args.workers)
    save("r14_heavy_page", "R14: chain migration against one heavy page", report(rows), rows, started, **{
        "grid": f"8 x 8, unit links, 40 VM pairs, {args.seeds} seeds per process",
        "fat-tree": f"k = 8, R11's workloads, {args.fattree_seeds} workloads", "epochs": f"{args.epochs} per run"})


if __name__ == "__main__":
    main()
