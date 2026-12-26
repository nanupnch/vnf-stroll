"""R20: online baselines from the literature on R18's runs, against the exact offline optimum.

- The lazy (rent-or-buy) rule with tolerance eta: move to the last interval's optimum once the cost lost since
  the last move, against each interval's own optimum, reaches eta times the cost of moving there. Its trigger
  has the form used by Zhang et al. (JSAC 2013) and by Zhang, Liu and Zeng (ToN 2021); the loss and the target
  are ours. eta = 1 is R11's lazy rule.
- NOM (Tziritas et al., TCC 2020) for a chain: per-neighbour counters of what a one-link move would have
  saved, a move once a counter reaches twice the move's cost, and counters that start afresh after a move and
  once the traffic since they started reaches 3.5 times the cost of moving the whole chain one link; the
  neighbours are the placements in which every function moves at most one link.
- The best fixed placement in hindsight, never moving, the shape phase, phase TOM and phase TOM with moves
  weighed (R18), for reference.

Runs: R18's k = 8 fat-tree (n = 3, five workloads, three busy-pod processes), R18's 8 x 8 grid (n = 2
and 3), and Theorem 1's network against its adversary.
"""

from __future__ import annotations

import argparse
import time

from experiments.common import RESULTS, policy_table, run_tasks, save, write_csv
from experiments.r18_online import network_tables
from experiments.scenarios import (BEST_FIXED, GRID_PROCESSES, PROCESSES, adversary_rows, adversary_table, fat_tree_run,
                                   fixed_rows, grid_run, measure)
from vnfstroll.online import Lazy, NeverMove, Nom, PhaseTom, ShapePhase, adjacency
from vnfstroll.reduction import shape_table

POLICIES = ("never move", "lazy", "lazy, tolerance 2", "lazy, tolerance 4", "NOM", "shape phase", "phase TOM",
            "phase TOM, moves weighed")


def policies(start, mu, D, n, shapes=None, adj=None):
    return [NeverMove(start, mu, D, n), Lazy(start, mu, D, n), Lazy(start, mu, D, n, 2.0), Lazy(start, mu, D, n, 4.0),
            Nom(start, mu, D, n, adj=adjacency(D) if adj is None else adj),
            ShapePhase(start, mu, D, n, 1.0, shapes=shapes),
            PhaseTom(start, mu, D, n, 1.0), PhaseTom(start, mu, D, n, 1.0, weigh_moves=True)]


def task(network, n, process, seed, n_epochs, rhos, splits):
    run = (fat_tree_run if network == "fat-tree" else grid_run)(seed, process, n, n_epochs)
    shapes, adj = shape_table(run.D, n), adjacency(run.D)
    rows = []
    for rho in rhos:
        mu = rho * run.lam
        opt = run.optimum(mu)[0]
        rows += fixed_rows(run, mu, opt, splits, rho=rho)
        rows += measure(run, opt, lambda s: policies(run.start, mu, run.D, n, shapes, adj), splits, rho=rho)
    return rows


def report(rows, adversary) -> str:
    out = ["% above the exact offline optimum: mean over runs (worst run in parentheses); ρ per epoch, s decision",
           "intervals per epoch.", "",
           "## Theorem 1's network (d = 1000): cost over the optimum", "", adversary_table(adversary, POLICIES), ""]
    names = (BEST_FIXED, *POLICIES)
    out += network_tables(rows, names)
    out += ["## Over all runs: mean (worst)", "", policy_table(rows, ("network",), names), "",
            "## % above the optimum after subtracting the placement-independent floor from both: mean (worst)", "",
            policy_table(rows, ("network",), names, "above_floor")]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--fattree-seeds", type=int, default=5)
    ap.add_argument("--fattree-rho", type=float, nargs="+", default=[0.002, 0.02, 0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--grid-seeds", type=int, default=5)
    ap.add_argument("--grid-rho", type=float, nargs="+", default=[0.03, 0.3, 3.0])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    adversary = adversary_rows(policies)
    jobs = [("fat-tree", 3, process, seed, args.epochs, args.fattree_rho, args.splits)
            for process in PROCESSES for seed in range(args.fattree_seeds)]
    jobs += [("grid", n, process, seed, args.epochs, args.grid_rho, args.splits)
             for n in (2, 3) for process in GRID_PROCESSES for seed in range(args.grid_seeds)]
    rows = run_tasks(task, jobs, args.workers)
    write_csv(RESULTS / "r20_two_groups.csv", adversary)
    save("r20_baselines", "R20: online baselines from the literature", report(rows, adversary), rows, started, **{
        "two groups": "n = 1 to 4, d = 100 and 1000, 400 intervals against Theorem 1's adversary",
        "fat-tree": f"k = 8, R11's workloads (1000 VM pairs, q = 0.7), n = 3, {args.fattree_seeds} workloads",
        "grid": f"8 x 8, R14's hotspots, 40 VM pairs, {args.grid_seeds} seeds per process, n = 2 and 3",
        "epochs": f"{args.epochs} per run, split into {args.splits} decision intervals"})


if __name__ == "__main__":
    main()
