"""R24: a search for bad traffic on small graphs, and R17's n = 5 solver on six instances.

1. Hill climb over traffic on small unit-link graphs (path, ring, star, 3x3 grid; 40 intervals, one unit
   flow per interval between any two nodes; n = 1, 2, 3; n*rho in {0.5, 1.0, 2.0}) that maximizes
   cost(ALG) / OPT for phase TOM, phase TOM with moves weighed and the shape phase. What it finds are
   lower bounds on the policies' worst cases; R30 and R33 compute exact ones for fewer kinds of traffic.
2. Six n = 5, k = 8 fat-tree instances solved by ``exact/pruned.py`` (three busy-pod processes x rho in
   {0.02, 0.3}, seed 0): the duality gap, the placements kept per epoch out of 80! / 75! = 2.885e9, and the
   time for the bound and the dynamic program.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from experiments.common import RESULTS, md_table, run_tasks, save, select, write_csv
from experiments.games import cycle, path, star
from experiments.scenarios import PROCESSES, Run, fat_tree_run, grid
from vnfstroll import Flows, Graph, chain_instance
from vnfstroll.exact import offline_optimum, offline_optimum_pruned
from vnfstroll.online import PhaseTom, ShapePhase, run as play

GRAPHS = {"path-7": path(7), "ring-8": cycle(8), "star-7": star(6), "grid-3x3": grid(3)}
POLICIES = {
    "phase TOM": lambda *setup: PhaseTom(*setup, 1.0),
    "phase TOM, moves weighed": lambda *setup: PhaseTom(*setup, 1.0, weigh_moves=True),
    "shape phase": lambda *setup: ShapePhase(*setup, 1.0),
}


def climb(graph: Graph, n: int, mu: float, make, intervals: int, steps: int, rng) -> float:
    """The largest cost(ALG) / OPT on a walk that changes one interval's flow at a time and never goes down;
    the optimum of the final traffic is re-costed by the independent checker."""
    D, m, start = graph.distances(), graph.num_nodes, tuple(range(n))
    flows = [Flows.single(int(s), int(t)) for s, t in rng.integers(0, m, size=(intervals, 2))]
    epochs = [chain_instance(graph, f, n, D) for f in flows]

    def ratio(opt=None):
        _, serve, move = play(make(start, mu, D, n), epochs)
        return (serve + move) / (offline_optimum(epochs, start, mu)[0] if opt is None else opt)

    best = ratio()
    for _ in range(steps):
        t = int(rng.integers(intervals))
        old = flows[t], epochs[t]
        flows[t] = Flows.single(int(rng.integers(m)), int(rng.integers(m)))
        epochs[t] = chain_instance(graph, flows[t], n, D)
        new = ratio()
        if new >= best:
            best = new
        else:
            flows[t], epochs[t] = old
    return ratio(Run(graph, flows, epochs, start, {}).optimum(mu)[0])


def climb_task(gname: str, n: int, intervals: int, restarts: int, steps: int) -> list[dict]:
    rows, i = [], list(GRAPHS).index(gname)
    for n_rho in (0.5, 1.0, 2.0):
        for j, (pname, make) in enumerate(POLICIES.items()):
            best = max(climb(GRAPHS[gname], n, n_rho / n, make, intervals, steps,
                             np.random.default_rng([r, n, int(n_rho * 100), i, j, 24])) for r in range(restarts))
            rows.append(dict(graph=gname, n=n, n_rho=n_rho, policy=pname, worst_ratio=round(best, 4)))
    return rows


def pruned_diagnostics(processes=PROCESSES, n_epochs: int = 48) -> list[dict]:
    rows = []
    for process in processes:
        run = fat_tree_run(0, process, 5, n_epochs)
        for rho in (0.02, 0.3):
            started = time.perf_counter()
            opt, _, info = offline_optimum_pruned(run.epochs, run.start, rho * run.lam)
            rows.append(dict(
                process=process, rho=rho, opt=round(opt, 2), bound=round(info["bound"], 2),
                gap_pct=round(100.0 * (opt - info["bound"]) / opt, 4), kept_max=info["kept_max"],
                kept_mean=round(info["kept_mean"], 1), total_chains=math.perm(run.graph.num_switches, 5),
                seconds_bound=round(info["seconds_bound"], 2), seconds_dp=round(info["seconds_dp"], 2),
                seconds_total=round(time.perf_counter() - started, 2)))
    return rows


def report(climbs, pruned) -> str:
    body = [[n, f"{n_rho:g}"] + [f"{max(r['worst_ratio'] for r in select(climbs, n=n, n_rho=n_rho, policy=p)):.2f}"
                                 for p in POLICIES] for n, n_rho in dict.fromkeys((r["n"], r["n_rho"]) for r in climbs)]
    out = ["## Part 1: hill climb on unit-link graphs (40 intervals), largest cost over the optimum found", "",
           md_table(["n", "nρ", *POLICIES], body), "",
           "## Part 2: R17's exact offline solver (k = 8 fat-tree, n = 5, 48 epochs)", ""]
    body = [[r["process"], f"{r['rho']:g}", f"{r['gap_pct']:.4f}%", f"{r['kept_max']:,}",
             f"{r['kept_mean']:.1f}", f"{r['seconds_bound']:.1f} s", f"{r['seconds_dp']:.1f} s",
             f"{r['seconds_total']:.1f} s"] for r in pruned]
    out += [md_table(["process", "ρ", "bound gap", "most kept (of 2.88e9)", "mean kept", "bound time", "DP time",
                      "total"], body)]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--intervals", type=int, default=40)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = [(graph, n, args.intervals, args.restarts, args.steps) for n in (1, 2, 3) for graph in GRAPHS]
    climbs = run_tasks(climb_task, jobs, args.workers)
    pruned = pruned_diagnostics()                    # in this process alone: its columns include times
    write_csv(RESULTS / "r24_pruned.csv", pruned)
    save("r24_diagnostics", "R24: a search for bad traffic, and R17's solver on six instances", report(climbs, pruned),
         climbs, started, **{
             "hill climb": f"path-7, ring-8, star-7, grid-3x3; {args.intervals} intervals, "
                           f"{args.restarts} restarts x {args.steps} steps",
             "pruned n = 5": "k = 8 fat-tree, n = 5, workload 0, 3 processes x rho {0.02, 0.3}"})


if __name__ == "__main__":
    main()
