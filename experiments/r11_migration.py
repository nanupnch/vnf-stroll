"""R11: migration over many epochs, against the cost of moving.

Eq. 8 adds a one-off migration cost (mu per hop a VNF moves) to a communication cost per unit of time,
so what a move is worth depends on how long the new traffic lasts. Here time is explicit: the traffic
is constant within an epoch, an epoch's communication cost is its Eq. 1 cost, and the moving cost is
set by rho = mu / Lambda, the cost of moving one VNF one hop relative to carrying all of the traffic
over one hop for one epoch.

The traffic is a fixed set of 1000 VM pairs on an unweighted k = 8 fat-tree with a busy pod (70% of the
traffic has its source there) that changes from epoch to epoch: in turn through the pods (cyclic),
staying with probability 0.9 (sticky), or drawn at random every epoch (random).

Policies, all starting from the placement that is optimal for the long-run mean traffic:
- never move;
- TOM, traffic known: the exact TOM optimum for the epoch's own traffic (Eq. 8 as posed, epoch by epoch);
- mPareto, traffic known: the paper's Algo. 5 towards the epoch's TOP optimum;
- TOM, last epoch: the exact TOM optimum for the previous epoch's traffic (the traffic of the coming
  epoch is not known yet);
- TOM, forecast: the exact TOM optimum for the expected traffic of the coming epoch, given the last
  busy pod and how the busy pod moves (the next pod in turn; the same pod with probability 0.9; any pod);
- lazy: stay until the cost lost since the last move, against each epoch's own optimum, reaches the
  cost of moving to the previous epoch's optimum; then move there (rent or buy);
- hindsight: the best sequence over the placements {optimum for the mean, optimum for each busy pod},
  with the whole future known (a dynamic program over epochs).
The free bound re-places the chain optimally every epoch at no cost; no policy can do better.
Every TOM and TOP instance is solved exactly by branch and bound. R13 measures the same policies against
the exact offline optimum.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import mean_of, policy_table, run_tasks, save, values
from experiments.scenarios import PROCESSES, World, fat_tree_run

POLICIES = ("never move", "TOM, traffic known", "mPareto, traffic known", "TOM, last epoch", "TOM, forecast", "lazy",
            "hindsight", "free bound")


def forecast(process: str, last: int, k: int) -> np.ndarray:
    """Probability of each pod being the busy one in the coming epoch, given the last busy pod."""
    if process == "cyclic":
        return np.eye(k)[(last + 1) % k]
    if process == "random":
        return np.full(k, 1.0 / k)
    w = np.full(k, 0.1 / (k - 1))
    w[last] = 0.9
    return w


def simulate(world: World, seq: list[int], mu: float, process: str) -> dict:
    """Total cost (communication + migration) and hops moved of every policy over the epochs."""
    out = {}

    def run(decide):
        p, total, moved = world.start, 0.0, 0.0
        for e, pod in enumerate(seq):
            new = decide(e, pod, p)
            step = world.hops(p, new)
            total += mu * step + world.cost(pod, new)
            moved += step
            p = new
        return total, moved

    out["never move"] = run(lambda e, pod, p: p)
    out["TOM, traffic known"] = run(lambda e, pod, p: world.tom(pod, p, mu))
    out["mPareto, traffic known"] = run(lambda e, pod, p: world.frontier(pod, p, mu))
    out["TOM, last epoch"] = run(lambda e, pod, p: p if e == 0 else world.tom(seq[e - 1], p, mu))
    k = world.ft.k
    out["TOM, forecast"] = run(
        lambda e, pod, p: p if e == 0 else world.tom_expected(forecast(process, seq[e - 1], k), p, mu))

    lost = 0.0

    def lazy(e, pod, p):
        nonlocal lost
        if e == 0:
            return p
        last = seq[e - 1]
        lost += world.cost(last, p) - world.cost(last, world.best[last])
        target = world.best[last]
        if lost >= mu * world.hops(p, target) and tuple(target) != tuple(p):
            lost = 0.0
            return target
        return p

    out["lazy"] = run(lazy)

    cands = [world.start] + world.best
    move = np.array([[world.hops(a, b) for b in cands] for a in cands])
    value = mu * move[0] + np.array([world.cost(seq[0], c) for c in cands])
    hops = move[0].copy()
    for pod in seq[1:]:
        through = value[:, None] + mu * move
        arg = through.argmin(axis=0)
        value = through[arg, np.arange(len(cands))] + np.array([world.cost(pod, c) for c in cands])
        hops = hops[arg] + move[arg, np.arange(len(cands))]
    j = int(np.argmin(value))
    out["hindsight"] = (float(value[j]), float(hops[j]))
    out["free bound"] = (sum(world.cost(pod, world.best[pod]) for pod in seq), "")
    return out


def hops_cell(rows: list[dict], column: str) -> str:
    """Mean of a column in %, and in parentheses the mean number of hops the chain moves per epoch."""
    moved = values(rows, "hops_per_epoch")
    return f"{np.mean(values(rows, column)):+z.1f}" + (f" ({np.mean(moved):.1f})" if moved else "")


def task(seed, n, n_epochs, rhos):
    rows = []
    for process in PROCESSES:
        run = fat_tree_run(seed, process, n, n_epochs)
        volume = sum(f.total_rate for f in run.flows)
        for rho in rhos:
            out = simulate(run.world, run.seq, rho * run.lam, process)
            best = out["hindsight"][0]
            rows += [dict(process=process, n=n, seed=seed, rho=rho, policy=policy,
                          cost_per_unit=round(cost / volume, 6),
                          above=round(100.0 * (cost / best - 1.0), 6),
                          hops_per_epoch="" if moved == "" else round(moved / n_epochs, 4), mean_rate=round(run.lam, 3))
                     for policy, (cost, moved) in out.items()]
    return rows


def report(rows) -> str:
    lam = np.mean(values(rows, "mean_rate"))
    best = ("cost per unit of traffic, hindsight", lambda part: mean_of("cost_per_unit", "{:.3f}")(
        [r for r in part if r["policy"] == "hindsight"]))
    return "\n".join([
        "% above the hindsight policy, mean over workloads, and in parentheses the hops that the chain moves per "
        "epoch. Costs are totals over the epochs, communication plus migration. Hindsight knows the whole future but "
        "uses only nine placements: the optimum for the mean traffic and for each busy pod. The free bound is below "
        f"every policy. With the rates of this workload (Λ = {lam:.3g} per epoch), the paper's μ = 10⁴ and 10⁵ are ρ = "
        f"{1e4 / lam:.4f} and {1e5 / lam:.3f}.", "",
        policy_table(rows, ("process", "n", "rho"), POLICIES, extra=[best], cell=hops_cell)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--rho", type=float, nargs="+", default=[0.002, 0.02, 0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    started = time.perf_counter()
    rows = run_tasks(task, [(seed, n, args.epochs, args.rho) for n in args.n for seed in range(args.seeds)],
                     args.workers)
    rows.sort(key=lambda r: PROCESSES.index(r["process"]))
    save("r11_migration", "R11: migration over many epochs, against the cost of moving",
         report(rows), rows, started, **{
        "fat-tree": "k = 8, unweighted, 1000 VM pairs, busy-pod share q = 0.7",
        "epochs": f"{args.epochs} per run, {args.seeds} workloads"})


if __name__ == "__main__":
    main()
