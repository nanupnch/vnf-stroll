"""R13: the exact offline optimum for R11, and how often to decide.

R11 compares its policies with the best sequence over nine placements (the optimum for the mean
traffic and for each busy pod). Here the reference is the exact offline optimum: the best sequence over
every placement of the chain with the traffic of every epoch known in advance, by dynamic programming
over all injective placements (``exact/offline.py``; n = 3 on the k = 8 fat-tree; n = 5 would need
80^5 entries). Its sequence is re-costed by the independent checker.

Second, R11's policies decide once per epoch and the busy pod changes at epoch boundaries, so a policy
that only uses the traffic it has seen is one epoch late after every change. Here each epoch is split
into s equal decision intervals and those policies (TOM on the last interval, the lazy rule) decide at
every interval. The traffic still changes only at epoch boundaries, so the offline optimum is the same
for every s: moving within an epoch never helps.

Same workloads, busy-pod processes and values of ρ as R11.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import RESULTS, md_table, metadata, write_csv, write_report
from experiments.r11_migration import POLICIES, PROCESSES, World, pod_sequence, simulate
from vnfstroll import Checker, FatTree, paper_workload
from vnfstroll.exact import offline_optimum

REACTIVE = ("TOM, last epoch", "lazy", "never move")


def exact(world: World, seq: list[int], mu: float, checker: Checker) -> tuple[float, float]:
    """Offline optimum and its hops moved per epoch; the sequence is re-costed by the checker."""
    inst = world.inst[0]
    value, path = offline_optimum([world.inst[pod] for pod in seq], inst.index_of(world.start), mu)
    total, moved, previous = 0.0, 0.0, [int(v) for v in world.start]
    for pod, idx in zip(seq, path):
        nodes = [int(v) for v in inst.candidates[list(idx)]]
        total += checker.cost(world.state[pod], nodes, previous=previous, mu=mu)
        moved += checker.migration_distance(previous, nodes)
        previous = nodes
    if abs(total - value) > 1e-9 * value:
        raise AssertionError(f"checker cost {total} differs from the dynamic program's {value}")
    return value, moved / len(seq)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flows", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--q", type=float, default=0.7)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.002, 0.02, 0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 4, 16])
    args = ap.parse_args()
    started = time.perf_counter()
    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    checker = Checker(ft)
    rows = []
    for seed in range(args.seeds):
        flows = paper_workload(ft, args.flows, np.random.default_rng([seed, args.flows, 11]))
        world = World(ft, flows, 3, args.q, dist)
        lam = float(np.mean([s.total_rate for s in world.state]))
        for process in PROCESSES:
            seq = pod_sequence(process, args.epochs, ft.k, np.random.default_rng([seed, 11, PROCESSES.index(process)]))
            for rho in args.rho:
                mu = rho * lam
                best, best_moved = exact(world, seq, mu, checker)
                base = dict(process=process, seed=seed, rho=rho)
                rows.append(dict(base, s=1, policy="offline optimum", above=0.0, hops_per_epoch=round(best_moved, 4)))
                for s in args.splits:
                    sub = [pod for pod in seq for _ in range(s)]
                    out = simulate(world, sub, mu * s, process)
                    for policy, (cost, moved) in out.items():
                        if s > 1 and policy not in REACTIVE:
                            continue  # the other policies are not defined per interval
                        rows.append(dict(base, s=s, policy=policy, above=round(100 * (cost / s / best - 1), 6),
                                         hops_per_epoch="" if np.isnan(moved) else round(moved / args.epochs, 4)))
        print(f"workload {seed} done ({time.perf_counter() - started:.0f} s)", flush=True)
    write_csv(RESULTS / "r13_offline.csv", rows)
    meta = metadata(**{
        "fat-tree": f"k = 8, unweighted, {args.flows} VM pairs, busy-pod share q = {args.q}, n = 3",
        "epochs": f"{args.epochs} per run, {args.seeds} workloads; decision intervals per epoch: {args.splits}",
        "wall time": f"{time.perf_counter() - started:.0f} s",
    })
    write_report(RESULTS / "r13_offline.md", "R13: the exact offline optimum for R11, and how often to decide", meta,
                 report(rows, args))
    print("wrote results/r13_offline.*")


def mean(rows, key="above", **where):
    sel = [r[key] for r in rows if all(r[k] == v for k, v in where.items()) and r[key] != ""]
    return float(np.mean(sel)) if sel else float("nan")


def worst(rows, **where):
    return max(r["above"] for r in rows if all(r[k] == v for k, v in where.items()))


def report(rows, args) -> str:
    low = min(args.rho)
    finest = max(args.splits)
    cheap = [rho for rho in args.rho if rho <= 0.02]
    out = [
        "Costs are totals over the epochs (communication plus migration), as % above the exact offline",
        "optimum of the same run, mean over the workloads. ρ = μ / Λ as in R11. s is the number of",
        "decision intervals per epoch; s = 1 is R11.",
        "",
        "## Findings",
        "",
        f"- **R11's hindsight against the exact optimum.** The best sequence over nine placements is at most "
        f"{worst(rows, policy='hindsight', s=1):.2f}% above the exact offline optimum (mean "
        f"{mean(rows, policy='hindsight', s=1):.2f}%), so R11's comparisons stand; the free bound is up to "
        f"{-min(r['above'] for r in rows if r['policy'] == 'free bound'):.1f}% below the optimum.",
        f"- **Seeing the epoch's traffic first.** Per-epoch exact TOM, which knows each epoch's traffic before deciding, "
        f"is at most {max(0.0, *(worst(rows, policy='TOM, traffic known', s=1, rho=rho) for rho in cheap)):.3f}% above the "
        f"optimum for ρ ≤ 0.02: with cheap moves the greedy rule is optimal. At ρ = 0.1 it is up to "
        f"{worst(rows, policy='TOM, traffic known', s=1, rho=0.1):.1f}% above.",
        f"- **Never moving** is at most {worst(rows, policy='never move', s=1):.1f}% above the optimum on these "
        "instances, which bounds what any migration policy can save here.",
        "- **Deciding more often, without forecasts.** TOM on the last interval at ρ = "
        f"{low:g}: " + "; ".join(
            f"{p} {mean(rows, policy='TOM, last epoch', s=1, rho=low, process=p):+.1f}% with one decision per epoch, "
            f"{mean(rows, policy='TOM, last epoch', s=finest, rho=low, process=p):+.1f}% with {finest}"
            for p in PROCESSES) + ".",
        "- **Weighing a move against one short interval.** With many intervals, TOM on the last interval stops "
        "moving once a move costs more than one interval saves: at ρ = 0.02 and s = "
        f"{finest} it is " + "; ".join(
            f"{p} {mean(rows, policy='TOM, last epoch', s=finest, rho=0.02, process=p):+.1f}% "
            f"(never moving {mean(rows, policy='never move', s=1, rho=0.02, process=p):+.1f}%)" for p in PROCESSES) + ".",
        f"- **The lazy rule with {finest} intervals.** It waits until the cost lost since its last move reaches "
        "the cost of moving: " + "; ".join(
            f"{p} at ρ = 0.1: {mean(rows, policy='lazy', s=finest, rho=0.1, process=p):+.1f}% "
            f"(never moving {mean(rows, policy='never move', s=1, rho=0.1, process=p):+.1f}%)" for p in PROCESSES)
        + ". It pays off when a shift lasts (sticky) and keeps moving when it does not (cyclic, random).",
    ]
    out += ["", "## All policies, one decision per epoch", ""]
    for process in PROCESSES:
        body = []
        for policy in ("offline optimum",) + POLICIES:
            line = [policy]
            for rho in args.rho:
                moved = mean(rows, "hops_per_epoch", policy=policy, s=1, rho=rho, process=process)
                cell = f"{mean(rows, policy=policy, s=1, rho=rho, process=process):+.2f}"
                line.append(cell if np.isnan(moved) else f"{cell} ({moved:.1f})")
            body.append(line)
        out += [f"### Busy pod: {process}", "", "% above the offline optimum (hops moved per epoch):", "",
                md_table(["policy"] + [f"ρ = {rho:g}" for rho in args.rho], body), ""]
    out += ["## Policies without knowledge of the coming traffic, s decisions per epoch", ""]
    for process in PROCESSES:
        body = []
        for policy in REACTIVE:
            for s in args.splits:
                body.append([policy, s] + [f"{mean(rows, policy=policy, s=s, rho=rho, process=process):+.2f}" for rho in args.rho])
        out += [f"### Busy pod: {process}", "", "% above the offline optimum:", "",
                md_table(["policy", "s"] + [f"ρ = {rho:g}" for rho in args.rho], body), ""]
    return "\n".join(out)


if __name__ == "__main__":
    main()
