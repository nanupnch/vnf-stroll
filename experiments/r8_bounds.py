"""R8: several chains sharing switch capacity, lower bound against heuristics at equal time.

Every instance gets a time budget T. Each method runs until T and records its best cost every time it
improves, so its cost at T/4, T/2 and T can be read off. The greedy start (one chain order, every
chain placed exactly on the switches left) is part of each method that starts from it, so its time
counts against T. Gaps are % above the Lagrangian lower bound (``vnfstroll.exact.lagrangian``), with
the best cost any method found as the Polyak target, and at most 1500 iterations or T seconds.

D. Unweighted k = 8, the 20 R7b instances each of 8, 12 and 16 chains (seeds 200-219), T = 20 s.
E. Weighted links (R7b's Fig. 10 delays), the 4 R7b instances each of 8, 12 and 16 chains, T = 60 s.
F. Unweighted k = 16 (320 switches), 3 instances each of 32 and 64 chains, T = 300 s. Greedy alone
   takes about a minute here: the exact chain search slows down once few switches are free, so chains
   with fewer than 120 free switches are solved by the MILP instead.

Chains have 5 VNFs serving 200 VM pairs of the paper's workload; one VNF per switch, so 16 chains on
k = 8 and 64 on k = 16 fill every switch. Methods:
- greedy: one chain order (largest rate first), each chain placed exactly on the free switches;
- multi-start: R7b's (random orders, each improved by local search and exact chain re-placement);
- annealing: restarts of 300k-move simulated annealing from the greedy start;
- annealing + pairs: each annealing run followed by pair descent (re-solve two chains jointly);
- tabu: tabu search from the greedy start;
- learned (k = 8 only): the R7 policy, best of 1024 samples; learned + pairs: then pair descent.
Results are saved after each instance; --report-only rebuilds the report from results/r8_bounds.csv.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from experiments.common import RESULTS, ROOT, md_table, metadata, write_csv, write_report
from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.exact.lagrangian import lagrangian_bound
from vnfstroll.metaheuristics import pair_descent, simulated_annealing, tabu_search
from vnfstroll.multi_sfc import chain_solver, greedy, improve, loads

CSV = RESULTS / "r8_bounds.csv"
MODEL = ROOT / "models" / "r7_policy.pt"
N, FLOWS, CAPACITY = 5, 200, 1
SA_MOVES = 300_000
PARTS = {
    "D": dict(k=8, weighted=False, sizes=(8, 12, 16), seeds=range(200, 220), budget=20.0, milp_below=40),
    "E": dict(k=8, weighted=True, sizes=(8, 12, 16), seeds=range(300, 304), budget=60.0, milp_below=40),
    "F": dict(k=16, weighted=False, sizes=(32, 64), seeds=range(400, 403), budget=300.0, milp_below=120),
}
METHODS = ("greedy", "multi-start", "annealing", "annealing + pairs", "tabu", "learned", "learned + pairs")
CHECKPOINTS = (0.25, 0.5, 1.0)


def fat_tree(part: str) -> FatTree:
    cfg = PARTS[part]
    if cfg["weighted"]:
        return FatTree.with_uniform_weights(cfg["k"], np.random.default_rng([2026, 10]))
    return FatTree(cfg["k"])


def instance(ft, dist, L, seed):
    rng = np.random.default_rng([seed, L, 5])  # the R7b instances for k = 8
    return [chain_instance(ft, paper_workload(ft, FLOWS, rng), N, dist) for _ in range(L)]


class Trace:
    """Best cost over time for one method, timed from ``origin``."""

    def __init__(self, origin: float):
        self.origin, self.points = origin, []

    def add(self, cost: float) -> None:
        if not self.points or cost < self.points[-1][1] - 1e-9:
            self.points.append((time.perf_counter() - self.origin, float(cost)))

    def left(self, budget: float) -> float:
        return budget - (time.perf_counter() - self.origin)


def restarts(chains, start, start_seconds, budget, pairs):
    """Annealing restarts from ``start`` (whose time counts), each optionally followed by pair descent."""
    trace = Trace(time.perf_counter() - start_seconds)
    trace.add(start.cost)
    seed = 0
    while trace.left(budget) > 0:
        sol = simulated_annealing(chains, CAPACITY, start, moves=SA_MOVES, seed=seed, time_limit=trace.left(budget))
        trace.add(sol.cost)
        if pairs and trace.left(budget) > 0:
            trace.add(pair_descent(chains, CAPACITY, sol, seed=seed, time_limit=trace.left(budget)).cost)
        seed += 1
    return trace.points


def multi_start(chains, solver, budget, seed):
    """R7b's multi-start: random chain orders (the first is greedy's), each improved, until the budget."""
    rng = np.random.default_rng(seed)
    trace = Trace(time.perf_counter())
    s = 0
    while trace.left(budget) > 0:
        g = greedy(chains, CAPACITY, solver, None if s == 0 else rng.permutation(len(chains)))
        trace.add(g.cost)
        if trace.left(budget) > 0:
            trace.add(improve(chains, g, CAPACITY, solver, time_limit=max(trace.left(budget), 0.0)).cost)
        s += 1
    return trace.points


def learned(policy, topo, chains, budget, seed):
    """The R7 policy's best of 1024 samples, then (second trace) pair descent from it."""
    import torch

    from vnfstroll.instance import MultiSolution
    from vnfstroll.learn.env import batch_from_instances
    from vnfstroll.learn.model import rollout

    trace = Trace(time.perf_counter())
    with torch.no_grad():
        state, _ = rollout(policy, batch_from_instances(topo, [chains], CAPACITY), repeat=1024, sample=True,
                           generator=torch.Generator().manual_seed(seed))
    r = int(torch.argmin(state.cost))
    placements = state.placements(r)
    if loads(chains, placements).max() > CAPACITY or any(len(set(p)) != N for p in placements):
        raise AssertionError("learned placement violates a constraint")
    cost = sum(ch.cost(ch.index_of(p)) for ch, p in zip(chains, placements))
    trace.add(cost)
    alone = list(trace.points)
    sol = pair_descent(chains, CAPACITY, MultiSolution(cost, placements, "learned", False), seed=seed,
                       time_limit=max(trace.left(budget), 0.0))
    trace.add(sol.cost)
    return alone, trace.points


def run_instance(part, L, seed, ft, dist, solver, policy, topo, rows):
    budget = PARTS[part]["budget"]
    chains = instance(ft, dist, L, seed)
    t0 = time.perf_counter()
    traces = {}
    g = greedy(chains, CAPACITY, solver)
    g_sec = time.perf_counter() - t0
    traces["greedy"] = [(g_sec, g.cost)]
    traces["multi-start"] = multi_start(chains, solver, budget, seed)
    traces["annealing"] = restarts(chains, g, g_sec, budget, pairs=False)
    traces["annealing + pairs"] = restarts(chains, g, g_sec, budget, pairs=True)
    t = Trace(time.perf_counter() - g_sec)
    t.add(g.cost)
    t.add(tabu_search(chains, CAPACITY, g, iterations=10**9, seed=seed, time_limit=t.left(budget)).cost)
    traces["tabu"] = t.points
    if policy is not None:
        traces["learned"], traces["learned + pairs"] = learned(policy, topo, chains, budget, seed)
    best = min(c for pts in traces.values() for _, c in pts)
    lag = lagrangian_bound(chains, CAPACITY, best, iterations=1500, patience=50, time_limit=budget)
    if best < lag.bound * (1 - 1e-9):
        raise AssertionError("a method beat the lower bound")
    common = {"part": part, "k": PARTS[part]["k"], "chains": L, "instance": seed, "budget_s": budget,
              "bound": round(lag.bound, 4), "bound_seconds": round(lag.seconds, 2), "best_known": round(best, 4)}
    for method, pts in traces.items():
        for sec, cost in pts:
            rows.append({**common, "method": method, "seconds": round(sec, 3), "cost": round(cost, 4)})
    print(f"{part}: {L} chains, instance {seed}: best {100 * (best / lag.bound - 1):.2f}% above bound, "
          f"{time.perf_counter() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", default="DEF")
    ap.add_argument("--instances", type=int, default=None, help="at most this many instances per size")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--csv", default=str(CSV), help="where to save rows (to run parts in parallel)")
    ap.add_argument("--merge", nargs="*", default=[], help="with --report-only: CSVs of parts run in parallel")
    ap.add_argument("--budget-scale", type=float, default=1.0, help="scale every T (for quick checks)")
    args = ap.parse_args()
    for cfg in PARTS.values():
        cfg["budget"] *= args.budget_scale
    started = time.perf_counter()
    out = type(CSV)(args.csv)
    if not args.report_only:
        rows = [r for r in _read_csv(out) if r["part"] not in args.parts] if out.exists() else []
        policy = None
        for part in args.parts:
            cfg = PARTS[part]
            ft = fat_tree(part)
            dist = ft.distances(ft.candidates)
            solver = chain_solver(ft, milp_below=cfg["milp_below"])
            policy, topo = None, None
            if cfg["k"] == 8:
                import torch

                from vnfstroll.learn.env import Topology
                from vnfstroll.learn.model import load

                torch.set_num_threads(2)
                policy, _ = load(MODEL)
                topo = Topology(ft)
            seeds = list(cfg["seeds"])[: args.instances]
            for L in cfg["sizes"]:
                for seed in seeds:
                    run_instance(part, L, seed, ft, dist, solver, policy, topo, rows)
                    write_csv(out, rows)
        if out != CSV:
            return
    if args.merge:
        write_csv(CSV, [r for path in args.merge for r in _read_csv(path)])
    rows = _read_csv(CSV)
    run = metadata(**{"wall time": f"{time.perf_counter() - started:.0f} s" + (" (report only)" if args.report_only else "")})
    write_report(RESULTS / "r8_bounds.md", "R8: lower bound and heuristics for several chains at equal time", run, report(rows))
    print("wrote results/r8_bounds.*")


def _read_csv(path=CSV):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for key in ("k", "chains", "instance"):
            r[key] = int(r[key])
        for key in ("budget_s", "bound", "bound_seconds", "best_known", "seconds", "cost"):
            r[key] = float(r[key])
    return rows


LATE = 0.02  # a method checks the clock between steps, so it may finish its last step a little after T


def cost_at(points, t, budget):
    """Best cost recorded by time t, allowing ``LATE * budget`` seconds of overrun (None if none yet)."""
    within = [c for s, c in points if s <= t + LATE * budget]
    return min(within) if within else None


def report(rows) -> str:
    out = [
        "Gaps are % above the Lagrangian lower bound, mean (max) over instances; '–' means the method had",
        "no solution yet at that time on some instance (count in brackets). Times include the greedy start.",
        "A result counts at time t if it was recorded by t + 0.02 T: methods check the clock between steps,",
        "and tabu search reports only when it stops.",
        "",
    ]
    for part, title in (("D", "D. Unweighted k = 8"), ("E", "E. Weighted links, k = 8"), ("F", "F. Unweighted k = 16")):
        sel = [r for r in rows if r["part"] == part]
        if not sel:
            continue
        T = sel[0]["budget_s"]
        sizes = sorted({r["chains"] for r in sel})
        methods = [m for m in METHODS if any(r["method"] == m for r in sel)]
        header = ["method"] + [f"{L} chains, {f:g}T" for L in sizes for f in CHECKPOINTS]
        body = []
        for m in methods:
            line = [m]
            for L in sizes:
                insts = sorted({r["instance"] for r in sel if r["chains"] == L})
                for f in CHECKPOINTS:
                    gaps, missing = [], 0
                    for i in insts:
                        rs = [r for r in sel if r["chains"] == L and r["instance"] == i]
                        pts = [(r["seconds"], r["cost"]) for r in rs if r["method"] == m]
                        c = cost_at(pts, f * T, T) if m not in ("greedy", "learned") else min(c for _, c in pts)
                        if c is None:
                            missing += 1
                        else:
                            gaps.append(100 * (c / rs[0]["bound"] - 1))
                    cell = f"{np.mean(gaps):.2f} ({np.max(gaps):.2f})" if gaps and not missing else "–"
                    line.append(cell + (f" [{missing}]" if missing else ""))
            body.append(line)
        bound_line = []
        for L in sizes:
            per = {r["instance"]: r for r in sel if r["chains"] == L}
            best = [100 * (r["best_known"] / r["bound"] - 1) for r in per.values()]
            secs = [r["bound_seconds"] for r in per.values()]
            bound_line.append(f"{L} chains: best known {np.mean(best):.2f}% (max {np.max(best):.2f}%) above the bound, "
                              f"bound in {np.mean(secs):.1f} s ({len(per)} instances)")
        greedy_secs = {L: np.mean([r["seconds"] for r in sel if r["chains"] == L and r["method"] == "greedy"]) for L in sizes}
        learned_secs = {L: [r["seconds"] for r in sel if r["chains"] == L and r["method"] == "learned"] for L in sizes}
        out += [f"## {title} (T = {T:g} s)", "", md_table(header, body), "",
                "- " + "\n- ".join(bound_line),
                "- greedy takes " + ", ".join(f"{greedy_secs[L]:.1f} s ({L} chains)" for L in sizes)
                + "; its row and the learned row are single results whatever the column."]
        if any(learned_secs.values()):
            out[-1] += "\n- learned (1024 samples) takes " + ", ".join(
                f"{np.mean(v):.1f} s ({L} chains)" for L, v in learned_secs.items() if v) + "."
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    main()
