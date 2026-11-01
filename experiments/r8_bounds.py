"""R8: several chains sharing switch capacity, lower bound against heuristics at equal time.

Every instance gets a time budget T. Each method runs until T and records its best cost every time it
improves, so its cost at T/4, T/2 and T can be read off. The greedy start (one chain order, every
chain placed exactly on the switches left) is part of each method that starts from it, so its time
counts against T. Gaps are % above the Lagrangian lower bound (``vnfstroll.exact.lagrangian``), with
the best cost any method found as the Polyak target, and at most 1500 iterations or T seconds, then
300 iterations that price exactly the chains whose dynamic-program minimizer repeats a switch. On
k = 16 with 64 chains the time limit stops the bound early, so those bounds are recomputed afterwards
with no time limit (--rebound F:64, about 25 minutes each); the report gives their time.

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
- learned (k = 8 only): the R7 policy, best of 1024 samples; learned + pairs: then pair descent;
- chain LNS: greedy with each chain placed by exact branch and bound, ties broken at random, then
  large neighbourhood search over whole chains with pair descent and restarts (``chain_lns``).
Results are saved after each instance; --report-only rebuilds the report from results/r8_bounds.csv;
--add METHOD runs only that method on the saved instances and merges its rows.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from experiments.common import RESULTS, ROOT, md_table, metadata, write_csv, write_report
from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.exact.lagrangian import lagrangian_bound
from vnfstroll.metaheuristics import chain_lns, pair_descent, placement_solver, simulated_annealing, tabu_search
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
METHODS = ("greedy", "multi-start", "annealing", "annealing + pairs", "tabu", "learned", "learned + pairs", "chain LNS")
EXACT_ITERATIONS = 300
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


def lns(chains, solver, weighted, budget, seed):
    """Greedy with exact branch-and-bound placement (random ties), then chain LNS until the budget.
    Best-first search places a chain when more than 120 switches are free (unweighted only)."""
    trace = Trace(time.perf_counter())
    big = None if weighted else solver
    g = greedy(chains, CAPACITY, placement_solver(big, rng=np.random.default_rng(seed)))
    trace.add(g.cost)
    chain_lns(chains, CAPACITY, g, solver=big, time_limit=max(trace.left(budget), 0.0), seed=seed, on_improve=trace.add)
    return trace.points


def bound_for(chains, upper, budget):
    return lagrangian_bound(chains, CAPACITY, upper, iterations=1500, patience=50, time_limit=budget,
                            exact_iterations=EXACT_ITERATIONS)


def add_method(part, L, seed, ft, dist, solver, method, rows):
    """Run ``method`` on a saved instance, replace its rows and update the instance's best known cost."""
    budget = PARTS[part]["budget"]
    chains = instance(ft, dist, L, seed)
    if method != "chain LNS":
        raise ValueError(f"--add supports chain LNS, not {method}")
    pts = lns(chains, solver, PARTS[part]["weighted"], budget, seed)
    mine = [r for r in rows if r["part"] == part and r["chains"] == L and r["instance"] == seed]
    if not mine:
        raise ValueError(f"no saved rows for {part}:{L}:{seed}")
    common = {k: mine[0][k] for k in ("part", "k", "chains", "instance", "budget_s", "bound", "bound_seconds", "best_known")}
    rows[:] = [r for r in rows if not (r in mine and r["method"] == method)]
    best = min(common["best_known"], min(c for _, c in pts))
    if best < common["bound"] * (1 - 1e-9):
        raise AssertionError("a method beat the lower bound")
    for r in rows:
        if r["part"] == part and r["chains"] == L and r["instance"] == seed:
            r["best_known"] = round(best, 4)
    for sec, cost in pts:
        rows.append({**common, "best_known": round(best, 4), "method": method, "seconds": round(sec, 3), "cost": round(cost, 4)})
    print(f"{part}: {L} chains, instance {seed}: {method} {100 * (min(c for _, c in pts) / common['bound'] - 1):.2f}% above bound",
          flush=True)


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
    traces["chain LNS"] = lns(chains, solver, PARTS[part]["weighted"], budget, seed)
    best = min(c for pts in traces.values() for _, c in pts)
    lag = bound_for(chains, best, budget)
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
    ap.add_argument("--rebound", nargs="*", default=[], metavar="PART:CHAINS",
                    help="recompute these bounds in results/r8_bounds.csv without the time limit (4000 iterations); "
                         "with --csv, write only their rows there")
    ap.add_argument("--budget-scale", type=float, default=1.0, help="scale every T (for quick checks)")
    ap.add_argument("--add", nargs="*", default=[], metavar="METHOD",
                    help="run only these methods on the saved instances of --parts, merging into --csv")
    ap.add_argument("--sizes", type=int, nargs="*", default=None, help="with --add: only these numbers of chains")
    args = ap.parse_args()
    for cfg in PARTS.values():
        cfg["budget"] *= args.budget_scale
    started = time.perf_counter()
    out = type(CSV)(args.csv)
    if args.add:
        rows = _read_csv(CSV)
        for part in args.parts:
            cfg = PARTS[part]
            ft = fat_tree(part)
            dist = ft.distances(ft.candidates)
            solver = chain_solver(ft, milp_below=cfg["milp_below"])
            for L in cfg["sizes"]:
                if args.sizes and L not in args.sizes:
                    continue
                for seed in list(cfg["seeds"])[: args.instances]:
                    for method in args.add:
                        add_method(part, L, seed, ft, dist, solver, method, rows)
                    write_csv(out, [r for r in rows if r["part"] == part and (not args.sizes or r["chains"] in args.sizes)]
                              if out != CSV else rows)
        if out != CSV:
            return
    elif not args.report_only:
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
    if args.rebound:
        rows = _read_csv(CSV)
        specs = [(part, int(L)) for part, L in (spec.split(":") for spec in args.rebound)]
        for part, L in specs:
            rebound(rows, part, L)
            write_csv(out, rows if out == CSV else [r for r in rows if (r["part"], r["chains"]) in specs])
        if out != CSV:
            return
    if args.merge:
        write_csv(CSV, [r for path in args.merge for r in _read_csv(path)])
    rows = _read_csv(CSV)
    run = metadata(**{"wall time": f"{time.perf_counter() - started:.0f} s" + (" (report only)" if args.report_only else "")})
    write_report(RESULTS / "r8_bounds.md", "R8: lower bound and heuristics for several chains at equal time", run, report(rows))
    print("wrote results/r8_bounds.*")


def rebound(rows, part, L):
    """Recompute the bound of every instance of ``part`` with ``L`` chains, with no time limit and the
    exact final iterations; keep the higher bound."""
    ft = fat_tree(part)
    dist = ft.distances(ft.candidates)
    for seed in sorted({r["instance"] for r in rows if r["part"] == part and r["chains"] == L}):
        rs = [r for r in rows if r["part"] == part and r["chains"] == L and r["instance"] == seed]
        lag = lagrangian_bound(instance(ft, dist, L, seed), CAPACITY, rs[0]["best_known"], iterations=4000, patience=50,
                               exact_iterations=EXACT_ITERATIONS)
        if lag.bound > rs[0]["bound"]:
            for r in rs:
                r["bound"], r["bound_seconds"] = round(lag.bound, 4), round(lag.seconds, 2)
        print(f"{part}: {L} chains, instance {seed}: bound {lag.bound:.4f} in {lag.seconds:.0f} s", flush=True)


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


def gaps_at_end(rows, part, L, method):
    """Per instance, % above the bound of the method's best cost by time T."""
    out = []
    for i in sorted({r["instance"] for r in rows if r["part"] == part and r["chains"] == L}):
        rs = [r for r in rows if r["part"] == part and r["chains"] == L and r["instance"] == i]
        pts = [(r["seconds"], r["cost"]) for r in rs if r["method"] == method]
        c = cost_at(pts, rs[0]["budget_s"], rs[0]["budget_s"]) if pts else None
        if c is not None:
            out.append(100 * (c / rs[0]["bound"] - 1))
    return out


def findings(rows) -> list[str]:
    def g(part, L, m):
        v = gaps_at_end(rows, part, L, m)
        return f"{np.mean(v):.2f}%" if v else "–"

    def best(part, L):
        per = {r["instance"]: r for r in rows if r["part"] == part and r["chains"] == L}
        return [100 * (r["best_known"] / r["bound"] - 1) for r in per.values()]

    parts = {p for p in "DEF" if any(r["part"] == p for r in rows)}
    if parts != set("DEF"):
        return ["- (findings need parts D, E and F)"]
    cases = [("D", 8), ("D", 12), ("D", 16), ("E", 8), ("E", 12), ("E", 16), ("F", 32), ("F", 64)]
    worst = max(max(best(p, L)) for p, L in cases)

    def mean_at_end(p, L, m):
        v = gaps_at_end(rows, p, L, m)
        return np.mean(v) if v else np.inf

    lns_behind = {(p, L): mean_at_end(p, L, "chain LNS") - min(mean_at_end(p, L, m) for m in METHODS if m != "chain LNS")
                  for p, L in cases}
    worse = [f"{p}, {L} chains (+{d:.2f})" for (p, L), d in lns_behind.items() if d > 0.05]
    out = [
        f"- **The bound is tight.** On every instance some method ends within {worst:.2f}% of the Lagrangian bound, so "
        "the optimum is known to that accuracy: within "
        + ", ".join(f"{max(max(best(p, L)) for L in Ls):.2f}% {name}" for p, Ls, name in
                    [("D", (8, 12, 16), "unweighted on k = 8"), ("E", (8, 12, 16), "weighted"), ("F", (32, 64), "on k = 16")]) + ". "
        "Pricing exactly the chains whose dynamic-program placement repeats a switch raises the bound by about 0.3 points (0.29-0.37) "
        "on weighted links, where such placements are common.",
        f"- **Chain LNS is the one method that is never far behind.** At T it is {g('D', 8, 'chain LNS')}, "
        f"{g('D', 12, 'chain LNS')} and {g('D', 16, 'chain LNS')} above the bound unweighted (8, 12, 16 chains), "
        f"{g('E', 8, 'chain LNS')}, {g('E', 12, 'chain LNS')} and {g('E', 16, 'chain LNS')} weighted, "
        f"{g('F', 32, 'chain LNS')} and {g('F', 64, 'chain LNS')} on k = 16; more than 0.05 points behind the best other "
        "method only in " + (", ".join(worse) if worse else "no case") + ". Its parts each matter: placing a chain by "
        "branch and bound takes 2-5 ms where the exact solvers took 30-830 ms on k = 8 (so greedy on weighted links takes "
        "under a second instead of 15-21 s); breaking ties at random lets equally cheap placements leave different switches "
        "to the other chains, which is what got 8 chains on k = 8 from 1.4-1.6% to the optimum; restarts and pair descent "
        "cover the rest.",
        f"- **Every switch used (16 chains on k = 8, 64 on k = 16): annealing followed by pair descent is best.** "
        f"At T it is {g('D', 16, 'annealing + pairs')} above the bound unweighted, {g('E', 16, 'annealing + pairs')} weighted "
        f"and {g('F', 64, 'annealing + pairs')} on k = 16; annealing alone {g('D', 16, 'annealing')}, {g('E', 16, 'annealing')} "
        f"and {g('F', 64, 'annealing')}. With every switch taken, a chain cannot move without displacing another, and "
        "re-solving two chains jointly is the move that does that well.",
        f"- **Free switches left (8 chains on k = 8, 32 on k = 16): re-placing whole chains is best.** Multi-start reaches "
        f"{g('D', 8, 'multi-start')} and {g('F', 32, 'multi-start')}, chain LNS {g('D', 8, 'chain LNS')} and "
        f"{g('F', 32, 'chain LNS')}; on k = 16 annealing, pair descent and tabu all stay at greedy's {g('F', 32, 'greedy')}. "
        "Greedy is then a local optimum for single moves and swaps, and the pair re-solve looks at only two free switches "
        "beyond the pair's own.",
        f"- **The learned policy needs the pair pass at full use.** Alone it is {g('D', 8, 'learned')}, {g('D', 12, 'learned')} "
        f"and {g('D', 16, 'learned')} above the bound at 8, 12 and 16 chains unweighted, and {g('E', 16, 'learned')} at 16 chains "
        f"weighted (links it was not trained on). Followed by pair descent it is {g('D', 16, 'learned + pairs')} and "
        f"{g('E', 16, 'learned + pairs')}, and it gets there within half the budget.",
        f"- **Tabu search lags.** At 16 chains it ends {g('D', 16, 'tabu')} unweighted and {g('E', 16, 'tabu')} weighted: on "
        "unweighted links many moves cost nothing, and it walks those plateaus.",
        "- **Greedy's time matters.** With the exact solvers it takes 15-21 s of the 60 s on weighted links and about 60 s "
        "of the 300 s at 64 chains on k = 16, and every method but the learned one and chain LNS starts after it.",
    ]
    r7b = RESULTS / "r7b_generalization.csv"
    if r7b.exists():
        old = {}
        with open(r7b) as f:
            for r in csv.DictReader(f):
                old[(r["part"], int(r["chains"]), int(r["instance"]))] = float(r["best_known"])
        diffs = {}
        for r in rows:
            key = (r["part"], r["chains"], r["instance"])
            if key in old:
                diffs.setdefault((r["part"], r["chains"]), {})[r["instance"]] = 100 * (old[key] / r["best_known"] - 1)
        if ("D", 16) in diffs and ("E", 16) in diffs:
            d, e = list(diffs[("D", 16)].values()), list(diffs[("E", 16)].values())
            out.append(f"- **R7b's reference was weak at full use.** On the same instances R7b's best known solution is "
                       f"{np.mean(d):.2f}% (max {np.max(d):.2f}%) above R8's at 16 chains unweighted and {np.mean(e):.2f}% weighted, "
                       "so R7b's gaps for the learned policy and multi-start at 16 chains were measured against a target "
                       "that much too high; the gaps here, to the bound, replace them.")
    return out


def report(rows) -> str:
    out = [
        "Gaps are % above the Lagrangian lower bound, mean (max) over instances; '–' means the method had",
        "no solution yet at that time on some instance (count in brackets). Times include the greedy start.",
        "A result counts at time t if it was recorded by t + 0.02 T: methods check the clock between steps,",
        "and tabu search reports only when it stops.",
        "",
        "## Findings",
        "",
        *findings(rows),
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
