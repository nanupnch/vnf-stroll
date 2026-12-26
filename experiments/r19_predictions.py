"""R19: forecasts, with phase TOM as the guard (Theorem 3).

Each run is one of R18's (the k = 8 fat-tree with R11's workloads and busy-pod processes, n = 3; the
8 x 8 grid with R14's hotspots, n = 2 and 3), each epoch split into s decision intervals. Policies,
each against the exact offline optimum of the run:
- never move, phase TOM (R18), and the best fixed placement in hindsight for reference;
- follow the forecast: the offline optimum of a forecast of every epoch's traffic, made in advance
  (Indyk et al.'s rule for page migration). A forecast with error rate q replaces each epoch's traffic,
  with probability q, by a wrong one (another busy pod on the fat-tree, another epoch's traffic on the
  grid); q = 0 is the true traffic;
- a learned forecast, made online: before each epoch, the offline optimum of ``ewma_dwell_forecast`` from the
  policy's own placement over the epochs until the next change that it expects (at most 16, the w-th and all
  later ones summed into one instance); its first step is played. It uses only the traffic of the epochs
  before, but it is told when an epoch begins;
- the online learned forecast, which is not told: the same forecast on the stream of decision intervals
  (``OnlineEwmaDwell``);
- guarded: each of these combined with phase TOM by Theorem 3 (ii), eps = 1, floor = "min", and
  gamma set on the first interval (no future traffic seen).
A forecast is fixed before the traffic of its epoch is seen (model (a)).

Theorem 1's network: the adversary against the guarded policy whose forecast never moves the chain.

With --sweep: the guard's eps from 0.1 to 1 on part of the runs, with exact, noisy and wrong forecasts
(Theorem 3's trade-off between trusting the forecast and falling back on phase TOM).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import (RESULTS, md_table, mean_worst, policy_table, run_tasks, save, select, values,
                                write_csv)
from experiments.forecasts import forecast_rows, learned_plans, noisy_path
from experiments.scenarios import (BEST_FIXED, GRID_PROCESSES, PROCESSES, adversary_rows, fat_tree_run, grid_run,
                                   measure)
from vnfstroll.online import FollowPredictions, Guarded, NeverMove, PhaseTom

EPS = 1.0
SWEEP_EPS = (0.1, 0.25, 0.5, 0.75, 1.0)


def make_run(network, n, process, seed):
    return fat_tree_run(seed, process, n) if network == "fat-tree" else grid_run(seed, process, n)


def task(network, n, process, seed, rhos, splits, qs, w):
    run, rows = make_run(network, n, process, seed), []
    ident = [seed, PROCESSES.index(process)] if network == "fat-tree" else [seed, n, GRID_PROCESSES.index(process)]
    for rho in rhos:
        mu = rho * run.lam
        opt, opt_path = run.optimum(mu)
        rng = np.random.default_rng([*ident, int(rho * 1000), 19])
        plans = {f"forecast, q = {q:g}": opt_path if q == 0 else noisy_path(run, q, mu, rng) for q in qs}
        rows += forecast_rows(run, mu, opt, opt_path, {**plans, **learned_plans(run, mu, w)}, splits, rho=rho)
    return rows


def sweep_task(network, n, process, seed, rhos, splits, qs):
    """The guard with every eps in SWEEP_EPS on one run's forecasts."""
    run, rows = make_run(network, n, process, seed), []
    start, D = run.start, run.D
    for rho in rhos:
        mu = rho * run.lam
        opt, opt_path = run.optimum(mu)
        rng = np.random.default_rng([seed, int(rho * 1000), 23])
        for q in qs:
            path = opt_path if q == 0 else noisy_path(run, q, mu, rng)
            cache, floors, guards = {}, {}, {}

            def make(s):
                out = []
                for eps in SWEEP_EPS:
                    phase = PhaseTom(start, mu, D, n, 1.0)
                    phase._cache = cache.setdefault(s, {})
                    predicted = [p for p in path for _ in range(s)]
                    guards[s, eps] = Guarded(FollowPredictions(start, mu, D, n, predicted), phase, eps, floor="min",
                                             floor_cache=floors.setdefault(s, {}), name=f"{eps:g}")
                    out.append(guards[s, eps])
                return out

            for r in measure(run, opt, make, splits, rho=rho, q=q):
                follow, phase = guards[r["s"], float(r["policy"])].costs
                rows.append(dict(r, follow=round(100 * (follow / opt - 1), 4), phase=round(100 * (phase / opt - 1), 4)))
    return rows


def sweep_report(rows) -> str:
    body = []
    for q in sorted({r["q"] for r in rows}):
        for eps in SWEEP_EPS:
            sel = select(rows, q=q, policy=f"{eps:g}")
            gap = [r["above"] - min(r["follow"], r["phase"]) for r in sel]
            body.append([f"{q:g}", f"{eps:g}", mean_worst(sel), f"{np.mean(gap):+.1f} ({max(gap):+.1f})",
                         f"{np.mean(values(sel, 'switches')):.1f}"])
    return "\n".join([
        "% above the exact offline optimum over the sweep's runs (fat-tree n = 3, workload 0, ρ = 0.02 and",
        "0.3; grid n = 3, three seeds per process, ρ = 0.3 and 3; s = 1 and 16), and the gap to the better of",
        "the two policies the guard follows (percentage points of the optimum): mean (worst).", "",
        md_table(["q", "eps", "guarded", "gap to better", "switches"], body)])


def sweep(workers: int):
    started = time.perf_counter()
    jobs = [("fat-tree", 3, process, 0, [0.02, 0.3], [1, 16], [0.0, 0.3, 1.0]) for process in PROCESSES]
    jobs += [("grid", 3, process, seed, [0.3, 3.0], [1, 16], [0.0, 0.3, 1.0])
             for process in GRID_PROCESSES for seed in range(3)]
    rows = run_tasks(sweep_task, jobs, workers)
    save("r19_sweep", "R19: the guard's eps", sweep_report(rows), rows, started)


def report(rows, adversary, qs) -> str:
    out = ["% above the exact offline optimum: mean over runs (worst run in parentheses). η is Theorem 3's",
           "action error over the optimum's cost.", ""]
    forecasts = [f"forecast, q = {q:g}" for q in qs] + ["learned forecast", "online learned forecast"]
    names = ([BEST_FIXED, "never move", "phase TOM"]
             + [f"{kind} {f}" for f in forecasts for kind in ("follow", "guarded")])
    for network, n in dict.fromkeys((r["network"], r["n"]) for r in rows):
        out += [f"## {network}, n = {n}", "",
                policy_table(select(rows, network=network, n=n), ("rho", "s"), names), ""]
    body = []
    for network in dict.fromkeys(r["network"] for r in rows):
        for p in names:
            sel = select(rows, network=network, policy=p)
            eta = values(sel, "eta")
            body.append([network, p, mean_worst(sel), mean_worst(sel, "above_floor"),
                         f"{np.mean(eta):.2f}" if eta else ""])
    out += ["## Summary over all runs", "",
            md_table(["network", "policy", "above the optimum", "above the optimum, floor subtracted from both",
                      "mean η / OPT"], body), "",
            "## Theorem 1's network (d = 1000)", "",
            md_table(["n", "nρ", "bound", "policy", "cost / OPT"],
                     [[r["n"], f"{r['n_rho']:g}", f"{r['bound']:.2f}", r["policy"], f"{r['ratio']:.2f}"]
                      for r in adversary])]
    return "\n".join(out)


def misled(start, mu, D, n):
    """Phase TOM, and the guard around a forecast that never moves."""
    guard = Guarded(NeverMove(start, mu, D, n), PhaseTom(start, mu, D, n, 1.0), EPS, floor="min",
                    name="guarded, forecast never moves")
    return [PhaseTom(start, mu, D, n, 1.0), guard]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fattree-seeds", type=int, default=3)
    ap.add_argument("--fattree-rho", type=float, nargs="+", default=[0.002, 0.02, 0.1, 0.3, 1.0])
    ap.add_argument("--grid-seeds", type=int, default=5)
    ap.add_argument("--grid-rho", type=float, nargs="+", default=[0.03, 0.3, 3.0])
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--q", type=float, nargs="+", default=[0.0, 0.1, 0.3, 1.0])
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sweep", action="store_true", help="only the sweep over the guard's eps")
    args = ap.parse_args()
    if args.sweep:
        sweep(args.workers)
        return
    started = time.perf_counter()
    jobs = [("fat-tree", 3, process, seed, args.fattree_rho, args.splits, args.q, args.window)
            for process in PROCESSES for seed in range(args.fattree_seeds)]
    jobs += [("grid", n, process, seed, args.grid_rho, args.splits, args.q, args.window)
             for n in (2, 3) for process in GRID_PROCESSES for seed in range(args.grid_seeds)]
    rows = run_tasks(task, jobs, args.workers)
    adversary = adversary_rows(misled, ns=(1, 2, 3), distances=(1000,))
    write_csv(RESULTS / "r19_two_groups.csv", adversary)
    save("r19_predictions", "R19: forecasts guarded by phase TOM", report(rows, adversary, args.q), rows, started, **{
        "fat-tree": f"k = 8, n = 3, R11's workloads ({args.fattree_seeds}), busy pod cyclic, sticky or random",
        "grid": f"8 x 8, R14's hotspots, 40 VM pairs, {args.grid_seeds} seeds per process, n = 2 and 3",
        "epochs": f"48 per run, split into {args.splits} decision intervals",
        "forecasts": f"error rates {args.q}; learned forecasts until the next change they expect, summed into at most "
                     f"{args.window} instances",
        "guard": f"eps = {EPS:g}, floor = min, online gamma"})


if __name__ == "__main__":
    main()
