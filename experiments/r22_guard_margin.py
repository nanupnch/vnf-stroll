"""R22: the guard's floor subtraction, margin gamma and restarts (Theorem 3 (ii) and (iv)).

R19's guard switches from the forecast F to phase TOM R once F's floor-subtracted cost exceeds R's / eps
+ gamma, with gamma = gamma_scale * (span_0 + 3 Delta) set on the first interval: span_0 bounds what one
interval like the first can cost above its best placement, and Delta is the most that one move of the
chain can cost. Here we compare raw totals (floor = "none", gamma_scale = 1) against floor-subtracted
excess costs (floor = "min") with gamma_scale = 1, 1/4 or 1/16, each without restarts and with restarts
every K = 4 margins (Theorem 3 (iv)), eps = 1, on part of R19's runs:
- fat-tree, n = 3, R11's workloads 0 to 2 and the three busy-pod processes, rho = 0.02 and 0.3;
- grid, n = 2 and 3, drift and jump, seeds 0 to 2, rho = 0.3 and 3;
with s = 1 and 16 decision intervals per epoch and these forecasts: exact; every epoch wrong with
probability 0.3 or 1 (as in R19); right for the first half of the run and wrong for the second, and the
reverse; and R19's learned forecast.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import md_table, mean_worst, run_tasks, save, select, values
from experiments.forecasts import ewma_dwell_forecast, noisy_path, rolling_plan
from experiments.scenarios import GRID_PROCESSES, PROCESSES, fat_tree_run, grid_run, measure
from vnfstroll.exact import offline_optimum
from vnfstroll.online import FollowPredictions, Guarded, PhaseTom

FORECASTS = ("exact", "q = 0.3", "q = 1", "right, then wrong", "wrong, then right", "learned")
SETTINGS = {     # name: (floor, gamma_scale, restarts every so many margins)
    f"{'raw, ' if floor == 'none' else ''}γ{'' if g == 1 else f'/{round(1 / g)}'}{', restarts' if K else ''}":
        (floor, g, K)
    for floor, g in (("none", 1.0), ("min", 1.0), ("min", 0.25), ("min", 0.0625)) for K in (None, 4.0)}


def forecast_paths(run, mu, opt_path, rng) -> dict:
    """One placement per epoch for each of FORECASTS."""
    T, start = len(run.epochs), run.start
    half = [inst if e < T // 2 else run.wrong_epoch(e, rng) for e, inst in enumerate(run.epochs)]
    flip = [run.wrong_epoch(e, rng) if e < T // 2 else inst for e, inst in enumerate(run.epochs)]
    paths = (opt_path, noisy_path(run, 0.3, mu, rng), noisy_path(run, 1.0, mu, rng),
             offline_optimum(half, start, mu)[1], offline_optimum(flip, start, mu)[1],
             rolling_plan(ewma_dwell_forecast(run.epochs, 4), T, start, mu))
    return dict(zip(FORECASTS, paths))


def task(network, n, process, seed, rhos, splits):
    if network == "fat-tree":
        run, ident = fat_tree_run(seed, process, n), [0, seed, PROCESSES.index(process)]
    else:
        run, ident = grid_run(seed, process, n), [1, n, GRID_PROCESSES.index(process), seed]
    start, D, rows = run.start, run.D, []
    for rho in rhos:
        mu = rho * run.lam
        opt, opt_path = run.optimum(mu)
        paths = forecast_paths(run, mu, opt_path, np.random.default_rng([*ident, int(rho * 1000), 22]))
        for s in splits:
            cache, floors = {}, {}
            for forecast, path in paths.items():
                predicted, guards = [p for p in path for _ in range(s)], {}
                for name, (floor, g, K) in SETTINGS.items():
                    phase = PhaseTom(start, mu, D, n, 1.0)
                    phase._cache = cache
                    guards[name] = Guarded(FollowPredictions(start, mu, D, n, predicted), phase, 1.0, gamma_scale=g,
                                           floor=floor, rounds=K, floor_cache=floors, name=name)
                for r in measure(run, opt, lambda _: list(guards.values()), [s], rho=rho, forecast=forecast):
                    guard = guards[r["policy"]]
                    follow, alone = guard.costs
                    rows.append(dict(r, gamma_over_opt=round(guard.gamma / opt, 4), restarts=guard.restarts,
                                     follow=round(100 * (follow / opt - 1), 4),
                                     phase=round(100 * (alone / opt - 1), 4)))
    return rows


def report(rows) -> str:
    out = ["% above the exact offline optimum: mean over runs (worst run in parentheses), and the gap to the",
           "better of the forecast and phase TOM on their own (percentage points of the optimum, mean / worst).", ""]
    for network in dict.fromkeys(r["network"] for r in rows):
        sel = select(rows, network=network)
        ratio = values(select(sel, policy="γ"), "gamma_over_opt")
        out += [f"## {network}", "",
                f"γ = span_0 + 3Δ is {100 * np.mean(ratio):.0f}% of the optimum's cost on average "
                f"({100 * min(ratio):.0f}–{100 * max(ratio):.0f}%).", ""]
        body = []
        for forecast in FORECASTS:
            part = select(sel, forecast=forecast)
            alone = select(part, policy="γ")
            line = [forecast] + [f"{np.mean(values(alone, k)):+.1f}" for k in ("follow", "phase")]
            for name in SETTINGS:
                cell = select(part, policy=name)
                gap = [r["above"] - min(r["follow"], r["phase"]) for r in cell]
                line.append(f"{mean_worst(cell)}; {np.mean(gap):+.1f} / {max(gap):+.1f}")
            body.append(line)
        out += [md_table(["forecast", "forecast alone", "phase TOM alone", *SETTINGS], body), ""]
    out += ["## Switches and restarts per run (mean)", "",
            md_table(["setting", "switches", "restarts"],
                     [[name]
                      + [f"{np.mean(values(select(rows, policy=name), k)):.1f}" for k in ("switches", "restarts")]
                      for name in SETTINGS])]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = [("fat-tree", 3, process, seed, [0.02, 0.3], [1, 16]) for process in PROCESSES for seed in range(3)]
    jobs += [("grid", n, process, seed, [0.3, 3.0], [1, 16]) for n in (2, 3) for process in GRID_PROCESSES
             for seed in range(3)]
    rows = run_tasks(task, jobs, args.workers)
    save("r22_guard_margin", "R22: the guard's margin and restarts", report(rows), rows, started, **{
        "runs": "fat-tree n = 3, workloads 0-2, three processes, rho 0.02 and 0.3; grid n = 2 and 3, "
                "drift and jump, seeds 0-2, rho 0.3 and 3; s = 1 and 16",
        "guard": "eps = 1; floor = none with γ; floor = min with γ, γ/4, γ/16; restarts every 4 margins or none"})


if __name__ == "__main__":
    main()
