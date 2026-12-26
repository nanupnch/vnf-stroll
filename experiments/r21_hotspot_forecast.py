"""R21: forecasting where the grid's hotspots move.

R19's learned forecast on the grid knows nothing of how the traffic is made. Here the forecaster models
it: each epoch has two hotspots, one for sources and one for destinations (R14's generator), and each
hotspot stays, steps to a neighbour or jumps anywhere. Before epoch e the forecaster locates both
hotspots in every epoch seen so far (the switch with the most traffic within one link), counts stays,
steps and jumps (pooled over both hotspots, with a prior of 0.5 each), and splits the last epoch's rate
into the part near each hotspot and the rest. The expected traffic of a later epoch then follows: near a
hotspot, sources are uniform within one link of it; elsewhere, uniform on the grid.

Two plans use the model, each played as R19's rolling plan (before each epoch, the offline optimum of the
forecast from the policy's own placement; its first step is played):
- "hotspot model, 4 epochs": the expected traffic of the next 4 epochs, jumps included;
- "hotspot model, until a jump": the traffic of the next 64 epochs, each weighted by the chance that its hotspot
  has not jumped yet (no knowledge of the run's length), the 4th and all later ones summed into one block.

They are compared with persistence over 4 epochs and with R19's learned forecast, each followed and
guarded by phase TOM (Theorem 3 (ii), eps = 1, floor = "min", gamma set on the first interval), and
with never move, the lazy rule, phase TOM and the best fixed placement in hindsight, on R18's grid runs (n = 2
and 3, drift and jump, 5 seeds, rho = 0.03, 0.3, 3, s = 1 to 64). Every forecast is told when epochs begin.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np

from experiments.common import md_table, mean_worst, policy_table, run_tasks, save, select, values
from experiments.forecasts import ewma_dwell_forecast, forecast_rows, persistence_forecast, rolling_plan
from experiments.scenarios import BEST_FIXED, GRID_PROCESSES, grid_run, measure
from vnfstroll.online import Lazy

FORECASTS = ("persistence", "learned forecast", "hotspot model, 4 epochs", "hotspot model, until a jump")
POLICIES = ((BEST_FIXED, "never move", "lazy", "phase TOM")
            + tuple(f"{kind} {f}" for f in FORECASTS for kind in ("follow", "guarded")))


def hotspots(dist, flows):
    """Per epoch, the switch with the most source traffic within one link, and likewise for destinations."""
    within = dist <= 1

    def centre(points, rate):
        return int(np.argmax(rate @ within[points]))
    return [(centre(f.src, f.rate), centre(f.dst, f.rate)) for f in flows]


def hotspot_forecast(dist, flows, epochs, w, until_jump, prior=0.5):
    """forecast(e): a list of at most w instances for epochs e, e + 1, ... (see the module docstring).
    With until_jump=False: the next w epochs, jumps included. With until_jump=True: the next 64 epochs,
    each weighted by the chance its hotspot has not jumped, epochs from the w-th on added into one."""
    m = dist.shape[0]
    near = (dist <= 1).astype(float)
    near_mean = (near @ dist) / near.sum(1, keepdims=True)  # mean distance from near(h) to each switch
    anywhere = dist.mean(0)
    step = (dist == 1).astype(float)
    step /= step.sum(1, keepdims=True)
    hot = hotspots(dist, flows)

    def forecast(e):
        if e == 0:
            return []
        counts = np.full(3, prior)
        for a, b in zip(hot[:e - 1], hot[1:e]):
            for h in range(2):
                d = dist[a[h], b[h]]
                counts[0 if d == 0 else 1 if d == 1 else 2] += 1
        stay, move, jump = counts / counts.sum()
        if until_jump:
            P = (stay * np.eye(m) + move * step) / (stay + move)
            survive, horizon = 1 - jump, 64
        else:
            P = stay * np.eye(m) + move * step + jump / m
            survive, horizon = 1.0, w
        last = flows[e - 1]
        parts = []
        for h, points in enumerate((last.src, last.dst)):
            local = dist[points, hot[e - 1][h]] <= 1
            parts.append((float(last.rate @ local), float(last.rate @ ~local)))
        lam = float(last.rate.sum())
        pi = [np.eye(m)[hot[e - 1][h]] for h in range(2)]
        out, weight = [], 1.0
        for k in range(horizon):
            pi = [p @ P for p in pi]
            weight *= survive
            if until_jump and weight < 1e-4:
                break
            A, B = (weight * (parts[h][0] * (pi[h] @ near_mean) + parts[h][1] * anywhere) for h in range(2))
            inst = replace(epochs[0], A=A, B=B, total_rate=weight * lam)
            if k < w:
                out.append(inst)
            else:
                out[-1] = replace(out[-1], A=out[-1].A + A, B=out[-1].B + B,
                                  total_rate=out[-1].total_rate + inst.total_rate)
        return out
    return forecast


def task(n, process, seed, rhos, splits, w):
    run = grid_run(seed, process, n)
    D, epochs, rows = run.D, run.epochs, []
    forecasts = (persistence_forecast(epochs, w), ewma_dwell_forecast(epochs, w),
                 hotspot_forecast(D, run.flows, epochs, w, until_jump=False),
                 hotspot_forecast(D, run.flows, epochs, w, until_jump=True))
    for rho in rhos:
        mu = rho * run.lam
        opt, opt_path = run.optimum(mu)
        plans = {name: rolling_plan(f, len(epochs), run.start, mu) for name, f in zip(FORECASTS, forecasts)}
        rows += forecast_rows(run, mu, opt, opt_path, plans, splits, rho=rho)
        rows += [dict(r, eta="") for r in measure(run, opt, lambda s: [Lazy(run.start, mu, D, n)], splits, rho=rho)]
    return rows


def report(rows) -> str:
    out = ["% above the exact offline optimum: mean over runs (worst run in parentheses).", ""]
    for n in dict.fromkeys(r["n"] for r in rows):
        out += [f"## n = {n}", "", policy_table(select(rows, n=n), ("rho", "s"), POLICIES), ""]
    out += ["## Over all runs, by process", "", policy_table(rows, ("process", "rho"), POLICIES), "",
            policy_table(rows, ("process",), POLICIES), "", policy_table(rows, ("network",), POLICIES), ""]
    body = []
    for f in FORECASTS:
        followed, guard = select(rows, policy=f"follow {f}"), select(rows, policy=f"guarded {f}")
        body.append([f, f"{np.mean(values(followed, 'eta')):.2f}", mean_worst(guard, "above_floor"),
                     f"{np.mean(values(guard, 'on_first')):.2f}"])
    out += ["## Action error, and % above the optimum after subtracting the floor from both", "",
            md_table(["forecast", "mean η / OPT", "guarded, above the optimum, floor subtracted from both",
                      "guard's share of intervals on the forecast"], body)]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.03, 0.3, 3.0])
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = [(n, process, seed, args.rho, args.splits, args.window)
            for n in (2, 3) for process in GRID_PROCESSES for seed in range(args.seeds)]
    rows = run_tasks(task, jobs, args.workers)
    save("r21_hotspot_forecast", "R21: forecasting where hotspots move", report(rows), rows, started, **{
        "grid": f"8 x 8, R14's hotspots, 40 VM pairs, {args.seeds} seeds per process, n = 2 and 3",
        "epochs": f"48 per run, split into {args.splits} decision intervals",
        "forecasts": f"window of {args.window} epochs, except the second hotspot model (up to 64) and the learned "
                     "forecast (until the next change it expects, at most 16)",
        "guard": "eps = 1, floor = min, online gamma"})


if __name__ == "__main__":
    main()
