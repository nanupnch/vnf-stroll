"""R7b: the R7 policy on more instances, against time, and on weighted links it was not trained on.

D. Unweighted k = 8 (the training setting), 20 fresh instances each of 8, 12 and 16 chains. The policy
   samples 1 (greedy decoding), 16, 128 and 1024 placements; multi-start runs 20 chain orders and its
   best cost is recorded after every order, so both methods can be compared at the same time budget.
E. Weighted links (the Fig. 10 setting, link delays U[0.275, 2.725]), never seen in training: single
   chains against the exact MILP, and 8, 12 and 16 chains against greedy and multi-start (5 orders),
   whose single-chain steps are exact MILPs.
Gaps are % above the best solution any method found for the instance; gaps to the lower bound (every
chain at its own optimum, ignoring capacity) are in the CSV. Results are saved after each part;
--report-only rebuilds the report and figure from results/r7b_generalization.csv.
"""

from __future__ import annotations

import argparse
import csv
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.common import RESULTS, ROOT, md_table, metadata, write_csv, write_report
from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.exact import solve_milp
from vnfstroll.learn.env import Topology, batch_from_instances, cheapest_step
from vnfstroll.learn.model import load, rollout
from vnfstroll.multi_sfc import chain_solver, greedy, improve, independent, loads

MODEL = ROOT / "models" / "r7_policy.pt"
CSV = RESULTS / "r7b_generalization.csv"
N, FLOWS, CAPACITY = 5, 200, 1
SAMPLES = (1, 16, 128, 1024)
SIZES = (8, 12, 16)


def learned_curve(policy, topo, chains, seed):
    """(samples, seconds, cost) for each sample budget; 1 = greedy decoding."""
    batch = batch_from_instances(topo, [chains], CAPACITY)
    out = []
    with torch.no_grad():
        for s in SAMPLES:
            t0 = time.perf_counter()
            state, _ = rollout(policy, batch, repeat=s, sample=s > 1, generator=torch.Generator().manual_seed(seed))
            r = int(torch.argmin(state.cost))
            seconds = time.perf_counter() - t0
            placements = state.placements(r)
            if loads(chains, placements).max() > CAPACITY or any(len(set(p)) != N for p in placements):
                raise AssertionError("learned placement violates a constraint")
            out.append((s, seconds, sum(ch.cost(ch.index_of(p)) for ch, p in zip(chains, placements))))
    return out


def multi_start_curve(chains, solver, starts, seed, time_limit=None):
    """Best cost after each chain order of multi-start (same orders as ``multi_sfc.multi_start``),
    as (orders, cumulative seconds, best cost); also the plain greedy result of the first order.
    With ``time_limit`` (seconds), no new order starts after it and improvement stops at it."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best, out, first_greedy = np.inf, [], None
    for s in range(starts):
        left = None if time_limit is None else time_limit - (time.perf_counter() - t0)
        if left is not None and left <= 0:
            break
        order = None if s == 0 else rng.permutation(len(chains))
        g = greedy(chains, CAPACITY, solver, order)
        if s == 0:
            first_greedy = (g.cost, time.perf_counter() - t0)
        left = None if time_limit is None else max(time_limit - (time.perf_counter() - t0), 0.0)
        best = min(best, improve(chains, g, CAPACITY, solver, time_limit=left).cost)
        out.append((s + 1, time.perf_counter() - t0, best))
    return out, first_greedy


def cheapest(topo, chains):
    t0 = time.perf_counter()
    state = cheapest_step(batch_from_instances(topo, [chains], CAPACITY))
    return sum(ch.cost(ch.index_of(p)) for ch, p in zip(chains, state.placements(0))), time.perf_counter() - t0


def run_instance(part, L, seed, ft, topo, solver, policy, starts, rows):
    rng = np.random.default_rng([seed, L, 5])
    dist = topo.dist
    chains = [chain_instance(ft, paper_workload(ft, FLOWS, rng), N, dist) for _ in range(L)]
    new = []
    t0 = time.perf_counter()
    if L == 1:
        exact = solve_milp(chains[0])
        if not exact.optimal:
            raise AssertionError("MILP did not prove optimality")
        bound = exact.cost
        new.append(("exact (MILP)", "", exact.seconds, exact.cost))
    else:
        bound = independent(chains, solver).cost
        curve, (g_cost, g_sec) = multi_start_curve(chains, solver, starts, seed)
        new.append(("greedy", "", g_sec, g_cost))
        new += [("multi-start", s, sec, c) for s, sec, c in curve]
    c_cost, c_sec = cheapest(topo, chains)
    new.append(("cheapest next step", "", c_sec, c_cost))
    new += [("learned", s, sec, c) for s, sec, c in learned_curve(policy, topo, chains, seed)]
    best = min(c for *_, c in new)
    if best < bound * (1 - 1e-9):
        raise AssertionError("a method beat the lower bound")
    for method, budget, sec, cost in new:
        rows.append({"part": part, "chains": L, "instance": seed, "method": method, "budget": budget,
                     "seconds": round(sec, 4), "cost": round(cost, 4), "best_known": round(best, 4),
                     "lower_bound": round(bound, 4), "gap_best_pct": round(100 * (cost / best - 1), 4),
                     "gap_bound_pct": round(100 * (cost / bound - 1), 4)})
    print(f"{part}: {L} chains, instance {seed} done in {time.perf_counter() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fresh", type=int, default=20, help="D: instances per number of chains")
    ap.add_argument("--starts", type=int, default=20, help="D: multi-start chain orders")
    ap.add_argument("--weighted-single", type=int, default=20)
    ap.add_argument("--weighted", type=int, default=4, help="E: instances per number of chains")
    ap.add_argument("--weighted-starts", type=int, default=5)
    ap.add_argument("--parts", default="DE")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    started = time.perf_counter()
    policy, meta = load(MODEL)
    policy.eval()
    torch.set_num_threads(4)

    rows = []
    if args.report_only:
        rows = _read_csv()
    else:
        if CSV.exists():
            rows = [r for r in _read_csv() if r["part"] not in args.parts]
        if "D" in args.parts:
            ft = FatTree(8)
            topo, solver = Topology(ft), chain_solver(ft)
            for L in SIZES:
                for seed in range(200, 200 + args.fresh):
                    run_instance("D", L, seed, ft, topo, solver, policy, args.starts, rows)
                write_csv(CSV, rows)
        if "E" in args.parts:
            ftw = FatTree.with_uniform_weights(8, np.random.default_rng([2026, 10]))
            topo, solver = Topology(ftw), chain_solver(ftw)
            for seed in range(300, 300 + args.weighted_single):
                run_instance("E", 1, seed, ftw, topo, solver, policy, 0, rows)
            write_csv(CSV, rows)
            for L in SIZES:
                for seed in range(300, 300 + args.weighted):
                    run_instance("E", L, seed, ftw, topo, solver, policy, args.weighted_starts, rows)
                    write_csv(CSV, rows)
        rows = _read_csv()
    plot(rows)
    run = metadata(**{
        "model": f"models/r7_policy.pt (the R7 model, trained on unweighted k = 8 only; {meta.get('trained (UTC)', '?')})",
        "wall time": f"{time.perf_counter() - started:.0f} s" + (" (report only)" if args.report_only else ""),
    })
    write_report(RESULTS / "r7b_generalization.md", "R7b: the learned policy on more instances, against time, and on weighted links",
                 run, report(rows))
    print("wrote results/r7b_generalization.*")


def _read_csv():
    with CSV.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("chains", "instance"):
            r[k] = int(r[k])
        r["budget"] = int(r["budget"]) if r["budget"] else ""
        for k in ("seconds", "cost", "best_known", "lower_bound", "gap_best_pct", "gap_bound_pct"):
            r[k] = float(r[k])
    return rows


def label(r) -> str:
    if r["method"] == "learned":
        return "learned, greedy decoding" if r["budget"] == 1 else f"learned, best of {r['budget']} samples"
    if r["method"] == "multi-start":
        return f"multi-start, {r['budget']} order{'s' if r['budget'] > 1 else ''}"
    return r["method"]


def select(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def stat(values, fmt="{:.2f}"):
    return f"{fmt.format(np.mean(values))} ({fmt.format(np.max(values))})" if values else "–"


def matched(rows, part, L):
    """Per instance: multi-start's best cost within the learned policy's time at 1024 samples, and the
    time multi-start needs to match the learned policy's 1024-sample cost (inf if it never does)."""
    out_gap, out_time, out_never = [], [], 0
    for inst in sorted({r["instance"] for r in select(rows, part=part, chains=L)}):
        learned = select(rows, part=part, chains=L, instance=inst, method="learned", budget=SAMPLES[-1])[0]
        ms = sorted(select(rows, part=part, chains=L, instance=inst, method="multi-start"), key=lambda r: r["budget"])
        within = [r for r in ms if r["seconds"] <= learned["seconds"]]
        out_gap.append(min(r["gap_best_pct"] for r in within) if within else None)
        reach = [r["seconds"] for r in ms if r["cost"] <= learned["cost"] * (1 + 1e-9)]
        if reach:
            out_time.append(reach[0] / learned["seconds"])
        else:
            out_never += 1
    return out_gap, out_time, out_never


def report(rows) -> str:
    out = [
        "The model is R7's, unchanged: trained on unweighted k = 8 instances with 1, 8, 12 and 16 chains of",
        "5 VNFs, one VNF per switch. Gaps are % above the best solution any method found for the instance,",
        "mean (max). At 16 chains that reference is weak: R8 finds solutions about 4.5% cheaper on these",
        "instances, so the gaps at 16 chains understate the distance to the optimum by that much.",
        "",
        "## Finding",
        "",
    ]
    for part, title in (("D", "Unweighted (training setting)"), ("E", "Weighted links (not seen in training)")):
        sel = select(rows, part=part)
        if not sel:
            continue
        for L in sorted({r["chains"] for r in sel}):
            if L == 1:
                g = [r["gap_best_pct"] for r in select(rows, part=part, chains=1, method="learned", budget=1)]
                s = [r["gap_best_pct"] for r in select(rows, part=part, chains=1, method="learned", budget=SAMPLES[-1])]
                out.append(f"- **{title}, single chains:** greedy decoding optimal on {100 * np.mean(np.array(g) < 1e-6):.0f}% "
                           f"(mean gap {np.mean(g):.2f}%, max {np.max(g):.2f}%); best of {SAMPLES[-1]} samples optimal on "
                           f"{100 * np.mean(np.array(s) < 1e-6):.0f}% (mean {np.mean(s):.2f}%).")
                continue
            lt = select(rows, part=part, chains=L, method="learned", budget=SAMPLES[-1])
            ms_budget = max(r["budget"] for r in select(rows, part=part, chains=L, method="multi-start"))
            ms = select(rows, part=part, chains=L, method="multi-start", budget=ms_budget)
            gaps, ratio, never = matched(rows, part, L)
            within = [g for g in gaps if g is not None]
            reach = (f"multi-start matches its cost on {len(ratio)} of {len(gaps)} instances, taking {np.median(ratio):.2g}× as long (median)"
                     if ratio else f"multi-start matches its cost on none of {len(gaps)} instances")
            if ratio and never:
                reach += f", and never within {ms_budget} orders on {never}"
            out.append(f"- **{title}, {L} chains:** learned (best of {SAMPLES[-1]}, {np.mean([r['seconds'] for r in lt]):.1f} s) "
                       f"{np.mean([r['gap_best_pct'] for r in lt]):.2f}% above best known; multi-start ({ms_budget} order{'s' if ms_budget > 1 else ''}, "
                       f"{np.mean([r['seconds'] for r in ms]):.0f} s) {np.mean([r['gap_best_pct'] for r in ms]):.2f}%; "
                       + (f"within the learned policy's time multi-start finishes no order on {len(gaps) - len(within)} of {len(gaps)} instances; " if len(within) < len(gaps) else "")
                       + reach + ".")
    for part, title in (("D", "D. Unweighted k = 8, fresh instances"), ("E", "E. Weighted links (zero-shot)")):
        sel = select(rows, part=part)
        if not sel:
            continue
        sizes = sorted({r["chains"] for r in sel})
        methods = list(dict.fromkeys(label(r) for r in sel))
        out += ["", f"## {title}", ""]
        body = []
        for name in methods:
            line = [name]
            for L in sizes:
                rs = [r for r in select(rows, part=part, chains=L) if label(r) == name]
                line.append(f"{stat([r['gap_best_pct'] for r in rs])} in {stat([r['seconds'] for r in rs], '{:.2f}')} s" if rs else "–")
            body.append(line)
        counts = [len({r["instance"] for r in select(rows, part=part, chains=L)}) for L in sizes]
        out.append(md_table(["method", *[f"{L} chain{'s' if L > 1 else ''} ({c} instances)" for L, c in zip(sizes, counts)]], body))
        out += ["", "Cells: % above the best known solution, mean (max), in seconds, mean (max)."
                + (" For single chains the best known is the exact optimum." if 1 in sizes else "")]
        bound = []
        for L in [s for s in sizes if s > 1]:
            best = [r["best_known"] / r["lower_bound"] - 1 for r in select(rows, part=part, chains=L, method="cheapest next step")]
            bound.append(f"{L} chains {100 * np.mean(best):.2f}% (max {100 * np.max(best):.2f}%)")
        if bound:
            out += ["", "Best known solution above the lower bound: " + ", ".join(bound) + "."]
    out += ["", "![quality against time](r7b_generalization.png)"]
    return "\n".join(out)


def plot(rows):
    parts = [p for p in ("D", "E") if select(rows, part=p)]
    sizes = list(SIZES)
    fig, axes = plt.subplots(len(parts), len(sizes), figsize=(4 * len(sizes), 3.3 * len(parts)), squeeze=False)
    for i, part in enumerate(parts):
        for j, L in enumerate(sizes):
            ax = axes[i][j]
            sel = select(rows, part=part, chains=L)
            if not sel:
                ax.axis("off")
                continue
            for method, marker in (("learned", "o-"), ("multi-start", "s-")):
                budgets = sorted({r["budget"] for r in sel if r["method"] == method})
                x = [np.mean([r["seconds"] for r in sel if r["method"] == method and r["budget"] == b]) for b in budgets]
                y = [np.mean([r["gap_best_pct"] for r in sel if r["method"] == method and r["budget"] == b]) for b in budgets]
                ax.plot(x, y, marker, label="learned (1–1024 samples)" if method == "learned" else f"multi-start (1–{budgets[-1]} orders)")
            for method, marker in (("greedy", "^"), ("cheapest next step", "v")):
                rs = [r for r in sel if r["method"] == method]
                if rs:
                    ax.plot([max(np.mean([r["seconds"] for r in rs]), 1e-3)], [np.mean([r["gap_best_pct"] for r in rs])], marker, label=method)
            ax.set_xscale("log")
            ax.set(title=f"{'unweighted' if part == 'D' else 'weighted links'}, {L} chains", xlabel="seconds (mean)")
            if j == 0:
                ax.set_ylabel("% above best known (mean)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "r7b_generalization.png", dpi=150)


if __name__ == "__main__":
    main()
