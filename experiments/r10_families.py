"""R10: several chains sharing switch capacity, on held-out instances of several families.

R8 measured one family (chains of 5 VNFs, one VNF per switch, every chain serving the whole data
center) with one run per method and instance, and its search methods were developed on those
instances. Here the instances are new (seeds 9000 and up; no parameter was changed after they were
generated), the families differ in what R8 held fixed, and every method runs with several seeds.

Families, all on k = 8 with 200 VM pairs per chain:
A. data-center chains, 5 VNFs, 1 VNF per switch, 16 chains (every switch used): R8's setting.
C. data-center chains, 5 VNFs, 2 VNFs per switch, 32 chains (every slot used).
D. pod chains (chain i serves VM pairs whose source is in pod i mod 8), 5 VNFs, 1 per switch, 16 chains.
E. pod chains, 5 VNFs, 2 per switch, 32 chains.
F. data-center chains, 7 VNFs, 1 per switch, 11 chains (77 of 80 switches).
G. data-center chains of 3, 5 and 7 VNFs (5, 6 and 5 of them), 1 per switch (every switch used).
H. weighted links, a new random tree per instance, data-center chains, 5 VNFs, 1 per switch, 16 chains.

Every method gets T seconds per run (20 s; 60 s on weighted links), its greedy start included:
- greedy: chains by decreasing rate, each placed exactly (branch and bound) on the free slots;
- annealing + pairs: restarts of simulated annealing (300k moves) from greedy, each followed by pair
  descent;
- chain LNS: greedy with ties broken at random, then large neighbourhood search over whole chains.
Gaps are % above a lower bound of the instance, the larger of two Lagrangian bounds computed after
the runs: subgradient steps as in R8 (1500 iterations or a time limit, then 300 iterations with exact
pricing, the best cost found as target) and column generation (``vnfstroll.exact.colgen``, every
chain priced exactly, up to a time limit).
Runs are spread over worker processes (--workers), so wall-clock budgets are shared with the other
workers. --report-only rebuilds the report from results/r10_families.csv. --runs-only skips the bounds
(to repeat the runs of some families into another file), --replace-runs FILE swaps such runs into
the main file before the report is rebuilt, and --colgen-only adds the column-generation bounds to an
existing file.
"""

from __future__ import annotations

import argparse
import csv
import time
from multiprocessing import Pool

import numpy as np
from scipy import stats

from experiments.common import RESULTS, md_table, metadata, write_csv, write_report

CSV = RESULTS / "r10_families.csv"
FLOWS, SA_MOVES, K = 200, 300_000, 8
FAMILIES = {
    "A": dict(label="data-center chains, 5 VNFs, 1 per switch, 16 chains", scope="dc", lengths=[5] * 16, capacity=1,
              weighted=False, budget=20.0, bound_limit=60.0),
    "C": dict(label="data-center chains, 5 VNFs, 2 per switch, 32 chains", scope="dc", lengths=[5] * 32, capacity=2,
              weighted=False, budget=20.0, bound_limit=120.0),
    "D": dict(label="pod chains, 5 VNFs, 1 per switch, 16 chains", scope="pod", lengths=[5] * 16, capacity=1,
              weighted=False, budget=20.0, bound_limit=60.0),
    "E": dict(label="pod chains, 5 VNFs, 2 per switch, 32 chains", scope="pod", lengths=[5] * 32, capacity=2,
              weighted=False, budget=20.0, bound_limit=120.0),
    "F": dict(label="data-center chains, 7 VNFs, 1 per switch, 11 chains", scope="dc", lengths=[7] * 11, capacity=1,
              weighted=False, budget=20.0, bound_limit=60.0),
    "G": dict(label="data-center chains of 3, 5 and 7 VNFs, 1 per switch, 16 chains", scope="dc",
              lengths=[3] * 5 + [5] * 6 + [7] * 5, capacity=1, weighted=False, budget=20.0, bound_limit=60.0),
    "H": dict(label="weighted links (a tree per instance), data-center chains, 5 VNFs, 1 per switch, 16 chains",
              scope="dc", lengths=[5] * 16, capacity=1, weighted=True, budget=60.0, bound_limit=120.0),
}
METHODS = ("greedy", "annealing + pairs", "chain LNS")
FIRST_SEED = 9000


def instance(family: str, seed: int):
    """The chains of one instance (and its fat-tree): fixed by (family, seed)."""
    from vnfstroll import FatTree, chain_instance, paper_workload

    cfg = FAMILIES[family]
    rng = np.random.default_rng([seed, sorted(FAMILIES).index(family), 10])
    ft = FatTree.with_uniform_weights(K, rng) if cfg["weighted"] else FatTree(K)
    dist = ft.distances(ft.candidates)
    lengths = rng.permutation(cfg["lengths"]).tolist()
    chains = []
    for c, n in enumerate(lengths):
        pods = [c % K] if cfg["scope"] == "pod" else None
        chains.append(chain_instance(ft, paper_workload(ft, FLOWS, rng, source_pods=pods), n, dist))
    return ft, chains


def run_method(job):
    family, seed, method, run, scale = job
    from vnfstroll.metaheuristics import chain_lns, pair_descent, placement_solver, simulated_annealing
    from vnfstroll.multi_sfc import greedy, loads

    cfg = FAMILIES[family]
    _, chains = instance(family, seed)
    cap, budget = cfg["capacity"], cfg["budget"] * scale
    t0 = time.perf_counter()
    left = lambda: budget - (time.perf_counter() - t0)
    if method == "chain LNS":
        start = greedy(chains, cap, placement_solver(None, rng=np.random.default_rng(run)))
        best = min(start.cost, chain_lns(chains, cap, start, time_limit=max(left(), 0.0), seed=run).cost)
        placements = None
    else:
        start = greedy(chains, cap, placement_solver(None))
        best, placements = start.cost, start.placements
        s = 1000 * run
        while method == "annealing + pairs" and left() > 0:
            sol = simulated_annealing(chains, cap, start, moves=SA_MOVES, seed=s, time_limit=left())
            if left() > 0:
                sol = pair_descent(chains, cap, sol, seed=s, time_limit=left())
            if sol.cost < best:
                best, placements = sol.cost, sol.placements
            s += 1
        if loads(chains, placements).max() > cap:
            raise AssertionError("capacity violated")
    return {"family": family, "instance": seed, "kind": "run", "method": method, "seed": run,
            "cost": round(best, 4), "seconds": round(time.perf_counter() - t0, 2)}


def run_bound(job):
    family, seed, upper, scale = job
    from vnfstroll.exact.lagrangian import lagrangian_bound

    cfg = FAMILIES[family]
    _, chains = instance(family, seed)
    lag = lagrangian_bound(chains, cfg["capacity"], upper, iterations=1500, patience=50,
                           time_limit=cfg["bound_limit"] * scale, exact_iterations=300)
    if upper < lag.bound * (1 - 1e-9):
        raise AssertionError("a method beat the lower bound")
    return {"family": family, "instance": seed, "kind": "bound", "method": "", "seed": "",
            "cost": round(lag.bound, 4), "seconds": round(lag.seconds, 2)}


def run_colgen(job):
    family, seed, scale = job
    from vnfstroll.exact.colgen import column_generation
    from vnfstroll.metaheuristics import placement_solver
    from vnfstroll.multi_sfc import greedy

    cfg = FAMILIES[family]
    _, chains = instance(family, seed)
    start = greedy(chains, cfg["capacity"], placement_solver(None))
    cg = column_generation(chains, cfg["capacity"], start.placements, time_limit=2 * cfg["bound_limit"] * scale)
    return {"family": family, "instance": seed, "kind": "bound-cg", "method": "converged" if cg.converged else "time limit",
            "seed": "", "cost": round(cg.bound, 4), "seconds": round(cg.seconds, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--families", default="".join(FAMILIES))
    ap.add_argument("--instances", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3, help="runs per method and instance")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--budget-scale", type=float, default=1.0, help="scale every time limit (for quick checks)")
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--runs-only", action="store_true", help="run the methods but not the bounds")
    ap.add_argument("--replace-runs", default=None, metavar="FILE",
                    help="with --report-only: take the runs of the families in FILE from FILE")
    ap.add_argument("--colgen-only", action="store_true", help="add the column-generation bounds to the saved runs")
    args = ap.parse_args()
    started = time.perf_counter()
    out = type(CSV)(args.csv)
    if args.replace_runs:
        fresh = read_rows(args.replace_runs)
        redone = {r["family"] for r in fresh}
        kept = [r for r in read_rows(out) if not (r["kind"] == "run" and r["family"] in redone)]
        write_csv(out, kept + [r for r in fresh if r["kind"] == "run"])
    if args.colgen_only:
        rows = [r for r in read_rows(out) if r["kind"] != "bound-cg"]
        todo = sorted({(r["family"], r["instance"], args.budget_scale) for r in rows if r["family"] in args.families})
        with Pool(args.workers) as pool:
            for row in pool.imap_unordered(run_colgen, todo):
                rows.append(row)
                write_csv(out, rows)
                print(f"{row['family']}: instance {row['instance']}: column generation {row['method']} in {row['seconds']:.0f} s", flush=True)
    elif not args.report_only:
        rows = []
        jobs = []
        for family in args.families:
            for seed in range(FIRST_SEED, FIRST_SEED + args.instances):
                jobs.append((family, seed, "greedy", 0, args.budget_scale))
                for method in METHODS[1:]:
                    jobs += [(family, seed, method, run, args.budget_scale) for run in range(args.seeds)]
        with Pool(args.workers) as pool:
            for row in pool.imap_unordered(run_method, jobs):
                rows.append(row)
                write_csv(out, rows)
            best = {}
            for r in rows:
                key = (r["family"], r["instance"])
                best[key] = min(best.get(key, np.inf), r["cost"])
            if args.runs_only:
                return
            for row in pool.imap_unordered(run_bound, [(f, s, c, args.budget_scale) for (f, s), c in best.items()]):
                rows.append(row)
                write_csv(out, rows)
                print(f"{row['family']}: instance {row['instance']}: bound in {row['seconds']:.0f} s", flush=True)
            for row in pool.imap_unordered(run_colgen, [(f, s, args.budget_scale) for f, s in best]):
                rows.append(row)
                write_csv(out, rows)
    rows = read_rows(out)
    meta = metadata(**{
        "runs": f"{args.workers} at a time; wall-clock budgets are shared with the other workers",
        "wall time": f"{time.perf_counter() - started:.0f} s" + (" (report only)" if args.report_only else ""),
    })
    write_report(out.with_suffix(".md"), "R10: several chains on held-out instances of several families", meta, report(rows))
    print(f"wrote {out.with_suffix('')}.*")


def read_rows(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["instance"] = int(r["instance"])
        r["cost"], r["seconds"] = float(r["cost"]), float(r["seconds"])
        r["seed"] = int(r["seed"]) if r["seed"] != "" else ""
    return rows


def gaps(rows, family):
    """Per instance: the bound (the larger of the two), and for every method the gaps (% above the
    bound) of its runs."""
    bound = {}
    for r in rows:
        if r["family"] == family and r["kind"] in ("bound", "bound-cg"):
            bound[r["instance"]] = max(bound.get(r["instance"], -np.inf), r["cost"])
    out = {}
    for i, b in sorted(bound.items()):
        runs = {m: [100 * (r["cost"] / b - 1) for r in rows
                    if r["family"] == family and r["kind"] == "run" and r["instance"] == i and r["method"] == m]
                for m in METHODS}
        out[i] = runs
    return out


def summary(rows, family):
    g = gaps(rows, family)
    if not g:
        return None
    mean = {m: np.array([np.mean(g[i][m]) for i in g]) for m in METHODS}
    best = np.array([min(min(g[i][m]) for m in METHODS) for i in g])
    spread = {m: float(np.sqrt(np.mean([np.var(g[i][m], ddof=1) for i in g if len(g[i][m]) > 1])))
              if any(len(g[i][m]) > 1 for i in g) else 0.0 for m in METHODS}
    a, b = mean["chain LNS"], mean["annealing + pairs"]
    diff = a - b
    moved = diff[np.abs(diff) > 1e-9]
    p = float(stats.wilcoxon(moved).pvalue) if len(moved) >= 6 else float("nan")
    return dict(instances=len(g), mean=mean, best=best, spread=spread, lns_wins=int((diff < -1e-9).sum()),
                sa_wins=int((diff > 1e-9).sum()), p=p)


def report(rows) -> str:
    families = [f for f in FAMILIES if summary(rows, f)]
    s = {f: summary(rows, f) for f in families}
    runs = max((r["seed"] for r in rows if r["kind"] == "run" and r["method"] != "greedy"), default=0) + 1
    out = [
        "Gaps are % above the lower bound of the instance, the larger of the subgradient bound and the",
        "column-generation bound. A method's gap on an instance is the",
        f"mean over its {runs} runs; tables give the mean (max) over instances. *Seed sd* is the standard deviation",
        "between runs of the same method on the same instance, in the same units. The instances were",
        "generated after the search code was final, and no parameter was changed after they were run.",
        "",
        "## Findings",
        "",
        *findings(s),
        *bound_findings(rows, families),
        "",
        "## Results",
        "",
    ]
    body = []
    for f in families:
        x = s[f]
        cell = lambda v: f"{v.mean():.2f} ({v.max():.2f})"
        body.append([f, FAMILIES[f]["label"], x["instances"], cell(x["best"]), cell(x["mean"]["greedy"]),
                     cell(x["mean"]["annealing + pairs"]), f"{x['spread']['annealing + pairs']:.2f}",
                     cell(x["mean"]["chain LNS"]), f"{x['spread']['chain LNS']:.2f}",
                     f"{x['lns_wins']} / {x['sa_wins']}", "–" if np.isnan(x["p"]) else f"{x['p']:.3f}"])
    out.append(md_table(["", "family", "instances", "best known", "greedy", "annealing + pairs", "seed sd", "chain LNS",
                         "seed sd", "instances won: LNS / annealing", "Wilcoxon p"], body))
    out += ["", "*Best known* is the best run of any method. *Instances won* compares the two methods' mean gaps per",
            "instance; the Wilcoxon signed-rank test is on those paired differences.", "",
            "## Time", ""]
    body = []
    for f in families:
        sel = [r for r in rows if r["family"] == f]
        secs = lambda kind, m="": [r["seconds"] for r in sel if r["kind"] == kind and (not m or r["method"] == m)]
        cg = [r for r in sel if r["kind"] == "bound-cg"]
        body.append([f, f"{FAMILIES[f]['budget']:g}", f"{np.mean(secs('run', 'greedy')):.2f}", f"{np.mean(secs('bound')):.0f}",
                     f"{np.mean([r['seconds'] for r in cg]):.0f}" if cg else "–",
                     f"{sum(r['method'] == 'converged' for r in cg)}/{len(cg)}" if cg else "–"])
    out.append(md_table(["", "budget T (s)", "greedy (s)", "subgradient bound (s)", "column generation (s)",
                         "column generation converged"], body))
    return "\n".join(out)


def bound_findings(rows, families) -> list[str]:
    """How the two bounds compare, per family: % by which column generation is above the subgradient bound."""
    parts = []
    for f in families:
        sub = {r["instance"]: r["cost"] for r in rows if r["family"] == f and r["kind"] == "bound"}
        cg = {r["instance"]: r["cost"] for r in rows if r["family"] == f and r["kind"] == "bound-cg"}
        both = sorted(set(sub) & set(cg))
        if both:
            gain = [100 * (cg[i] / sub[i] - 1) for i in both]
            parts.append(f"{f} {np.mean(gain):+.2f}% (max {np.max(gain):+.2f}%)")
    if not parts:
        return []
    return ["- **The two bounds.** Column generation against the subgradient bound: " + ", ".join(parts)
            + ". The subgradient bound prices most chains by a dynamic program that lets a chain repeat a switch; column "
            "generation prices every chain exactly."]


def findings(s) -> list[str]:
    if not s:
        return ["- (no results)"]
    worst = max(s, key=lambda f: s[f]["best"].max())
    out = [f"- **How close the best solutions are.** Over all {len(s)} families the best solution found is at most "
           f"{max(x['best'].max() for x in s.values()):.2f}% above the bound (family {worst}); per family the mean is "
           + ", ".join(f"{f} {x['best'].mean():.2f}%" for f, x in s.items()) + "."]
    lns = [f for f, x in s.items() if x["lns_wins"] > x["sa_wins"]]
    sa = [f for f, x in s.items() if x["sa_wins"] > x["lns_wins"]]
    clear = [f for f, x in s.items() if not np.isnan(x["p"]) and x["p"] < 0.05]
    title = ("Neither search wins everywhere." if lns and sa else
             "Annealing + pairs is ahead in every family." if sa and len(sa) == len(s) else
             "Chain LNS is ahead in every family." if lns and len(lns) == len(s) else "The two searches.")
    out.append(f"- **{title}** Chain LNS has the lower mean gap on more instances in "
               + (", ".join(lns) if lns else "no family") + "; annealing + pairs in " + (", ".join(sa) if sa else "no family")
               + ". The difference passes a paired test at 5% in " + (", ".join(clear) if clear else "no family") + ".")
    out.append("- **Run-to-run spread.** The seed sd is " + ", ".join(
        f"{f} {x['spread']['annealing + pairs']:.2f} / {x['spread']['chain LNS']:.2f}" for f, x in s.items())
        + " points (annealing + pairs / chain LNS): differences smaller than this between two single runs mean nothing.")
    out.append("- **Greedy alone** ends " + ", ".join(f"{f} {x['mean']['greedy'].mean():.1f}%" for f, x in s.items())
               + " above the bound.")
    return out


if __name__ == "__main__":
    main()
