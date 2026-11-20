"""R12: column generation for several chains: a tighter bound, and solutions built from its columns.

R8 left open how much of the gap on weighted links was the bound's and how much the search's. Column
generation (``vnfstroll.exact.colgen``) computes the best Lagrangian bound without a step-size
search, and its columns (placements of single chains) can be combined by an integer program.

For every instance of R8's weighted part (E) and of R10's families:
1. greedy start, then column generation: the bound;
2. the integer master over the generated columns (restricted master): a joint placement;
3. pair descent, then 20 s of chain LNS from it, collecting every placement the search computes;
4. the integer master again over all columns collected.
The earlier bound and best solution of the same instance (R8's or R10's) are read from their CSV
files, so R10 must have been run. --report-only rebuilds the report from results/r12_colgen.csv.
"""

from __future__ import annotations

import argparse
import csv
import time
from multiprocessing import Pool

import numpy as np

from experiments.common import RESULTS, md_table, metadata, write_csv, write_report

CSV = RESULTS / "r12_colgen.csv"


def reference():
    """Earlier bound and best cost per instance: {(set, key): (bound, best)}."""
    ref = {}
    with open(RESULTS / "r8_bounds.csv") as fh:
        for r in csv.DictReader(fh):
            if r["part"] == "E":
                ref[f"R8-E, {r['chains']} chains", int(r["instance"])] = (float(r["bound"]), float(r["best_known"]))
    with open(RESULTS / "r10_families.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if r["kind"] in ("bound", "bound-cg"):
            key = (f"R10-{r['family']}", int(r["instance"]))
            best = min(float(x["cost"]) for x in rows if x["kind"] == "run" and x["family"] == r["family"] and x["instance"] == r["instance"])
            ref[key] = (max(float(r["cost"]), ref[key][0] if key in ref else -np.inf), best)
    return ref


def load(name: str, key: int):
    if name.startswith("R8-E"):
        from experiments.r8_bounds import CAPACITY, fat_tree, instance

        ft = fat_tree("E")
        return instance(ft, ft.distances(ft.candidates), int(name.split(", ")[1].split()[0]), key), CAPACITY
    from experiments.r10_families import FAMILIES, instance

    family = name.split("-")[1]
    return instance(family, key)[1], FAMILIES[family]["capacity"]


def run(job):
    name, key, cg_limit = job
    from vnfstroll.exact.colgen import column_generation, restricted_master
    from vnfstroll.metaheuristics import chain_lns, pair_descent, placement_solver
    from vnfstroll.multi_sfc import greedy, loads

    chains, cap = load(name, key)
    t0 = time.perf_counter()
    start = greedy(chains, cap, placement_solver(None))
    cg = column_generation(chains, cap, start.placements, time_limit=cg_limit)
    first = restricted_master(chains, cap, cg.columns, time_limit=60)
    sol = first if first.cost < start.cost else start
    polished = pair_descent(chains, cap, sol, time_limit=20)
    pool = [set() for _ in chains]
    searched = chain_lns(chains, cap, polished, time_limit=20, seed=0, columns=pool)
    columns = [list(dict.fromkeys(list(a) + [tuple(int(x) for x in ch.index_of(p))] + sorted(b)))
               for a, b, ch, p in zip(cg.columns, pool, chains, searched.placements)]
    second = restricted_master(chains, cap, columns, time_limit=60)
    final = second if second.cost < searched.cost else searched
    if loads(chains, final.placements).max() > cap or any(len(set(p)) != ch.n for ch, p in zip(chains, final.placements)):
        raise AssertionError("infeasible result")
    if final.cost < cg.bound * (1 - 1e-9):
        raise AssertionError("a solution beat the bound")
    return dict(set=name, instance=key, bound=round(cg.bound, 4), converged=cg.converged, iterations=cg.iterations,
                bound_seconds=round(cg.seconds, 1), columns=sum(len(c) for c in cg.columns),
                cost_greedy=round(start.cost, 4), cost_master=round(first.cost, 4), cost_pairs=round(polished.cost, 4),
                cost_search=round(searched.cost, 4), cost_final=round(final.cost, 4), seconds=round(time.perf_counter() - t0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--cg-limit", type=float, default=300.0, help="seconds for column generation per instance")
    ap.add_argument("--sets", nargs="*", default=None, help="only these instance sets, e.g. 'R10-H'")
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    started = time.perf_counter()
    out = type(CSV)(args.csv)
    ref = reference()
    if not args.report_only:
        jobs = [(name, key, args.cg_limit) for name, key in sorted(ref) if not args.sets or name in args.sets]
        rows = []
        with Pool(args.workers) as pool:
            for row in pool.imap_unordered(run, jobs):
                rows.append(row)
                write_csv(out, sorted(rows, key=lambda r: (r["set"], r["instance"])))
                print(f"{row['set']} {row['instance']}: final {100 * (row['cost_final'] / row['bound'] - 1):.3f}% above the bound, "
                      f"{row['seconds']:.0f} s", flush=True)
    rows = read_rows(out)
    meta = metadata(**{
        "runs": f"{args.workers} at a time",
        "wall time": f"{time.perf_counter() - started:.0f} s" + (" (report only)" if args.report_only else ""),
    })
    write_report(out.with_suffix(".md"), "R12: column generation for several chains", meta, report(rows, ref))
    print(f"wrote {out.with_suffix('')}.*")


def read_rows(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["instance"] = int(r["instance"])
        r["converged"] = r["converged"] == "True"
        for key in ("bound", "bound_seconds", "cost_greedy", "cost_master", "cost_pairs", "cost_search", "cost_final", "seconds"):
            r[key] = float(r[key])
        for key in ("iterations", "columns"):
            r[key] = int(r[key])
    return rows


def labels():
    from experiments.r10_families import FAMILIES

    return {f"R10-{f}": cfg["label"] for f, cfg in FAMILIES.items()}


def table(rows, ref):
    names = list(dict.fromkeys(r["set"] for r in rows))
    out = {}
    for name in names:
        sel = [r for r in rows if r["set"] == name]
        old_bound = np.array([ref[name, r["instance"]][0] for r in sel])
        old_best = np.array([ref[name, r["instance"]][1] for r in sel])
        bound = np.array([r["bound"] for r in sel])
        pct = lambda cost: 100 * (np.asarray(cost) / bound - 1)
        master = pct([r["cost_master"] for r in sel])
        out[name] = dict(
            n=len(sel), converged=sum(r["converged"] for r in sel),
            bound_gain=100 * (bound / old_bound - 1), old_gap_old=100 * (old_best / old_bound - 1), old_gap=pct(old_best),
            master=master[np.isfinite(master)], master_found=int(np.isfinite(master).sum()), final=pct([r["cost_final"] for r in sel]),
            best=pct(np.minimum(old_best, [r["cost_final"] for r in sel])),
            improved=100 * (1 - np.array([r["cost_final"] for r in sel]) / old_best),
            bound_s=np.array([r["bound_seconds"] for r in sel]), total_s=np.array([r["seconds"] for r in sel]))
    return out


def report(rows, ref) -> str:
    t = table(rows, ref)
    lab = labels()
    cell = lambda v: f"{np.mean(v):.2f} ({np.max(v):.2f})"

    def master_cell(x):
        if x["master_found"] == 0:
            return "no solution in 60 s"
        return cell(x["master"]) + (f"; found on {x['master_found']} of {x['n']}" if x["master_found"] < x["n"] else "")

    out = [
        "Gaps are % above the column-generation bound of the instance, mean (max) over the instances of a set.",
        "*Earlier* refers to R8 (sets R8-E) or R10 (sets R10-…). R8's bound came from subgradient steps; R10's is",
        "already the larger of that and a column-generation bound. The earlier best solutions came from",
        "annealing + pairs or chain LNS (R8: also tabu search, multi-start and the learned policy), each within",
        "a budget of 20 s (60 s on weighted links; R8's k = 8 weighted part: 60 s). The method here is not held",
        "to those budgets; the last column gives its time.",
        "",
        "## Findings",
        "",
        *findings(t),
        "",
        "## Results",
        "",
    ]
    body = [[name + (f": {lab[name]}" if name in lab else ""), x["n"], f"{np.mean(x['bound_gain']):+.3f} ({np.max(x['bound_gain']):+.3f})",
             cell(x["old_gap_old"]), cell(x["old_gap"]), master_cell(x), cell(x["final"]), cell(x["best"]),
             f"{np.mean(x['improved']):+.2f}", f"{x['converged']}/{x['n']}", f"{np.mean(x['bound_s']):.0f}", f"{np.mean(x['total_s']):.0f}"]
            for name, x in t.items()]
    out.append(md_table(["instances", "count", "bound: % above the earlier bound", "earlier best, above the earlier bound",
                         "earlier best, above this bound", "integer master over the columns", "after search and second master",
                         "best known now", "this method against the earlier best (% cheaper)", "column generation converged",
                         "bound (s)", "whole method (s)"], body))
    out += ["", "*Integer master over the columns*: the best joint placement that uses only placements generated while",
            "computing the bound (60 s limit; the solver is not given a starting solution, and where it finds none the",
            "greedy start is used instead). *After search and second master*: pair descent and 20 s of chain LNS from it,",
            "then the integer master over all placements met. *Best known now*: the better of the earlier best and this method."]
    return "\n".join(out)


def findings(t) -> list[str]:
    if not t:
        return ["- (no results)"]
    weighted = [n for n in t if n.startswith("R8-E") or n == "R10-H"]
    other = [n for n in t if n not in weighted]
    out = [f"- **The bound.** Column generation converges on {sum(x['converged'] for x in t.values())} of {sum(x['n'] for x in t.values())} "
           f"instances. Against the earlier bound of the same instance it ranges from "
           f"{min(np.min(x['bound_gain']) for x in t.values()):+.3f}% to {max(np.max(x['bound_gain']) for x in t.values()):+.3f}%. Mean time "
           + ", ".join(f"{n} {np.mean(x['bound_s']):.0f} s" for n, x in t.items()) + "."]
    if weighted:
        closed = all(np.mean(t[n]["final"]) < 0.5 * np.mean(t[n]["old_gap"]) for n in weighted)
        out.append("- **Weighted links" + (": most of the earlier gap was the search's" if closed else "") + ".** Earlier best "
                   "solutions were " + ", ".join(f"{np.mean(t[n]['old_gap']):.2f}% ({n})" for n in weighted)
                   + " above this bound; the method here ends "
                   + ", ".join(f"{np.mean(t[n]['final']):.2f}% (max {np.max(t[n]['final']):.2f}%)" for n in weighted)
                   + " above it, " + ", ".join(f"{np.mean(t[n]['improved']):+.2f}%" for n in weighted)
                   + " against the earlier best (positive: cheaper).")
    if other:
        out.append("- **Unweighted links.** The integer master over the generated columns alone is "
                   + ", ".join((f"{n} {np.mean(t[n]['master']):.1f}%" + ("" if t[n]["master_found"] == t[n]["n"]
                                                                         else f" (a solution on {t[n]['master_found']} of {t[n]['n']})"))
                               if t[n]["master_found"] else f"{n} without a solution in 60 s" for n in other)
                   + " above the bound (with equal link costs many placements tie). After the search the method ends "
                   + ", ".join(f"{np.mean(t[n]['final']):.2f}%" for n in other) + " above the bound; the earlier best was "
                   + ", ".join(f"{np.mean(t[n]['old_gap']):.2f}%" for n in other) + ".")
    out.append("- **How close the best known solutions are now.** Above the bound, mean (max): "
               + "; ".join(f"{n} {np.mean(x['best']):.2f}% ({np.max(x['best']):.2f}%)" for n, x in t.items()) + ".")
    return out


if __name__ == "__main__":
    main()
