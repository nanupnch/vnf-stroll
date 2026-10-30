"""R6: where exact solving gets hard.

A. One SFC on unweighted links (the paper's TOP), k = 8 to 32: the exact decomposition and best-first
   search, the MILP (k = 8, 16) and Algo. 3 (k = 8, 16).
B. One SFC on weighted links (the delays of Fig. 10), k = 8, 12, 16: the MILP and Algo. 3, as printed and
   with both orientations and the no-revisit inner stroll.
C. Several SFCs sharing switch capacity (k = 8, one VNF per switch): the joint MILP, greedy sequential
   placement, and the lower bound from placing every chain on its own.

Learning has room where exact solving is slow and fast heuristics are far from the optimum.
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import RESULTS, md_table, metadata, write_csv, write_report
from vnfstroll import Checker, FatTree, chain_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_milp, solve_top_decomposition
from vnfstroll.exact.best_first import solve_top_best_first
from vnfstroll.exact.milp import solve_multi_milp
from vnfstroll.heuristics import top_dp
from vnfstroll.multi_sfc import chain_solver, greedy, improve, independent, loads

ALGO3 = "Algo. 3 as printed"
ALGO3_PLUS = "Algo. 3, both orientations, no-revisit inner stroll (not in the paper)"
GREEDY = "greedy"
IMPROVED = "greedy + improvement"
QUICK = "joint MILP, short limit"
JOINT = "joint MILP"


def gap(cost, reference):
    value = 100 * (cost / reference - 1)
    return 0.0 if -1e-6 < value < 0 else value  # rounding when a solution meets the bound


def part_a(args, rows):
    for k in args.a_k:
        ft = FatTree(k)
        dist = ft.distances(ft.candidates)
        table = InnerTable(ft, m_max=max(args.a_n) - 2)
        for seed in range(args.seeds):
            flows = paper_workload(ft, args.flows, np.random.default_rng([seed, args.flows, k]))
            for n in args.a_n:
                inst = chain_instance(ft, flows, n, dist)
                exact = solve_top_decomposition(ft, inst, table)
                base = dict(setting="A", size=k, n=n, seed=seed, reference=round(exact.cost, 3))
                rows.append({**base, "method": "decomposition", "seconds": exact.seconds, "cost": exact.cost, "optimal": True, "gap_pct": 0.0})
                bf = solve_top_best_first(ft, inst)
                if not np.isclose(bf.cost, exact.cost, rtol=1e-9):
                    raise AssertionError("best-first disagrees with the decomposition")
                rows.append({**base, "method": "best-first", "seconds": bf.seconds, "cost": bf.cost, "optimal": bf.optimal, "gap_pct": 0.0})
                if k in args.milp_k:
                    sol = solve_milp(inst, time_limit=args.time_limit)
                    rows.append({**base, "method": "MILP", "seconds": sol.seconds, "cost": sol.cost, "optimal": sol.optimal,
                                 "gap_pct": gap(sol.cost, exact.cost)})
                if k in args.algo3_k:
                    sol = top_dp(inst)
                    rows.append({**base, "method": ALGO3, "seconds": sol.seconds, "cost": sol.cost, "optimal": False,
                                 "gap_pct": gap(sol.cost, exact.cost)})
            print(f"A: k={k} seed={seed} done", flush=True)


def part_b(args, rows):
    for k in args.b_k:
        for seed in range(args.seeds):
            rng = np.random.default_rng([seed, args.flows, k, 2])
            ft = FatTree.with_uniform_weights(k, rng)
            dist = ft.distances(ft.candidates)
            flows = paper_workload(ft, args.flows, rng)
            checker = Checker(ft)
            for n in args.b_n:
                inst = chain_instance(ft, flows, n, dist)
                exact = solve_milp(inst, time_limit=args.time_limit)
                reference = exact.cost if exact.optimal else exact.bound
                base = dict(setting="B", size=k, n=n, seed=seed, reference=round(reference, 3))
                rows.append({**base, "method": "MILP", "seconds": exact.seconds, "cost": exact.cost, "optimal": exact.optimal,
                             "gap_pct": gap(exact.cost, reference)})
                for name, kw in ((ALGO3, {}), (ALGO3_PLUS, dict(orientations="both", rule="no-revisit"))):
                    sol = top_dp(inst, **kw)
                    if not np.isclose(checker.cost(flows, sol.placement), sol.cost, rtol=1e-9):
                        raise AssertionError("checker disagrees")
                    rows.append({**base, "method": name, "seconds": sol.seconds, "cost": sol.cost, "optimal": False,
                                 "gap_pct": gap(sol.cost, reference)})
            print(f"B: k={k} seed={seed} done", flush=True)


def part_c(args, rows):
    ft = FatTree(args.c_k)
    dist = ft.distances(ft.candidates)
    solver = chain_solver(ft)
    for chains_count in args.c_chains:
        for seed in range(args.seeds):
            rng = np.random.default_rng([seed, chains_count, 3])
            chains = [chain_instance(ft, paper_workload(ft, args.c_flows, rng), args.c_n, dist) for _ in range(chains_count)]
            ind = independent(chains, solver)
            gr = greedy(chains, args.c_capacity, solver)
            im = improve(chains, gr, args.c_capacity, solver)
            quick = solve_multi_milp(chains, args.c_capacity, time_limit=args.c_quick_limit)
            joint = solve_multi_milp(chains, args.c_capacity, time_limit=args.c_time_limit)
            for sol in (gr, im, quick, joint):
                if np.isfinite(sol.cost) and loads(chains, sol.placements).max() > args.c_capacity:
                    raise AssertionError("capacity violated")
            bounds = [b for b in (ind.cost, quick.bound, joint.bound) if b is not None]
            reference = joint.cost if joint.optimal else max(bounds)
            base = dict(setting="C", size=chains_count, n=args.c_n, seed=seed, reference=round(reference, 3))
            rows.append({**base, "method": "independent (lower bound)", "seconds": ind.seconds, "cost": ind.cost, "optimal": False,
                         "gap_pct": gap(ind.cost, reference), "max_load": ind.info["max_load"]})
            for name, sol in ((GREEDY, gr), (IMPROVED, im), (QUICK, quick), (JOINT, joint)):
                rows.append({**base, "method": name, "seconds": sol.seconds, "cost": sol.cost, "optimal": sol.optimal,
                             "gap_pct": gap(sol.cost, reference) if np.isfinite(sol.cost) else np.inf})
            print(f"C: chains={chains_count} seed={seed} done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--flows", type=int, default=1000)
    ap.add_argument("--time-limit", type=float, default=900, help="seconds per single-chain MILP")
    ap.add_argument("--a-k", type=int, nargs="+", default=[8, 16, 24, 32])
    ap.add_argument("--a-n", type=int, nargs="+", default=[5, 9, 13])
    ap.add_argument("--milp-k", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--algo3-k", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--b-k", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--b-n", type=int, nargs="+", default=[5, 9])
    ap.add_argument("--c-k", type=int, default=8)
    ap.add_argument("--c-n", type=int, default=5)
    ap.add_argument("--c-flows", type=int, default=200, help="VM pairs per chain")
    ap.add_argument("--c-capacity", type=int, default=1, help="VNFs per switch")
    ap.add_argument("--c-chains", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16])
    ap.add_argument("--c-time-limit", type=float, default=300, help="seconds per joint MILP")
    ap.add_argument("--c-quick-limit", type=float, default=10, help="seconds for the short joint MILP run")
    ap.add_argument("--parts", default="ABC", help="parts to compute, e.g. 'C'")
    ap.add_argument("--reuse", action="store_true", help="keep the other parts' rows from results/r6_hardness.csv (computed with their own settings)")
    ap.add_argument("--report-only", action="store_true", help="rebuild the report and figure from the saved results")
    args = ap.parse_args()
    started = time.perf_counter()

    out_csv = RESULTS / "r6_hardness.csv"
    run_file = RESULTS / "r6_hardness_run.json"
    if args.report_only:
        rows = load_rows(out_csv)
        saved = json.loads(run_file.read_text())
        args = argparse.Namespace(**saved["args"])
        meta = {**saved["meta"], "report rebuilt from the saved results": metadata()["date (UTC)"]}
    else:
        rows = [r for r in load_rows(out_csv) if r["setting"] not in args.parts] if args.reuse else []
        for part, run in (("A", part_a), ("B", part_b), ("C", part_c)):
            if part in args.parts:
                fresh = []
                run(args, fresh)
                rows += [formatted(r) for r in fresh]
                write_csv(out_csv, rows)  # saved after every part
        meta = metadata(**{
            "workloads": f"{args.seeds} per size; {args.flows} VM pairs per SFC in A and B, {args.c_flows} per SFC in C",
            "time limits": f"{args.time_limit:.0f} s per single-chain MILP, {args.c_time_limit:.0f} s per joint MILP",
            "wall time": f"{time.perf_counter() - started:.0f} s",
        })
        run_file.write_text(json.dumps({"meta": meta, "args": vars(args)}, indent=2) + "\n")
    plot(rows, args)
    write_report(RESULTS / "r6_hardness.md", "R6: where exact solving gets hard", meta, report(rows, args))
    print("wrote results/r6_hardness.*")


def formatted(r: dict) -> dict:
    r = dict(r)
    r.setdefault("max_load", "")
    r["seconds"] = round(r["seconds"], 4)
    r["cost"] = round(r["cost"], 3) if np.isfinite(r["cost"]) else ""
    r["gap_pct"] = round(r["gap_pct"], 4) if np.isfinite(r["gap_pct"]) else ""
    return r


def load_rows(path) -> list[dict]:
    """Rows of an earlier run, with the types ``formatted`` produces."""
    if not path.exists():
        return []
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for key in ("size", "n", "seed"):
            r[key] = int(r[key])
        for key in ("seconds", "reference", "cost", "gap_pct"):
            r[key] = float(r[key]) if r[key] != "" else ""
        r["max_load"] = int(r["max_load"]) if r["max_load"] != "" else ""
        r["optimal"] = r["optimal"] == "True"
    return rows


def mean_of(values) -> float:
    """Mean of the numeric values; runs without a solution have an empty entry."""
    v = [x for x in values if x != ""]
    return float(np.mean(v)) if v else np.nan


def select(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def stat(values, fmt="{:.2f}"):
    v = [x for x in values if x != ""]
    if not v:
        return "–"
    return f"{fmt.format(np.mean(v))} ({fmt.format(np.max(v))})"


def proven(sel):
    return f"{sum(bool(r['optimal']) for r in sel)}/{len(sel)}"


C_METHODS = (GREEDY, IMPROVED, QUICK, JOINT)


def c_view(rows) -> list[dict]:
    """Part C rows with each method's gap to the best solution any method found for the same workload
    (a lower bound on its true gap), and that best solution's distance from the lower bound."""
    out = []
    keys = sorted({(r["size"], r["seed"]) for r in rows if r["setting"] == "C"})
    for size, seed in keys:
        sel = select(rows, setting="C", size=size, seed=seed)
        best = min(r["cost"] for r in sel if r["method"] in C_METHODS and r["cost"] != "")
        above = max(0.0, 100 * (best / sel[0]["reference"] - 1))
        for r in sel:
            gap_best = "" if r["cost"] == "" else max(0.0, 100 * (r["cost"] / best - 1))
            out.append({**r, "best_above_bound": above, "gap_best": gap_best})
    return out


def utilization(args, chains_count) -> str:
    return f"{100 * chains_count * args.c_n / (5 * args.c_k * args.c_k // 4 * args.c_capacity):.0f}%"


def report(rows, args) -> str:
    seeds = args.seeds
    out = [
        "Each size is solved for several workloads; times are in seconds on one machine, shown as mean",
        "(max). Gaps are cost over the reference minus 1, in %, mean (max). The reference is the exact",
        "optimum when one is proven; otherwise it is the best lower bound, and the gap is an upper bound",
        "on the true gap (marked ≤).",
        "",
        "## Finding",
        "",
        *findings(rows, args),
    ]
    if select(rows, setting="A"):
        out += ["", "## A. One SFC, unweighted links (the paper's TOP)", "",
                f"{args.flows} VM pairs with the paper's workload, {seeds} workload{'s' if seeds > 1 else ''} per size.", ""]
        body = []
        for k in args.a_k:
            for n in args.a_n:
                at = select(rows, setting="A", size=k, n=n)
                if not at:
                    continue
                dec = select(at, method="decomposition")
                bf = select(at, method="best-first")
                mi = select(at, method="MILP")
                a3 = select(at, method=ALGO3)
                body.append([
                    k, 5 * k * k // 4, n,
                    stat([1000 * r["seconds"] for r in dec], "{:.1f}"),
                    stat([1000 * r["seconds"] for r in bf], "{:.1f}"),
                    stat([r["seconds"] for r in mi], "{:.1f}") + (f", proven {proven(mi)}" if mi else ""),
                    stat([r["seconds"] for r in a3], "{:.2f}"),
                    stat([r["gap_pct"] for r in a3]),
                ])
        out.append(md_table(["k", "switches", "n", "decomposition ms", "best-first ms", "MILP s", "Algo. 3 s", "Algo. 3 gap %"], body))
    if select(rows, setting="B"):
        out += ["", "## B. One SFC, weighted links (the delays of Fig. 10)", "",
                f"{args.flows} VM pairs, {seeds} workload{'s' if seeds > 1 else ''} per size, each on its own random delays.", ""]
        body = []
        for k in args.b_k:
            for n in args.b_n:
                at = select(rows, setting="B", size=k, n=n)
                if not at:
                    continue
                mi = select(at, method="MILP")
                a3 = select(at, method=ALGO3)
                a3p = select(at, method=ALGO3_PLUS)
                mark = "" if all(r["optimal"] for r in mi) else "≤ "
                body.append([
                    k, 5 * k * k // 4, n,
                    stat([r["seconds"] for r in mi], "{:.1f}") + f", proven {proven(mi)}",
                    stat([r["seconds"] for r in a3], "{:.2f}"),
                    mark + stat([r["gap_pct"] for r in a3]),
                    stat([r["seconds"] for r in a3p], "{:.2f}"),
                    mark + stat([r["gap_pct"] for r in a3p]),
                ])
        out.append(md_table(["k", "switches", "n", "MILP s", "Algo. 3 s", "Algo. 3 gap %", "Algo. 3+ s", "Algo. 3+ gap %"], body))
        out += ["", f"Algo. 3+ is {ALGO3_PLUS}."]
    if select(rows, setting="C"):
        switches = 5 * args.c_k * args.c_k // 4
        out += ["", "## C. Several SFCs sharing switch capacity", "",
                f"k = {args.c_k} ({switches} switches), at most {args.c_capacity} VNF{'s' if args.c_capacity > 1 else ''} per switch, chains of {args.c_n} VNFs, "
                f"{args.c_flows} VM pairs per chain with the paper's workload, {seeds} workload{'s' if seeds > 1 else ''} per size. Utilization is",
                "the share of all VNF slots that the chains need.", ""]
        cv = c_view(rows)
        body = []
        for chains_count in args.c_chains:
            at = select(cv, size=chains_count)
            if not at:
                continue
            ind = select(at, method="independent (lower bound)")
            jm = select(at, method=JOINT)
            line = [chains_count, utilization(args, chains_count), stat([r["max_load"] for r in ind], "{:.1f}"),
                    stat([r["best_above_bound"] for r in jm])]
            for name in (GREEDY, IMPROVED, QUICK):
                sel = select(at, method=name)
                line.append(f"{stat([r['gap_best'] for r in sel])} in {stat([r['seconds'] for r in sel], '{:.1f}')} s")
            line.append(f"{stat([r['gap_best'] for r in jm])} in {stat([r['seconds'] for r in jm], '{:.0f}')} s, proven {proven(jm)}")
            body.append(line)
        out.append(md_table(["chains", "utilization", "independent: max VNFs per switch", "best known: % above lower bound",
                             "greedy", "greedy + improvement", f"joint MILP, {args.c_quick_limit:.0f} s limit",
                             f"joint MILP, {args.c_time_limit:.0f} s limit"], body))
        out += ["", "The method columns give the % above the best solution any method found for the same workload,",
                "mean (max), and the time taken. That is a lower bound on each method's true gap. Where the MILP",
                "proves no optimum, the optimum lies between the lower bound (the MILP's dual bound or the",
                "independent placement) and the best known solution; the fourth column gives that range.",
                "",
                "*Independent* places every chain at its own optimum, ignoring capacity: a lower bound that",
                "violates capacity once the chains compete (max VNFs per switch > capacity). *Greedy* places the",
                "chains one at a time in decreasing order of total rate, each exactly on the switches with capacity",
                "left. *Improvement* then alternates local search (moving one VNF to a free switch, or swapping two",
                "VNFs) with re-placing each chain exactly around the others, until neither lowers the cost."]
    out += ["", "![exact solve time and heuristic gaps](r6_hardness.png)"]
    return "\n".join(out)


def findings(rows, args) -> list[str]:
    out = []
    a = select(rows, setting="A")
    if a:
        dec = max(r["seconds"] for r in select(a, method="decomposition"))
        mi = select(a, method="MILP")
        a3 = select(a, method=ALGO3)
        line = f"- **A, the paper's setting.** The exact decomposition takes at most {1000 * dec:.1f} ms up to k = {max(args.a_k)}"
        if mi:
            line += f"; the generic MILP takes up to {max(r['seconds'] for r in mi):.0f} s"
        if a3:
            line += f"; Algo. 3 takes up to {max(r['seconds'] for r in a3):.1f} s and is up to {max(r['gap_pct'] for r in a3):.1f}% above the optimum"
        if a3 and dec < min(r["seconds"] for r in a3):
            line += ". Exact solving is faster than the heuristic, so a learned solver has nothing to add here"
        out.append(line + ".")
    b = select(rows, setting="B")
    if b:
        mi = select(b, method="MILP")
        a3 = select(b, method=ALGO3)
        a3p = select(b, method=ALGO3_PLUS)
        slow = max(mi, key=lambda r: r["seconds"])
        out.append(
            f"- **B, weighted links.** The MILP needs up to {slow['seconds']:.0f} s (k = {slow['size']}, n = {slow['n']}), "
            f"proving {sum(bool(r['optimal']) for r in mi)} of {len(mi)} instances optimal. Algo. 3 stays within "
            f"{max(r['gap_pct'] for r in a3):.2f}% in at most {max(r['seconds'] for r in a3):.1f} s; Algo. 3+ within "
            f"{max(r['gap_pct'] for r in a3p):.2f}%."
        )
    c = select(rows, setting="C")
    if c:
        cv = c_view(rows)
        sizes = sorted({r["size"] for r in cv})

        def worst(name, among):
            values = [r["gap_best"] for r in cv if r["method"] == name and r["size"] in among and r["gap_best"] != ""]
            return max(values) if values else float("nan")

        closed = [s for s in sizes if all(r["optimal"] for r in select(cv, method=JOINT, size=s))]
        open_ = [s for s in sizes if s not in closed]
        if closed:
            top = max(closed)
            out.append(
                f"- **C, shared capacity.** Up to {top} chains ({utilization(args, top)} of the VNF slots) the joint MILP "
                f"proves the optimum within {max(r['seconds'] for r in cv if r['method'] == JOINT and r['size'] in closed):.0f} s, "
                f"and greedy is at most {worst(GREEDY, closed):.1f}% above it."
            )
        if open_:
            above = max(r["best_above_bound"] for r in cv if r["method"] == JOINT and r["size"] in open_)
            out.append(
                f"- With {', '.join(map(str, open_))} chains ({', '.join(utilization(args, s) for s in open_)}) the joint MILP "
                f"proves nothing within {args.c_time_limit:.0f} s, and the best solutions found are up to {above:.1f}% above "
                f"the lower bound. Greedy + improvement ends up to {worst(IMPROVED, open_):.1f}% above the best solution found, "
                f"the {args.c_time_limit:.0f} s MILP up to {worst(JOINT, open_):.1f}%, and the {args.c_quick_limit:.0f} s MILP up to "
                f"{worst(QUICK, open_):.0f}%: no method is both fast and reliably close to the optimum."
            )
            hard = [s for s in open_ if worst(IMPROVED, [s]) > 1.0]
            if hard:
                out.append(
                    f"- **Where learning could help:** shared capacity at high utilization ({', '.join(map(str, hard))} chains), "
                    "where exact solving does not finish and the fast heuristics can be several percent off."
                )
    return out


def plot(rows, args):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    ax = axes[0, 0]
    for setting, method, label, style in (
        ("A", "decomposition", "unweighted: decomposition", "o-"),
        ("A", "MILP", "unweighted: MILP", "s-"),
        ("A", ALGO3, "unweighted: Algo. 3", "s--"),
        ("B", "MILP", "weighted: MILP", "^-"),
        ("B", ALGO3, "weighted: Algo. 3", "^--"),
    ):
        sel = select(rows, setting=setting, method=method)
        ks = sorted({r["size"] for r in sel})
        if ks:
            ax.plot([5 * k * k // 4 for k in ks], [mean_of([r["seconds"] for r in sel if r["size"] == k]) for k in ks], style, label=label)
    ax.set(xscale="log", yscale="log", xlabel="switches", ylabel="seconds (mean)", title="One SFC: solve time")
    ax = axes[0, 1]
    for setting, n in [("A", n) for n in args.a_n] + [("B", n) for n in args.b_n]:
        sel = select(rows, setting=setting, method=ALGO3, n=n)
        ks = sorted({r["size"] for r in sel})
        if ks:
            ax.plot([5 * k * k // 4 for k in ks], [mean_of([r["gap_pct"] for r in sel if r["size"] == k]) for k in ks],
                    "o-" if setting == "A" else "^--", label=f"{'unweighted' if setting == 'A' else 'weighted'}, n = {n}")
    ax.set(xscale="log", xlabel="switches", ylabel="% above the optimum (mean)", title="One SFC: Algo. 3 gap")
    cv = c_view(rows)
    sizes = sorted({r["size"] for r in cv})
    if sizes:
        ax = axes[1, 0]
        for name, style in ((GREEDY, "o--"), (IMPROVED, "o-"), (QUICK, "s:"), (JOINT, "k^-")):
            label = {QUICK: f"joint MILP, {args.c_quick_limit:.0f} s", JOINT: f"joint MILP, {args.c_time_limit:.0f} s"}.get(name, name)
            ax.plot(sizes, [mean_of([r["gap_best"] for r in select(cv, method=name, size=s)]) for s in sizes], style, label=label)
        ax.set(xlabel="number of SFCs", ylabel="% above best known (mean)", title=f"Shared capacity (k = {args.c_k}): solution quality")
        ax.set_yscale("symlog", linthresh=1)
        ax = axes[1, 1]
        ax.plot(sizes, [mean_of([r["seconds"] for r in select(cv, method=JOINT, size=s)]) for s in sizes], "k^-",
                label="joint MILP time")
        ax.axhline(args.c_time_limit, color="gray", ls=":", label="time limit")
        ax.set(yscale="log", xlabel="number of SFCs", ylabel="seconds", title=f"Shared capacity (k = {args.c_k}): exact solving")
        twin = ax.twinx()
        bars = twin.bar(sizes, [max(r["best_above_bound"] for r in select(cv, method=JOINT, size=s)) for s in sizes],
                        width=0.8, alpha=0.3, color="tab:red", label="best known above lower bound (max)")
        twin.set_ylabel("% above lower bound")
        handles = ax.get_lines() + [bars]
        ax.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=8)
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "r6_hardness.png", dpi=150)


if __name__ == "__main__":
    main()
