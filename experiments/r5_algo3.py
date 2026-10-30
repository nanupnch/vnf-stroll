"""R5: Algo. 3 against the exact TOP optimum on a k = 8 fat-tree.

Three workloads, l = 1000 VM pairs each:
- the paper's workload on unweighted links (the settings of Fig. 9), 20 workloads, n = 3..13;
- directional traffic, every source in pod 7 and every destination in pod 0, 10 workloads, n = 3..13;
- the paper's workload on weighted links (the setting of Fig. 10), 5 workloads, n = 3, 5, 7, 9, 11.
Exact optima come from the decomposition (unweighted) or the MILP (weighted); every returned placement
is re-costed by the independent checker.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from experiments.common import DATA, RESULTS, md_table, metadata, write_csv, write_report
from vnfstroll import Checker, FatTree, chain_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_milp, solve_top_decomposition
from vnfstroll.heuristics import top_dp
from vnfstroll.workload import pod_to_pod_workload

VARIANTS = {
    "as printed (i < j)": dict(orientations="printed", inner="dp"),
    "both orientations": dict(orientations="both", inner="dp"),
    "no-revisit, both orientations": dict(orientations="both", inner="dp", rule="no-revisit"),
    "i < j, exact inner stroll": dict(orientations="printed", inner="exact"),
}
WEIGHTED_VARIANTS = ["as printed (i < j)", "both orientations", "no-revisit, both orientations"]
PARTS = {
    "paper workload": "The paper's workload on unweighted links (the settings of Fig. 9)",
    "directional": "Directional traffic: sources in pod 7, destinations in pod 0, unweighted links",
    "weighted": "The paper's workload on weighted links (the setting of Fig. 10)",
}


def paper_ratios():
    with (DATA / "ipdps2022_dp_ratios.csv").open() as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    return {(r["figure"], int(r["n"])): float(r["dp_over_optimal"]) for r in rows if r["panel"] == "b"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flows", type=int, default=1000)
    ap.add_argument("--paper-seeds", type=int, default=20)
    ap.add_argument("--directional-seeds", type=int, default=10)
    ap.add_argument("--weighted-seeds", type=int, default=5)
    ap.add_argument("--n-max", type=int, default=13)
    ap.add_argument("--weighted-n", type=int, nargs="+", default=[3, 5, 7, 9, 11])
    args = ap.parse_args()
    started = time.perf_counter()
    l = args.flows
    ns = list(range(3, args.n_max + 1))

    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    table = InnerTable(ft, m_max=args.n_max - 2)
    checker = Checker(ft)
    rows = []

    def evaluate(part, seed, graph, flows, n, exact, names, chk, dist):
        inst = chain_instance(graph, flows, n, dist)
        for name in names:
            kw = dict(VARIANTS[name])
            if kw["inner"] == "exact":
                kw["inner_table"] = table
            sol = top_dp(inst, **kw)
            if not np.isclose(chk.cost(flows, sol.placement), sol.cost, rtol=1e-9):
                raise AssertionError("checker disagrees")
            if sol.cost < exact.cost * (1 - 1e-9):
                raise AssertionError("heuristic beats the exact optimum")
            rows.append({
                "part": part,
                "seed": seed,
                "n": n,
                "variant": name,
                "optimum": round(exact.cost, 3),
                "cost": round(sol.cost, 3),
                "gap_pct": round(100 * (sol.cost / exact.cost - 1), 4),
                "estimate": round(sol.info.get("estimate", sol.cost), 3),
                "pairs_without_stroll": sol.info.get("pairs_without_stroll", 0),
                "seconds": round(sol.seconds, 3),
                "exact_seconds": round(exact.seconds, 3),
                "pattern": graph.describe(sol.placement),
            })

    for part, seeds in (("paper workload", args.paper_seeds), ("directional", args.directional_seeds)):
        for seed in range(seeds):
            if part == "paper workload":
                flows = paper_workload(ft, l, np.random.default_rng([seed, l]))
            else:
                flows = pod_to_pod_workload(ft, l, np.random.default_rng([seed, l, 1]), ft.k - 1, 0)
            for n in ns:
                exact = solve_top_decomposition(ft, chain_instance(ft, flows, n, dist), table)
                evaluate(part, seed, ft, flows, n, exact, list(VARIANTS), checker, dist)
            print(f"{part}, workload {seed}: done", flush=True)

    for seed in range(args.weighted_seeds):
        rng = np.random.default_rng([seed, l, 2])
        ftw = FatTree.with_uniform_weights(8, rng)
        flows = paper_workload(ftw, l, rng)
        wdist = ftw.distances(ftw.candidates)
        for n in args.weighted_n:
            exact = solve_milp(chain_instance(ftw, flows, n, wdist), time_limit=1800)
            if not exact.optimal:
                raise AssertionError("MILP did not prove optimality")
            evaluate("weighted", seed, ftw, flows, n, exact, WEIGHTED_VARIANTS, Checker(ftw), wdist)
        print(f"weighted, workload {seed}: done", flush=True)

    write_csv(RESULTS / "r5_algo3.csv", rows)
    meta = metadata(**{
        "workloads": f"{l} VM pairs; {args.paper_seeds} paper, {args.directional_seeds} directional, {args.weighted_seeds} weighted",
        "wall time": f"{time.perf_counter() - started:.0f} s",
    })
    write_report(RESULTS / "r5_algo3.md", "R5: Algo. 3 against the exact TOP optimum (k = 8)", meta, report(rows))
    print("wrote results/r5_algo3.*")


def summarize(values):
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.2f} ({v.max():.2f})"


def report(rows) -> str:
    ratios = paper_ratios()
    out = [
        "Algo. 3 is implemented as printed (`vnfstroll/heuristics/top_dp.py`): for each pair of switches",
        "(s_i, s_j) with i < j it takes s_i as ingress and s_j as egress, joins them by the DP-Stroll",
        "(Algo. 2: first tie, core-agg-edge order) through n − 2 distinct other switches, and keeps the pair",
        "with the smallest A(s_i) + B(s_j) + Λ·(inner stroll cost). *Both orientations* also tries j < i;",
        "*no-revisit, both orientations* also gives the DP-Stroll the no-revisit rule of R4, which is not in",
        "the paper: it skips any stored stroll that already contains the current switch;",
        "*exact inner stroll* keeps the printed loops but replaces the DP-Stroll by the exact inner stroll,",
        "which isolates the effect of the loop bounds. Gaps are the Eq. 1 cost of the returned placement over",
        "the exact optimum, minus 1, shown as mean (max) in %. Algo. 3 ranks pairs by the inner stroll's cost,",
        "revisits included, so the placement it returns can cost less than the value it minimizes, and trying",
        "more pairs does not always give a cheaper placement.",
        "",
        "## Finding",
        "",
        *findings(rows),
    ]
    for part, title in PARTS.items():
        sel = [r for r in rows if r["part"] == part]
        if not sel:
            continue
        names = list(dict.fromkeys(r["variant"] for r in sel))
        figure = {"paper workload": "9", "weighted": "10"}.get(part)
        header = ["n", *[f"{name}: gap %" for name in names], "Algo. 3 s (printed)", "exact s"]
        if figure:
            header.append(f"paper Fig. {figure}(b), DP ÷ Optimal")
        body = []
        for n in sorted({r["n"] for r in sel}):
            at = [r for r in sel if r["n"] == n]
            line = [n]
            for name in names:
                line.append(summarize([r["gap_pct"] for r in at if r["variant"] == name]))
            line.append(f"{np.mean([r['seconds'] for r in at if r['variant'] == names[0]]):.2f}")
            line.append(f"{np.mean([r['exact_seconds'] for r in at if r['variant'] == names[0]]):.3f}")
            if figure:
                ratio = ratios.get((figure, n))
                line.append("–" if ratio is None else f"{ratio:.3f}")
            body.append(line)
        workloads = len({r["seed"] for r in sel})
        out += ["", f"## {title}", "", f"{workloads} workload{'' if workloads == 1 else 's'}.", "", md_table(header, body)]
    return "\n".join(out)


def findings(rows) -> list[str]:
    out = []
    for part, title in PARTS.items():
        sel = [r for r in rows if r["part"] == part]
        if not sel:
            continue
        out.append(f"- **{PARTS[part]}.**")
        for name in dict.fromkeys(r["variant"] for r in sel):
            mine = [r for r in sel if r["variant"] == name]
            mean_gap = {n: np.mean([r["gap_pct"] for r in mine if r["n"] == n]) for n in sorted({r["n"] for r in mine})}
            large = [n for n, g in mean_gap.items() if g > 1.0]
            rest = [r["gap_pct"] for r in mine if r["n"] not in large]
            if large:
                text = (f"mean gap above 1% at n = {', '.join(map(str, large))} (up to {max(mean_gap[n] for n in large):.1f}%), "
                        f"at most {max(rest):.2f}% elsewhere" if rest else
                        f"mean gap above 1% at every n (up to {max(mean_gap.values()):.1f}%)")
            elif max(r["gap_pct"] for r in mine) < 0.005:
                text = "optimal at every n"
            else:
                text = f"within {max(r['gap_pct'] for r in mine):.2f}% at every n"
            out.append(f"  - {name}: {text}.")
    return out


if __name__ == "__main__":
    main()
