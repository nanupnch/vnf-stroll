"""R4: DP-Stroll (Algo. 2) against the exact TOP-1 optimum.

Unweighted links: every ordered host pair of a k = 4 fat-tree, and 50 random pairs of each type on k = 8,
for n = 1..13. Weighted links as in the paper's Fig. 10 (uniform delays, mean 1.5, variance 0.5): k = 8,
4 pairs of each type, each on its own random delays. Exact optima come from the search (unweighted) or
the MILP (weighted); every returned placement is re-costed by the independent checker.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time

import numpy as np

from experiments.common import DATA, RESULTS, md_table, metadata, write_csv, write_report
from vnfstroll import Checker, FatTree, Flows, chain_instance
from vnfstroll.exact import solve_milp, top1_search
from vnfstroll.fattree import PAIR_TYPES
from vnfstroll.heuristics import dp_stroll

VARIANTS = {
    "as printed, first tie, core-agg-edge order": dict(rule="no-backtrack", ties="first", order="core-agg-edge"),
    "as printed, first tie, edge-agg-core order": dict(rule="no-backtrack", ties="first", order="edge-agg-core"),
    "as printed, random tie": dict(rule="no-backtrack", ties="random", order="core-agg-edge"),
    "no-revisit rule (not in the paper)": dict(rule="no-revisit", ties="first", order="core-agg-edge"),
}
WEIGHTED_VARIANTS = ["as printed, first tie, core-agg-edge order", "no-revisit rule (not in the paper)"]
SHORT = {
    "as printed, first tie, core-agg-edge order": "printed, first tie, c-a-e",
    "as printed, first tie, edge-agg-core order": "printed, first tie, e-a-c",
    "as printed, random tie": "printed, random tie",
    "no-revisit rule (not in the paper)": "no-revisit (not in paper)",
}


def pairs_by_type(ft):
    out = {p: [] for p in PAIR_TYPES}
    for s, t in itertools.permutations(ft.hosts.tolist(), 2):
        out[ft.pair_type(s, t)].append((s, t))
    return out


def paper_mix(ft) -> dict:
    """Probability of each pair type when 80% of VM pairs share an edge switch and the rest are uniform."""
    others = ft.num_host - 1
    return {
        "same-rack": 0.8 + 0.2 * (ft.half - 1) / others,
        "same-pod": 0.2 * (ft.half * ft.half - ft.half) / others,
        "cross-pod": 0.2 * (ft.num_host - ft.half * ft.half) / others,
    }


def run(setting, ft, dist, pairs, ns, variants, exact_of, checker, seed, rows):
    for idx, (s, t) in enumerate(pairs):
        ptype = ft.pair_type(s, t)
        for n in ns:
            exact = exact_of(s, t, n)
            for name in variants:
                kw = dict(VARIANTS[name])
                kw["order"] = ft.switch_order(kw["order"])
                sol = dp_stroll(ft, s, t, n, dist=dist, rng=np.random.default_rng([seed, idx, n]), **kw)
                failed = not np.isfinite(sol.cost)
                if not failed and not np.isclose(checker.cost(Flows.single(s, t), sol.placement), sol.cost, rtol=1e-9):
                    raise AssertionError("checker disagrees")
                rows.append({
                    "setting": setting,
                    "pair_type": ptype,
                    "pair": idx,
                    "s": s,
                    "t": t,
                    "n": n,
                    "variant": name,
                    "optimum": round(exact, 6),
                    "failed": failed,
                    "placement_cost": "" if failed else round(sol.cost, 6),
                    "stroll_cost": "" if failed else round(sol.info["stroll_cost"], 6),
                    "r": "" if failed else sol.info["r"],
                    "placement_gap_pct": "" if failed else round(100 * (sol.cost / exact - 1), 4),
                    "stroll_gap_pct": "" if failed else round(100 * (sol.info["stroll_cost"] / exact - 1), 4),
                })


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-per-type", type=int, default=50, help="sampled pairs of each type at k = 8")
    ap.add_argument("--weighted-pairs-per-type", type=int, default=4)
    ap.add_argument("--weighted-n", type=int, nargs="+", default=[3, 5, 7, 9, 11, 13])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    started = time.perf_counter()
    rows = []
    ns = list(range(1, 14))

    ft4 = FatTree(4)
    pairs4 = list(itertools.permutations(ft4.hosts.tolist(), 2))
    run("unweighted, k = 4, all pairs", ft4, ft4.distances(ft4.candidates), pairs4, ns, list(VARIANTS),
        lambda s, t, n: top1_search(ft4, s, t, n).cost, Checker(ft4), args.seed, rows)
    print("k = 4 done", flush=True)

    ft8 = FatTree(8)
    rng = np.random.default_rng(args.seed)
    by_type = pairs_by_type(ft8)
    pairs8 = [by_type[p][i] for p in PAIR_TYPES for i in rng.choice(len(by_type[p]), args.pairs_per_type, replace=False)]
    run("unweighted, k = 8, sampled pairs", ft8, ft8.distances(ft8.candidates), pairs8, ns, list(VARIANTS),
        lambda s, t, n: top1_search(ft8, s, t, n).cost, Checker(ft8), args.seed, rows)
    print("k = 8 done", flush=True)

    milp_seconds = []
    for idx in range(args.weighted_pairs_per_type * len(PAIR_TYPES)):
        wrng = np.random.default_rng([args.seed, idx, 10])
        ftw = FatTree.with_uniform_weights(8, wrng)
        ptype = PAIR_TYPES[idx % len(PAIR_TYPES)]
        candidates = pairs_by_type(ftw)[ptype]
        s, t = candidates[wrng.integers(len(candidates))]
        dist = ftw.distances(ftw.candidates)

        def exact_of(s, t, n, ftw=ftw, dist=dist):
            sol = solve_milp(chain_instance(ftw, Flows.single(s, t), n, dist), time_limit=1800)
            if not sol.optimal:
                raise AssertionError("MILP did not prove optimality")
            milp_seconds.append(sol.seconds)
            return sol.cost

        before = len(rows)
        run("weighted, k = 8", ftw, dist, [(s, t)], args.weighted_n, WEIGHTED_VARIANTS, exact_of, Checker(ftw), args.seed, rows)
        for r in rows[before:]:
            r["pair"] = idx
        print(f"weighted instance {idx} done", flush=True)

    write_csv(RESULTS / "r4_dp_stroll.csv", rows)
    meta = metadata(**{
        "pairs": f"k = 4: all {len(pairs4)}; k = 8: {args.pairs_per_type} per type; weighted: {args.weighted_pairs_per_type} per type",
        "wall time": f"{time.perf_counter() - started:.0f} s",
        "weighted MILP time": f"{min(milp_seconds):.1f}–{max(milp_seconds):.1f} s per instance",
    })
    write_report(RESULTS / "r4_dp_stroll.md", "R4: DP-Stroll (Algo. 2) against the exact TOP-1 optimum", meta,
                 report(rows, ns, args, paper_mix(ft8)))
    print("wrote results/r4_dp_stroll.*")


def fig7_ratios():
    with (DATA / "ipdps2022_dp_ratios.csv").open() as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    return {int(r["n"]): float(r["dp_over_optimal"]) for r in rows if r["figure"] == "7"}


def cell_failures(sel):
    if not sel:
        return "–"
    share = 100 * np.mean([r["failed"] for r in sel])
    return "0" if share == 0 else f"{share:.0f}"


def cell_gap(sel, key="placement_gap_pct"):
    ok = [r[key] for r in sel if not r["failed"]]
    return f"{np.mean(ok):.1f}" if ok else "–"


def report(rows, ns, args, mix) -> str:
    out = [
        "Algo. 2 is implemented as printed (`vnfstroll/heuristics/dp_stroll.py`): on the complete graph of",
        "shortest-path costs over {s, t} ∪ switches it keeps, for every node and stroll length, one cheapest",
        "stroll to t that never traverses an edge twice in a row, and it increases r from n + 1 until the",
        "traced stroll visits n distinct switches. The pseudocode leaves open the order of the switches, which",
        "decides ties, and puts no bound on r. Here r stops at n + 61; a run that still has fewer than n",
        "distinct switches counts as a failure. The no-revisit rule, which is not in the paper, also skips any",
        "stroll that contains the current node anywhere.",
        "",
        "The *gap* is the Eq. 1 cost of the returned placement over the exact optimum, minus 1. Algo. 2",
        "itself returns c(s, t, r), the cost of the whole stroll; its gap is in the CSV and in the Fig. 7 table.",
        "",
        "## Finding",
        "",
    ]
    out += findings(rows)
    settings = [
        ("unweighted, k = 4, all pairs", ns, list(VARIANTS)),
        ("unweighted, k = 8, sampled pairs", ns, list(VARIANTS)),
        ("weighted, k = 8", args.weighted_n, WEIGHTED_VARIANTS),
    ]
    for setting, setting_ns, names in settings:
        sel_setting = [r for r in rows if r["setting"] == setting]
        if not sel_setting:
            continue
        pairs = len({(r["pair"], r["s"], r["t"]) for r in sel_setting})
        out += ["", f"## {setting[0].upper() + setting[1:]} ({pairs} pairs)", "", "Failures (% of runs):", ""]
        body = [[SHORT[name]] + [cell_failures([r for r in sel_setting if r["variant"] == name and r["n"] == n]) for n in setting_ns] for name in names]
        out.append(md_table(["variant \\ n", *setting_ns], body))
        out += ["", "Mean gap of the returned placement (% above the optimum, successful runs):", ""]
        body = [[SHORT[name]] + [cell_gap([r for r in sel_setting if r["variant"] == name and r["n"] == n]) for n in setting_ns] for name in names]
        out.append(md_table(["variant \\ n", *setting_ns], body))

    out += [
        "",
        "## Fig. 7 setting: k = 8, the paper's VM-pair mix",
        "",
        "Mean cost returned by Algo. 2, c(s, t, r), over the mean optimum, with pair types weighted as in the",
        f"paper's workload (same rack {mix['same-rack']:.3f}, same pod {mix['same-pod']:.3f}, cross pod {mix['cross-pod']:.3f}).",
        "A variant that fails on some pairs is shown with its failure probability instead.",
        "",
    ]
    paper = fig7_ratios()
    sel8 = [r for r in rows if r["setting"] == "unweighted, k = 8, sampled pairs"]
    body = []
    for n in sorted(paper):
        line = [n, f"{paper[n]:.3f}"]
        for name in VARIANTS:
            sel = [r for r in sel8 if r["variant"] == name and r["n"] == n]
            fail = sum(mix[p] * np.mean([r["failed"] for r in sel if r["pair_type"] == p]) for p in PAIR_TYPES)
            if fail > 0:
                line.append(f"fails {100 * fail:.0f}%")
                continue
            dp = sum(mix[p] * np.mean([r["stroll_cost"] for r in sel if r["pair_type"] == p]) for p in PAIR_TYPES)
            opt = sum(mix[p] * np.mean([r["optimum"] for r in sel if r["pair_type"] == p]) for p in PAIR_TYPES)
            line.append(f"{dp / opt:.3f}")
        body.append(line)
    out.append(md_table(["n", "paper, DP-Stroll ÷ Optimal", *(SHORT[v] for v in VARIANTS)], body))
    return "\n".join(out)


def findings(rows) -> list[str]:
    out = []
    for setting in ("unweighted, k = 8, sampled pairs", "weighted, k = 8"):
        sel = [r for r in rows if r["setting"] == setting]
        if not sel:
            continue
        out.append(f"- **{setting[0].upper() + setting[1:]}.**")
        for name in dict.fromkeys(r["variant"] for r in sel):
            mine = [r for r in sel if r["variant"] == name]
            failing = sorted({r["n"] for r in mine if r["failed"]})
            gaps = [r["placement_gap_pct"] for r in mine if not r["failed"]]
            text = f"  - {name}: "
            if failing:
                worst = max(np.mean([r["failed"] for r in mine if r["n"] == n]) for n in failing)
                text += f"fails from n = {failing[0]} (up to {100 * worst:.0f}% of runs at one n); "
            else:
                text += "never fails; "
            if gaps:
                optimal = 100 * np.mean([g < 1e-9 for g in gaps])
                text += f"successful runs are optimal {optimal:.0f}% of the time, mean gap {np.mean(gaps):.2f}%, max {np.max(gaps):.1f}%."
            else:
                text += "no run succeeds."
            out.append(text)
    return out


if __name__ == "__main__":
    main()
