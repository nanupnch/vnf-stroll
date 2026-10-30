"""R2b: when does the TOP optimum leave Λ·(n + 5)? Traffic concentrated in one pod or one rack.

R2 shows that under the paper's workload the optimal chain starts and ends at core switches and costs
Λ·(n + 5) for odd n, although VNFs may be placed on any switch, edge switches included. Here a share q
of the VM pairs has its source in one pod (or one rack); the rest follow the paper's workload. Each
optimum comes from the exact decomposition, is re-costed by the independent checker and, for the
first workloads, re-solved by the MILP. k = 8, unweighted, l = 1000.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import RESULTS, md_table, metadata, write_csv, write_report
from vnfstroll import Checker, FatTree, Flows, chain_instance, paper_rates, paper_workload
from vnfstroll.exact import InnerTable, solve_milp, solve_top_decomposition, top_spread_cost
from vnfstroll.fattree import LAYER_LETTERS
from vnfstroll.workload import pod_shares

LEVELS = {"pod": "one pod (pod 0)", "rack": "one rack (edge switch e0.0)"}


def rack_workload(ft: FatTree, num_flows: int, rng, same_rack: float = 0.8) -> Flows:
    """The paper's VM-pair mix with every source under edge switch e0.0."""
    half = ft.half
    slot = rng.integers(0, half, size=num_flows)
    src = ft.host_id(0, 0, 0) + slot
    dst = np.empty(num_flows, dtype=np.int64)
    in_rack = rng.random(num_flows) < same_rack
    shift = rng.integers(1, half, size=int(in_rack.sum()))
    dst[in_rack] = ft.host_id(0, 0, 0) + (slot[in_rack] + shift) % half
    other = ~in_rack
    pick = ft.num_switches + rng.integers(0, ft.num_host - 1, size=int(other.sum()))
    dst[other] = pick + (pick >= src[other])
    return Flows(src, dst, paper_rates(rng, num_flows))


def concentrated_workload(ft: FatTree, num_flows: int, rng, q: float, level: str) -> Flows:
    hot = int(round(q * num_flows))
    parts = []
    if hot:
        parts.append(paper_workload(ft, hot, rng, source_pods=[0]) if level == "pod" else rack_workload(ft, hot, rng))
    if num_flows - hot:
        parts.append(paper_workload(ft, num_flows - hot, rng))
    return Flows(*(np.concatenate([getattr(p, a) for p in parts]) for a in ("src", "dst", "rate")))


def pattern(ft: FatTree, placement) -> str:
    return "-".join(LAYER_LETTERS[int(ft.layer[v])] for v in placement)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flows", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--milp-seeds", type=int, default=2)
    ap.add_argument("--n", type=int, nargs="+", default=[3, 4, 5, 7])
    ap.add_argument("--q", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    args = ap.parse_args()
    started = time.perf_counter()

    ft = FatTree(8)
    dist = ft.distances(ft.candidates)
    table = InnerTable(ft, m_max=max(args.n) - 2)
    checker = Checker(ft)
    rows = []
    for level in LEVELS:
        for q in args.q:
            for seed in range(args.seeds):
                flows = concentrated_workload(ft, args.flows, np.random.default_rng([seed, int(round(100 * q)), len(level)]), q, level)
                f_src, f_dst = pod_shares(ft, flows)
                for n in args.n:
                    inst = chain_instance(ft, flows, n, dist)
                    dec = solve_top_decomposition(ft, inst, table)
                    if not np.isclose(checker.cost(flows, dec.placement), dec.cost, rtol=1e-9):
                        raise AssertionError("checker disagrees")
                    if seed < args.milp_seeds:
                        sol = solve_milp(inst)
                        if not sol.optimal or not np.isclose(sol.cost, dec.cost, rtol=1e-9):
                            raise AssertionError(f"MILP disagrees at {level} q={q} n={n} seed={seed}")
                    predicted = top_spread_cost(ft, flows, n)
                    rows.append({
                        "level": level,
                        "q": q,
                        "n": n,
                        "seed": seed,
                        "max_pod_share": round(float(max(f_src.max(), f_dst.max())), 4),
                        "cost_per_unit_rate": round(dec.cost / flows.total_rate, 6),
                        "n_plus_5": n + 5,
                        "closed_form": "" if predicted is None else round(predicted, 6),
                        "pattern": pattern(ft, dec.placement),
                        "edge_switches_used": int(sum(ft.layer[v] == 2 for v in dec.placement)),
                        "milp_checked": seed < args.milp_seeds,
                    })
            print(f"{level} q={q} done", flush=True)

    write_csv(RESULTS / "r2b_concentration.csv", rows)
    plot(rows, args)
    meta = metadata(**{
        "fat-tree": "k = 8, unweighted",
        "workloads": f"{args.flows} VM pairs, {args.seeds} seeds per (level, q), shared across n; MILP re-solve on the first {args.milp_seeds}",
        "wall time": f"{time.perf_counter() - started:.0f} s",
    })
    write_report(RESULTS / "r2b_concentration.md", "R2b: TOP when traffic is concentrated (k = 8, unweighted)", meta, report(rows, args))
    print("wrote results/r2b_concentration.csv, .md and .png")


def select(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def report(rows, args) -> str:
    def leaves(level, n):
        """Smallest q at which some optimum costs less than the core-anchored chain's (n + 5, or the R2 closed form for even n)."""
        for q in args.q:
            sel = select(rows, level=level, q=q, n=n)
            base = [n + 5 if n % 2 else r["closed_form"] for r in sel]
            if any(b == "" or r["cost_per_unit_rate"] < b - 1e-9 for r, b in zip(sel, base)):
                return q
        return None

    odd = [n for n in args.n if n % 2]
    first_pod = {n: leaves("pod", n) for n in odd}
    first_rack = {n: leaves("rack", n) for n in odd}
    edge_any = {lv: min((r["q"] for r in rows if r["level"] == lv and r["edge_switches_used"]), default=None) for lv in LEVELS}
    odd_rows = [r for r in rows if r["n"] % 2]
    below = [r["max_pod_share"] for r in odd_rows if r["cost_per_unit_rate"] < r["n_plus_5"] - 1e-9]
    at = [r["max_pod_share"] for r in odd_rows if r["cost_per_unit_rate"] >= r["n_plus_5"] - 1e-9]
    out = [
        "VNFs may be placed on any switch: core, aggregation or edge. A share q of the 1000 VM pairs has its",
        "source in one pod, or under one edge switch; the other pairs follow the paper's workload (80% of",
        "pairs under the same edge switch). Every optimum is exact and re-costed by the independent checker.",
        "",
        "## Finding",
        "",
        "Per unit of traffic, entering or leaving the chain at a core switch costs 3 hops from any host, at an",
        "aggregation switch of pod P 4 − 2·f(P), and at an edge switch 5 − 2·f(P) − 2·r, where f(P) and r are",
        "the shares of the traffic in that pod and rack. While no pod holds more than half of the traffic no",
        "switch beats a core switch, and the optimum stays Λ·(n + 5) for odd n, edge switches allowed.",
        "",
        "- **One pod:** for odd n the optimum first drops below Λ·(n + 5) at q = "
        + ", ".join(f"{first_pod[n]} (n = {n})" for n in odd) + ".",
        "- **One rack:** for odd n the optimum first drops below Λ·(n + 5) at q = "
        + ", ".join(f"{first_rack[n]} (n = {n})" for n in odd) + ".",
        f"- An optimal chain uses an edge switch from q = {edge_any['pod']} (one pod) and q = {edge_any['rack']} (one rack).",
        f"- No odd-n optimum drops below Λ·(n + 5) while every pod's share is at most 1/2, as the closed form"
        f" proves; the smallest largest-pod share with a cheaper optimum is {min(below):.3f}, and some"
        f" instances with shares up to {max(at):.3f} still cost Λ·(n + 5)" if below else "- No odd-n optimum is below Λ·(n + 5).",
        "  (the share is source or destination; the remaining pairs put about 1/8 of their traffic in the hot pod too).",
        "",
    ]
    for level, label in LEVELS.items():
        out += [f"## Sources concentrated in {label}", "", "Optimum per unit of traffic, mean (min–max) over the workloads, and the most common placement",
                "(c = core, a = aggregation, e = edge, in VNF order).", ""]
        body = []
        for q in args.q:
            share = np.mean([r["max_pod_share"] for r in select(rows, level=level, q=q, n=args.n[0])])
            line = [q, f"{share:.2f}"]
            for n in args.n:
                sel = select(rows, level=level, q=q, n=n)
                c = np.array([r["cost_per_unit_rate"] for r in sel])
                common = Counter(r["pattern"] for r in sel).most_common(1)[0][0]
                line.append(f"{c.mean():.3f} ({c.min():.3f}–{c.max():.3f}) {common}")
            body.append(line)
        out.append(md_table(["q", "largest pod share", *[f"n = {n} (n + 5 = {n + 5})" for n in args.n]], body))
        out.append("")
    return "\n".join(out)


def plot(rows, args):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (level, label) in zip(axes, LEVELS.items()):
        for n in [n for n in args.n if n % 2]:
            y = [np.mean([r["cost_per_unit_rate"] for r in select(rows, level=level, q=q, n=n)]) - (n + 5) for q in args.q]
            ax.plot(args.q, y, "o-", label=f"n = {n}")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(xlabel="share q of VM pairs with their source there", title=f"sources in {label}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("optimum / Λ − (n + 5)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "r2b_concentration.png", dpi=150)


if __name__ == "__main__":
    main()
