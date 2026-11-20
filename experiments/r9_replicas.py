"""R9: what the cost-optimal chain puts on the links, and several copies of the chain.

The paper places one instance of every VNF, takes the links to have enough bandwidth, and names VNF
replication as future work. On an unweighted k = 8 fat-tree with 1000 VM pairs:

A. Links. Traffic on every link (equal-cost multipath) when the VM pairs talk directly and when all of
   them traverse the cost-optimal chain.
B. Copies. The chain gets R copies on separate switches and every VM pair uses the cheapest one
   (``vnfstroll.replicas``): cost and busiest link against R, with the lower bound that holds for any
   number of copies.
C. Copies or migration. A busy pod moves from pod to pod (one epoch per pod; a share q of the traffic
   has its source there). One chain left in place, one chain re-placed optimally every epoch at no
   migration cost, and R copies left in place.
"""

from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import RESULTS, md_table, metadata, write_csv, write_report
from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.exact import solve_bnb
from vnfstroll.load import LinkLoads
from vnfstroll.replicas import evaluate, flowwise_bound, place_replicas
from vnfstroll.workload import FACEBOOK_LOCALITY, hot_pod_rates, locality_workload

WORKLOADS = {
    "paper (80% of pairs in a rack)": lambda ft, l, rng: paper_workload(ft, l, rng),
    "Facebook locality (Roy et al. 2015)": lambda ft, l, rng: locality_workload(ft, l, rng, FACEBOOK_LOCALITY["all"]),
}


def part_a(args, ft, dist, links, rows):
    for seed in range(args.seeds_a):
        flows = paper_workload(ft, args.flows, np.random.default_rng([seed, args.flows, 9]))
        lam = flows.total_rate
        direct = links.direct(flows)
        base = dict(part="A", workload="paper", seed=seed, n=0, copies=0, policy="direct",
                    cost_per_unit=links.volume(direct) / lam, busiest_link=direct.max() / lam, bound_per_unit="", q="")
        rows.append({**base, "links_above_direct_max": 0})
        for n in args.n_a:
            placement = solve_bnb(chain_instance(ft, flows, n, dist)).placement
            load = links.chain(flows, placement)
            rows.append({**base, "n": n, "copies": 1, "policy": "one chain", "cost_per_unit": links.volume(load) / lam,
                         "busiest_link": load.max() / lam, "links_above_direct_max": int((load > direct.max()).sum())})
    print("A done", flush=True)


def copy_counts(n: int, switches: int) -> list[int]:
    most = min(16, switches // n)
    return sorted({r for r in (1, 2, 4, 8, 16) if r <= most} | {most})


def part_b(args, ft, dist, links, rows):
    for name, make in WORKLOADS.items():
        for seed in range(args.seeds_b):
            flows = make(ft, args.flows, np.random.default_rng([seed, args.flows, 9]))
            lam = flows.total_rate
            for n in args.n_b:
                counts = copy_counts(n, ft.num_switches)
                sol = place_replicas(ft, flows, n, counts[-1], dist)
                bound = flowwise_bound(ft, flows, n) / lam
                for copies in counts:
                    placements, assign = sol.info["snapshots"][copies - 1]
                    load = links.chains(flows, placements, assign)
                    if not np.isclose(links.volume(load), sol.info["history"][copies - 1], rtol=1e-9):
                        raise AssertionError("link loads disagree with the cost")
                    rows.append(dict(part="B", workload=name, seed=seed, n=n, copies=copies, policy="copies",
                                     cost_per_unit=sol.info["history"][copies - 1] / lam, busiest_link=load.max() / lam,
                                     bound_per_unit=bound, q="", links_above_direct_max=""))
        print(f"B: {name} done", flush=True)


def part_c(args, ft, dist, links, rows):
    cand = ft.candidates
    for q in args.q:
        for seed in range(args.seeds_c):
            flows = paper_workload(ft, args.flows, np.random.default_rng([seed, args.flows, 9]))
            epochs = [flows.with_rates(hot_pod_rates(ft, flows, pod, q)) for pod in range(ft.k)]
            mean = flows.with_rates(np.mean([e.rate for e in epochs], axis=0))
            total = sum(e.total_rate for e in epochs)
            for n in args.n_c:
                fixed = solve_bnb(chain_instance(ft, mean, n, dist)).placement
                results = {
                    "one chain, left in place": (sum(evaluate(dist, e, [fixed], cand)[0] for e in epochs),
                                                 max(links.chain(e, fixed).max() / e.total_rate for e in epochs)),
                }
                moving_cost, moving_link = 0.0, 0.0
                for e in epochs:
                    p = solve_bnb(chain_instance(ft, e, n, dist)).placement
                    moving_cost += evaluate(dist, e, [p], cand)[0]
                    moving_link = max(moving_link, links.chain(e, p).max() / e.total_rate)
                results["one chain, re-placed every epoch for free"] = (moving_cost, moving_link)
                sol = place_replicas(ft, mean, n, max(args.copies_c), dist)
                for copies in args.copies_c:
                    placements, _ = sol.info["snapshots"][copies - 1]
                    cost, link = 0.0, 0.0
                    for e in epochs:
                        c, assign = evaluate(dist, e, placements, cand)
                        cost += c
                        link = max(link, links.chains(e, placements, assign).max() / e.total_rate)
                    results[f"{copies} copies, left in place"] = (cost, link)
                for policy, (cost, link) in results.items():
                    rows.append(dict(part="C", workload="paper, busy pod moves", seed=seed, n=n, copies="", policy=policy,
                                     cost_per_unit=cost / total, busiest_link=link, bound_per_unit="", q=q,
                                     links_above_direct_max=""))
        print(f"C: q = {q} done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--flows", type=int, default=1000)
    ap.add_argument("--seeds-a", type=int, default=20)
    ap.add_argument("--n-a", type=int, nargs="+", default=[3, 5, 7, 9])
    ap.add_argument("--seeds-b", type=int, default=10)
    ap.add_argument("--n-b", type=int, nargs="+", default=[3, 5, 7])
    ap.add_argument("--seeds-c", type=int, default=5)
    ap.add_argument("--n-c", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--q", type=float, nargs="+", default=[0.6, 0.8])
    ap.add_argument("--copies-c", type=int, nargs="+", default=[2, 4, 8])
    args = ap.parse_args()
    started = time.perf_counter()
    ft = FatTree(args.k)
    dist = ft.distances(ft.candidates)
    links = LinkLoads(ft)
    rows = []
    part_a(args, ft, dist, links, rows)
    part_b(args, ft, dist, links, rows)
    part_c(args, ft, dist, links, rows)
    for r in rows:
        for key in ("cost_per_unit", "busiest_link", "bound_per_unit"):
            if r[key] != "":
                r[key] = round(float(r[key]), 6)
    write_csv(RESULTS / "r9_replicas.csv", rows)
    plot(rows, args)
    meta = metadata(**{
        "fat-tree": f"k = {args.k}, unweighted, {args.flows} VM pairs",
        "workloads": f"A {args.seeds_a}, B {args.seeds_b} per workload type, C {args.seeds_c} per q",
        "wall time": f"{time.perf_counter() - started:.0f} s",
    })
    write_report(RESULTS / "r9_replicas.md", "R9: the links under the optimal chain, and several copies of the chain", meta,
                 report(rows, args))
    print("wrote results/r9_replicas.*")


def mean(rows, key, **where):
    sel = [r[key] for r in rows if all(r[k] == v for k, v in where.items())]
    return float(np.mean(sel)) if sel else float("nan")


def span(rows, key, **where):
    sel = [r[key] for r in rows if all(r[k] == v for k, v in where.items())]
    return (float(np.min(sel)), float(np.max(sel))) if sel else (float("nan"), float("nan"))


def report(rows, args) -> str:
    out = [
        "Costs are per unit of traffic (hops, since links are unweighted). The load of a link is the total",
        "rate crossing it in both directions under equal-cost multipath routing, as a share of the total",
        "rate Λ of all VM pairs: a value of 1 means the link carries as much as all VM pairs send together.",
        "",
        "## Findings",
        "",
        *findings(rows, args),
        "",
        "## A. Links: direct routing against the optimal chain",
        "",
    ]
    d_cost, d_link = mean(rows, "cost_per_unit", part="A", policy="direct"), mean(rows, "busiest_link", part="A", policy="direct")
    body = [["no chain (direct)", f"{d_cost:.2f}", "1.0", f"{d_link:.4f}", "1", "0"]]
    for n in args.n_a:
        w = dict(part="A", policy="one chain", n=n)
        lo, hi = span(rows, "busiest_link", **w)
        per = [r["busiest_link"] / d["busiest_link"] for r in rows if r["part"] == "A" and r["policy"] == "one chain" and r["n"] == n
               for d in rows if d["part"] == "A" and d["policy"] == "direct" and d["seed"] == r["seed"]]
        body.append([f"optimal chain, n = {n}", f"{mean(rows, 'cost_per_unit', **w):.2f}", f"{mean(rows, 'cost_per_unit', **w) / d_cost:.1f}",
                     f"{mean(rows, 'busiest_link', **w):.3f} ({lo:.3f}–{hi:.3f})", f"{np.mean(per):.0f} ({np.min(per):.0f}–{np.max(per):.0f})",
                     f"{mean(rows, 'links_above_direct_max', **w):.0f}"])
    out.append(md_table(["", "hops per unit of traffic", "× direct", "busiest link (share of Λ)", "× the busiest link of direct routing",
                         "links busier than any link of direct routing"], body))
    out += ["", f"Mean (min–max) over {args.seeds_a} workloads; {FatTree.num_links_for(args.k)} links.", "",
            "## B. Copies of the chain", ""]
    for name in WORKLOADS:
        out += [f"### {name}", ""]
        body = []
        for n in args.n_b:
            for copies in copy_counts(n, 5 * args.k * args.k // 4):
                w = dict(part="B", workload=name, n=n, copies=copies)
                one = mean(rows, "cost_per_unit", part="B", workload=name, n=n, copies=1)
                c = mean(rows, "cost_per_unit", **w)
                body.append([n, copies, f"{c:.3f}", f"{100 * (1 - c / one):.1f}", f"{mean(rows, 'bound_per_unit', **w):.3f}",
                             f"{mean(rows, 'busiest_link', **w):.3f}", f"{mean(rows, 'busiest_link', **w) / d_link:.0f}"])
        out.append(md_table(["n", "copies", "cost per unit", "saving %", "bound for any number of copies", "busiest link (share of Λ)",
                             "× the busiest link of direct routing"], body))
        out.append("")
    out += [f"Mean over {args.seeds_b} workloads. Costs for R copies come from a heuristic (copies added one at a time, then",
            "re-assignment and exact re-placement of each copy), so they are upper bounds on the best cost with R copies;",
            "the bound is every VM pair on the best chain it could have alone.", "",
            "![cost and busiest link against the number of copies](r9_replicas.png)", "",
            "## C. A busy pod that moves: copies or migration", ""]
    policies = list(dict.fromkeys(r["policy"] for r in rows if r["part"] == "C"))
    header = ["policy"] + [f"q = {q}, n = {n}: cost" for q in args.q for n in args.n_c] + [f"q = {q}, n = {n}: busiest link" for q in args.q for n in args.n_c]
    body = []
    for p in policies:
        line = [p]
        line += [f"{mean(rows, 'cost_per_unit', part='C', policy=p, q=q, n=n):.3f}" for q in args.q for n in args.n_c]
        line += [f"{mean(rows, 'busiest_link', part='C', policy=p, q=q, n=n):.2f}" for q in args.q for n in args.n_c]
        body.append(line)
    out.append(md_table(header, body))
    out += ["", f"Each of the {args.k} pods is the busy one for one epoch: a share q of the traffic has its source there.",
            "Cost: total over the epochs per unit of traffic; busiest link: the largest share of an epoch's Λ on one link.",
            f"Chains and copies that stay in place are placed for the mean traffic. Mean over {args.seeds_c} workloads."]
    return "\n".join(out)


def findings(rows, args) -> list[str]:
    d_cost, d_link = mean(rows, "cost_per_unit", part="A", policy="direct"), mean(rows, "busiest_link", part="A", policy="direct")
    ratios = [r["busiest_link"] / d["busiest_link"] for r in rows if r["part"] == "A" and r["policy"] == "one chain"
              for d in rows if d["part"] == "A" and d["policy"] == "direct" and d["seed"] == r["seed"]]
    vol = [mean(rows, "cost_per_unit", part="A", policy="one chain", n=n) / d_cost for n in args.n_a]
    out = [f"- **One chain concentrates the traffic on a few links.** Every link between two VNFs carries all of the traffic. The "
           f"busiest link carries {mean(rows, 'busiest_link', part='A', policy='one chain'):.2f} Λ, {np.min(ratios):.0f}–{np.max(ratios):.0f} "
           f"times the busiest link when the VM pairs talk directly ({d_link:.3f} Λ), and the traffic volume is {min(vol):.1f}–{max(vol):.1f} "
           f"times the direct volume (n = {args.n_a[0]}–{args.n_a[-1]}). Eq. 1 counts rate × distance and takes the links to have room "
           "for this."]
    name = next(iter(WORKLOADS))
    parts = []
    for n in args.n_b:
        counts = copy_counts(n, 5 * args.k * args.k // 4)
        one = mean(rows, "cost_per_unit", part="B", workload=name, n=n, copies=1)
        eight = min(counts, key=lambda c: abs(c - args.k))
        last = counts[-1]
        parts.append(f"n = {n}: {100 * (1 - mean(rows, 'cost_per_unit', part='B', workload=name, n=n, copies=eight) / one):.0f}% with {eight} copies, "
                     f"{100 * (1 - mean(rows, 'cost_per_unit', part='B', workload=name, n=n, copies=last) / one):.0f}% with {last}; no number of copies "
                     f"can save more than {100 * (1 - mean(rows, 'bound_per_unit', part='B', workload=name, n=n, copies=1) / one):.0f}%")
    n0 = args.n_b[0]
    counts = copy_counts(n0, 5 * args.k * args.k // 4)
    eight = min(counts, key=lambda c: abs(c - args.k))
    out.append(f"- **Copies lower the cost and spread the load.** With the paper's workload, copies save " + "; ".join(parts) + ". "
               f"The busiest link falls from {mean(rows, 'busiest_link', part='B', workload=name, n=n0, copies=1):.2f} Λ to "
               f"{mean(rows, 'busiest_link', part='B', workload=name, n=n0, copies=eight):.2f} Λ with {eight} copies and "
               f"{mean(rows, 'busiest_link', part='B', workload=name, n=n0, copies=counts[-1]):.2f} Λ with {counts[-1]} (n = {n0}), "
               f"still {mean(rows, 'busiest_link', part='B', workload=name, n=n0, copies=counts[-1]) / d_link:.0f} times direct routing: "
               "a copy that serves one pod still funnels that pod's traffic through its own links.")
    cells, ahead = [], []
    for q in args.q:
        for n in args.n_c:
            w = dict(part="C", q=q, n=n)
            stay = mean(rows, "cost_per_unit", policy="one chain, left in place", **w)
            move = mean(rows, "cost_per_unit", policy="one chain, re-placed every epoch for free", **w)
            most = max(args.copies_c)
            cop = mean(rows, "cost_per_unit", policy=f"{most} copies, left in place", **w)
            ahead.append(cop < move)
            cells.append(f"q = {q}, n = {n}: re-placing saves {100 * (1 - move / stay):.1f}%, {most} copies {100 * (1 - cop / stay):.1f}%")
    title = ("When a busy pod moves, copies that stay in place do better than a chain that follows it." if all(ahead)
             else "A busy pod that moves: copies that stay against a chain that follows.")
    out.append(f"- **{title}** Against one chain left in place, re-placing the chain optimally every epoch, with migration "
               "free, and copies that never move: " + "; ".join(cells) + ".")
    return out


def plot(rows, args):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    name = next(iter(WORKLOADS))
    d_link = mean(rows, "busiest_link", part="A", policy="direct")
    for n, color in zip(args.n_b, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        counts = copy_counts(n, 5 * args.k * args.k // 4)
        axes[0].plot(counts, [mean(rows, "cost_per_unit", part="B", workload=name, n=n, copies=c) for c in counts], "o-", color=color,
                     label=f"n = {n}")
        axes[0].axhline(mean(rows, "bound_per_unit", part="B", workload=name, n=n, copies=1), color=color, ls=":", lw=1)
        axes[1].plot(counts, [mean(rows, "busiest_link", part="B", workload=name, n=n, copies=c) for c in counts], "o-", color=color,
                     label=f"n = {n}")
    axes[0].set(xlabel="copies of the chain", ylabel="cost per unit of traffic (hops)", xscale="log",
                title="Cost (dotted: bound for any number of copies)")
    axes[1].axhline(d_link, color="gray", ls="--", lw=1, label="direct routing, no chain")
    axes[1].set(xlabel="copies of the chain", ylabel="busiest link (share of all traffic)", xscale="log", yscale="log",
                title="Busiest link")
    for ax in axes:
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "r9_replicas.png", dpi=150)


if __name__ == "__main__":
    main()
