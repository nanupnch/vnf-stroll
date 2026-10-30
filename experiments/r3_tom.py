"""R3: value of migrating the chain (TOM) on an unweighted k = 8 fat-tree.

The chain starts at the exact TOP optimum for the traffic before a change. After the change, the exact
TOM optimum (MILP; moving f_j costs mu per unit of distance) is compared with leaving the chain in place.

Scenarios:
- diurnal, coasts mixed: the paper's Eq. 9 with east-coast flows (day from 6 AM) and west-coast flows
  (day from 9 AM) assigned at random, so both coasts use every pod;
- diurnal, coasts by pod: east-coast VMs in pods 0..k/2-1 and west-coast VMs in pods k/2..k-1;
- hot spot moves: a share q of the traffic has its source in pod 0 before the change and in pod 1 after.

With --day, the chain is also followed hour by hour from 6 AM to 9 PM under the diurnal model, as in
the paper's Fig. 11.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import RESULTS, md_table, metadata, write_csv, write_report
from vnfstroll import Checker, FatTree, Flows, chain_instance, migration_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_milp, solve_top_decomposition
from vnfstroll.workload import diurnal_multiplier, pod_shares

EAST_START, WEST_START = 6, 9


def concat(*parts: Flows) -> Flows:
    return Flows(
        np.concatenate([f.src for f in parts]),
        np.concatenate([f.dst for f in parts]),
        np.concatenate([f.rate for f in parts]),
    )


def coasts(ft, num_flows, rng, by_pod):
    """Flows and a mask of east-coast flows."""
    if by_pod:
        half = num_flows // 2
        east = paper_workload(ft, half, rng, source_pods=range(ft.k // 2))
        west = paper_workload(ft, num_flows - half, rng, source_pods=range(ft.k // 2, ft.k))
        return concat(east, west), np.arange(num_flows) < half
    flows = paper_workload(ft, num_flows, rng)
    return flows, rng.random(num_flows) < 0.5


def diurnal_rates(flows, east, hour):
    mult = np.where(east, diurnal_multiplier(hour, EAST_START), diurnal_multiplier(hour, WEST_START))
    return flows.rate * mult


def scale_to_share(ft, flows, group, hot, share):
    """Scale the rates of group ``hot`` (VMs sourced in pod ``hot``) so that pod ``hot`` holds ``share``
    of the total source traffic."""
    rate = flows.rate.copy()
    in_group = group == hot
    other = rate[~in_group].sum()
    local = rate[~in_group & (ft.pod[flows.src] == hot)].sum()
    alpha = (share * other - local) / ((1 - share) * rate[in_group].sum())
    rate[in_group] *= alpha
    return rate


def hot_spot(ft, num_flows, rng, share):
    quarter = num_flows // 4
    parts = [
        paper_workload(ft, quarter, rng, source_pods=[0]),
        paper_workload(ft, quarter, rng, source_pods=[1]),
        paper_workload(ft, num_flows - 2 * quarter, rng),
    ]
    flows = concat(*parts)
    group = np.repeat([0, 1, 2], [len(p) for p in parts])
    before = flows.with_rates(scale_to_share(ft, flows, group, 0, share))
    after = flows.with_rates(scale_to_share(ft, flows, group, 1, share))
    return before, after


def scenarios(args):
    out = []
    for by_pod, name in ((False, "diurnal, coasts mixed"), (True, "diurnal, coasts by pod")):
        def make(ft, rng, by_pod=by_pod):
            flows, east = coasts(ft, args.flows, rng, by_pod)
            return (flows.with_rates(diurnal_rates(flows, east, args.before)),
                    flows.with_rates(diurnal_rates(flows, east, args.after)))
        out.append((f"{name} ({args.before}:00 → {args.after}:00)", make))
    for q in args.hot_share:
        out.append((f"hot spot moves pod 0 → pod 1 (q = {q})", lambda ft, rng, q=q: hot_spot(ft, args.flows, rng, q)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--flows", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n", type=int, nargs="+", default=[3, 4, 5, 7, 8])
    ap.add_argument("--mu", type=float, nargs="+", default=[1e4, 1e5])
    ap.add_argument("--before", type=int, default=10, help="hour of the traffic before the change")
    ap.add_argument("--after", type=int, default=16, help="hour of the traffic after the change")
    ap.add_argument("--hot-share", type=float, nargs="+", default=[0.6, 0.8])
    ap.add_argument("--day", action="store_true", help="also follow the chain hour by hour (Fig. 11 style)")
    ap.add_argument("--day-n", type=int, nargs="+", default=[7, 8])
    ap.add_argument("--day-seeds", type=int, default=3)
    args = ap.parse_args()
    started = time.perf_counter()

    ft = FatTree(args.k)
    dist = ft.distances(ft.candidates)
    table = InnerTable(ft, m_max=max(args.n + args.day_n) - 2)
    checker = Checker(ft)

    rows = []
    for name, make in scenarios(args):
        for seed in range(args.seeds):
            before, after = make(ft, np.random.default_rng([seed, args.flows]))
            f_src, _ = pod_shares(ft, before)
            g_src, _ = pod_shares(ft, after)
            for n in args.n:
                p = solve_top_decomposition(ft, chain_instance(ft, before, n, dist), table).placement
                inst_after = chain_instance(ft, after, n, dist)
                stay = inst_after.cost(inst_after.index_of(p))
                best = solve_top_decomposition(ft, inst_after, table)
                for mu in args.mu:
                    tom = solve_milp(migration_instance(ft, after, p, mu, dist))
                    if not tom.optimal:
                        raise AssertionError("MILP did not prove optimality")
                    if not np.isclose(checker.cost(after, tom.placement, previous=p, mu=mu), tom.cost, rtol=1e-9):
                        raise AssertionError("checker disagrees")
                    rows.append({
                        "scenario": name,
                        "seed": seed,
                        "n": n,
                        "mu": mu,
                        "max_pod_share_before": round(float(f_src.max()), 4),
                        "max_pod_share_after": round(float(g_src.max()), 4),
                        "placement_before": ft.describe(p),
                        "placement_after": ft.describe(tom.placement),
                        "cost_no_migration": round(stay, 3),
                        "cost_tom_optimal": round(tom.cost, 3),
                        "saving_pct": round(100 * (1 - tom.cost / stay), 4),
                        "saving_if_migration_free_pct": round(100 * (1 - best.cost / stay), 4),
                        "migration_hops": checker.migration_distance(p, tom.placement),
                        "milp_seconds": round(tom.seconds, 3),
                    })
        print(f"{name}: done", flush=True)
    write_csv(RESULTS / "r3_tom.csv", rows)

    day_rows = day(args, ft, dist, table, checker) if args.day else []
    if day_rows:
        write_csv(RESULTS / "r3_tom_day.csv", day_rows)

    meta = metadata(**{
        "fat-tree": f"k = {args.k}, unweighted",
        "workloads": f"{args.flows} VM pairs, {args.seeds} seeds per scenario",
        "wall time": f"{time.perf_counter() - started:.0f} s",
    })
    write_report(RESULTS / "r3_tom.md", f"R3: value of migration (TOM), k = {args.k}", meta, report(args, rows, day_rows))
    print("wrote results/r3_tom.*")


def day(args, ft, dist, table, checker):
    rows = []
    hours = range(EAST_START, WEST_START + 13)  # 6 AM .. 9 PM
    for by_pod in (False, True):
        for seed in range(args.day_seeds):
            flows, east = coasts(ft, args.flows, np.random.default_rng([seed, args.flows, 7]), by_pod)
            at = {h: flows.with_rates(diurnal_rates(flows, east, h)) for h in hours}
            for n in args.day_n:
                p0 = solve_top_decomposition(ft, chain_instance(ft, at[hours[0]], n, dist), table).placement
                for mu in args.mu:
                    p, fixed, migrating, best, hops = p0, 0.0, 0.0, 0.0, 0.0
                    for h in hours:
                        inst = chain_instance(ft, at[h], n, dist)
                        fixed += inst.cost(inst.index_of(p0))
                        best += solve_top_decomposition(ft, inst, table).cost
                        if h == hours[0]:
                            migrating += inst.cost(inst.index_of(p))
                            continue
                        tom = solve_milp(migration_instance(ft, at[h], p, mu, dist))
                        migrating += tom.cost
                        hops += checker.migration_distance(p, tom.placement)
                        p = tom.placement
                    rows.append({
                        "coasts": "by pod" if by_pod else "mixed",
                        "seed": seed,
                        "n": n,
                        "mu": mu,
                        "day_cost_no_migration": round(fixed, 3),
                        "day_cost_tom": round(migrating, 3),
                        "day_cost_reoptimised_free": round(best, 3),
                        "saving_pct": round(100 * (1 - migrating / fixed), 4),
                        "migration_hops": hops,
                    })
            print(f"day, coasts {'by pod' if by_pod else 'mixed'}, seed {seed}: done", flush=True)
    return rows


def summarize(values):
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.2f} ({v.min():.2f}–{v.max():.2f})"


def report(args, rows, day_rows) -> str:
    diurnal = [r for r in rows if r["scenario"].startswith("diurnal")]
    hot = [r for r in rows if r["scenario"].startswith("hot")]
    odd = max(r["saving_pct"] for r in diurnal if r["n"] % 2)
    even = max(r["saving_pct"] for r in diurnal if r["n"] % 2 == 0)
    finding = [
        "Under the paper's diurnal model the traffic stays spread over the pods. For odd n the chain stays",
        f"at its core-anchored optimum and migration saves {odd:.2f}%; for even n it saves at most {even:.2f}%,",
        "by moving the chain's aggregation-switch end to the pod that has become the busiest.",
    ]
    if day_rows:
        finding.append(f"Followed hour by hour over a whole day, the saving is at most {max(r['saving_pct'] for r in day_rows):.2f}%.")
    if hot:
        finding.append(
            f"When a pod-level hot spot moves, migration saves {min(r['saving_pct'] for r in hot):.1f}–"
            f"{max(r['saving_pct'] for r in hot):.1f}%, moving the chain {min(r['migration_hops'] for r in hot):.0f}–"
            f"{max(r['migration_hops'] for r in hot):.0f} hops."
        )
    out = [
        "TOM moves an already placed chain when traffic changes; moving f_j from switch p_j to m_j costs",
        "μ·c(p_j, m_j) (Eq. 8). Here the chain starts at the exact TOP optimum for the traffic before the",
        "change, and the exact TOM optimum for the traffic after the change (MILP, proven optimal, re-costed",
        "by the independent checker) is compared with leaving the chain in place. Savings are",
        "1 − (TOM optimum)/(cost without migration).",
        "",
        "## Finding",
        "",
        *finding,
        "",
        "## Snapshot: one traffic change",
        "",
    ]
    header = ["scenario", "n"]
    for mu in args.mu:
        header += [f"saving % (μ = {mu:.0e})", f"hops moved (μ = {mu:.0e})"]
    header += ["saving % if migration were free", "MILP s"]
    body = []
    for name in dict.fromkeys(r["scenario"] for r in rows):
        for n in args.n:
            sel = [r for r in rows if r["scenario"] == name and r["n"] == n]
            line = [name, n]
            for mu in args.mu:
                at = [r for r in sel if r["mu"] == mu]
                line += [summarize([r["saving_pct"] for r in at]), f"{np.mean([r['migration_hops'] for r in at]):.1f}"]
            line += [summarize([r["saving_if_migration_free_pct"] for r in sel]), f"{np.mean([r['milp_seconds'] for r in sel]):.2f}"]
            body.append(line)
    out.append(md_table(header, body))
    out += ["", f"Savings: mean (min–max) over {args.seeds} workloads of {args.flows} VM pairs; hops: mean."]
    if day_rows:
        out += ["", "## A full day, hour by hour (6 AM to 9 PM)", "",
                "The chain starts at the 6 AM optimum and is re-optimized by exact TOM every hour.", ""]
        body = []
        for coast in ("mixed", "by pod"):
            for n in args.day_n:
                for mu in args.mu:
                    sel = [r for r in day_rows if r["coasts"] == coast and r["n"] == n and r["mu"] == mu]
                    body.append([coast, n, f"{mu:.0e}", summarize([r["saving_pct"] for r in sel]),
                                 summarize([r["migration_hops"] for r in sel])])
        out.append(md_table(["coasts", "n", "μ", "day saving % vs no migration", "hops moved in the day"], body))
        out += ["", f"Mean over {args.day_seeds} workloads."]
    return "\n".join(out)


if __name__ == "__main__":
    main()
