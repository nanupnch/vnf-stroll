"""R3: value of migrating the chain (TOM) on an unweighted k = 8 fat-tree.

TOM moves an already placed chain when the traffic changes; moving f_j from p_j to m_j costs
mu * c(p_j, m_j) (Eq. 8). The chain starts at the exact TOP optimum for the traffic before a change;
after it, the exact TOM optimum (MILP, proven optimal, re-costed by the independent checker) is
compared with leaving the chain in place.

One change of the traffic:
- diurnal, coasts mixed: the paper's Eq. 9 with east-coast flows (day from 6 AM) and west-coast flows
  (day from 9 AM) assigned at random, so both coasts use every pod;
- diurnal, coasts by pod: east-coast VMs in pods 0..k/2-1 and west-coast VMs in pods k/2..k-1;
- hot spot moves: a share q of the traffic has its source in pod 0 before the change and in pod 1 after.

A full day: the chain starts at the 6 AM optimum of the diurnal model and is re-optimized by exact TOM
every hour until 9 PM, as in the paper's Fig. 11.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import RESULTS, md_table, run_tasks, save, select, values, write_csv
from vnfstroll import Checker, FatTree, Flows, chain_instance, migration_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_milp, solve_top_decomposition
from vnfstroll.workload import diurnal_multiplier, pod_shares

EAST_START, WEST_START = 6, 9
BEFORE, AFTER = 10, 16                           # hours of the traffic before and after the change
FLOWS = 1000
MU = (1e4, 1e5)
SCENARIOS = {f"diurnal, coasts mixed ({BEFORE}:00 → {AFTER}:00)": ("diurnal", False),
             f"diurnal, coasts by pod ({BEFORE}:00 → {AFTER}:00)": ("diurnal", True),
             "hot spot moves pod 0 → pod 1 (q = 0.6)": ("hot spot", 0.6),
             "hot spot moves pod 0 → pod 1 (q = 0.8)": ("hot spot", 0.8)}


def concat(*parts: Flows) -> Flows:
    return Flows(np.concatenate([f.src for f in parts]), np.concatenate([f.dst for f in parts]),
                 np.concatenate([f.rate for f in parts]))


def coasts(ft, rng, by_pod):
    """Flows and a mask of east-coast flows."""
    if by_pod:
        half = FLOWS // 2
        east = paper_workload(ft, half, rng, source_pods=range(ft.k // 2))
        west = paper_workload(ft, FLOWS - half, rng, source_pods=range(ft.k // 2, ft.k))
        return concat(east, west), np.arange(FLOWS) < half
    flows = paper_workload(ft, FLOWS, rng)
    return flows, rng.random(FLOWS) < 0.5


def at_hour(flows, east, hour) -> Flows:
    return flows.with_rates(flows.rate * np.where(east, diurnal_multiplier(hour, EAST_START),
                                                  diurnal_multiplier(hour, WEST_START)))


def scale_to_share(ft, flows, group, hot, share) -> Flows:
    """Scale the rates of group ``hot`` (VMs sourced in pod ``hot``) so that pod ``hot`` holds ``share`` of the
    total source traffic."""
    rate, in_group = flows.rate.copy(), group == hot
    other = rate[~in_group].sum()
    local = rate[~in_group & (ft.pod[flows.src] == hot)].sum()
    rate[in_group] *= (share * other - local) / ((1 - share) * rate[in_group].sum())
    return flows.with_rates(rate)


def hot_spot(ft, rng, share) -> tuple[Flows, Flows]:
    quarter = FLOWS // 4
    parts = [paper_workload(ft, quarter, rng, source_pods=[0]), paper_workload(ft, quarter, rng, source_pods=[1]),
             paper_workload(ft, FLOWS - 2 * quarter, rng)]
    flows, group = concat(*parts), np.repeat([0, 1, 2], [len(p) for p in parts])
    return scale_to_share(ft, flows, group, 0, share), scale_to_share(ft, flows, group, 1, share)


def migrate(ft, checker, flows, placement, mu, dist):
    """The exact TOM optimum from ``placement``, and the hops it moves."""
    tom = solve_milp(migration_instance(ft, flows, placement, mu, dist))
    if not tom.optimal:
        raise AssertionError("the MILP did not prove optimality")
    if not np.isclose(checker.cost(flows, tom.placement, previous=placement, mu=mu), tom.cost, rtol=1e-9):
        raise AssertionError("the checker disagrees with the MILP")
    return tom, checker.migration_distance(placement, tom.placement)


def snapshot_task(scenario, seed, ns):
    ft = FatTree(8)
    dist, table, checker = ft.distances(ft.candidates), InnerTable(ft, m_max=max(ns) - 2), Checker(ft)
    kind, option = SCENARIOS[scenario]
    rng = np.random.default_rng([seed, FLOWS])
    if kind == "diurnal":
        flows, east = coasts(ft, rng, option)
        before, after = at_hour(flows, east, BEFORE), at_hour(flows, east, AFTER)
    else:
        before, after = hot_spot(ft, rng, option)
    rows = []
    for n in ns:
        p = solve_top_decomposition(ft, chain_instance(ft, before, n, dist), table).placement
        inst = chain_instance(ft, after, n, dist)
        stay, best = inst.cost(inst.index_of(p)), solve_top_decomposition(ft, inst, table)
        for mu in MU:
            tom, hops = migrate(ft, checker, after, p, mu, dist)
            rows.append(dict(scenario=scenario, seed=seed, n=n, mu=mu,
                             max_pod_share_before=round(float(pod_shares(ft, before)[0].max()), 4),
                             max_pod_share_after=round(float(pod_shares(ft, after)[0].max()), 4),
                             placement_before=ft.describe(p), placement_after=ft.describe(tom.placement),
                             cost_no_migration=round(stay, 3), cost_tom_optimal=round(tom.cost, 3),
                             saving_pct=round(100 * (1 - tom.cost / stay), 4),
                             saving_if_migration_free_pct=round(100 * (1 - best.cost / stay), 4), migration_hops=hops))
    return rows


def day_task(by_pod, seed, ns, hours=range(EAST_START, WEST_START + 13)):        # 6 AM to 9 PM
    ft = FatTree(8)
    dist, table, checker = ft.distances(ft.candidates), InnerTable(ft, m_max=max(ns) - 2), Checker(ft)
    flows, east = coasts(ft, np.random.default_rng([seed, FLOWS, 7]), by_pod)
    traffic = [at_hour(flows, east, hour) for hour in hours]
    rows = []
    for n in ns:
        insts = [chain_instance(ft, f, n, dist) for f in traffic]
        best = [solve_top_decomposition(ft, inst, table) for inst in insts]
        fixed = sum(inst.cost(inst.index_of(best[0].placement)) for inst in insts)
        for mu in MU:
            p, total, moved = best[0].placement, best[0].cost, 0.0
            for f in traffic[1:]:
                tom, hops = migrate(ft, checker, f, p, mu, dist)
                p, total, moved = tom.placement, total + tom.cost, moved + hops
            rows.append(dict(coasts="by pod" if by_pod else "mixed", seed=seed, n=n, mu=mu,
                             day_cost_no_migration=round(fixed, 3), day_cost_tom=round(total, 3),
                             day_cost_reoptimised_free=round(sum(b.cost for b in best), 3),
                             saving_pct=round(100 * (1 - total / fixed), 4), migration_hops=moved))
    return rows


def spread(rows, column) -> str:
    v = values(rows, column)
    return f"{np.mean(v):.2f} ({min(v):.2f}–{max(v):.2f})"


def savings_table(rows, by, extra=()) -> str:
    """Per line the savings (mean, and least to most over the workloads) and mean hops moved for each mu."""
    header = [*by, *(f"{what} (μ = {mu:.0e})" for mu in MU for what in ("saving %", "hops moved")), *extra]
    body = []
    for line in dict.fromkeys(tuple(r[k] for k in by) for r in rows):
        part = select(rows, **dict(zip(by, line)))
        cells = [f(select(part, mu=mu)) for mu in MU
                 for f in (lambda s: spread(s, "saving_pct"), lambda s: f"{np.mean(values(s, 'migration_hops')):.1f}")]
        body.append([*line, *cells, *(spread(part, column) for column in extra.values())] if extra else [*line, *cells])
    return md_table(header, body)


def report(rows, day) -> str:
    return "\n".join([
        "Savings: 1 − (TOM optimum) / (cost without migration), mean (least–most) over the workloads; hops: mean.", "",
        "## One change of the traffic", "",
        savings_table(rows, ("scenario", "n"), {"saving % if migration were free": "saving_if_migration_free_pct"}), "",
        "## A full day of the diurnal model, hour by hour (6 AM to 9 PM)", "",
        "The chain starts at the 6 AM optimum and is re-optimized by exact TOM every hour, against never moving.", "",
        savings_table(day, ("coasts", "n"))])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n", type=int, nargs="+", default=[3, 4, 5, 7, 8])
    ap.add_argument("--day-n", type=int, nargs="+", default=[7, 8])
    ap.add_argument("--day-seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    started = time.perf_counter()
    rows = run_tasks(snapshot_task, [(name, seed, args.n) for name in SCENARIOS for seed in range(args.seeds)],
                     args.workers)
    day = run_tasks(day_task, [(by_pod, seed, args.day_n) for by_pod in (False, True)
                               for seed in range(args.day_seeds)], args.workers)
    write_csv(RESULTS / "r3_tom_day.csv", day)
    save("r3_tom", "R3: value of migration (TOM) on the k = 8 fat-tree", report(rows, day), rows, started, **{
        "fat-tree": "k = 8, unweighted",
        "workloads": f"{FLOWS} VM pairs, {args.seeds} seeds per scenario, {args.day_seeds} per day"})


if __name__ == "__main__":
    main()
