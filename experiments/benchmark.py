"""Benchmark instances with exact optima, and a check of placements computed by any other code.

``export`` writes a set of TOP-1 and TOP instances in plain files that any language can read:

  data/benchmark/topologies/<name>.csv   links: u,v,weight (node names as in the paper: c, a, e, h)
  data/benchmark/workloads/<name>.csv    VM pairs: src,dst,rate (host names h1, h2, ...)
  data/benchmark/instances.csv           id, problem, topology, workload (or s,t for TOP-1), n,
                                         exact optimum and one optimal placement

Node names: core switch g.i is ``c<g>.<i>``, aggregation switch j of pod p ``a<p>.<j>``, edge switch
e of pod p ``e<p>.<e>``, hosts ``h1, h2, ...`` numbered pod by pod and edge by edge. Aggregation
switch j of every pod connects to all cores of group j.

``compare FILE`` reads placements computed elsewhere, as a CSV with columns ``id`` and ``placement``
(switch names in VNF order, separated by spaces) and optionally ``reported_cost`` (the cost that code
computed). Every placement is re-costed by the independent checker and compared with the exact
optimum and with this repository's implementations of DP-Stroll and Algo. 3 on the same instance.
The report goes to results/benchmark_compare.md.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from experiments.common import DATA, RESULTS, md_table, metadata, write_csv, write_report
from vnfstroll import Checker, FatTree, Flows, chain_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_milp, solve_top_decomposition, top1_search
from vnfstroll.fattree import PAIR_TYPES
from vnfstroll.heuristics import dp_stroll, top_dp

BENCH = DATA / "benchmark"


def topology(name: str) -> FatTree:
    """'k8' or 'k8-weighted-<seed>'."""
    if name == "k8":
        return FatTree(8)
    seed = int(name.rsplit("-", 1)[1])
    return FatTree.with_uniform_weights(8, np.random.default_rng([seed, 2026]))


def write_topology(ft: FatTree, name: str) -> None:
    rows = [{"u": ft.names[u], "v": ft.names[v], "weight": repr(float(w))} for (u, v), w in zip(ft.links.tolist(), ft.weights.tolist())]
    write_csv(BENCH / "topologies" / f"{name}.csv", rows)


def write_workload(ft: FatTree, flows: Flows, name: str) -> None:
    rows = [{"src": ft.names[s], "dst": ft.names[t], "rate": repr(float(r))} for s, t, r in zip(flows.src, flows.dst, flows.rate)]
    write_csv(BENCH / "workloads" / f"{name}.csv", rows)


def read_workload(ft: FatTree, name: str) -> Flows:
    index = {v: i for i, v in enumerate(ft.names)}
    with (BENCH / "workloads" / f"{name}.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    return Flows([index[r["src"]] for r in rows], [index[r["dst"]] for r in rows], [float(r["rate"]) for r in rows])


def pair_of_type(ft: FatTree, ptype: str, rng) -> tuple[int, int]:
    hosts = ft.hosts
    while True:
        s, t = (int(x) for x in rng.choice(hosts, 2, replace=False))
        if ft.pair_type(s, t) == ptype:
            return s, t


def export(args) -> None:
    started = time.perf_counter()
    rows = []
    ft = FatTree(8)
    write_topology(ft, "k8")
    rng = np.random.default_rng(0)

    # TOP-1 (Fig. 7 setting): single VM pairs of each type, n = 1..13
    for ptype in PAIR_TYPES:
        for i in range(args.pairs_per_type):
            s, t = pair_of_type(ft, ptype, rng)
            for n in range(1, 14):
                sol = top1_search(ft, s, t, n)
                rows.append(_row(ft, f"top1-{ptype}-{i}-n{n}", "TOP-1", "k8", "", ft.names[s], ft.names[t], n, sol))
    print("TOP-1 done", flush=True)

    # TOP, unweighted (Fig. 9 setting): l = 1000, n = 3..13
    dist = ft.distances(ft.candidates)
    table = InnerTable(ft, m_max=11)
    for seed in range(args.workloads):
        name = f"paper-l1000-{seed}"
        flows = paper_workload(ft, 1000, np.random.default_rng([seed, 1000]))
        write_workload(ft, flows, name)
        for n in range(3, 14):
            sol = solve_top_decomposition(ft, chain_instance(ft, flows, n, dist), table)
            rows.append(_row(ft, f"top-{name}-n{n}", "TOP", "k8", name, "", "", n, sol))
    print("TOP unweighted done", flush=True)

    # TOP, weighted links (Fig. 10 setting): l = 1000, n = 3, 5, 7
    for seed in range(args.weighted):
        tname = f"k8-weighted-{seed}"
        ftw = topology(tname)
        write_topology(ftw, tname)
        name = f"paper-l1000-w{seed}"
        flows = paper_workload(ftw, 1000, np.random.default_rng([seed, 1000, 2]))
        write_workload(ftw, flows, name)
        wdist = ftw.distances(ftw.candidates)
        for n in (3, 5, 7):
            sol = solve_milp(chain_instance(ftw, flows, n, wdist), time_limit=1800)
            if not sol.optimal:
                raise AssertionError("MILP did not prove optimality")
            rows.append(_row(ftw, f"top-{name}-n{n}", "TOP", tname, name, "", "", n, sol))
        print(f"weighted {seed} done", flush=True)

    write_csv(BENCH / "instances.csv", rows)
    print(f"wrote {len(rows)} instances to {BENCH} in {time.perf_counter() - started:.0f} s")


def _row(ft, iid, problem, tname, wname, s, t, n, sol) -> dict:
    return {
        "id": iid, "problem": problem, "topology": tname, "workload": wname, "s": s, "t": t, "n": n,
        "optimum": repr(float(sol.cost)), "optimal_placement": " ".join(ft.names[v] for v in sol.placement),
    }


def compare(args) -> None:
    started = time.perf_counter()
    with (BENCH / "instances.csv").open() as fh:
        instances = {r["id"]: r for r in csv.DictReader(fh)}
    with Path(args.file).open() as fh:
        given = list(csv.DictReader(fh))
    graphs, checkers, tables = {}, {}, {}
    rows = []
    for g in given:
        inst = instances[g["id"]]
        tname = inst["topology"]
        if tname not in graphs:
            graphs[tname] = topology(tname)
            checkers[tname] = Checker(graphs[tname])
        ft, chk = graphs[tname], checkers[tname]
        index = {v: i for i, v in enumerate(ft.names)}
        n = int(inst["n"])
        if inst["problem"] == "TOP-1":
            flows = Flows.single(index[inst["s"]], index[inst["t"]])
        else:
            flows = read_workload(ft, inst["workload"])
        optimum = float(inst["optimum"])
        placement = [index[v] for v in g["placement"].split()]
        note = ""
        try:
            cost = chk.cost(flows, placement)
            if len(placement) != n:
                note = f"{len(placement)} VNFs instead of {n}"
        except ValueError as err:
            cost, note = float("nan"), str(err)
        ours = _ours(ft, inst, flows, n, tables)
        rows.append({
            "id": g["id"], "setting": _setting(inst), "n": n, "optimum": optimum,
            "their_cost_rechecked": cost, "their_gap_pct": 100 * (cost / optimum - 1),
            "their_reported_cost": g.get("reported_cost", ""),
            "ours_as_printed_gap_pct": 100 * (ours / optimum - 1) if np.isfinite(ours) else "failed",
            "note": note,
        })
    write_csv(RESULTS / "benchmark_compare.csv", rows)
    meta = metadata(**{"placements": args.file, "wall time": f"{time.perf_counter() - started:.0f} s"})
    write_report(RESULTS / "benchmark_compare.md", "Placements from other code against the exact optimum", meta, _report(rows))
    print("wrote results/benchmark_compare.csv and .md")


def _setting(inst) -> str:
    if inst["problem"] == "TOP-1":
        return "TOP-1, unweighted (Fig. 7 setting)"
    if "weighted" in inst["topology"]:
        return "TOP, weighted links (Fig. 10 setting)"
    return "TOP, unweighted (Fig. 9 setting)"


def _ours(ft, inst, flows, n, tables) -> float:
    """This repository's reading of the paper: DP-Stroll (TOP-1) or Algo. 3 (TOP), as printed, first tie."""
    dist = ft.distances(ft.candidates)
    if inst["problem"] == "TOP-1":
        return dp_stroll(ft, int(flows.src[0]), int(flows.dst[0]), n, dist=dist, order=ft.switch_order("core-agg-edge")).cost
    return top_dp(chain_instance(ft, flows, n, dist)).cost


def _report(rows) -> str:
    out = [
        "Each placement was re-costed by the independent checker (Eq. 1) and compared with the exact optimum",
        "of the same instance. *Ours* is this repository's implementation of the paper's pseudocode (DP-Stroll",
        "for TOP-1, Algo. 3 for TOP), as printed, lowest-index tie-breaking.",
        "",
    ]
    for setting in dict.fromkeys(r["setting"] for r in rows):
        sel = [r for r in rows if r["setting"] == setting]
        out += [f"## {setting}", ""]
        body = []
        for n in sorted({r["n"] for r in sel}):
            rn = [r for r in sel if r["n"] == n]
            theirs = np.array([r["their_gap_pct"] for r in rn])
            ok = theirs[np.isfinite(theirs)]
            ours = np.array([r["ours_as_printed_gap_pct"] for r in rn if r["ours_as_printed_gap_pct"] != "failed"])
            mismatched = sum(1 for r in rn if r["their_reported_cost"] not in ("", None)
                             and not np.isclose(float(r["their_reported_cost"]), r["their_cost_rechecked"], rtol=1e-6))
            body.append([
                n, len(rn), f"{np.mean(ok < 1e-7) * 100:.0f}%" if len(ok) else "–",
                f"{max(ok.mean(), 0):.2f} ({max(ok.max(), 0):.2f})" if len(ok) else "–", len(rn) - len(ok), mismatched,
                f"{max(ours.mean(), 0):.2f} ({max(ours.max(), 0):.2f})" if len(ours) else "–", len(rn) - len(ours),
            ])
        out.append(md_table(["n", "instances", "theirs optimal", "theirs gap % mean (max)", "theirs invalid",
                             "their cost ≠ re-checked", "ours gap % mean (max)", "ours failed"], body))
        out.append("")
    notes = [r for r in rows if r["note"]]
    if notes:
        out += ["## Invalid placements", "", md_table(["id", "reason"], [[r["id"], r["note"]] for r in notes])]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write the benchmark instances and their exact optima")
    e.add_argument("--pairs-per-type", type=int, default=10)
    e.add_argument("--workloads", type=int, default=5)
    e.add_argument("--weighted", type=int, default=3)
    c = sub.add_parser("compare", help="check placements computed by other code")
    c.add_argument("file")
    args = ap.parse_args()
    export(args) if args.cmd == "export" else compare(args)


if __name__ == "__main__":
    main()
