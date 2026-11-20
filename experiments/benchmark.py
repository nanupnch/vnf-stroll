"""Benchmark instances with exact optima, and a check of placements computed by any other code.

``export`` writes a set of TOP-1 and TOP instances in plain files that any language can read:

  data/benchmark/topologies/<name>.csv   links: u,v,weight (node names as in the paper: c, a, e, h)
  data/benchmark/workloads/<name>.csv    VM pairs: src,dst,rate (host names h1, h2, ...)
  data/benchmark/instances.csv           id, problem, topology, workload (or s,t for TOP-1), n,
                                         exact optimum and one optimal placement

Node names: core switch g.i is ``c<g>.<i>``, aggregation switch j of pod p ``a<p>.<j>``, edge switch
e of pod p ``e<p>.<e>``, hosts ``h1, h2, ...`` numbered pod by pod and edge by edge. Aggregation
switch j of every pod connects to all cores of group j.

The released files are frozen: data/benchmark/MANIFEST.sha256 holds a SHA-256 checksum of each,
and ``export`` refuses to write into a directory that has one. ``export --out DIR`` writes a fresh copy
elsewhere (to check that the code still regenerates the release); ``freeze DIR`` writes the manifest.

``verify`` checks the checksums, re-costs every stored placement with the independent checker and
re-derives every TOP optimum by branch and bound (``vnfstroll.exact.chain_bnb``, milliseconds each);
``verify --reprove`` also re-solves every instance with the MILP (and for TOP-1 the closed form as
well) and checks that it finds the same optimum.

``compare FILE`` reads placements computed elsewhere, as a CSV with columns ``id`` and ``placement``
(switch names in VNF order, separated by spaces) and optionally ``reported_cost`` (the cost that code
computed). Every placement is re-costed by the independent checker and compared with the exact
optimum and with this repository's implementations of DP-Stroll and Algo. 3 on the same instance.
The report goes to results/benchmark_compare.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np

from experiments.common import DATA, RESULTS, md_table, metadata, write_csv, write_report
from vnfstroll import Checker, FatTree, Flows, chain_instance, paper_workload
from vnfstroll.exact import InnerTable, place_chain, solve_milp, solve_top_decomposition, top1_closed_form, top1_search
from vnfstroll.fattree import PAIR_TYPES
from vnfstroll.heuristics import dp_stroll, top_dp

BENCH = DATA / "benchmark"
MANIFEST = "MANIFEST.sha256"


def topology(name: str) -> FatTree:
    """'k8' or 'k8-weighted-<seed>'."""
    if name == "k8":
        return FatTree(8)
    seed = int(name.rsplit("-", 1)[1])
    return FatTree.with_uniform_weights(8, np.random.default_rng([seed, 2026]))


def write_topology(ft: FatTree, name: str, out: Path = BENCH) -> None:
    rows = [{"u": ft.names[u], "v": ft.names[v], "weight": repr(float(w))} for (u, v), w in zip(ft.links.tolist(), ft.weights.tolist())]
    write_csv(out / "topologies" / f"{name}.csv", rows)


def write_workload(ft: FatTree, flows: Flows, name: str, out: Path = BENCH) -> None:
    rows = [{"src": ft.names[s], "dst": ft.names[t], "rate": repr(float(r))} for s, t, r in zip(flows.src, flows.dst, flows.rate)]
    write_csv(out / "workloads" / f"{name}.csv", rows)


def read_workload(ft: FatTree, name: str, base: Path = BENCH) -> Flows:
    index = {v: i for i, v in enumerate(ft.names)}
    with (base / "workloads" / f"{name}.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    return Flows([index[r["src"]] for r in rows], [index[r["dst"]] for r in rows], [float(r["rate"]) for r in rows])


def pair_of_type(ft: FatTree, ptype: str, rng) -> tuple[int, int]:
    hosts = ft.hosts
    while True:
        s, t = (int(x) for x in rng.choice(hosts, 2, replace=False))
        if ft.pair_type(s, t) == ptype:
            return s, t


def export(args) -> None:
    out = Path(args.out)
    if (out / MANIFEST).exists():
        raise SystemExit(f"{out} is a frozen release ({MANIFEST} present); export to another directory with --out")
    started = time.perf_counter()
    rows = []
    ft = FatTree(8)
    write_topology(ft, "k8", out)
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
        write_workload(ft, flows, name, out)
        for n in range(3, 14):
            sol = solve_top_decomposition(ft, chain_instance(ft, flows, n, dist), table)
            rows.append(_row(ft, f"top-{name}-n{n}", "TOP", "k8", name, "", "", n, sol))
    print("TOP unweighted done", flush=True)

    # TOP, weighted links (Fig. 10 setting): l = 1000, n = 3, 5, 7
    for seed in range(args.weighted):
        tname = f"k8-weighted-{seed}"
        ftw = topology(tname)
        write_topology(ftw, tname, out)
        name = f"paper-l1000-w{seed}"
        flows = paper_workload(ftw, 1000, np.random.default_rng([seed, 1000, 2]))
        write_workload(ftw, flows, name, out)
        wdist = ftw.distances(ftw.candidates)
        for n in (3, 5, 7):
            sol = solve_milp(chain_instance(ftw, flows, n, wdist), time_limit=1800)
            if not sol.optimal:
                raise AssertionError("MILP did not prove optimality")
            rows.append(_row(ftw, f"top-{name}-n{n}", "TOP", tname, name, "", "", n, sol))
        print(f"weighted {seed} done", flush=True)

    write_csv(out / "instances.csv", rows)
    print(f"wrote {len(rows)} instances to {out} in {time.perf_counter() - started:.0f} s")


def data_files(base: Path) -> list[Path]:
    """The benchmark's data files, relative to ``base``, in a fixed order."""
    files = [base / "instances.csv", *sorted((base / "topologies").glob("*.csv")), *sorted((base / "workloads").glob("*.csv"))]
    return [f.relative_to(base) for f in files]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest(base: Path = BENCH) -> dict[str, str]:
    lines = (base / MANIFEST).read_text().splitlines()
    return {name: digest for digest, name in (line.split("  ", 1) for line in lines if line.strip())}


def freeze(args) -> None:
    base = Path(args.dir)
    if (base / MANIFEST).exists():
        raise SystemExit(f"{base} is already frozen")
    lines = [f"{sha256(base / f)}  {f.as_posix()}" for f in data_files(base)]
    (base / MANIFEST).write_text("\n".join(lines) + "\n")
    print(f"wrote {base / MANIFEST} ({len(lines)} files)")


def verify(args) -> None:
    base = Path(args.dir)
    manifest = read_manifest(base)
    present = {f.as_posix() for f in data_files(base)}
    if present != set(manifest):
        raise SystemExit(f"files differ from the manifest: missing {sorted(set(manifest) - present)}, extra {sorted(present - set(manifest))}")
    bad = [name for name, digest in manifest.items() if sha256(base / name) != digest]
    if bad:
        raise SystemExit(f"checksum mismatch: {bad}")
    print(f"checksums: {len(manifest)} files match {MANIFEST}")

    with (base / "instances.csv").open() as fh:
        instances = list(csv.DictReader(fh))
    graphs = {}
    worst = {"recost": 0.0, "reprove": 0.0, "bnb": 0.0}
    checked = 0
    started = time.perf_counter()
    for i, inst in enumerate(instances):
        tname = inst["topology"]
        if tname not in graphs:
            ft = topology(tname)
            on_disk = {(r["u"], r["v"]): float(r["weight"]) for r in csv.DictReader((base / "topologies" / f"{tname}.csv").open())}
            if on_disk != {(ft.names[u], ft.names[v]): w for (u, v), w in zip(ft.links.tolist(), ft.weights.tolist())}:
                raise SystemExit(f"topology {tname} on disk differs from the code's")
            graphs[tname] = (ft, Checker(ft), {v: j for j, v in enumerate(ft.names)}, ft.distances(ft.candidates))
        ft, chk, index, dist = graphs[tname]
        n, optimum = int(inst["n"]), float(inst["optimum"])
        if inst["problem"] == "TOP-1":
            flows = Flows.single(index[inst["s"]], index[inst["t"]])
        else:
            flows = read_workload(ft, inst["workload"], base)
        placement = [index[v] for v in inst["optimal_placement"].split()]
        if len(placement) != n:
            raise SystemExit(f"{inst['id']}: {len(placement)} VNFs instead of {n}")
        rel = abs(chk.cost(flows, placement) / optimum - 1)
        worst["recost"] = max(worst["recost"], rel)
        if rel > 1e-12:
            raise SystemExit(f"{inst['id']}: stored placement costs {chk.cost(flows, placement)}, stored optimum {optimum}")
        if inst["problem"] != "TOP-1":  # with one VM pair nearly all placements tie and the bound prunes little
            rel = abs(place_chain(chain_instance(ft, flows, n, dist))[0] / optimum - 1)
            worst["bnb"] = max(worst["bnb"], rel)
            checked += 1
            if rel > 1e-9:
                raise SystemExit(f"{inst['id']}: branch and bound disagrees with the stored optimum {optimum}")
        if args.reprove:
            sol = solve_milp(chain_instance(ft, flows, n, dist), time_limit=1800)
            if not sol.optimal:
                raise SystemExit(f"{inst['id']}: MILP did not prove optimality")
            rel = abs(sol.cost / optimum - 1)
            if inst["problem"] == "TOP-1":
                rel = max(rel, abs(top1_closed_form(ft.k, ft.pair_type(index[inst["s"]], index[inst["t"]]), n) / optimum - 1))
            worst["reprove"] = max(worst["reprove"], rel)
            if rel > 1e-6:
                raise SystemExit(f"{inst['id']}: second method finds {sol.cost}, stored optimum {optimum}")
        if (i + 1) % 100 == 0:
            print(f"{i + 1} instances checked", flush=True)
    print(f"re-costed {len(instances)} stored placements: largest relative difference {worst['recost']:.1e}")
    print(f"re-derived the {checked} TOP optima by branch and bound: largest relative difference {worst['bnb']:.1e}")
    if args.reprove:
        print(f"re-proved {len(instances)} optima with the MILP (and the closed form for TOP-1): largest relative difference {worst['reprove']:.1e}")
    print(f"verified in {time.perf_counter() - started:.0f} s")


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
    e.add_argument("--out", default=str(BENCH), help="directory to write (must not be a frozen release)")
    f = sub.add_parser("freeze", help="write the checksum manifest of an exported directory")
    f.add_argument("dir")
    v = sub.add_parser("verify", help="check the release's checksums and stored optima")
    v.add_argument("--dir", default=str(BENCH))
    v.add_argument("--reprove", action="store_true", help="also re-solve every instance with a second exact method")
    c = sub.add_parser("compare", help="check placements computed by other code")
    c.add_argument("file")
    args = ap.parse_args()
    {"export": export, "freeze": freeze, "verify": verify, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
