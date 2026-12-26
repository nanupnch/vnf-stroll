"""R26: the best deterministic ratios on unit-link graphs.

Theorem 1's bound max(3, 1 + 2 / (n rho)) uses a network with direct d-hop links. On unit-link graphs a
d-hop path has intermediate nodes where a chain can wait. ``vnfstroll.game`` computes, for a graph and a
finite set of request types, the best ratio any deterministic algorithm can guarantee against an adversary
that picks one request type per interval (model (a), traffic 1 per interval, moving cost mu = rho per
function and unit of distance). Adversaries (``experiments.games.family``):

- page: n = 1 on a path of m nodes, traffic at the two ends;
- ends: a chain of n on a path of m nodes, traffic at the two ends;
- ends + flips: n = 2, as ends, plus traffic that rewards each orientation of the chain at each end;
- quarters: n = 2 on a cycle of m nodes, traffic at four equally spaced nodes.
"""

from __future__ import annotations

import argparse
import time

from experiments.common import md_table, run_tasks, save, select
from experiments.games import family
from vnfstroll.game import best_ratio, build_game


def cases():
    for n_rho in (1.0, 2.0, 4.0):
        yield from (("page", 1, n_rho, m) for m in (8, 16, 32, 64))
    for n_rho, sizes in ((0.5, (8, 16, 24, 32, 48, 64)), (1.0, (8, 16, 24, 32, 48, 64)), (2.0, (8, 16, 32, 64)),
                         (4.0, (8, 16, 32, 64))):
        yield from (("ends", 2, n_rho, m) for m in sizes)
    for n_rho in (0.5, 1.0):
        yield from (("ends", 3, n_rho, m) for m in (8, 16, 32, 48))
    for name in ("ends + flips", "quarters"):
        for n_rho in (1.0, 2.0):
            yield from ((name, 2, n_rho, m) for m in (8, 12, 16))


def fit(name, n, n_rho, m):
    """Formulas that all computed values follow. They are fits, not theorems."""
    return {("ends", 2, 1.0): 3 - 8 / m, ("ends + flips", 2, 1.0): 3 - 2 / (m - 1),
            ("ends + flips", 2, 2.0): 2.5 - 1.5 / (m - 1)}.get((name, n, n_rho), "")


def task(name, n, n_rho, m):
    D, requests = family("ends" if name == "page" else name, m)
    game = build_game(D, n, n_rho / n, requests, scale=12, max_states=40_000)
    f = fit(name, n, n_rho, m)
    return [dict(family=name, n=n, n_rho=n_rho, m=m, states=game.states, ratio=round(best_ratio(game), 4),
                 fit=f if f == "" else round(f, 4))]


def report(rows) -> str:
    out = ["The best ratio of a deterministic algorithm against each adversary, certified to 0.001; in brackets the "
           "value of a formula that fits every size, where one was found (no proof). `Theorem 1`: max(3, 1 + 2/(nρ)), "
           "the bound on networks with direct links.", ""]
    for name, n in dict.fromkeys((r["family"], r["n"]) for r in rows):
        body = []
        for n_rho in dict.fromkeys(r["n_rho"] for r in select(rows, family=name, n=n)):
            cells = [f"{r['m']}: {r['ratio']:.3f}" + (f" [{r['fit']:.3f}]" if r["fit"] != "" else "")
                     for r in select(rows, family=name, n=n, n_rho=n_rho)]
            body.append([f"{n_rho:g}", f"{max(3.0, 1 + 2 / n_rho):.2f}", ", ".join(cells)])
        out += [f"## {name}, n = {n}", "", md_table(["nρ", "Theorem 1", "m: ratio"], body), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    rows = run_tasks(task, list(cases()), args.workers)
    save("r26_game", "R26: the best deterministic ratios on unit-link graphs", report(rows), rows, started)


if __name__ == "__main__":
    main()
