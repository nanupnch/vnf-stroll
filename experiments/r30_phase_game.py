"""R30: the exact worst case of phase TOM on small graphs, against its proven bound and the best ratio.

``vnfstroll.game`` builds R26's game (traffic 1 per interval, one request type per interval, moving cost
mu = rho per function and unit of distance) and, with ``PhaseAutomaton``, its product with phase TOM or
with phase TOM with moves weighed, in which only the adversary chooses: the policy's exact ratio against
the request types. Phases end after theta intervals, i.e. beta = theta / (n rho), and hold exactly theta
of traffic, so the proven bounds of Theorems 2 and 2b apply with kappa = 1.

Cases: traffic entering and leaving at the same node, any node of the graph:
- n = 1 on a path of 5 nodes, a cycle of 5 and 6 nodes and a star with 3 leaves;
- n = 2 on a path and a cycle of 6 nodes, and on Theorem 1's two-group network (d = 3), traffic at the
  first node of either group.
"""

from __future__ import annotations

import argparse
import time

from experiments.common import md_table, run_tasks, save, select
from experiments.games import small_graph
from vnfstroll.bounds import phase_constants
from vnfstroll.game import PhaseAutomaton, best_ratio, build_game, build_policy_game, policy_ratio

MAX_PRODUCT = 200_000
THETAS = (1, 2, 3, 4, 6, 8)
CASES = [(g, 1, x) for g in ("path5", "cycle5", "cycle6", "star3") for x in (2.0, 4.0)]
CASES += [(g, 2, x) for g in ("path6", "cycle6", "two groups") for x in (2.0, 4.0)]


def bound(n: int, beta: float, weigh_moves: bool = False) -> float:
    """Theorem 2's (2b's) ratio for phases that hold exactly theta of traffic."""
    return max(phase_constants(beta, 1.0, zeta=float(n > 1), weigh_moves=weigh_moves))


def task(name, n, n_rho):
    D, requests = small_graph(name)
    mu = n_rho / n
    game = build_game(D, n, mu, requests, scale=12, max_states=60_000)
    best = best_ratio(game)
    rows = []
    for theta in THETAS:
        beta = theta / n_rho
        row = dict(graph=name, n=n, n_rho=n_rho, theta=theta, beta=round(beta, 4), work_functions=game.states,
                   best=round(best, 3))
        for weigh, key in ((False, "phase_tom"), (True, "moves_weighed")):
            row.update({key: "", f"{key}_bound": "", f"{key}_states": ""})
            if weigh and beta <= 0.5:
                continue
            row[f"{key}_bound"] = round(bound(n, beta, weigh), 3)
            try:
                pg = build_policy_game(game, PhaseAutomaton(D, n, mu, requests, theta, weigh_moves=weigh),
                                       max_states=MAX_PRODUCT)
            except RuntimeError:
                row[f"{key}_states"] = f">{MAX_PRODUCT}"
                continue
            row.update({key: round(policy_ratio(pg)[0], 4), f"{key}_states": pg.size})
        rows.append(row)
    return rows


def report(rows) -> str:
    def cell(r, key):
        value = f"{r[key]:.2f}" if r[key] != "" else "–"
        return f"{value} [{r[key + '_bound']:.1f}]" if r[key + "_bound"] != "" else "–"
    out = ["Exact ratios against traffic at any one node (two groups: at the first node of either group), and in "
           "brackets the proven bound. `best`: the best ratio of any deterministic policy against the same traffic "
           "(certified to 0.001). θ is the phase length in intervals and β = θ / (nρ). A dash: more than "
           f"{MAX_PRODUCT:,} product states; moves weighed only for β > 1/2, where Theorem 2b holds.", ""]
    for key, title in (("phase_tom", "Phase TOM"), ("moves_weighed", "Phase TOM, moves weighed")):
        body = []
        for name, n, n_rho in dict.fromkeys((r["graph"], r["n"], r["n_rho"]) for r in rows):
            sel = select(rows, graph=name, n=n, n_rho=n_rho)
            body.append([name, n, f"{n_rho:g}", f"{sel[0]['best']:.2f}"]
                        + [f"{cell(r, key)} (β = {r['beta']:g})" for r in sel])
        out += [f"## {title}", "", md_table(["graph", "n", "nρ", "best", *(f"θ = {t}" for t in THETAS)], body), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    rows = run_tasks(task, CASES, args.workers)
    save("r30_phase_game", "R30: exact worst cases of phase TOM on small graphs", report(rows), rows, started)


if __name__ == "__main__":
    main()
