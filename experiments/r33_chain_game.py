"""R33: exact worst cases of phase TOM, the work function algorithm and the lazy rule on longer graphs.

R30 covers small graphs with traffic at any node. Here a few request types (``experiments.games.family``),
so that longer graphs fit: traffic at the two ends of a path of m nodes (n = 1, 2, 3), the ends plus the
orientation flips (n = 2), and traffic at four (n = 2, 3) or at three nodes (n = 2) of a cycle. For each
case: the best ratio any deterministic policy guarantees (R26's game), phase TOM's exact ratio for phases of
theta = n rho / 2, n rho and 2 n rho intervals (beta = 1/2, 1, 2), phase TOM with moves weighed at beta = 1,
the work function algorithm (``WfaAutomaton``, alpha = 1) and the lazy rule.
"""

from __future__ import annotations

import argparse
import time

from experiments.common import md_table, run_tasks, save
from experiments.games import family
from vnfstroll.game import (LazyAutomaton, PhaseAutomaton, WfaAutomaton, best_ratio, build_game, build_policy_game,
                            policy_ratio)

MAX_PRODUCT = 300_000
BEST_BUDGET = 250_000   # (work functions) x (placements) of the game in which the algorithm also chooses
POLICIES = ("beta 1/2", "beta 1", "beta 2", "moves weighed", "WFA", "lazy")
SIZES = (("ends", 1, (8, 16)), ("ends", 2, (8, 12, 16)), ("ends", 3, (8, 12)), ("ends + flips", 2, (8, 12)),
         ("quarters", 2, (8, 12)), ("quarters", 3, (8,)), ("thirds", 2, (12, 24, 48)))


def task(name, n, m, n_rho):
    D, requests = family(name, m)
    mu = n_rho / n
    row = dict(family=name, n=n, m=m, n_rho=n_rho, work_functions="", best="", **{p: "" for p in POLICIES})
    try:
        game = build_game(D, n, mu, requests, scale=12, max_states=40_000)
    except RuntimeError:                              # too many work functions: leave the case blank
        return [row]
    row["work_functions"] = game.states
    if game.states * len(game.X) <= BEST_BUDGET:
        row["best"] = round(best_ratio(game), 3)
    automata = (PhaseAutomaton(D, n, mu, requests, n_rho / 2), PhaseAutomaton(D, n, mu, requests, n_rho),
                PhaseAutomaton(D, n, mu, requests, 2 * n_rho),
                PhaseAutomaton(D, n, mu, requests, n_rho, weigh_moves=True),
                WfaAutomaton(game), LazyAutomaton(D, n, mu, requests))
    for policy, automaton in zip(POLICIES, automata):
        try:
            row[policy] = round(policy_ratio(build_policy_game(game, automaton, max_states=MAX_PRODUCT))[0], 4)
        except RuntimeError:
            continue
    return [row]


def report(rows) -> str:
    body = [[r["family"], r["n"], r["m"], f"{r['n_rho']:g}"]
            + [f"{r[c]:.2f}" if r[c] != "" else "" for c in ("best", *POLICIES)]
            for r in rows]
    return "\n".join([
        "Exact ratios against each adversary. `best`: the best ratio of any deterministic policy (certified to 0.001); "
        "phase TOM for β = 1/2, 1 and 2; moves weighed at β = 1; the work function algorithm (WFA); the lazy rule. A "
        f"blank: more than {MAX_PRODUCT:,} product states (for `best`, more than {BEST_BUDGET:,} pairs of a work "
        "function and a placement; for the whole row, more than 40,000 work functions).", "",
        md_table(["adversary", "n", "m", "nρ", "best",
                  *(f"phase TOM, {p}" if p.startswith("beta") else p for p in POLICIES)], body)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = [(name, n, m, n_rho) for name, n, sizes in SIZES for m in sizes for n_rho in (2.0, 4.0)]
    rows = run_tasks(task, jobs, args.workers)
    save("r33_chain_game", "R33: exact worst cases on longer graphs", report(rows), rows, started)


if __name__ == "__main__":
    main()
