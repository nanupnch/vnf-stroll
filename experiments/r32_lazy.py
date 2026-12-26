"""R32: the lazy rule has no constant ratio, and phase TOM as its guard restores one.

1. Exact worst cases (``vnfstroll.game``) of the lazy rule (``online.Lazy``) and of always following the
   last interval's Eq. 1 optimum (tolerance 0), against traffic that enters and leaves at any one node of a
   small graph. The worst cycle, repeated for about 800 intervals, is replayed against the lazy rule, phase
   TOM and the lazy rule guarded by phase TOM.
2. A decoy for every n, the lower bound of ``bounds.py``: three groups of n nodes, 1 apart inside a group
   and 1000 between groups. The traffic stays in the first group until the lazy chain, in another one, is
   about to come, then spends one interval in the third group, so that is where the chain goes.
3. A variant that sums its loss and moves to the best placement for all the traffic since its last move
   (``LazySum``), against a stockpile: k intervals at its own node, then traffic at another node.
4. Measured: the lazy rule guarded by phase TOM (Theorem 3 (ii), eps = 1) and by phase TOM with moves
   weighed, on R25's grid and WAN (n = 3, uniform and NFV profiles, epochs split into s intervals). R29 has
   both guards on the backbones.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import time

import numpy as np

from experiments.common import RESULTS, guard_summary, md_table, policy_table, run_tasks, save, write_csv
from experiments.games import small_graph
from experiments.measured import guarded
from experiments.scenarios import BEST_FIXED, fixed_rows, measure, profile, weighted_run, weighted_traffic
from vnfstroll.bounds import groups, tune_pi, weighted_theta
from vnfstroll.exact import offline_optimum
from vnfstroll.game import LazyAutomaton, build_game, build_policy_game, policy_ratio, witness
from vnfstroll.instance import ChainInstance
from vnfstroll.online import Lazy, NeverMove, PhaseTom, Policy, best_placement, chain_cost, move_cost, run as play

EXACT = [(name, 1, x) for name in ("path3", "star3") for x in (1.0, 2.0, 3.0, 4.0, 8.0, 16.0)]
EXACT += [("path5", 1, x) for x in (1.0, 2.0, 3.0, 4.0, 8.0)]
EXACT += [("path4", 2, x) for x in (1.0, 2.0, 4.0, 8.0)] + [("cycle6", 2, x) for x in (1.0, 2.0, 4.0)]
MAX_PRODUCT = 300_000
POLICIES = ("never move", "lazy", "phase TOM", "phase TOM, moves weighed", "guarded lazy",
            "guarded lazy, moves weighed")


class LazySum(Policy):
    """Rent or buy against the best fixed placement for all the traffic since the last move."""
    name = "lazy, summed"

    def __init__(self, start, mu, D, n):
        super().__init__(start, mu, D, n)
        self._reset()

    def _reset(self):
        m = len(self.D)
        self.A, self.B, self.R = np.zeros(m), np.zeros(m), 0.0

    def observe(self, inst):
        self.A, self.B, self.R = self.A + inst.A, self.B + inst.B, self.R + inst.hop_rates
        y = best_placement(self.A, self.B, self.R, self.D, self.n, self.cur)
        lost = chain_cost(self.A, self.B, self.R, self.D, self.cur) - chain_cost(self.A, self.B, self.R, self.D, y)
        price = move_cost(self.mu, self.D, self.cur, y)
        if y != self.cur and lost >= price - 1e-9 * max(1.0, price):
            self.cur = y
            self._reset()


def traffic_at(D, node: int, n: int) -> ChainInstance:
    """An interval whose traffic, of rate 1, enters and leaves at one node."""
    return ChainInstance(D=D, A=D[node], B=D[node], total_rate=1.0, n=n, candidates=np.arange(len(D)))


def ratios(D, nodes, n: int, mu: float, start, policies) -> list[float]:
    """Every policy's cost over the exact optimum on traffic at the given nodes, one per interval."""
    intervals = [traffic_at(D, v, n) for v in nodes]
    opt = offline_optimum(intervals, start, mu)[0]
    return [round(sum(play(policy, intervals)[1:]) / opt, 3) for policy in policies]


def trio(start, mu, D, n):
    """The lazy rule, phase TOM and the lazy rule guarded by phase TOM."""
    return (Lazy(start, mu, D, n), PhaseTom(start, mu, D, n),
            guarded(Lazy(start, mu, D, n), PhaseTom(start, mu, D, n), POLICIES[4]))


def exact_task(name, n, n_rho):
    (D, requests), mu, start = small_graph(name), n_rho / n, tuple(range(n))
    game = build_game(D, n, mu, requests, start=start, scale=4, max_states=60_000)
    row = dict(graph=name, n=n, n_rho=n_rho, follow_last="", lazy="", cycle="", replay_lazy="", replay_phase_tom="",
               replay_guarded="")
    for tolerance, key in ((0.0, "follow_last"), (1.0, "lazy")):
        try:
            pg = build_policy_game(game, LazyAutomaton(D, n, mu, requests, tolerance), max_states=MAX_PRODUCT)
        except RuntimeError:
            continue
        ratio, cycle = policy_ratio(pg)
        row[key] = round(ratio, 4)
    if row["lazy"] != "":
        row["cycle"] = " ".join(f"{v}x{len(list(part))}" for v, part in itertools.groupby(r for _, r in cycle))
        nodes = witness(pg, cycle, -(-800 // len(cycle)))
        row.update(zip(("replay_lazy", "replay_phase_tom", "replay_guarded"),
                       ratios(D, nodes, n, mu, start, trio(start, mu, D, n))))
    return [row]


def decoy(D, n: int, mu: float, start, rounds: int = 200) -> list[int]:
    """The nodes of the decoy's traffic against the lazy rule that starts in the second group."""
    lazy, nodes = Lazy(start, mu, D, n), []
    while rounds:
        probe = copy.deepcopy(lazy)
        probe.observe(traffic_at(D, 0, n))
        comes = probe.cur != lazy.cur
        nodes.append((3 - lazy.cur[0] // n) * n if comes else 0)
        lazy.observe(traffic_at(D, nodes[-1], n))
        rounds -= comes
    return nodes


def decoy_task(n, n_rho):
    D, mu, start = groups(3, n, 1000.0), n_rho / n, tuple(range(n, 2 * n))
    values = ratios(D, decoy(D, n, mu, start), n, mu, start, trio(start, mu, D, n))
    return [dict(zip(("n", "n_rho", "lazy", "phase_tom", "guarded"), (n, n_rho, *values)))]


def stockpile_task(k, mu=4.0):
    """Two nodes: k intervals at the chain's node, then k + 4 mu at the other one."""
    D, start = small_graph("path2")[0], (0,)
    policies = (LazySum(start, mu, D, 1), Lazy(start, mu, D, 1), PhaseTom(start, mu, D, 1))
    return [dict(zip(("k", "lazy_summed", "lazy", "phase_tom"),
                     (k, *ratios(D, [0] * k + [1] * int(k + 4 * mu), 1, mu, start, policies))))]


def measured_task(network, seed, n_epochs, rhos, splits):
    rows = []
    for g, dist, flows, process in weighted_traffic(network, seed, n_epochs):
        for name in ("uniform", "NFV"):
            w, nu = profile(name)
            run = weighted_run(g, dist, flows, w, dict(network=network, process=process, seed=seed, profile=name))
            start, D, n = run.start, run.D, run.n
            for rho in rhos:
                mu = rho * run.lam * nu
                theta = weighted_theta(1.0, tune_pi(w, mu, 1.0)["K"])
                opt, _ = run.optimum(mu)

                def make(s):
                    def phase(weigh=False):
                        return PhaseTom(start, mu, D, n, 1.0, weigh_moves=weigh, theta=theta)
                    pols = [NeverMove(start, mu, D, n), Lazy(start, mu, D, n), phase(), phase(True)]
                    for policy, label in zip(pols, POLICIES):
                        policy.name = label
                    return pols + [guarded(Lazy(start, mu, D, n), phase(), POLICIES[4]),
                                   guarded(Lazy(start, mu, D, n), phase(True), POLICIES[5])]
                rows += fixed_rows(run, mu, opt, splits, rho=rho) + measure(run, opt, make, splits, rho=rho)
    return rows


def report(exact, decoys, stock, rows) -> str:
    return "\n".join([
        "## Exact worst cases (traffic at any one node)", "",
        "Exact ratios. `cycle`: the lazy rule's worst cycle as node x intervals; `replay`: the cycle repeated for "
        "about 800 intervals, cost over the exact optimum.", "",
        md_table(["graph", "n", "nρ", "always follow the last interval's optimum", "lazy", "cycle", "replay: lazy",
                  "replay: phase TOM", "replay: guarded lazy"],
                 [[r["graph"], r["n"], f"{r['n_rho']:g}",
                   *(f"{r[k]:.3f}" if r[k] != "" else "" for k in ("follow_last", "lazy")),
                   r["cycle"], r["replay_lazy"], r["replay_phase_tom"], r["replay_guarded"]] for r in exact]), "",
        "## The decoy for every n (three groups, 1000 apart)", "",
        "Cost over the exact optimum on the traffic that fools the lazy rule 200 times. The first round, in which the "
        "chain starts away from the optimum's group, is included.", "",
        md_table(["n", "nρ", "lazy", "phase TOM", "guarded lazy"],
                 [[r["n"], f"{r['n_rho']:g}", r["lazy"], r["phase_tom"], r["guarded"]] for r in decoys]), "",
        "## The stockpile against the variant that sums its loss (two nodes, nρ = 4)", "",
        "k intervals at the chain's node, then k + 16 at the other one; cost over the exact optimum.", "",
        md_table(["k", "lazy, summed", "lazy", "phase TOM"],
                 [[r["k"], r["lazy_summed"], r["lazy"], r["phase_tom"]] for r in stock]), "",
        "## Measured: % above the exact offline optimum, mean (worst)", "",
        policy_table(rows, ("network", "profile", "rho"), (BEST_FIXED, *POLICIES)), "", guard_summary(rows)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    exact = run_tasks(exact_task, EXACT, args.workers)
    decoys = run_tasks(decoy_task, [(n, x) for n in (1, 2, 3) for x in (4.0, 8.0, 16.0, 32.0)], args.workers)
    stock = run_tasks(stockpile_task, [(k,) for k in (0, 16, 64, 256)], args.workers)
    rows = run_tasks(measured_task, [(net, seed, args.epochs, (0.3, 3.0), (1, 16)) for net in ("grid", "wan")
                                     for seed in range(args.seeds)], args.workers)
    write_csv(RESULTS / "r32_lazy_exact.csv", exact)
    write_csv(RESULTS / "r32_lazy_decoy.csv", decoys)
    save("r32_lazy", "R32: the lazy rule's worst case and its guard",
         report(exact, decoys, stock, rows), rows, started, **{
        "measured": f"8 x 8 grid and 59-node WAN, n = 3, {args.seeds} seeds, {args.epochs} epochs, rho = 0.3, 3, s = "
                    "1, 16"})


if __name__ == "__main__":
    main()
