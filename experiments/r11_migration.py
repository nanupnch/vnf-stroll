"""R11: migration over many epochs, against the cost of moving.

Eq. 8 adds a one-off migration cost (mu per hop a VNF moves) to a communication cost per unit of time,
so what a move is worth depends on how long the new traffic lasts. Here time is explicit: the traffic
is constant within an epoch, an epoch's communication cost is its Eq. 1 cost, and the moving cost is
set by rho = mu / Lambda, the cost of moving one VNF one hop relative to carrying all of the traffic
over one hop for one epoch.

The traffic is a fixed set of 1000 VM pairs on an unweighted k = 8 fat-tree with a busy pod (a share q
of the traffic has its source there) that changes from epoch to epoch: in turn through the pods
(cyclic), staying with probability 0.9 (sticky), or drawn at random every epoch (random).

Policies, all starting from the placement that is optimal for the long-run mean traffic:
- never move;
- TOM, traffic known: the exact TOM optimum for the epoch's own traffic (Eq. 8 as posed, epoch by epoch);
- mPareto, traffic known: the paper's Algo. 5 towards the epoch's TOP optimum;
- TOM, last epoch: the exact TOM optimum for the previous epoch's traffic (the traffic of the coming
  epoch is not known yet);
- TOM, forecast: the exact TOM optimum for the expected traffic of the coming epoch, given the last
  busy pod and how the busy pod moves (the next pod in turn; the same pod with probability 0.9; any pod);
- lazy: stay until the cost lost since the last move, against each epoch's own optimum, reaches the
  cost of moving to the previous epoch's optimum; then move there (rent or buy);
- hindsight: the best sequence over the placements {optimum for the mean, optimum for each busy pod},
  with the whole future known (a dynamic program over epochs).
The free bound re-places the chain optimally every epoch at no cost; no policy can do better.
Every TOM and TOP instance is solved exactly by branch and bound.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import RESULTS, md_table, metadata, write_csv, write_report
from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.exact import solve_bnb
from vnfstroll.heuristics import mpareto
from vnfstroll.workload import hot_pod_rates

POLICIES = ("never move", "TOM, traffic known", "mPareto, traffic known", "TOM, last epoch", "TOM, forecast", "lazy", "hindsight",
            "free bound")
PROCESSES = ("cyclic", "sticky", "random")


def forecast(process: str, last: int, k: int) -> np.ndarray:
    """Probability of each pod being the busy one in the coming epoch, given the last busy pod."""
    if process == "cyclic":
        return np.eye(k)[(last + 1) % k]
    if process == "random":
        return np.full(k, 1.0 / k)
    w = np.full(k, 0.1 / (k - 1))
    w[last] = 0.9
    return w


def pod_sequence(process: str, epochs: int, k: int, rng) -> list[int]:
    if process == "cyclic":
        return [e % k for e in range(epochs)]
    if process == "random":
        return rng.integers(0, k, epochs).tolist()
    seq = [int(rng.integers(k))]
    while len(seq) < epochs:
        seq.append(seq[-1] if rng.random() < 0.9 else int((seq[-1] + rng.integers(1, k)) % k))
    return seq


class World:
    """The traffic states (one per busy pod, and the mean), their optima and the cost of any placement."""

    def __init__(self, ft, flows, n, q, dist):
        self.ft, self.n, self.dist = ft, n, dist
        self.D = dist[:, : ft.num_switches]
        self.state = [flows.with_rates(hot_pod_rates(ft, flows, pod, q)) for pod in range(ft.k)]
        self.mean = flows.with_rates(np.mean([s.rate for s in self.state], axis=0))
        self.inst = [chain_instance(ft, s, n, dist) for s in self.state]
        self.best = [solve_bnb(inst).placement for inst in self.inst]
        self.start = solve_bnb(chain_instance(ft, self.mean, n, dist)).placement
        self._tom = {}

    def cost(self, pod: int, placement) -> float:
        return self.inst[pod].cost(self.inst[pod].index_of(placement))

    def hops(self, a, b) -> float:
        return float(sum(self.D[x, y] for x, y in zip(a, b)))

    def tom(self, pod: int, current, mu: float):
        """Exact TOM optimum for the traffic of ``pod`` from ``current``."""
        key = (pod, tuple(current), mu)
        if key not in self._tom:
            inst = chain_instance(self.ft, self.state[pod], self.n, self.dist)
            inst.node_cost = mu * inst.D[inst.index_of(current), :]
            self._tom[key] = solve_bnb(inst).placement
        return self._tom[key]

    def tom_expected(self, weights: np.ndarray, current, mu: float):
        """Exact TOM optimum for the mixture of the pods' traffic with the given weights."""
        key = (tuple(np.round(weights, 12)), tuple(current), mu)
        if key not in self._tom:
            rate = sum(w * s.rate for w, s in zip(weights, self.state))
            inst = chain_instance(self.ft, self.state[0].with_rates(rate), self.n, self.dist)
            inst.node_cost = mu * inst.D[inst.index_of(current), :]
            self._tom[key] = solve_bnb(inst).placement
        return self._tom[key]

    def frontier(self, pod: int, current, mu: float):
        inst = chain_instance(self.ft, self.state[pod], self.n, self.dist)
        inst.node_cost = mu * inst.D[inst.index_of(current), :]
        return mpareto(self.ft, inst, current, self.best[pod]).placement


def simulate(world: World, seq: list[int], mu: float, process: str) -> dict:
    """Total cost (communication + migration) and hops moved of every policy over the epochs."""
    out = {}

    def run(decide):
        p, total, moved = world.start, 0.0, 0.0
        for e, pod in enumerate(seq):
            new = decide(e, pod, p)
            step = world.hops(p, new)
            total += mu * step + world.cost(pod, new)
            moved += step
            p = new
        return total, moved

    out["never move"] = run(lambda e, pod, p: p)
    out["TOM, traffic known"] = run(lambda e, pod, p: world.tom(pod, p, mu))
    out["mPareto, traffic known"] = run(lambda e, pod, p: world.frontier(pod, p, mu))
    out["TOM, last epoch"] = run(lambda e, pod, p: p if e == 0 else world.tom(seq[e - 1], p, mu))
    k = world.ft.k
    out["TOM, forecast"] = run(lambda e, pod, p: p if e == 0 else world.tom_expected(forecast(process, seq[e - 1], k), p, mu))

    lost = 0.0

    def lazy(e, pod, p):
        nonlocal lost
        if e == 0:
            return p
        last = seq[e - 1]
        lost += world.cost(last, p) - world.cost(last, world.best[last])
        target = world.best[last]
        if lost >= mu * world.hops(p, target) and tuple(target) != tuple(p):
            lost = 0.0
            return target
        return p

    out["lazy"] = run(lazy)

    cands = [world.start] + world.best
    move = np.array([[world.hops(a, b) for b in cands] for a in cands])
    value = mu * move[0] + np.array([world.cost(seq[0], c) for c in cands])
    hops = move[0].copy()
    for pod in seq[1:]:
        through = value[:, None] + mu * move
        arg = through.argmin(axis=0)
        value = through[arg, np.arange(len(cands))] + np.array([world.cost(pod, c) for c in cands])
        hops = hops[arg] + move[arg, np.arange(len(cands))]
    j = int(np.argmin(value))
    out["hindsight"] = (float(value[j]), float(hops[j]))
    out["free bound"] = (sum(world.cost(pod, world.best[pod]) for pod in seq), float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--flows", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--q", type=float, default=0.7)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.002, 0.02, 0.1, 0.3, 1.0, 3.0])
    args = ap.parse_args()
    started = time.perf_counter()
    ft = FatTree(args.k)
    dist = ft.distances(ft.candidates)
    rows = []
    for seed in range(args.seeds):
        flows = paper_workload(ft, args.flows, np.random.default_rng([seed, args.flows, 11]))
        for n in args.n:
            world = World(ft, flows, n, args.q, dist)
            lam = float(np.mean([s.total_rate for s in world.state]))
            for process in PROCESSES:
                seq = pod_sequence(process, args.epochs, ft.k, np.random.default_rng([seed, 11, PROCESSES.index(process)]))
                volume = sum(world.state[pod].total_rate for pod in seq)
                for rho in args.rho:
                    for policy, (cost, moved) in simulate(world, seq, rho * lam, process).items():
                        rows.append(dict(process=process, n=n, seed=seed, rho=rho, policy=policy,
                                         cost_per_unit=round(cost / volume, 6),
                                         hops_per_epoch="" if np.isnan(moved) else round(moved / args.epochs, 4),
                                         mean_rate=round(lam, 3)))
        print(f"workload {seed} done", flush=True)
    write_csv(RESULTS / "r11_migration.csv", rows)
    meta = metadata(**{
        "fat-tree": f"k = {args.k}, unweighted, {args.flows} VM pairs, busy-pod share q = {args.q}",
        "epochs": f"{args.epochs} per run, {args.seeds} workloads",
        "wall time": f"{time.perf_counter() - started:.0f} s",
    })
    write_report(RESULTS / "r11_migration.md", "R11: migration over many epochs, against the cost of moving", meta, report(rows, args))
    print("wrote results/r11_migration.*")


def avg(rows, key="cost_per_unit", **where):
    sel = [r[key] for r in rows if all(r[k] == v for k, v in where.items()) and r[key] != ""]
    return float(np.mean(sel)) if sel else float("nan")


def above(rows, policy, **where):
    """Mean % above the hindsight policy, per run."""
    ref = {(r["seed"],): r["cost_per_unit"] for r in rows if r["policy"] == "hindsight" and all(r[k] == v for k, v in where.items())}
    sel = [100 * (r["cost_per_unit"] / ref[(r["seed"],)] - 1) for r in rows
           if r["policy"] == policy and all(r[k] == v for k, v in where.items())]
    return float(np.mean(sel))


def report(rows, args) -> str:
    lam = avg(rows, "mean_rate")
    out = [
        "ρ = μ / Λ is the cost of moving one VNF one hop, relative to carrying all of the traffic over one",
        "hop for one epoch. Costs are totals over the epochs, communication plus migration, shown as % above",
        "the hindsight policy (which knows the whole future but uses only nine placements: the optimum for the",
        "mean traffic and the optimum for each busy pod). The free bound is below every policy.",
        f"With the rates of this workload (Λ = {lam:.3g} per epoch), the paper's μ = 10⁴ and 10⁵ are",
        f"ρ = {1e4 / lam:.4f} and {1e5 / lam:.3f}.",
        "",
        "## Findings",
        "",
        *findings(rows, args),
    ]
    for process in PROCESSES:
        for n in args.n:
            out += ["", f"## Busy pod: {process}; n = {n}", "", "Cost, % above hindsight (hops moved per epoch):", ""]
            body = []
            for policy in POLICIES:
                line = [policy]
                for rho in args.rho:
                    w = dict(process=process, n=n, rho=rho)
                    moved = avg(rows, "hops_per_epoch", policy=policy, **w)
                    cell = f"{above(rows, policy, **w):+.1f}"
                    line.append(cell if np.isnan(moved) else f"{cell} ({moved:.1f})")
                body.append(line)
            out.append(md_table(["policy"] + [f"ρ = {rho:g}" for rho in args.rho], body))
            out.append("")
            out.append("Hindsight's own cost per unit of traffic: " + ", ".join(
                f"{avg(rows, policy='hindsight', process=process, n=n, rho=rho):.3f}" for rho in args.rho) + ".")
    return "\n".join(out)


def findings(rows, args) -> list[str]:
    low, high = min(args.rho), max(args.rho)
    n0 = args.n[0]
    out = []
    cheap = [f"{p}: exact TOM {above(rows, 'TOM, traffic known', process=p, n=n0, rho=low):+.1f}%, mPareto "
             f"{above(rows, 'mPareto, traffic known', process=p, n=n0, rho=low):+.1f}%, never moving "
             f"{above(rows, 'never move', process=p, n=n0, rho=low):+.1f}%" for p in PROCESSES]
    out.append(f"- **When moving is nearly free (ρ = {low:g}, the range of the paper's μ).** Above hindsight at n = {n0}: "
               + "; ".join(cheap) + ".")
    gap, where = max((above(rows, "TOM, traffic known", process=p, n=n0, rho=rho), (p, rho)) for p in PROCESSES for rho in args.rho)
    out.append(f"- **The length of an epoch matters.** Eq. 8 weighs the cost of a move against the saving of one epoch. Even with "
               f"the epoch's traffic known, TOM ends up to {gap:+.1f}% above hindsight ({where[0]} pod, ρ = {where[1]:g}): it moves "
               f"{avg(rows, 'hops_per_epoch', policy='TOM, traffic known', process=where[0], n=n0, rho=where[1]):.1f} hops per epoch "
               f"where hindsight moves {avg(rows, 'hops_per_epoch', policy='hindsight', process=where[0], n=n0, rho=where[1]):.1f}.")
    worse = []
    for p in PROCESSES:
        for rho in args.rho:
            a, b = above(rows, "TOM, last epoch", process=p, n=n0, rho=rho), above(rows, "never move", process=p, n=n0, rho=rho)
            if a > b + 1e-9:
                worse.append(f"{p} at ρ = {rho:g} ({a:+.1f}% against {b:+.1f}%)")
    out.append("- **Not knowing the coming epoch changes the picture.** Solving TOM for the previous epoch's traffic is worse than "
               "never moving for " + ("; ".join(worse) if worse else "no case tried") + ".")
    fc = [f"{p}: {above(rows, 'TOM, forecast', process=p, n=n0, rho=low):+.1f}% with the forecast, "
          f"{above(rows, 'TOM, last epoch', process=p, n=n0, rho=low):+.1f}% with the last epoch" for p in PROCESSES]
    out.append(f"- **What a forecast is worth (ρ = {low:g}).** Solving TOM for the expected traffic of the coming epoch instead of "
               "the last epoch's: " + "; ".join(fc) + ".")
    stay = {p: next((rho for rho in args.rho
                     if above(rows, "never move", process=p, n=n0, rho=rho) <= min(
                         above(rows, q, process=p, n=n0, rho=rho) for q in ("TOM, last epoch", "TOM, forecast", "lazy")) + 1e-9), None)
            for p in PROCESSES}
    out.append("- **Where moving stops paying.** Without knowledge of the coming epoch, never moving is the best of the "
               "policies from " + "; ".join(f"ρ = {v:g} ({p})" if v is not None else f"no ρ tried ({p})" for p, v in stay.items())
               + f". At ρ = {high:g} hindsight moves {avg(rows, 'hops_per_epoch', policy='hindsight', process='sticky', n=n0, rho=high):.2f} "
               "hops per epoch on the sticky pod.")
    lazy = [f"{p}: {above(rows, 'lazy', process=p, n=n0, rho=rho):+.1f}% (TOM on the last epoch {above(rows, 'TOM, last epoch', process=p, n=n0, rho=rho):+.1f}%)"
            for p in PROCESSES for rho in args.rho if rho == 0.1]
    if lazy:
        out.append("- **Waiting before moving.** The lazy rule at ρ = 0.1: " + "; ".join(lazy) + ".")
    return out


if __name__ == "__main__":
    main()
