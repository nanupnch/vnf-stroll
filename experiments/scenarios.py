"""Networks, traffic, chain profiles and run setups shared by the experiments.

- The k = 8 fat-tree with a busy pod (R11): ``World``, ``pod_sequence``, ``fat_tree_run``.
- The 8 x 8 grid with drifting or jumping hotspots (R14): ``grid``, ``grid_epochs``, ``grid_run``.
- The 59-node WAN with regional demand (R23): ``wan_graph``, ``wan_epochs``, ``wan_run``.
- Chains whose functions change the traffic volume (R25): ``PROFILES``, ``normalized``, ``profile``,
  ``weighted_traffic``, ``weighted_run``.
- Theorem 1's two groups of nodes far apart, with its adversary (R18): ``adversary_rows``.

A ``Run`` is one sequence of epochs with its start placement. ``Run.optimum`` solves it exactly and
re-costs the optimal sequence from the raw link list with the independent ``Checker``; ``Run.intervals``
splits every epoch into s decision intervals. Traffic is constant within an epoch, so the optimum over
the epochs is also the optimum over the intervals. ``measure`` runs policies on the intervals, and
``fixed_rows`` gives the reference that moves at most once, before the first interval, but knows the whole
run beforehand.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from experiments.common import md_table
from vnfstroll import Checker, FatTree, Flows, Graph, chain_instance, paper_workload, weighted_instance
from vnfstroll.bounds import against_two_groups, lower_bound_ratio, two_groups
from vnfstroll.exact import offline_optimum, offline_optimum_pruned, placement_table, solve_bnb
from vnfstroll.heuristics import mpareto
from vnfstroll.instance import ChainInstance
from vnfstroll.online import Guarded, best_placement, chain_cost, move_cost, run as play
from vnfstroll.workload import hot_pod_rates

PROCESSES = ("cyclic", "sticky", "random")     # how the fat-tree's busy pod moves
GRID_PROCESSES = ("drift", "jump")             # how the grid's hotspots move
BEST_FIXED = "best fixed placement"


def split(inst: ChainInstance, s: int) -> ChainInstance:
    """One decision interval of an epoch split into s."""
    return replace(inst, A=inst.A / s, B=inst.B / s, total_rate=inst.total_rate / s)


def first_optimum(inst: ChainInstance) -> tuple[int, ...]:
    """The best placement for one instance, as candidate indices (the first one in index order)."""
    table = placement_table(inst)
    return tuple(int(v) for v in np.unravel_index(int(np.argmin(table)), table.shape))


def busy_start(epochs: list[ChainInstance]) -> tuple[int, ...]:
    """The best placement for the first epoch that has traffic."""
    return first_optimum(next((e for e in epochs if e.total_rate > 1e-9), epochs[0]))


def recost(checker: Checker, flows: list[Flows], candidates, path, start, mu, weights=None) -> float:
    """Total cost of a sequence of placements (candidate indices) according to the independent checker."""
    nodes = [[int(candidates[v]) for v in p] for p in [start, *path]]
    return sum(checker.cost(f, p, previous=q, mu=mu, weights=weights) for f, q, p in zip(flows, nodes, nodes[1:]))


@dataclass
class Run:
    graph: Graph
    flows: list[Flows]              # the traffic of every epoch
    epochs: list[ChainInstance]
    start: tuple[int, ...]          # placement before the first epoch, as candidate indices
    base: dict                      # the columns that identify the run
    seq: list[int] | None = None    # fat-tree: the busy pod of every epoch
    world: "World | None" = None    # fat-tree: the pods' traffic states
    _checker: Checker | None = field(default=None, repr=False)

    @property
    def n(self) -> int:
        return self.epochs[0].n

    @property
    def D(self) -> np.ndarray:
        return self.epochs[0].D

    @property
    def lam(self) -> float:
        """Mean traffic per epoch, so that mu = rho * lam (on the fat-tree, the mean over the pods' states)."""
        source = self.flows if self.world is None else self.world.state
        return float(np.mean([f.total_rate for f in source]))

    @property
    def floor(self) -> float:
        """A cost that every placement pays: at least one link per hop of the chain and, on the fat-tree, one
        link from every host to its switch."""
        host_links = 0 if self.world is None else 2
        return float(sum(np.broadcast_to(e.hop_rates, (e.n - 1,)).sum() + host_links * e.total_rate
                         for e in self.epochs))

    def intervals(self, s: int) -> list[ChainInstance]:
        pieces = {id(e): split(e, s) for e in self.epochs}
        return [pieces[id(e)] for e in self.epochs for _ in range(s)]

    def optimum(self, mu) -> tuple[float, list[tuple[int, ...]]]:
        """The exact offline optimum and a sequence that attains it, re-costed by the checker."""
        dense = len(self.D) ** self.n <= 10 ** 6                        # the table over all placements is small
        opt, path = (offline_optimum if dense else offline_optimum_pruned)(self.epochs, self.start, mu)[:2]
        if self._checker is None:
            self._checker = Checker(self.graph)
        inst = self.epochs[0]
        again = recost(self._checker, self.flows, inst.candidates, path, self.start, mu, inst.weights)
        if abs(again - opt) > 1e-7 * max(1.0, abs(opt)):
            raise AssertionError(f"the checker gives {again}, the solver {opt}")
        return opt, path

    def wrong_epoch(self, e: int, rng) -> ChainInstance:
        """A wrong forecast of epoch e: another busy pod on the fat-tree, another epoch's traffic elsewhere."""
        if self.world is not None:
            k = self.world.ft.k
            return self.world.inst[(self.seq[e] + int(rng.integers(1, k))) % k]
        T = len(self.epochs)
        return self.epochs[(e + int(rng.integers(1, T))) % T]

    def moved(self, path) -> float:
        """Total distance that the functions move along a sequence of placements from the start."""
        P = np.asarray([self.start, *path], dtype=np.int64)
        return float(self.D[P[:-1], P[1:]].sum())


def move_share(run: Run, mu, opt: float, path) -> float:
    """The share (%) of the optimum's cost that it spends on moving."""
    return round(100.0 * sum(move_cost(mu, run.D, a, b) for a, b in zip([run.start, *path], path)) / opt, 2)


def excess_pct(cost: float, opt: float, floor: float) -> float:
    """% above the optimum after subtracting ``floor`` from both."""
    return 100.0 * ((cost - floor) / (opt - floor) - 1.0) if opt > floor + 1e-12 else 0.0


def best_fixed(run: Run, mu) -> tuple[tuple[int, ...], float]:
    """The single placement that serves the whole run at the least cost, the move there from the start
    included, and that cost. Finding it takes the traffic of the whole run."""
    total = (sum(e.A for e in run.epochs), sum(e.B for e in run.epochs),
             sum(np.asarray(e.hop_rates, dtype=float) for e in run.epochs), run.D)
    placement = best_placement(*total, run.n, run.start, mu)
    return placement, chain_cost(*total, placement) + move_cost(mu, run.D, run.start, placement)


def _row(run: Run, opt: float, s: int, policy: str, cost: float, path, columns: dict, switches="", on_first="") -> dict:
    return dict(run.base, **columns, s=s, policy=policy, above=round(100.0 * (cost / opt - 1.0), 4),
                above_floor=round(excess_pct(cost, opt, run.floor), 4),
                hops_per_epoch=round(run.moved(path) / len(run.epochs), 4), switches=switches, on_first=on_first)


def fixed_rows(run: Run, mu, opt: float, splits, **columns) -> list[dict]:
    """``best_fixed`` as a row of ``measure`` for each s (its cost does not depend on s)."""
    placement, cost = best_fixed(run, mu)
    return [_row(run, opt, s, BEST_FIXED, cost, [placement], columns) for s in splits]


def measure(run: Run, opt: float, make, splits, **columns) -> list[dict]:
    """The policies that ``make(s)`` returns, on the run's epochs split into s decision intervals, for each s.
    One row per policy: its cost in % above ``opt``, in total (``above``) and after subtracting the run's
    ``floor`` from both (``above_floor``), and the distance its functions move per epoch; for a guard, how
    often it switched and the share of intervals on which it followed its first policy."""
    rows = []
    for s in splits:
        intervals = run.intervals(s)
        for policy in make(s):
            path, serve, move = play(policy, intervals)
            guard = ((policy.switches, round(1.0 - float(np.mean(policy.followed)), 4))
                     if isinstance(policy, Guarded) else ())
            rows.append(_row(run, opt, s, policy.name, serve + move, path, columns, *guard))
    return rows


# The fat-tree with a busy pod (R11).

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


@lru_cache(maxsize=4)
def fat_tree_world(seed: int, n: int) -> World:
    """R11's workload ``seed``: 1000 VM pairs on the unweighted k = 8 fat-tree, busy-pod share 0.7."""
    ft = FatTree(8)
    flows = paper_workload(ft, 1000, np.random.default_rng([seed, 1000, 11]))
    return World(ft, flows, n, 0.7, ft.distances(ft.candidates))


def fat_tree_run(seed: int, process: str, n: int = 3, n_epochs: int = 48) -> Run:
    """The chain starts at the optimum for the mean traffic over the pods' states."""
    world = fat_tree_world(seed, n)
    seq = pod_sequence(process, n_epochs, world.ft.k, np.random.default_rng([seed, 11, PROCESSES.index(process)]))
    return Run(world.ft, [world.state[pod] for pod in seq], [world.inst[pod] for pod in seq],
               tuple(int(v) for v in world.inst[0].index_of(world.start)),
               dict(network="fat-tree", n=n, process=process, seed=seed), seq, world)


# The grid with hotspots (R14).

def grid(side: int) -> Graph:
    links = [(r * side + c, r * side + c + 1) for r in range(side) for c in range(side - 1)]
    links += [(r * side + c, (r + 1) * side + c) for r in range(side - 1) for c in range(side)]
    return Graph(side * side, links)


def grid_epochs(graph: Graph, dist, process: str, epochs: int, pairs: int, rng) -> list[Flows]:
    """Four pairs in five have their source within one link of one hotspot and their destination within
    one link of another; the rest are uniform. Each epoch a hotspot drifts to a random neighbour with
    probability 0.3, or jumps to a random node with probability 0.1."""
    m = graph.num_nodes
    hot = rng.integers(0, m, 2)
    rate = rng.uniform(0.5, 1.5, pairs)
    local = rng.random(pairs) < 0.8
    out = []
    for _ in range(epochs):
        for h in range(2):
            if process == "drift" and rng.random() < 0.3:
                hot[h] = rng.choice(graph.adj[int(hot[h])])
            elif process == "jump" and rng.random() < 0.1:
                hot[h] = rng.integers(0, m)
        near = [np.flatnonzero(dist[int(h)] <= 1) for h in hot]
        src = np.where(local, rng.choice(near[0], pairs), rng.integers(0, m, pairs))
        dst = np.where(local, rng.choice(near[1], pairs), rng.integers(0, m, pairs))
        out.append(Flows(src, dst, rate))
    return out


def grid_run(seed: int, process: str, n: int, n_epochs: int = 48) -> Run:
    """R14's hotspots with 40 VM pairs on the 8 x 8 grid; the chain starts at the first epoch's optimum."""
    g = grid(8)
    dist = g.distances()
    flows = grid_epochs(g, dist, process, n_epochs, 40,
                        np.random.default_rng([seed, n, GRID_PROCESSES.index(process), 14]))
    epochs = [chain_instance(g, f, n, dist) for f in flows]
    return Run(g, flows, epochs, first_optimum(epochs[0]), dict(network="grid", n=n, process=process, seed=seed))


# The wide-area network with regional demand (R23).

def wan_graph() -> Graph:
    """59-node unit-link WAN: six 2x3 metro clusters joined in a ring by 4-hop transit paths plus
    one 6-hop chord between clusters 0 and 3 (diameter 20)."""
    links = []
    for c in range(6):
        b = c * 6
        for r in range(2):
            for col in range(2):
                links.append((b + r * 3 + col, b + r * 3 + col + 1))
        for col in range(3):
            links.append((b + col, b + 3 + col))
    nxt = 36
    for c in range(6):
        u = c * 6 + 2
        v = ((c + 1) % 6) * 6 + 0
        mid = [nxt, nxt + 1, nxt + 2]
        nxt += 3
        links += [(u, mid[0]), (mid[0], mid[1]), (mid[1], mid[2]), (mid[2], v)]
    mid = [nxt + i for i in range(5)]
    nxt += 5
    links += [(0 * 6 + 5, mid[0])] + [(mid[i], mid[i + 1]) for i in range(4)] + [(mid[4], 3 * 6 + 3)]
    return Graph(nxt, links)


def wan_epochs(n_epochs: int, pairs: int, rng) -> list[Flows]:
    """Regionalized demand: 85% of flows stay inside the active metro cluster, 15% uniform over
    all cluster nodes; the active cluster stays with probability 0.85 and jumps otherwise."""
    cluster = int(rng.integers(6))
    out = []
    for _ in range(n_epochs):
        if rng.random() < 0.15:
            cluster = int((cluster + int(rng.integers(1, 6))) % 6)
        local = rng.random(pairs) < 0.85
        src = np.where(local, cluster * 6 + rng.integers(6, size=pairs), rng.integers(36, size=pairs))
        dst = np.where(local, cluster * 6 + rng.integers(6, size=pairs), rng.integers(36, size=pairs))
        out.append(Flows(src, dst, rng.uniform(0.5, 1.5, pairs)))
    return out


def wan_run(seed: int, n: int, n_epochs: int = 48) -> Run:
    """Regional demand with 30 VM pairs; the chain starts at the first epoch's optimum."""
    g = wan_graph()
    dist = g.distances()
    flows = wan_epochs(n_epochs, 30, np.random.default_rng([seed, n, 23]))
    epochs = [chain_instance(g, f, n, dist) for f in flows]
    return Run(g, flows, epochs, first_optimum(epochs[0]), dict(network="wan", n=n, seed=seed))


# Chains whose functions change the traffic volume (R25): w scaled to w_0 + w_n = 2, nu to mean 1.

PROFILES = {   # name: (volume on the entry, the hops and the exit; state per function)
    "uniform": ((1, 1, 1, 1), (1, 1, 1)),
    "NFV": ((1, 0.95, 0.9, 0.9), (1, 3, 1)),
    "transcode": ((1, 1, 0.3, 0.3), (1, 4, 1)),
    "light hop": ((1, 0.2, 1, 1), (1, 1, 1)),
    "retrieval": ((0.4, 16, 4.4, 1.2), (15, 1, 1)),
    "expand-contract": ((1, 4, 4, 1), (1, 2, 1)),
    "wide interior": ((1, 40, 40, 1), (1, 1, 1)),
}


def normalized(w, nu) -> tuple[np.ndarray, np.ndarray]:
    w, nu = np.asarray(w, dtype=float), np.asarray(nu, dtype=float)
    return 2.0 * w / (w[0] + w[-1]), nu * len(nu) / nu.sum()


def profile(name: str) -> tuple[np.ndarray, np.ndarray]:
    return normalized(*PROFILES[name])


def weighted_traffic(network: str, seed: int, n_epochs: int = 48):
    """(graph, distances, flows per epoch, process) of every run of one seed (n = 3): the grid with drifting
    and with jumping hotspots, or the WAN."""
    if network == "grid":
        g = grid(8)
        dist = g.distances()
        for process in GRID_PROCESSES:
            rng = np.random.default_rng([seed, 3, GRID_PROCESSES.index(process), 25])
            yield g, dist, grid_epochs(g, dist, process, n_epochs, 40, rng), process
    else:
        g = wan_graph()
        dist = g.distances()
        yield g, dist, wan_epochs(n_epochs, 30, np.random.default_rng([seed, 3, 23, 25])), "regional"


def weighted_run(graph: Graph, dist, flows: list[Flows], w, base: dict) -> Run:
    """The run of a chain with volume profile ``w`` on given traffic, from the first epoch's optimum."""
    epochs = [weighted_instance(graph, f, len(w) - 1, w, dist) for f in flows]
    return Run(graph, flows, epochs, first_optimum(epochs[0]), base)


# Theorem 1's network and adversary (R18).

def adversary_rows(make, ns=(1, 2, 3, 4), distances=(100, 1000), n_rhos=(0.25, 1.0, 2.0, 8.0), intervals: int = 400):
    """Every policy of ``make(start, mu, D, n)`` against the adversary that keeps the traffic (1 per interval) in
    one group until the chain lies wholly in it: its cost over the exact optimum, and Theorem 1's bound."""
    rows = []
    for n in ns:
        for d in distances:
            D, start = two_groups(n, d), tuple(range(n))
            pairs = [(u, v) for u in range(2 * n) for v in range(u)]
            graph = Graph(2 * n, pairs, weights=[D[u, v] for u, v in pairs])
            for n_rho in n_rhos:
                mu = n_rho / n
                for policy in make(start, mu, D, n):
                    out = against_two_groups(policy, n, 1.0, intervals)
                    ends = [int(np.argmin(e.A)) for e in out["intervals"]]      # where the traffic enters and leaves
                    run = Run(graph, [Flows.single(z, z, 1.0) for z in ends], out["intervals"], start, {})
                    opt, _ = run.optimum(mu)
                    rows.append(dict(n=n, d=d, n_rho=n_rho, policy=policy.name,
                                     ratio=round((out["serve"] + out["move"]) / opt, 4),
                                     bound=round(lower_bound_ratio(n, d, mu), 4)))
    return rows


def adversary_table(rows: list[dict], policies, d: int = 1000) -> str:
    rows = [r for r in rows if r["d"] == d]
    lines = list(dict.fromkeys((r["n"], r["n_rho"], r["bound"]) for r in rows))
    ratio = {(r["n"], r["n_rho"], r["policy"]): r["ratio"] for r in rows}
    return md_table(["n", "nρ per interval", "bound", *policies],
                    [[n, f"{x:g}", f"{bound:.2f}"] + [f"{ratio[n, x, p]:.2f}" for p in policies]
                     for n, x, bound in lines])
