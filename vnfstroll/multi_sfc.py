"""Several SFCs sharing switch capacity.

The paper places one SFC at a time and lists, as future work, switches that host several VNFs and VM
flows that request different SFCs. Here chain i serves its own VM pairs with n_i VNFs on distinct
switches, and switch v hosts at most cap(v) VNFs over all chains. The cost is the sum of the chains'
Eq. 1 costs. The joint exact solution is ``vnfstroll.exact.solve_multi_milp``.
"""

from __future__ import annotations

import time

import numpy as np

from .exact.best_first import solve_top_best_first
from .exact.milp import solve_milp
from .graph import Graph
from .instance import ChainInstance, MultiSolution, Solution


def restricted(inst: ChainInstance, available) -> ChainInstance:
    """The same chain with only the ``available`` candidates."""
    keep = np.flatnonzero(np.asarray(available, dtype=bool))
    return ChainInstance(
        D=inst.D[np.ix_(keep, keep)],
        A=inst.A[keep],
        B=inst.B[keep],
        total_rate=inst.total_rate,
        n=inst.n,
        candidates=inst.candidates[keep],
        node_cost=None if inst.node_cost is None else inst.node_cost[:, keep],
    )


def chain_solver(graph: Graph, milp_below: int = 40):
    """Exact single-chain solver honouring an availability mask (None: all candidates). On unweighted
    graphs it uses best-first search, or the MILP when fewer than ``milp_below`` candidates are left
    (the MILP is then small, while the search slows down); on weighted graphs always the MILP."""

    def solve(inst: ChainInstance, available) -> Solution:
        if available is None:
            available = np.ones(inst.m, dtype=bool)
        if graph.unweighted and np.count_nonzero(available) >= milp_below:
            return solve_top_best_first(graph, inst, available)
        return solve_milp(restricted(inst, available))

    return solve


def loads(chains: list[ChainInstance], placements, m: int | None = None) -> np.ndarray:
    """Number of VNFs on each of the ``m`` candidates (default: the chains' candidate count)."""
    count = np.zeros(chains[0].m if m is None else m, dtype=np.int64)
    for ch, p in zip(chains, placements):
        np.add.at(count, ch.index_of(p), 1)
    return count


def better(new: float, old: float) -> bool:
    """``new`` is lower than ``old`` by more than rounding. Costs are sums of rate x distance and reach
    1e7 to 1e9, where an absolute tolerance is below the resolution of floating point."""
    return new < old - 1e-12 * max(1.0, abs(old))


def can_place(left, lengths) -> bool:
    """Whether chains needing ``lengths`` distinct switches each fit on switches with ``left`` free
    slots. A switch serves a chain at most once, so r chains can draw at most min(left, r) slots from
    it: the chains fit if and only if, for every r, the r longest need no more than
    sum_v min(left_v, r) slots (the Gale-Ryser condition for a 0-1 matrix with given row sums and
    bounded column sums). With one slot per switch this is just: enough free switches."""
    left = np.asarray(left, dtype=np.int64)
    need = np.sort(np.asarray(lengths, dtype=np.int64))[::-1]
    if len(need) == 0:
        return True
    left = left[left > 0]
    demand = np.cumsum(need)
    for r in range(1, len(need) + 1):
        if np.minimum(left, r).sum() < demand[r - 1]:
            return False
    return True


def place_keeping_room(inst: ChainInstance, left, later, solve) -> Solution:
    """Place one chain exactly on the switches with free slots (``solve(inst, available)``) so that
    chains needing ``later`` distinct switches each still fit afterwards. With more than one slot per
    switch the cheapest placement can strand the last slots on too few switches; it is then solved
    again on the switches with the most free slots, and as a last resort on exactly the ``inst.n``
    switches with the most free slots, which always keeps the rest feasible (an exchange argument:
    a chain on a switch with fewer free slots can swap to one with more)."""
    left = np.asarray(left, dtype=np.int64)
    later = list(later)

    def keeps_room(sol: Solution) -> bool:
        after = left.copy()
        np.subtract.at(after, inst.index_of(sol.placement), 1)
        return can_place(after, later)

    sol = solve(inst, left > 0)
    if not later or keeps_room(sol):
        return sol
    for level in sorted(set(left[left > 1].tolist())):
        mask = left >= level
        if mask.sum() >= inst.n:
            sol = solve(inst, mask)
            if keeps_room(sol):
                return sol
    mask = np.zeros(len(left), dtype=bool)
    mask[np.argsort(-left, kind="stable")[: inst.n]] = True
    return solve(inst, mask)


def independent(chains: list[ChainInstance], solver) -> MultiSolution:
    """Every chain at its own optimum, ignoring capacity. Its cost is a lower bound on the joint optimum."""
    start = time.perf_counter()
    sols: list[Solution] = [solver(ch, None) for ch in chains]
    placements = [s.placement for s in sols]
    return MultiSolution(
        cost=float(sum(s.cost for s in sols)),
        placements=placements,
        method="independent",
        optimal=False,
        bound=float(sum(s.cost for s in sols)) if all(s.optimal for s in sols) else None,
        seconds=time.perf_counter() - start,
        info={"max_load": int(loads(chains, placements).max())},
    )


def improve(chains: list[ChainInstance], start: MultiSolution, capacity, solver, max_rounds: int = 20,
            time_limit: float | None = None) -> MultiSolution:
    """Alternate ``local_search`` with re-placing whole chains: each chain in turn is removed and placed
    again exactly on the switches the others leave free, until neither step lowers the cost, or until
    ``time_limit`` seconds have passed (checked between chains)."""
    t0 = time.perf_counter()
    out_of_time = lambda: time_limit is not None and time.perf_counter() - t0 > time_limit
    m = chains[0].m
    cap = np.broadcast_to(np.asarray(capacity, dtype=np.int64), (m,))
    best = start
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        current = local_search(chains, best, capacity)
        placements = list(current.placements)
        cost = [ch.cost(ch.index_of(p)) for ch, p in zip(chains, placements)]
        changed = False
        for i in np.argsort([-ch.total_rate for ch in chains], kind="stable"):
            if out_of_time():
                break
            others = loads([c for j, c in enumerate(chains) if j != i], [p for j, p in enumerate(placements) if j != i], m)
            sol = solver(chains[i], cap - others > 0)
            if better(sol.cost, cost[i]):
                placements[i], cost[i] = sol.placement, sol.cost
                changed = True
        candidate = MultiSolution(float(sum(cost)), placements, "improved", False)
        if not better(candidate.cost, best.cost) and not changed:
            best = candidate if candidate.cost < best.cost else best
            break
        best = candidate
        if out_of_time():
            break
    return MultiSolution(best.cost, best.placements, "greedy + improvement", False,
                         seconds=start.seconds + time.perf_counter() - t0, info={"rounds": rounds, "out_of_time": out_of_time()})


def local_search(chains: list[ChainInstance], start: MultiSolution, capacity, max_passes: int = 200) -> MultiSolution:
    """First-improvement local search from ``start``: move one VNF to a switch with capacity left, or swap
    the switches of two VNFs (of the same or different chains), while the total cost decreases."""
    t0 = time.perf_counter()
    m = chains[0].m
    left = np.broadcast_to(np.asarray(capacity, dtype=np.int64), (m,)).copy()
    place = [list(ch.index_of(p)) for ch, p in zip(chains, start.placements)]
    for ch, p in zip(chains, place):
        np.subtract.at(left, p, 1)
    cost = [ch.cost(p) for ch, p in zip(chains, place)]
    positions = [(i, a) for i, ch in enumerate(chains) for a in range(ch.n)]
    moves = 0
    for _ in range(max_passes):
        improved = False
        for i, a in positions:  # relocate
            ch, p = chains[i], place[i]
            for v in np.flatnonzero(left > 0):
                if v in p:
                    continue
                trial = p.copy()
                trial[a] = v
                new = ch.cost(trial)
                if better(new, cost[i]):
                    left[p[a]] += 1
                    left[v] -= 1
                    place[i], cost[i] = trial, new
                    p = trial
                    improved = True
                    moves += 1
        for x in range(len(positions)):  # swap
            i, a = positions[x]
            for y in range(x + 1, len(positions)):
                j, b = positions[y]
                u, v = place[i][a], place[j][b]
                if u == v:
                    continue
                if i == j:
                    trial = place[i].copy()
                    trial[a], trial[b] = v, u
                    new = chains[i].cost(trial)
                    if better(new, cost[i]):
                        place[i], cost[i] = trial, new
                        improved = True
                        moves += 1
                    continue
                if v in place[i] or u in place[j]:
                    continue
                ti, tj = place[i].copy(), place[j].copy()
                ti[a], tj[b] = v, u
                ni, nj = chains[i].cost(ti), chains[j].cost(tj)
                if better(ni + nj, cost[i] + cost[j]):
                    place[i], place[j], cost[i], cost[j] = ti, tj, ni, nj
                    improved = True
                    moves += 1
        if not improved:
            break
    placements = [tuple(int(ch.candidates[x]) for x in p) for ch, p in zip(chains, place)]
    return MultiSolution(float(sum(cost)), placements, "local search", False,
                         seconds=start.seconds + time.perf_counter() - t0, info={"moves": moves})


def multi_start(chains: list[ChainInstance], capacity, solver, starts: int = 10, rng=None) -> MultiSolution:
    """``greedy`` followed by ``improve`` from several chain orders: decreasing total rate first, then
    random orders. Returns the best result."""
    t0 = time.perf_counter()
    rng = rng if rng is not None else np.random.default_rng(0)
    best = None
    for s in range(starts):
        order = None if s == 0 else rng.permutation(len(chains))
        result = improve(chains, greedy(chains, capacity, solver, order), capacity, solver)
        if best is None or better(result.cost, best.cost):
            best = result
    return MultiSolution(best.cost, best.placements, "multi-start", False,
                         seconds=time.perf_counter() - t0, info={"starts": starts})


def greedy(chains: list[ChainInstance], capacity, solver, order=None) -> MultiSolution:
    """Chains in decreasing order of total rate (or in ``order``), each placed optimally on the switches
    with capacity left, keeping room for the chains still to come (``place_keeping_room``). Raises
    ValueError when the chains cannot fit at all."""
    start = time.perf_counter()
    left = np.broadcast_to(np.asarray(capacity, dtype=np.int64), (chains[0].m,)).copy()
    placements = [None] * len(chains)
    total = 0.0
    if order is None:
        order = np.argsort([-ch.total_rate for ch in chains], kind="stable")
    order = [int(i) for i in order]
    if not can_place(left, [chains[i].n for i in order]):
        raise ValueError("the chains do not fit: too few switches with free slots for the VNFs to be placed")
    for pos, i in enumerate(order):
        ch = chains[i]
        sol = place_keeping_room(ch, left, [chains[j].n for j in order[pos + 1:]], solver)
        placements[i] = sol.placement
        total += sol.cost
        np.subtract.at(left, ch.index_of(sol.placement), 1)
    return MultiSolution(total, placements, "greedy", False, seconds=time.perf_counter() - start)
