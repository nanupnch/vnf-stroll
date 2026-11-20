"""Simulated annealing, tabu search and pair re-solving for several chains sharing switch capacity.

Annealing and tabu work on the same neighbourhood as ``multi_sfc.local_search``: move one VNF to a
switch with capacity left, or swap the switches of two VNFs (of the same chain or of two chains). A
chain has few VNFs, so a move is costed by re-costing the one or two chains it touches.

``pair_descent`` is a larger neighbourhood: take two chains out and place both again exactly, on the
switches they used plus a few free ones, by a dynamic program over (set of switches, last switch) for
each chain. It handles two chains of up to 18 VNFs in total.

``chain_lns`` takes out a few chains that lie close together and places them back one at a time, each
exactly on every switch left free (``place_chain``), keeping the result when it is no worse; it runs
pair descent whenever that stops helping. Moving whole chains to free switches is what single moves,
swaps and pair re-solves on a few free switches cannot do.
"""

from __future__ import annotations

import math
import time
from functools import lru_cache
from itertools import combinations

import numpy as np

from .exact.chain_bnb import place_chain
from .instance import ChainInstance, MultiSolution, Solution
from .multi_sfc import better, place_keeping_room


class _State:
    """Placements as candidate indices, with per-chain costs and switch loads, in plain Python lists."""

    def __init__(self, chains: list[ChainInstance], capacity, placements):
        self.chains = chains
        self.m = chains[0].m
        self.cap = [int(c) for c in np.broadcast_to(np.asarray(capacity, dtype=np.int64), (self.m,))]
        self.A = [ch.A.tolist() for ch in chains]
        self.B = [ch.B.tolist() for ch in chains]
        self.lam = [float(ch.total_rate) for ch in chains]
        self.D = chains[0].D.tolist()
        self.Dn = np.asarray(chains[0].D, dtype=float)
        if len(placements) != len(chains) or any(len(p) != ch.n for ch, p in zip(chains, placements)):
            raise ValueError("the start must place every VNF of every chain (an infeasible start has no placements)")
        self.place = [list(int(x) for x in ch.index_of(p)) for ch, p in zip(chains, placements)]
        self.load = [0] * self.m
        for p in self.place:
            for v in p:
                self.load[v] += 1
        self.cost = [self.chain_cost(i, p) for i, p in enumerate(self.place)]
        self.slots = [(i, a) for i, p in enumerate(self.place) for a in range(len(p))]

    def chain_cost(self, i: int, p: list[int]) -> float:
        D = self.D
        hops = 0.0
        for a in range(len(p) - 1):
            hops += D[p[a]][p[a + 1]]
        return self.A[i][p[0]] + self.B[i][p[-1]] + self.lam[i] * hops

    @property
    def total(self) -> float:
        return float(sum(self.cost))

    def swap_delta(self, x: int, y: int):
        """Change in cost from swapping the switches of slots x and y; None if not allowed."""
        (i, a), (j, b) = self.slots[x], self.slots[y]
        u, v = self.place[i][a], self.place[j][b]
        if u == v:
            return None
        if i == j:
            p = self.place[i][:]
            p[a], p[b] = v, u
            new = self.chain_cost(i, p)
            return new - self.cost[i], (i, p, new), None
        if v in self.place[i] or u in self.place[j]:
            return None
        pi, pj = self.place[i][:], self.place[j][:]
        pi[a], pj[b] = v, u
        ni, nj = self.chain_cost(i, pi), self.chain_cost(j, pj)
        return ni + nj - self.cost[i] - self.cost[j], (i, pi, ni), (j, pj, nj)

    def move_delta(self, x: int, v: int):
        """Change in cost from moving slot x to switch v (which must have capacity left)."""
        i, a = self.slots[x]
        if self.load[v] >= self.cap[v] or v in self.place[i]:
            return None
        p = self.place[i][:]
        p[a] = v
        new = self.chain_cost(i, p)
        return new - self.cost[i], (i, p, new), None

    def apply(self, change) -> None:
        for part in change[1:]:
            if part is None:
                continue
            i, p, new = part
            for v in self.place[i]:
                self.load[v] -= 1
            for v in p:
                self.load[v] += 1
            self.place[i], self.cost[i] = p, new

    def solution(self, method: str, seconds: float, info: dict) -> MultiSolution:
        placements = [tuple(int(ch.candidates[x]) for x in p) for ch, p in zip(self.chains, self.place)]
        return MultiSolution(self.total, placements, method, False, seconds=seconds, info=info)


PAIR_SWITCHES = 18  # most switches a pair re-solve looks at (2^18 sets per chain)


@lru_cache(maxsize=None)
def _sets_by_size(u: int) -> tuple:
    """The subsets of u switches as bit masks, grouped by size."""
    masks = np.arange(1 << u, dtype=np.int64)
    size = np.zeros(1 << u, dtype=np.int64)
    for b in range(u):
        size += (masks >> b) & 1
    return tuple(masks[size == c] for c in range(u + 1))


def _best_per_subset(state: _State, i: int, U: np.ndarray):
    """Chain i placed on n of the switches U, every way: for each set of n switches (a bit mask over
    positions in U), the cost of its best order. A dynamic program over (set, last switch), so the
    work grows as 2^|U| and not as the number of ordered placements. Returns (masks, costs, last
    switch of the best order, parents) for ``_order``."""
    u, n = len(U), len(state.place[i])
    A, B = np.asarray(state.A[i])[U], np.asarray(state.B[i])[U]
    W = state.lam[i] * state.Dn[np.ix_(U, U)]
    sets = _sets_by_size(u)
    bit = np.int64(1) << np.arange(u, dtype=np.int64)
    dp = np.full((1 << u, u), np.inf)
    parent = np.full((1 << u, u), -1, dtype=np.int8)
    dp[bit, np.arange(u)] = A
    for c in range(1, n):
        M = sets[c]
        cur = dp[M]
        for w in range(u):
            rows = np.flatnonzero((M >> w) & 1 == 0)
            if len(rows) == 0:
                continue
            cand = cur[rows] + W[:, w][None, :]
            arg = cand.argmin(axis=1)
            target = M[rows] | bit[w]
            dp[target, w] = cand[np.arange(len(rows)), arg]
            parent[target, w] = arg
    M = sets[n]
    end = dp[M] + B[None, :]
    last = end.argmin(axis=1)
    return M, end[np.arange(len(M)), last], last, parent


def _order(mask: int, last: int, parent: np.ndarray, U: np.ndarray) -> list[int]:
    """The best order of the switches in ``mask`` that ends at position ``last``, as switches."""
    out = []
    while last >= 0:
        out.append(int(U[last]))
        before = int(parent[mask, last])
        mask ^= 1 << last
        last = before
    return out[::-1]


def _cheapest_within(u: int, masks: np.ndarray, costs: np.ndarray):
    """For every set S of the u switches, the cheapest of the given sets contained in S and which set
    it is: a minimum over subsets, one switch at a time."""
    best = np.full(1 << u, np.inf)
    which = np.arange(1 << u, dtype=np.int64)
    best[masks] = costs
    every = np.arange(1 << u, dtype=np.int64)
    for b in range(u):
        has = every[(every >> b) & 1 == 1]
        without = has ^ (np.int64(1) << b)
        lower = best[without] < best[has]
        best[has] = np.where(lower, best[without], best[has])
        which[has] = np.where(lower, which[without], which[has])
    return best, which


def _best_free(state: _State, pair, free: list[int], extra: int) -> list[int]:
    """The ``extra`` free switches whose single move into one of the two chains costs least."""
    if extra <= 0 or not free:
        return []
    F = np.asarray(free)
    score = np.full(len(F), np.inf)
    D = state.Dn
    for i in pair:
        p, lam = state.place[i], state.lam[i]
        A, B = np.asarray(state.A[i]), np.asarray(state.B[i])
        for a in range(len(p)):
            new = np.zeros(len(F))
            old = 0.0
            if a == 0:
                new += A[F]
                old += state.A[i][p[0]]
            else:
                new += lam * D[p[a - 1], F]
                old += lam * D[p[a - 1], p[a]]
            if a == len(p) - 1:
                new += B[F]
                old += state.B[i][p[-1]]
            else:
                new += lam * D[F, p[a + 1]]
                old += lam * D[p[a], p[a + 1]]
            score = np.minimum(score, new - old)
    return F[np.argsort(score, kind="stable")[:extra]].tolist()


def pair_resolve(state: _State, i: int, j: int, extra: int = 2):
    """The best joint placement of chains i and j on the switches they use plus the ``extra`` most
    promising free switches, as a change for ``state.apply`` (None if it does not lower the cost).
    Exact on those switches. At most ``PAIR_SWITCHES`` switches are looked at: free switches are
    dropped first, and two chains with more VNFs than that in total are left alone (None)."""
    ni, nj = len(state.place[i]), len(state.place[j])
    for x in (i, j):
        for v in state.place[x]:
            state.load[v] -= 1
    own = set(state.place[i]) | set(state.place[j])
    extra = min(extra, PAIR_SWITCHES - len(own))
    free = [v for v in range(state.m) if state.load[v] < state.cap[v] and v not in own]
    U = np.array(sorted(own | set(_best_free(state, (i, j), free, extra))))
    shared = sum(1 << a for a, v in enumerate(U) if state.cap[v] - state.load[v] >= 2)
    for x in (i, j):
        for v in state.place[x]:
            state.load[v] += 1
    u = len(U)
    if u > PAIR_SWITCHES or u < max(ni, nj):
        return None
    mi, ci, li, pi = _best_per_subset(state, i, U)
    mj, cj, lj, pj = _best_per_subset(state, j, U)
    # chain j takes its best set among the switches chain i leaves, plus those with room for both
    best_j, which_j = _cheapest_within(u, mj, cj)
    rest = (((1 << u) - 1) ^ mi) | (mi & shared)
    total = ci + best_j[rest]
    a = int(np.argmin(total))
    if not np.isfinite(total[a]):
        return None
    set_j = int(which_j[rest[a]])
    b = int(np.searchsorted(mj, set_j))
    order_i = _order(int(mi[a]), int(li[a]), pi, U)
    order_j = _order(set_j, int(lj[b]), pj, U)
    new_i, new_j = state.chain_cost(i, order_i), state.chain_cost(j, order_j)
    before = state.cost[i] + state.cost[j]
    delta = new_i + new_j - before
    if delta >= -1e-9 * max(1.0, abs(before)):  # the same placement re-costed differs by rounding
        return None
    return delta, (i, order_i, new_i), (j, order_j, new_j)


def pair_descent(chains: list[ChainInstance], capacity, start: MultiSolution, extra: int = 2,
                 time_limit: float | None = None, seed: int = 0) -> MultiSolution:
    """Re-solve pairs of chains (``pair_resolve``) in random order, keeping every improvement, until a
    full pass over all pairs improves nothing or ``time_limit`` seconds have passed."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    state = _State(chains, capacity, start.placements)
    pairs = list(combinations(range(len(chains)), 2))
    passes = tried = 0
    out_of_time = False
    improved = True
    while improved and not out_of_time:
        improved = False
        passes += 1
        for k in rng.permutation(len(pairs)):
            change = pair_resolve(state, *pairs[k], extra=extra)
            tried += 1
            if change is not None:
                state.apply(change)
                improved = True
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                out_of_time = True
                break
    return state.solution("pair descent", start.seconds + time.perf_counter() - t0,
                          {"passes": passes, "pairs_tried": tried, "out_of_time": out_of_time})


def _random_move(state: _State, rng, free: list[int]):
    """A random move (to a free switch, half of the time when there is one) or swap; returns the
    change and whether it is a move (which changes the switch loads)."""
    x = int(rng.integers(len(state.slots)))
    if free and rng.random() < 0.5:
        return state.move_delta(x, free[int(rng.integers(len(free)))]), True
    y = int(rng.integers(len(state.slots) - 1))
    return state.swap_delta(x, y + (y >= x)), False


def simulated_annealing(chains: list[ChainInstance], capacity, start: MultiSolution, moves: int = 1_000_000,
                        t_start: float | None = None, t_end: float | None = None, seed: int = 0,
                        time_limit: float | None = None) -> MultiSolution:
    """Simulated annealing from ``start`` with geometric cooling over ``moves`` proposed moves. By
    default the temperature starts at the mean uphill change of 200 random moves (about 37% of them
    accepted at first) and ends 1000 times lower. Returns the best solution seen."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    state = _State(chains, capacity, start.placements)

    def free_switches():
        return [v for v in range(state.m) if state.load[v] < state.cap[v]]

    free = free_switches()
    if t_start is None:
        ups = [c[0] for c, _ in (_random_move(state, rng, free) for _ in range(200)) if c is not None and c[0] > 0]
        t_start = float(np.mean(ups)) if ups else 1.0
    t_end = t_start / 1000 if t_end is None else t_end
    alpha = (t_end / t_start) ** (1.0 / max(1, moves))
    temp = t_start
    best_cost, best_place = state.total, [p[:] for p in state.place]
    current = state.total
    accepted = 0
    done = 0
    for done in range(1, moves + 1):
        change, is_move = _random_move(state, rng, free)
        temp *= alpha
        if change is None:
            continue
        delta = change[0]
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            state.apply(change)
            current += delta
            accepted += 1
            if is_move:
                free = free_switches()
            if better(current, best_cost):
                best_cost, best_place = current, [p[:] for p in state.place]
        if time_limit is not None and done % 1000 == 0 and time.perf_counter() - t0 > time_limit:
            break
    state = _State(chains, capacity, [tuple(int(ch.candidates[x]) for x in p) for ch, p in zip(chains, best_place)])
    return state.solution("simulated annealing", start.seconds + time.perf_counter() - t0,
                          {"moves": done, "accepted": accepted, "t_start": t_start})


def tabu_search(chains: list[ChainInstance], capacity, start: MultiSolution, iterations: int = 2000,
                tenure: int = 15, seed: int = 0, time_limit: float | None = None) -> MultiSolution:
    """Tabu search from ``start``: each iteration makes the best move of the whole neighbourhood
    (every swap and every move to a switch with capacity left) whose result does not put a VNF back on
    a switch it left within the last ``tenure`` iterations, unless the move gives a new best solution.
    Returns the best solution seen."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    state = _State(chains, capacity, start.placements)
    S = len(state.slots)
    tabu_until: dict[tuple[int, int], int] = {}  # (slot, switch) -> iteration until which it is tabu
    best_cost, best_place = state.total, [p[:] for p in state.place]
    it = 0
    for it in range(1, iterations + 1):
        free = [v for v in range(state.m) if state.load[v] < state.cap[v]]
        best_move, best_delta = None, math.inf
        current = state.total
        for x in range(S):
            i, a = state.slots[x]
            u = state.place[i][a]
            for v in free:
                change = state.move_delta(x, v)
                if change is None:
                    continue
                d = change[0]
                tabu = tabu_until.get((x, v), 0) >= it
                if (not tabu or better(current + d, best_cost)) and d < best_delta - 1e-12:
                    best_move, best_delta = (change, [(x, u)]), d
            for y in range(x + 1, S):
                change = state.swap_delta(x, y)
                if change is None:
                    continue
                d = change[0]
                j, b = state.slots[y]
                v = state.place[j][b]
                tabu = tabu_until.get((x, v), 0) >= it or tabu_until.get((y, u), 0) >= it
                if (not tabu or better(current + d, best_cost)) and (d < best_delta - 1e-12 or (
                        abs(d - best_delta) <= 1e-12 and rng.random() < 0.5)):
                    best_move, best_delta = (change, [(x, u), (y, v)]), d
        if best_move is None:
            break
        change, left = best_move
        state.apply(change)
        for slot, switch in left:
            tabu_until[(slot, switch)] = it + tenure + int(rng.integers(0, 5))
        if better(state.total, best_cost):
            best_cost, best_place = state.total, [p[:] for p in state.place]
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            break
    state = _State(chains, capacity, [tuple(int(ch.candidates[x]) for x in p) for ch, p in zip(chains, best_place)])
    return state.solution("tabu search", start.seconds + time.perf_counter() - t0, {"iterations": it})


def placement_solver(solver=None, large: int = 120, rng=None):
    """A single-chain solver ``solve(inst, available) -> Solution`` for ``multi_sfc.greedy`` and
    ``chain_lns``: ``place_chain``, or ``solver`` when it is given and more than ``large`` switches
    are available. ``rng`` breaks ties at random (see ``place_chain``)."""

    def solve(inst: ChainInstance, available) -> Solution:
        available = np.ones(inst.m, dtype=bool) if available is None else np.asarray(available, dtype=bool)
        if solver is not None and np.count_nonzero(available) > large:
            return solver(inst, available)
        t0 = time.perf_counter()
        cost, idx = place_chain(inst, available, rng=rng)
        return Solution(cost, tuple(int(inst.candidates[x]) for x in idx), "branch and bound", True,
                        seconds=time.perf_counter() - t0)

    return solve


def chain_lns(chains: list[ChainInstance], capacity, start: MultiSolution, solver=None, large: int = 120,
              max_remove: int = 3, wide: float = 0.1, blockers: bool = False, restart: int = 3, anneal_moves: int = 100_000, steps: int = 5000, stall: int | None = None, t_start: float | None = None,
              time_limit: float | None = None, seed: int = 0, on_improve=None, columns=None) -> MultiSolution:
    """Large neighbourhood search over whole chains, with annealing acceptance. Each step takes out a
    random chain and up to ``max_remove - 1`` others (on a fraction ``wide`` of the steps, up to all
    chains): the closest ones, or with ``blockers`` first the chains on switches the removed ones would
    use if every switch were free; and places them back in random order, each exactly on the switches with capacity left. A result costing more by d is kept with probability
    exp(-d / t); t falls geometrically to ``t_start``/1000 over ``time_limit`` seconds (or over ``steps``
    steps without a time limit). By default ``t_start`` is the mean cost increase of the uphill steps
    among the first 2L (L chains), during which only steps that cost no more are kept. After ``stall``
    steps (default 10 L) without a new best, pair descent runs from the best solution; after ``restart``
    such runs in a row without a new best, the search starts again: alternately from the chains placed
    one by one in a random order, and (if ``anneal_moves``) from ``simulated_annealing`` with that many
    moves followed by pair descent from the best solution. The best solution found is kept. A chain is placed
    by ``place_chain``, or by ``solver(inst, available)`` when more than ``large`` switches are available
    and a solver is given (best-first search is faster there on unweighted graphs). Returns the best
    solution seen; ``on_improve(cost)`` is called at each new best. ``columns``, a list of one set per
    chain, collects every placement the search computes (candidate indices), for the restricted master
    of ``vnfstroll.exact.colgen``."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    L, m = len(chains), chains[0].m
    cap = np.broadcast_to(np.asarray(capacity, dtype=np.int64), (m,))
    stall = 10 * L if stall is None else stall
    if len(start.placements) != L or any(len(p) != ch.n for ch, p in zip(chains, start.placements)):
        raise ValueError("chain_lns needs a start that places every VNF of every chain")
    place = [np.asarray(ch.index_of(p), dtype=np.int64) for ch, p in zip(chains, start.placements)]
    cost = np.array([ch.cost(p) for ch, p in zip(chains, place)])
    load = np.zeros(m, dtype=np.int64)
    for p in place:
        np.add.at(load, p, 1)
    D = chains[0].D
    best, best_place = float(cost.sum()), [p.copy() for p in place]
    ups: list[float] = []
    done = since = pair_runs = accepted_up = idle = restarts = 0

    def progress():
        if time_limit is not None:
            return (time.perf_counter() - t0) / time_limit if time_limit > 0 else 1.0
        return done / steps

    solve = placement_solver(solver, large, rng)

    def place_one(i, left, later=()):
        # ``left``: free slots per switch; ``later``: chains still to be placed after this one
        sol = place_keeping_room(chains[i], left, [chains[j].n for j in later], solve)
        return sol.cost, chains[i].index_of(sol.placement)

    wish = [place_one(i, cap)[1] for i in range(L)] if blockers else []  # each chain alone

    def set_state(placements):
        nonlocal place, cost, load
        place = [p.copy() for p in placements]
        cost = np.array([ch.cost(p) for ch, p in zip(chains, place)])
        load = np.zeros(m, dtype=np.int64)
        for p in place:
            np.add.at(load, p, 1)

    def note_best():
        nonlocal best, best_place, since
        total = float(cost.sum())
        if total < best * (1 - 1e-12):
            best, best_place, since = total, [p.copy() for p in place], 0
            if on_improve is not None:
                on_improve(best)

    while L > 0 and progress() < 1:
        done += 1
        since += 1
        i = int(rng.integers(L))
        r = int(rng.integers(1, (L if rng.random() < wide else min(max_remove, L)) + 1))
        out = [i]
        k = 0
        while blockers and len(out) < r and k < len(out):  # chains in the way of the removed ones
            owner = [j for j in rng.permutation(L) if j not in out and np.isin(place[j], wish[out[k]]).any()]
            out += owner[: r - len(out)]
            k += 1
        if len(out) < r:
            near = np.array([D[np.ix_(place[i], place[j])].min() for j in range(L)])
            near[out] = np.inf
            out += list(np.lexsort((rng.random(L), near))[: r - len(out)])
        out = np.array(out)
        left = cap - load
        for j in out:
            np.add.at(left, place[j], 1)
        new = {}
        turn = [int(j) for j in rng.permutation(out)]
        for pos, j in enumerate(turn):
            c, p = place_one(j, left, turn[pos + 1:])
            new[j] = (c, np.asarray(p, dtype=np.int64))
            np.subtract.at(left, new[j][1], 1)
            if columns is not None:
                columns[j].add(tuple(int(x) for x in p))
        before = float(cost[out].sum())
        delta = sum(c for c, _ in new.values()) - before
        if delta > 1e-9 * before and t_start is None:
            ups.append(delta)
            if done >= 2 * L:
                t_start = float(np.mean(ups))
        temp = None if t_start is None else t_start * 1000.0 ** (-progress())
        if delta <= 1e-12 * before or (temp is not None and rng.random() < math.exp(-delta / temp)):
            accepted_up += delta > 1e-12 * before
            for j, (c, p) in new.items():
                np.subtract.at(load, place[j], 1)
                np.add.at(load, p, 1)
                place[j], cost[j] = p, c
            note_best()
        if since >= stall and progress() < 1:
            current = MultiSolution(best, [tuple(int(ch.candidates[x]) for x in p) for ch, p in zip(chains, best_place)],
                                    "chain LNS", False)
            remaining = None if time_limit is None else max(0.0, time_limit - (time.perf_counter() - t0))
            sol = pair_descent(chains, capacity, current, time_limit=remaining, seed=done)
            pair_runs += 1
            since = 0
            if sol.cost < best * (1 - 1e-12):
                set_state([np.asarray(ch.index_of(p), dtype=np.int64) for ch, p in zip(chains, sol.placements)])
                note_best()
                idle = 0
            else:
                idle += 1
            if restart and idle >= restart and progress() < 1:
                if anneal_moves and restarts % 2 == 1:
                    remaining = None if time_limit is None else max(0.0, time_limit - (time.perf_counter() - t0))
                    base = MultiSolution(best, [tuple(int(ch.candidates[x]) for x in p) for ch, p in zip(chains, best_place)],
                                         "chain LNS", False)
                    sol = simulated_annealing(chains, capacity, base, moves=anneal_moves, seed=done, time_limit=remaining)
                    remaining = None if time_limit is None else max(0.0, time_limit - (time.perf_counter() - t0))
                    sol = pair_descent(chains, capacity, sol, time_limit=remaining, seed=done)
                    fresh = [np.asarray(ch.index_of(p), dtype=np.int64) for ch, p in zip(chains, sol.placements)]
                else:
                    left = cap.copy()
                    fresh = [None] * L
                    turn = [int(j) for j in rng.permutation(L)]
                    for pos, j in enumerate(turn):
                        c, p = place_one(j, left, turn[pos + 1:])
                        fresh[j] = np.asarray(p, dtype=np.int64)
                        np.subtract.at(left, fresh[j], 1)
                set_state(fresh)
                note_best()
                restarts += 1
                idle = 0
    placements = [tuple(int(ch.candidates[x]) for x in p) for ch, p in zip(chains, best_place)]
    return MultiSolution(best, placements, "chain LNS", False, seconds=start.seconds + time.perf_counter() - t0,
                         info={"steps": done, "pair_runs": pair_runs, "restarts": restarts, "accepted_uphill": accepted_up,
                               "t_start": t_start})
