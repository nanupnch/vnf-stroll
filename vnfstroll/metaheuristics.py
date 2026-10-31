"""Simulated annealing, tabu search and pair re-solving for several chains sharing switch capacity.

Annealing and tabu work on the same neighbourhood as ``multi_sfc.local_search``: move one VNF to a
switch with capacity left, or swap the switches of two VNFs (of the same chain or of two chains). A
chain has few VNFs, so a move is costed by re-costing the one or two chains it touches.

``pair_descent`` is a larger neighbourhood: take two chains out and place both again exactly, on the
switches they used plus a few free ones, by enumerating every ordered placement of each chain.
"""

from __future__ import annotations

import math
import time
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np

from .instance import ChainInstance, MultiSolution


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


@lru_cache(maxsize=None)
def _permutations(N: int, n: int) -> np.ndarray:
    return np.array(list(permutations(range(N), n)), dtype=np.int64).reshape(-1, n)


def _best_per_subset(state: _State, i: int, U: np.ndarray):
    """Chain i placed on n of the switches U, every way: for each set of n switches (a bit mask over
    positions in U), the cost of its best order and that order (as switches)."""
    P = _permutations(len(U), len(state.place[i]))
    S = U[P]
    A, B = np.asarray(state.A[i]), np.asarray(state.B[i])
    cost = A[S[:, 0]] + B[S[:, -1]] + state.lam[i] * state.Dn[S[:, :-1], S[:, 1:]].sum(axis=1)
    mask = (np.int64(1) << P).sum(axis=1)
    order = np.lexsort((cost, mask))
    keep = order[np.r_[True, mask[order][1:] != mask[order][:-1]]]
    return mask[keep], cost[keep], S[keep]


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
    promising free switches, as a change for ``state.apply`` (None if it does not lower the cost)."""
    for x in (i, j):
        for v in state.place[x]:
            state.load[v] -= 1
    free = [v for v in range(state.m) if state.load[v] < state.cap[v] and v not in state.place[i] and v not in state.place[j]]
    U = np.array(sorted(set(state.place[i]) | set(state.place[j]) | set(_best_free(state, (i, j), free, extra))))
    shared = sum(1 << a for a, v in enumerate(U) if state.cap[v] - state.load[v] >= 2)
    for x in (i, j):
        for v in state.place[x]:
            state.load[v] += 1
    mi, ci, si = _best_per_subset(state, i, U)
    mj, cj, sj = _best_per_subset(state, j, U)
    total = ci[:, None] + cj[None, :]
    total[(mi[:, None] & mj[None, :]) & ~np.int64(shared) != 0] = np.inf
    a, b = np.unravel_index(int(np.argmin(total)), total.shape)
    before = state.cost[i] + state.cost[j]
    delta = float(total[a, b]) - before
    if delta >= -1e-9 * max(1.0, abs(before)):  # the same placement re-costed differs by rounding
        return None
    return delta, (i, si[a].tolist(), float(ci[a])), (j, sj[b].tolist(), float(cj[b]))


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
            if current < best_cost - 1e-9:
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
                if (not tabu or current + d < best_cost - 1e-9) and d < best_delta - 1e-12:
                    best_move, best_delta = (change, [(x, u)]), d
            for y in range(x + 1, S):
                change = state.swap_delta(x, y)
                if change is None:
                    continue
                d = change[0]
                j, b = state.slots[y]
                v = state.place[j][b]
                tabu = tabu_until.get((x, v), 0) >= it or tabu_until.get((y, u), 0) >= it
                if (not tabu or current + d < best_cost - 1e-9) and (d < best_delta - 1e-12 or (
                        abs(d - best_delta) <= 1e-12 and rng.random() < 0.5)):
                    best_move, best_delta = (change, [(x, u), (y, v)]), d
        if best_move is None:
            break
        change, left = best_move
        state.apply(change)
        for slot, switch in left:
            tabu_until[(slot, switch)] = it + tenure + int(rng.integers(0, 5))
        if state.total < best_cost - 1e-9:
            best_cost, best_place = state.total, [p[:] for p in state.place]
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            break
    state = _State(chains, capacity, [tuple(int(ch.candidates[x]) for x in p) for ch, p in zip(chains, best_place)])
    return state.solution("tabu search", start.seconds + time.perf_counter() - t0, {"iterations": it})
