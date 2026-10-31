"""Simulated annealing and tabu search for several chains sharing switch capacity.

Both work on the same neighbourhood as ``multi_sfc.local_search``: move one VNF to a switch with
capacity left, or swap the switches of two VNFs (of the same chain or of two chains). A chain has few
VNFs, so a move is costed by re-costing the one or two chains it touches.
"""

from __future__ import annotations

import math
import time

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
