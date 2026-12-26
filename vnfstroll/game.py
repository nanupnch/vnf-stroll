"""Exact worst-case ratios of online chain migration on small graphs, as games over work functions.

Model (a) of PLAN.md, Step 1. Before each interval the algorithm places the chain on distinct nodes,
paying mu_j per unit of distance that function j moves; then the adversary picks the interval's
traffic from a finite set of request types r (cost C_r(x) per placement x); the algorithm pays C_r of
its placement. The offline optimum is tracked by its work function, the least cost of serving the
intervals so far and ending at x:

    W_t = C_{r_t} + close(W_{t-1}),   close(f)(x) = min_y f(y) + sum_j mu_j c(y_j, x_j),

with W_0 = sum_j mu_j c(x^0_j, x_j) and OPT_t = min_x W_t(x). With integer distances and rational weights and moving
costs, the work function minus its minimum takes finitely many values, so the games are finite.

Every ratio is exact (``best_ratio``'s to within ``tol``) for its graph and the listed request types only. More types
(more sources, unequal volumes) give the adversary more, so it is a lower bound on the ratio against any traffic on
that graph, and so on any ratio that holds for all networks. A longer graph can raise the value or lower it (R26).

``best_ratio``: the best ratio any deterministic algorithm has. For a ratio c the game pays, per interval, the
algorithm's cost minus c times OPT's increase; an algorithm costs at most c OPT plus a constant on every request
sequence if and only if it keeps the total payoff bounded above. Let T be the value operator (the adversary's best
reply, then the algorithm's best move). It is monotone and commutes with adding constants, so any v with T(v) <= v
proves that some algorithm has ratio c, and any v with T(v) >= v + e, e > 0, that none has.

``policy_ratio``: the ratio of one policy, given as an automaton over the request types. The adversary
alone plays, so the ratio is the largest ratio of the policy's cost to OPT's increase over a cycle of
the product of the automaton and the work functions. It is returned with a cycle that attains it, and
only after potentials have shown that no cycle exceeds it.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass

import numpy as np

from .online import _reaches, best_placement, chain_cost, move_cost


def _close(f: np.ndarray, MD: list[np.ndarray], m: int, n: int) -> np.ndarray:
    """close(f) for a batch of tables f (B, m**n): min over y of f[y] + sum_j MD[j][y_j, x_j]."""
    B = f.shape[0]
    g = f.reshape((B,) + (m,) * n)
    for j in range(n):
        g = np.moveaxis(g, 1 + j, -1)                                 # (..., y_j)
        g = (g[..., :, None] + MD[j]).min(axis=-2)                    # (..., x_j)
        g = np.moveaxis(g, -1, 1 + j)
    return g.reshape(B, -1)


@dataclass
class Game:
    m: int
    n: int
    X: np.ndarray            # (|X|, n) placements on distinct nodes
    flat: np.ndarray         # (|X|,) index of each placement in the m**n table
    C: np.ndarray            # (R, |X|) request costs
    W: np.ndarray            # (S, |X|) normalized work functions (integer multiples of 1 / scale)
    nxt: np.ndarray          # (S, R) next work function
    delta: np.ndarray        # (S, R) increase of OPT
    MD: list                 # per function, mu_j * distances
    start: int               # index of the start placement in X
    scale: int

    @property
    def states(self) -> int:
        return len(self.W)

    def index(self, placement) -> int:
        return int(np.flatnonzero((self.X == np.asarray(placement)).all(axis=1))[0])


def build_game(D: np.ndarray, n: int, mu, requests, start=None, weights=None, scale: int = 2,
               max_states: int = 200_000) -> Game:
    """Enumerate the work functions reachable from the start under the request types. ``requests`` is
    a list of (s, t) pairs (traffic 1 from s through the chain to t). ``scale`` must make every cost a
    multiple of 1 / scale (for example 2 when mu is a multiple of 1/2)."""
    D = np.asarray(D, dtype=float)
    m = len(D)
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    X = np.array(list(itertools.permutations(range(m), n)), dtype=np.int64)
    flat = np.ravel_multi_index(tuple(X.T), (m,) * n)
    A, B, hop = _legs(D, n, requests, weights)
    C = A[:, X[:, 0]] + B[:, X[:, -1]] + (hop * D[X[:, :-1], X[:, 1:]]).sum(axis=1)
    MD = [mus[j] * D for j in range(n)]
    x0 = tuple(range(n)) if start is None else tuple(int(v) for v in start)
    W0 = sum(MD[j][x0[j], X[:, j]] for j in range(n))
    W0 = W0 - W0.min()

    def scaled(arr: np.ndarray) -> np.ndarray:
        units = np.rint(arr * scale)
        if not np.allclose(arr * scale, units, atol=1e-6, rtol=0.0):
            raise ValueError(f"costs are not integer multiples of 1 / {scale}; increase scale")
        return units.astype(np.int64)

    for table in (C, *MD):
        scaled(table)
    first = scaled(W0)
    index = {first.tobytes(): 0}
    W = [first / scale]
    nxt, delta = [], []
    frontier = [0]
    while frontier:
        full = np.full((len(frontier), m ** n), np.inf)
        full[:, flat] = np.array([W[i] for i in frontier])
        closed = _close(full, MD, m, n)[:, flat]                      # (B, |X|)
        nx = np.empty((len(frontier), len(C)), dtype=np.int64)
        dl = np.empty((len(frontier), len(C)))
        new_frontier = []
        for b in range(len(frontier)):
            for r in range(len(C)):
                Wn = C[r] + closed[b]
                low = Wn.min()
                units = scaled(Wn - low)
                k = units.tobytes()
                if k not in index:
                    index[k] = len(W)
                    W.append(units / scale)
                    new_frontier.append(index[k])
                    if len(W) > max_states:
                        raise RuntimeError(f"more than {max_states} work functions")
                nx[b, r], dl[b, r] = index[k], low
        nxt.append(nx)
        delta.append(dl)
        frontier = new_frontier
    # States are numbered as they are found and expanded level by level in that order, so the rows of
    # nxt and delta are already in state order.
    game = Game(m=m, n=n, X=X, flat=flat, C=C, W=np.array(W), nxt=np.concatenate(nxt), delta=np.concatenate(delta),
                MD=MD, start=0, scale=scale)
    game.start = game.index(x0)
    return game


def _legs(D: np.ndarray, n: int, requests, weights):
    """Per request type the entry and exit cost of every node, and the weights of the n - 1 hops."""
    w = np.ones(n + 1) if weights is None else np.asarray(weights, dtype=float)
    return (np.array([w[0] * D[s] for s, _ in requests]), np.array([w[n] * D[:, t] for _, t in requests]), w[1:n])


# Both sides play.

def verdict(game: Game, c: float, iterations: int = 3000) -> int:
    """1 if some deterministic algorithm has ratio c, -1 if none has, 0 if ``iterations`` ran out before
    either was proved. The search for v is value iteration damped by half, which also settles when the
    play is periodic."""
    m, n = game.m, game.n
    base = game.C[None, :, :] - c * game.delta[:, :, None]            # (S, R, |X|)
    full = np.full((game.states, m ** n), np.inf)
    v = np.zeros(game.W.shape)
    for _ in range(iterations):
        full[:, game.flat] = (base + v[game.nxt]).max(axis=1)         # the adversary's best reply
        step = _close(full, game.MD, m, n)[:, game.flat] - v          # the algorithm's best move: T(v) - v
        if step.max() <= 1e-9:
            return 1
        if step.min() > 1e-9:
            return -1
        v = v + 0.5 * step
        v -= v[0, 0]
    return 0


def best_ratio(game: Game, low: float = 1.0, high: float = 9.0, tol: float = 1e-3) -> float:
    """The best ratio of a deterministic algorithm against the game's request types, by bisection: some
    algorithm has the returned ratio, and none has a ratio smaller by ``tol`` (both proved by ``verdict``)."""
    if verdict(game, high) != 1:
        raise RuntimeError(f"no proof that some algorithm has ratio {high}")
    while high - low > tol:
        mid = 0.5 * (low + high)
        sign = verdict(game, mid)
        if sign == 0:
            raise RuntimeError(f"ratio {mid} is not settled: more iterations are needed")
        low, high = (low, mid) if sign > 0 else (mid, high)
    return high


# One given deterministic policy against the adversary.

class PhaseAutomaton:
    """``online.PhaseTom`` (or, with ``weigh_moves``, Eq. 8 per phase) as a finite automaton over the
    request types of a game with traffic 1 per interval: its state is the placement and the number of
    intervals of each request type in the current phase; a phase ends once it holds theta of traffic."""

    def __init__(self, D: np.ndarray, n: int, mu, requests, theta: float, weights=None, weigh_moves: bool = False):
        self.D, self.n, self.mu, self.theta, self.weigh = np.asarray(D, dtype=float), n, mu, float(theta), weigh_moves
        self.A, self.B, self.hop = _legs(self.D, n, requests, weights)
        self._targets = {}

    def init(self, start):
        return tuple(int(v) for v in start), (0,) * len(self.A)

    def step(self, state, r: int):
        x, counts = state
        cost = chain_cost(self.A[r], self.B[r], self.hop, self.D, x)
        counts = tuple(c + (k == r) for k, c in enumerate(counts))
        if not _reaches(sum(counts), self.theta):
            return (x, counts), cost
        if (x, counts) not in self._targets:
            k = np.asarray(counts, dtype=float)
            self._targets[x, counts] = best_placement(k @ self.A, k @ self.B, k.sum() * self.hop, self.D, self.n, x,
                                                      self.mu if self.weigh else 0.0)
        y = self._targets[x, counts]
        return (y, (0,) * len(counts)), cost + move_cost(self.mu, self.D, x, y)


class LazyAutomaton:
    """``online.Lazy`` as a finite automaton over the request types of a game with traffic 1 per
    interval: its state is the placement and the cost lost since the last move (against each
    interval's optimum); it moves to the last interval's Eq. 1 optimum once the loss reaches
    ``tolerance`` times the cost of moving there. With tolerance 0 it always follows the last interval's
    Eq. 1 optimum, whatever the move costs (``online.TomLast`` weighs the move)."""

    def __init__(self, D: np.ndarray, n: int, mu, requests, tolerance: float = 1.0, weights=None, digits: int = 9):
        self.D, self.n, self.mu, self.tol, self.digits = np.asarray(D, dtype=float), n, mu, float(tolerance), digits
        self.A, self.B, self.hop = _legs(self.D, n, requests, weights)
        self.target = [best_placement(a, b, self.hop, self.D, n) for a, b in zip(self.A, self.B)]
        self.best = [chain_cost(a, b, self.hop, self.D, y) for a, b, y in zip(self.A, self.B, self.target)]

    def init(self, start):
        return tuple(int(v) for v in start), 0.0

    def step(self, state, r: int):
        x, lost = state
        cost = chain_cost(self.A[r], self.B[r], self.hop, self.D, x)
        lost = round(lost + cost - self.best[r], self.digits)
        y = self.target[r]
        move = move_cost(self.mu, self.D, x, y)
        if y != x and _reaches(lost, self.tol * move):
            return (y, 0.0), cost + move
        return (x, lost), cost


class WfaAutomaton:
    """The work function algorithm as a finite automaton over a ``Game``: its state is the pair (index of
    the placement in game.X, work function). After serving a request it moves to a placement y of least
    W_t(y) + alpha * (cost of moving to y), and stays on ties."""

    def __init__(self, game: Game, alpha: float = 1.0):
        self.game, self.alpha = game, float(alpha)
        self._targets = {}

    def init(self, start):
        return self.game.index(start), 0

    def step(self, state, r: int):
        x, w = state
        g = self.game
        now = x, int(g.nxt[w, r])
        if now not in self._targets:
            move = sum(g.MD[j][g.X[x, j], g.X[:, j]] for j in range(g.n))
            score = g.W[now[1]] + self.alpha * move
            y = x if score[x] <= score.min() + 1e-9 * max(1.0, abs(float(score.min()))) else int(np.argmin(score))
            self._targets[now] = y, float(move[y])
        y, moved = self._targets[now]
        return (y, now[1]), float(g.C[r, x]) + moved


@dataclass
class PolicyGame:
    nxt: np.ndarray          # (P, R) next product state
    alg: np.ndarray          # (P, R) the policy's cost (serving the interval, then moving)
    delta: np.ndarray        # (P, R) increase of OPT
    states: list             # (policy state, work function index) of each product state

    @property
    def size(self) -> int:
        return len(self.states)


def build_policy_game(game: Game, automaton, max_states: int = 500_000) -> PolicyGame:
    """The product of a policy automaton and the work functions, reachable from the game's start (state 0)."""
    first = (automaton.init(game.X[game.start]), 0)
    index = {first: 0}
    states, nxt, alg = [first], [], []
    for pstate, w in states:                          # grows while it is read
        row_n, row_a = [], []
        for r in range(len(game.C)):
            ps, cost = automaton.step(pstate, r)
            key = (ps, int(game.nxt[w, r]))
            if key not in index:
                index[key] = len(states)
                states.append(key)
                if len(states) > max_states:
                    raise RuntimeError(f"more than {max_states} product states")
            row_n.append(index[key])
            row_a.append(cost)
        nxt.append(row_n)
        alg.append(row_a)
    return PolicyGame(nxt=np.array(nxt, dtype=np.int64), alg=np.array(alg), delta=game.delta[[w for _, w in states]],
                      states=states)


def _cycles(successor: np.ndarray) -> list[list[int]]:
    """The cycles of a graph in which every node has at most one successor (-1: none)."""
    size = len(successor)
    f = np.append(np.where(successor < 0, size, successor), size)     # node ``size`` ends every path
    for _ in range(size.bit_length()):
        f = f[f]                                                      # 2^k steps: only cycle nodes are left
    out, seen = [], set()
    for u in np.unique(f)[:-1].tolist():
        nodes = []
        while u not in seen:
            seen.add(u)
            nodes.append(u)
            u = int(successor[u])
        if nodes:
            out.append(nodes)
    return out


def policy_ratio(pg: PolicyGame, tol: float = 1e-9, check: int = 16) -> tuple[float, list[tuple[int, int]]]:
    """The largest ratio of the policy's cost to OPT's increase over a cycle (infinite if OPT can stand still
    while the policy pays), and a cycle that attains it as (state, request) pairs.

    For a trial ratio c the payoff of an edge is cost - c * increase, and v holds the longest walks from every
    state (Bellman and Ford). If they stop growing, payoff + v(next) <= v on every edge, so no cycle has a
    ratio above c. Otherwise the edges that define v form a cycle of positive payoff, whose ratio is the next
    c; every c after the first is attained by a cycle, and so is the last."""
    rows, best, cycle = np.arange(pg.size), 0.0, []
    while True:
        payoff = pg.alg - best * pg.delta
        v, successor, request = np.zeros(pg.size), np.full(pg.size, -1), np.zeros(pg.size, dtype=np.int64)
        for k in itertools.count(1):
            total = payoff + v[pg.nxt]
            r = total.argmax(axis=1)
            longer = np.flatnonzero(total[rows, r] > v + tol)
            if len(longer) == 0:
                return best, cycle
            r = r[longer]
            v[longer], successor[longer], request[longer] = total[longer, r], pg.nxt[longer, r], r
            if k % check:
                continue
            found = best
            for nodes in _cycles(successor):
                cost, opt = pg.alg[nodes, request[nodes]].sum(), pg.delta[nodes, request[nodes]].sum()
                ratio = float(cost / opt) if opt > tol else np.inf
                if ratio > found:
                    found, cycle = ratio, [(u, int(request[u])) for u in nodes]
            if found > best:
                best = found
                break
        if np.isinf(best):
            return best, cycle


def witness(pg: PolicyGame, cycle: list[tuple[int, int]], repeats: int) -> list[int]:
    """Request types that lead from the start to the cycle and go round it ``repeats`` times."""
    goal, came = cycle[0][0], {0: None}
    queue = deque([0])
    while goal not in came:
        u = queue.popleft()
        for r, v in enumerate(pg.nxt[u].tolist()):
            if v not in came:
                came[v] = u, r
                queue.append(v)
    path, u = [], goal
    while came[u] is not None:
        u, r = came[u]
        path.append(r)
    return path[::-1] + [r for _, r in cycle] * repeats
