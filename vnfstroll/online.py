"""Online migration of one chain when each placement is chosen before its interval's traffic is seen.

Model (a) of PLAN.md, Step 1: before interval t the policy fixes the placement p^t (candidate indices),
pays sum_j mu_j c(p^{t-1}_j, p^t_j) to get there and then C_t(p^t) = A_t(p_1) + B_t(p_n) + the cost of its
hops; only then does it see interval t's traffic. ``mu`` is one moving cost per unit of distance or one per
function; the hops carry Lambda_t each (Eq. 1) or Lambda_t w_h (weighted hops, ``ChainInstance.weights``).

Policies (``run`` drives them; none of them looks at an interval before placing the chain for it):
- ``NeverMove``;
- ``TomLast``: the exact TOM optimum (Eq. 8) for the last interval's traffic;
- ``Lazy``: rent or buy: stay until the cost lost since the last move, against each interval's own optimum,
  reaches the cost of moving to the last interval's optimum; then move there;
- ``Nom``: Tziritas et al.'s rule for one service on a tree, for a chain whose functions each move at
  most one link at a time;
- ``PhaseTom``: sum the traffic since the last phase ended; once it reaches theta (beta times the cost of
  moving the whole chain by one unit of distance), move to the exact optimum for the phase's summed traffic;
- ``ShapePhase``: the same phases, choosing in O(n m) time among 2m fixed shapes and the current placement;
- ``PageLift``: the same phases for one page that pays A + B, which the chain follows with a fixed shape;
- ``SplitLift``, ``MultiSplitLift``: two or more pages, one per block of the chain between light hops;
- ``FollowPredictions``: plays a predicted placement for every interval, given before the interval;
- ``Guarded``: runs two policies side by side and follows one of them.

``bounds.py`` states and proves what is guaranteed about them.
"""

from __future__ import annotations

import numpy as np

from .exact.pruned import best_chain
from .instance import ChainInstance
from .reduction import multi_split_place, shape_table, split_blocks

_TOL = 1e-9


def _reaches(value: float, level: float) -> bool:
    """value >= level up to rounding."""
    return value >= level - _TOL * max(1.0, abs(level))


def chain_cost(A: np.ndarray, B: np.ndarray, rate, D: np.ndarray, p) -> float:
    """Eq. 1 cost of placement p; ``rate`` is the traffic on every hop, or an (n - 1,) array with the
    traffic on each hop (weighted hops)."""
    p = np.asarray(p, dtype=np.int64)
    return float(A[p[0]] + B[p[-1]] + (np.asarray(rate, dtype=float) * D[p[:-1], p[1:]]).sum())


def move_cost(mu, D: np.ndarray, p, q) -> float:
    """sum_j mu_j c(p_j, q_j); ``mu`` is one moving cost per unit of distance or one per function."""
    return float((np.asarray(mu, dtype=float) * D[np.asarray(p, dtype=np.int64), np.asarray(q, dtype=np.int64)]).sum())


def total_mu(mu, n: int) -> float:
    """sum_j mu_j: the cost of moving the whole chain by one unit of distance."""
    return float(np.broadcast_to(np.asarray(mu, dtype=float), (n,)).sum())


def best_placement(A: np.ndarray, B: np.ndarray, rate, D: np.ndarray, n: int,
                   current=None, mu=0.0) -> tuple[int, ...]:
    """Exact minimizer of Eq. 1 (Eq. 8 if ``current`` and ``mu`` are given) on distinct candidates. The
    current placement is kept when it is optimal. ``rate`` and ``mu`` may be per hop and per function."""
    W = np.zeros((n, len(A)))
    W[0] += A
    W[n - 1] += B
    if current is not None and np.any(np.asarray(mu) > 0):
        W = W + np.asarray(mu, dtype=float).reshape(-1, 1) * D[np.asarray(current, dtype=np.int64)]
    value, x = best_chain(W, rate, D)
    if current is not None and _reaches(value, chain_cost(A, B, rate, D, current)):
        return tuple(int(v) for v in current)
    return tuple(int(v) for v in x)


def _traffic_key(inst: ChainInstance) -> tuple[bytes, bytes, bytes]:
    return inst.A.tobytes(), inst.B.tobytes(), np.asarray(inst.hop_rates).tobytes()


class Policy:
    name = "policy"

    def __init__(self, start, mu, D: np.ndarray, n: int):
        self.cur = tuple(int(v) for v in start)
        self.mu, self.D, self.n = mu, D, n
        self.mu_total = total_mu(mu, n)

    def place(self) -> tuple[int, ...]:
        return self.cur

    def observe(self, inst: ChainInstance) -> None:
        pass


def run(policy: Policy, intervals: list[ChainInstance]) -> tuple[list[tuple[int, ...]], float, float]:
    """Drive a policy over the intervals: its path, serving cost and moving cost."""
    D, path, serve, move = policy.D, [], 0.0, 0.0
    previous = np.array(policy.cur)
    for inst in intervals:
        p = policy.place()
        move += move_cost(policy.mu, D, previous, p)
        serve += chain_cost(inst.A, inst.B, inst.hop_rates, D, p)
        path.append(p)
        previous = np.array(p)
        policy.observe(inst)
    return path, serve, move


class NeverMove(Policy):
    name = "never move"


class TomLast(Policy):
    """Eq. 8 on the last interval's traffic."""
    name = "TOM, last interval"

    def __init__(self, *args):
        super().__init__(*args)
        self._cache = {}

    def observe(self, inst):
        key = (*_traffic_key(inst), self.cur)
        if key not in self._cache:
            self._cache[key] = best_placement(inst.A, inst.B, inst.hop_rates, self.D, self.n, self.cur, self.mu)
        self.cur = self._cache[key]


class Lazy(Policy):
    """Rent or buy, decided after each interval: move to the last interval's optimum once the cost lost
    since the last move, against each interval's own optimum, reaches ``tolerance`` times the cost of moving
    there. The trigger has the form used by Zhang et al. (JSAC 2013) and by Zhang, Liu and Zeng (ToN 2021);
    the loss and the target are our own.
    The target is the first optimum that ``best_placement`` finds, so once the loss covers it the chain also
    moves between equally good placements, for instance after an interval without traffic."""
    name = "lazy"

    def __init__(self, start, mu, D, n, tolerance: float = 1.0):
        super().__init__(start, mu, D, n)
        self.tolerance = tolerance
        if tolerance != 1:
            self.name = f"lazy, tolerance {tolerance:g}"
        self.lost = 0.0
        self._cache = {}

    def observe(self, inst):
        rate, key = inst.hop_rates, _traffic_key(inst)
        if key not in self._cache:
            self._cache[key] = best_placement(inst.A, inst.B, rate, self.D, self.n)
        target = self._cache[key]
        self.lost += (chain_cost(inst.A, inst.B, rate, self.D, self.cur)
                      - chain_cost(inst.A, inst.B, rate, self.D, target))
        if target != self.cur and _reaches(self.lost, self.tolerance * move_cost(self.mu, self.D, self.cur, target)):
            self.cur, self.lost = target, 0.0


def adjacency(D: np.ndarray) -> list[np.ndarray]:
    """For each candidate, the candidates one link away: no third candidate lies on a shortest path
    between them."""
    m = len(D)
    out = []
    for v in range(m):
        via = D[v][:, None] + D            # via[w, u] = c(v, w) + c(w, u)
        np.fill_diagonal(via, np.inf)       # w = u
        via[v, :] = np.inf                  # w = v
        direct = D[v] + _TOL * np.maximum(1.0, D[v])
        out.append(np.flatnonzero((D[v] > 0) & (via.min(axis=0) > direct)))
    return out


class Nom(Policy):
    """NOM (Tziritas et al., TCC 2020) for a chain. NOM keeps, for one service on a tree, a counter per
    neighbouring node of what serving from there would have saved, moves one hop once a counter reaches
    twice the cost of the move, and restarts its counters once accumulated traffic reaches 3.5 times the
    moving cost per link. Here the neighbours are the placements in which every function moves at most one
    link and the functions stay on distinct nodes (one function at a time cannot advance a chain along a
    path: the node ahead is taken, and moving the front function alone saves nothing), and the counters
    restart at ``reset`` * sum_j mu_j."""
    name = "NOM"

    def __init__(self, start, mu, D, n, benefit: float = 2.0, reset: float = 3.5, adj=None):
        super().__init__(start, mu, D, n)
        self.benefit, self.reset = benefit, reset
        self.adj = adjacency(D) if adj is None else adj
        self._neighbours()

    def _neighbours(self):
        options = [np.concatenate(([v], self.adj[v])) for v in self.cur]
        grid = np.stack(np.meshgrid(*options, indexing="ij"), axis=-1).reshape(-1, self.n)
        distinct = np.ones(len(grid), dtype=bool)
        for j in range(self.n):
            for i in range(j + 1, self.n):
                distinct &= grid[:, j] != grid[:, i]
        self.nb = grid[distinct]
        shift = self.D[np.array(self.cur)[None, :], self.nb]
        self.hops = shift.sum(axis=1)
        self.price = (np.asarray(self.mu, dtype=float) * shift).sum(axis=1)
        self.gain, self.T = np.zeros(len(self.nb)), 0.0

    def observe(self, inst):
        nb, rate, price = self.nb, inst.hop_rates, self.price
        cost = (inst.A[nb[:, 0]] + inst.B[nb[:, -1]]
                + (np.asarray(rate, dtype=float) * self.D[nb[:, :-1], nb[:, 1:]]).sum(axis=1))
        self.gain += chain_cost(inst.A, inst.B, rate, self.D, self.cur) - cost
        self.T += inst.total_rate
        ready = (self.hops > 0) & (self.gain >= self.benefit * price - _TOL * np.maximum(1.0, self.benefit * price))
        if ready.any():
            k = int(np.argmax(np.where(ready, self.gain / np.where(price > 0, price, 1.0), -np.inf)))
            self.cur = tuple(int(v) for v in nb[k])
            self._neighbours()
        elif _reaches(self.T, self.reset * self.mu_total):
            self.gain, self.T = np.zeros(len(self.nb)), 0.0


class _Phases(Policy):
    """Sums the traffic of the current phase; a phase ends once its traffic reaches theta, by default
    beta * sum_j mu_j (beta * n * mu with one moving cost). For Theorem 2 with weighted hops pass ``theta`` =
    ``bounds.weighted_theta``."""

    def __init__(self, start, mu, D, n, beta: float = 1.0, theta: float | None = None):
        super().__init__(start, mu, D, n)
        self.beta = beta
        self.theta = beta * self.mu_total if theta is None else float(theta)
        self._reset()
        self.phases = []   # (first interval, last interval, target) of every finished phase
        self._t, self._first = 0, 0

    def _reset(self):
        m = len(self.D)
        self.A, self.B, self.T, self.R = np.zeros(m), np.zeros(m), 0.0, 0.0

    def observe(self, inst):
        self.A = self.A + inst.A
        self.B = self.B + inst.B
        self.T += inst.total_rate
        self.R = self.R + inst.hop_rates
        if _reaches(self.T, self.theta):
            self.cur = self.target()
            self.phases.append((self._first, self._t, self.cur))
            self._first = self._t + 1
            self._reset()
        self._t += 1


class PhaseTom(_Phases):
    """Move to the exact TOP optimum for the traffic of each phase (Theorem 2). With ``weigh_moves``
    the target is the TOM optimum instead (Eq. 8 with the phase's traffic; Theorem 2b)."""
    name = "phase TOM"

    def __init__(self, start, mu, D, n, beta: float = 1.0, weigh_moves: bool = False, theta: float | None = None):
        super().__init__(start, mu, D, n, beta, theta)
        self.weigh = weigh_moves
        self.name = ("phase TOM" + (f", beta = {beta:g}" if beta != 1 else "")
                     + (", moves weighed" if weigh_moves else ""))
        self._cache = {}

    def target(self):
        key = (self.A.tobytes(), self.B.tobytes(), np.asarray(self.R).tobytes(), self.cur)
        if key not in self._cache:
            self._cache[key] = best_placement(self.A, self.B, self.R, self.D, self.n, self.cur,
                                              self.mu if self.weigh else 0.0)
        return self._cache[key]


class ShapePhase(_Phases):
    """Move to the cheapest breadth-first shape (``reduction.shape``) or reversed shape for each phase's
    summed traffic, or stay if that is as cheap, in O(n m) time per phase (Theorem 2 for Eq. 1 on unit links)."""
    name = "shape phase"

    def __init__(self, start, mu, D, n, beta: float = 1.0, shapes: np.ndarray | None = None,
                 theta: float | None = None):
        super().__init__(start, mu, D, n, beta, theta)
        base = shape_table(D, n) if shapes is None else np.asarray(shapes, dtype=np.int64)
        self.shapes = np.concatenate([base, base[:, ::-1]], axis=0) if n > 1 else base
        self.hops = D[self.shapes[:, :-1], self.shapes[:, 1:]]
        self.name = "shape phase" + (f", beta = {beta:g}" if beta != 1 else "")

    def target(self):
        costs = self.A[self.shapes[:, 0]] + self.B[self.shapes[:, -1]] + (self.hops * self.R).sum(axis=1)
        k = int(np.argmin(costs))
        if _reaches(float(costs[k]), chain_cost(self.A, self.B, self.R, self.D, self.cur)):
            return self.cur
        return tuple(int(v) for v in self.shapes[k])


def _page_target(cost: np.ndarray, page: int) -> int:
    """The cheapest node for a page, or where it is if that is as cheap."""
    z = int(np.argmin(cost))
    return page if _reaches(float(cost[z]), float(cost[page])) else z


class PageLift(_Phases):
    """Move the heavy page to the optimum of each phase; the chain follows with a fixed shape (Theorem 4
    with ``theta`` = ``bounds.page_theta``). ``pages`` records the page's position after every phase."""
    name = "page lift"

    def __init__(self, start, mu, D, n, beta: float = 1.0, shapes: np.ndarray | None = None,
                 theta: float | None = None):
        super().__init__(start, mu, D, n, beta, theta)
        self.shapes = shape_table(D, n) if shapes is None else shapes
        self.anchor = self.page = int(start[0])
        self.pages = []

    def target(self):
        self.page = _page_target(self.A + self.B, self.page)
        self.pages.append(self.page)
        if self.D[self.page, self.anchor] >= self.n:
            self.anchor = self.page
        return tuple(int(v) for v in self.shapes[self.anchor])


class _Pages(Policy):
    """Several pages, each serving its own cost by phases of ``theta[r]`` traffic; page r's anchor jumps to it
    once it is ``tau[r]`` or more away, and the chain sits on ``chain(anchors)`` from the first interval's end.
    ``trace`` records the pages and anchors in effect during each interval."""

    def __init__(self, start, mu, D, n, theta, tau, pages):
        super().__init__(start, mu, D, n)
        self.theta, self.tau = tuple(float(x) for x in theta), tuple(int(x) for x in tau)
        self.pages = [int(v) for v in pages]
        self.anchors = list(self.pages)
        self.trace = []
        self._sum = [np.zeros(len(D)) for _ in self.pages]
        self._T = [0.0] * len(self.pages)

    def observe(self, inst):
        self.trace.append((tuple(self.pages), tuple(self.anchors)))
        for r, cost in enumerate(self.page_costs(inst)):
            self._sum[r] = self._sum[r] + cost
            self._T[r] += inst.total_rate
            if _reaches(self._T[r], self.theta[r]):
                self.pages[r] = _page_target(self._sum[r], self.pages[r])
                if self.D[self.pages[r], self.anchors[r]] >= self.tau[r]:
                    self.anchors[r] = self.pages[r]
                self._sum[r], self._T[r] = np.zeros(len(self.D)), 0.0
        self.cur = self.chain(tuple(self.anchors))


class SplitLift(_Pages):
    """Theorem 5: split the chain at hop h. The left page follows the entry traffic and the right one the exit
    traffic (``theta`` = ``bounds.split_theta``), and the chain sits on ``table[y_L, y_R]``
    (``reduction.split_table``). Default: ``tau`` = the groups' sizes, ``pages`` = the start's ends."""
    name = "split lift"

    def __init__(self, start, mu, D, n, table: np.ndarray, h: int, theta, tau=None, pages=None):
        super().__init__(start, mu, D, n, theta, (h, n - h) if tau is None else tau,
                         (start[0], start[-1]) if pages is None else pages)
        self.table = table

    def page_costs(self, inst):
        return inst.A, inst.B

    def chain(self, anchors):
        return tuple(int(v) for v in self.table[anchors])


class MultiSplitLift(_Pages):
    """Proposition 5k: one page per block of the chain between the light hops ``splits``, with the entry and
    exit weights of ``reduction.split_blocks`` and ``theta`` = ``bounds.multi_split_theta``; the blocks sit where
    ``reduction.multi_split_place`` puts them around their anchors. Default: ``tau`` = n for every block,
    ``pages`` = each block's first function (the last block's: its last)."""
    name = "multi-split lift"

    def __init__(self, start, mu, D, n, w, splits, theta, tau=None, pages=None):
        self.w = np.asarray(w, dtype=float)
        self.splits, blocks, self.page_w = split_blocks(self.w, splits)
        if pages is None:
            pages = [start[B[0]] for B in blocks[:-1]] + [start[-1]]
        super().__init__(start, mu, D, n, theta, (n,) * len(blocks) if tau is None else tau, pages)
        self._paths, self._chains = {}, {}

    def page_costs(self, inst):
        w = self.w
        return [(wl / w[0] if wl else 0.0) * inst.A + (wr / w[-1] if wr else 0.0) * inst.B for wl, wr in self.page_w]

    def chain(self, anchors):
        if anchors not in self._chains:
            self._chains[anchors] = multi_split_place(self.D, self.w, self.splits, self.mu, anchors, self._paths)
        return self._chains[anchors]


class FollowPredictions(Policy):
    """Plays the predicted placement of every interval (Theorem 3 (i)). ``predicted`` holds one placement
    per interval; subclasses may override ``predict`` to form predictions online."""
    name = "follow predictions"

    def __init__(self, start, mu, D, n, predicted=None):
        super().__init__(start, mu, D, n)
        self.predicted = predicted
        self._t = 0

    def predict(self, t: int) -> tuple[int, ...]:
        return tuple(int(v) for v in self.predicted[t])

    def place(self):
        self.cur = self.predict(self._t)
        return self.cur

    def observe(self, inst):
        self._t += 1


class Guarded(Policy):
    """Follows ``follow`` (F) unless its cost runs ahead of ``fallback``'s (R): switches to R once
    F' > R' / eps + gamma and back once F' <= R' / eps (Theorem 3 (ii)). Both run on the same intervals
    whichever is followed.

    F' and R' are the costs so far (serving and moving) minus a floor that both must pay: with ``floor`` =
    ``"min"`` the interval's own optimum min_p C_t(p), with ``"none"`` nothing (at eps = 1 the floor cancels, so
    it only matters with restarts). Without ``gamma``, the first interval that has traffic, or before which F or R
    moves, sets it to ``gamma_scale`` * (span_0 + 3 Delta): span_0 bounds how much two placements' costs can differ
    in that interval and Delta is the cost of moving the whole chain across the network. With ``rounds`` = K the
    comparison restarts once both F' and R' have grown by at least K gamma since the round began (Theorem 3 (iv))."""

    def __init__(self, follow: Policy, fallback: Policy, eps: float, gamma: float | None = None,
                 name: str | None = None, rounds: float | None = None, floor: str = "min",
                 gamma_scale: float = 1.0, floor_cache: dict | None = None):
        if floor not in ("none", "min"):
            raise ValueError("floor must be 'none' or 'min'")
        super().__init__(follow.cur, follow.mu, follow.D, follow.n)
        self.pols = (follow, fallback)
        self.eps, self.gamma, self.rounds = eps, gamma, rounds
        self.floor, self.gamma_scale = floor, gamma_scale
        self._floor_cache = {} if floor_cache is None else floor_cache
        self.name = name or f"guarded ({follow.name}; {fallback.name})"
        self.costs = [0.0, 0.0]          # F and R
        self.excess_costs = [0.0, 0.0]   # F' and R'
        self.round_costs = [0.0, 0.0]    # F' and R' since the round began
        self.round_log = []              # (F', R') of every finished round
        self.floor_total = 0.0
        self._prev = [np.array(follow.cur), np.array(fallback.cur)]
        self.using, self.switches = 0, 0
        self.followed = []               # index of the followed policy, per interval

    @property
    def restarts(self) -> int:
        return len(self.round_log)

    def _interval_floor(self, inst: ChainInstance) -> float:
        if self.floor == "none":
            return 0.0
        key = _traffic_key(inst)
        if key not in self._floor_cache:
            best = best_placement(inst.A, inst.B, inst.hop_rates, self.D, self.n)
            self._floor_cache[key] = chain_cost(inst.A, inst.B, inst.hop_rates, self.D, best)
        return self._floor_cache[key]

    def _default_gamma(self, inst: ChainInstance) -> float:
        off = self.D[~np.eye(len(self.D), dtype=bool)]
        hops = float(np.sum(np.broadcast_to(np.asarray(inst.hop_rates, dtype=float), (self.n - 1,))))
        span = float(np.ptp(inst.A) + np.ptp(inst.B)) + hops * float(off.max() - off.min())
        return self.gamma_scale * (span + 3.0 * self.mu_total * float(off.max()))

    def place(self):
        self._now = [pol.place() for pol in self.pols]
        self.cur = self._now[self.using]
        self.followed.append(self.using)
        return self.cur

    def observe(self, inst):
        floor = self._interval_floor(inst)
        self.floor_total += floor
        for i, pol in enumerate(self.pols):
            p = np.array(self._now[i])
            cost = move_cost(self.mu, self.D, self._prev[i], p) + chain_cost(inst.A, inst.B, inst.hop_rates, self.D, p)
            excess = max(0.0, cost - floor)
            self.costs[i] += cost
            self.excess_costs[i] += excess
            self.round_costs[i] += excess
            self._prev[i] = p
            pol.observe(inst)
        if self.gamma is None:
            if inst.total_rate <= 0 and max(self.round_costs) <= 0:
                return
            self.gamma = self._default_gamma(inst)
        F, R = self.round_costs
        if self.rounds is not None and self.gamma > 0 and min(F, R) >= self.rounds * self.gamma:
            self.round_log.append((F, R))
            self.round_costs = [0.0, 0.0]
            if self.using == 1:
                self.using, self.switches = 0, self.switches + 1
        elif self.using == 0 and F > R / self.eps + self.gamma:
            self.using, self.switches = 1, self.switches + 1
        elif self.using == 1 and F <= R / self.eps:
            self.using, self.switches = 0, self.switches + 1
