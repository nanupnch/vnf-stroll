"""One live model session shared by a changing group of users: where its state sits and when to move it.

The state is an attention cache that is read and extended at every step, so it exists once. Time runs in short steps.
Placement x costs ``cost[t, x]`` in step t: the delay that distance adds for everyone present. A placement is a site
(n = 1) or a whole chain. Changing it before step t costs ``price[t]`` whatever the distance: a pause for everyone
present, or a second set of accelerators while the model loads. It is free when nobody is present. ``first[t]`` is the
placement next to the first user to arrive in a step that began empty, else -1: today's services put a session there and
leave it there.

Every rule returns one placement per step, chosen from what is known before the step: the costs of the steps before,
``price[t]``, ``first[t]`` and, for ``plan_ahead``, a forecast. All but the timetable and the plan open a busy period
next to its first user.

What is proven (R: at most how many times as much as the cheapest placement the dearest one costs in the same step;
compute time counts):

(A) ``lazy`` costs at most 2R - 1 times the optimum, for any prices, also if they vary over time. Each of its moves
    costs at most what it lost since the one before, so it pays at most sum(2 cost[t, x_t] - min cost[t]). Never moving
    costs at most R times the optimum.
(B) Within one busy period and with a constant price K, ``loss_phases`` with q > 3 costs at most
    q((k + 1)(1 + c/K) + k) times the optimum plus a constant, where k = max(1, ceil(log_g(Dmax/Dmin))), g = (q - 1)/2,
    c is the dearest step and, for chains x and y, D(x, y) = c(x_1, y_1) + c(x_n, y_n) + len(x) + len(y) (2 c(x, y) for
    n = 1). Every user's loops through x and y differ by at most D(x, y) and add up to at least that. The optimum pays
    K/q per phase, by moving or by staying; the rule pays at most K + c on each of the k + 1 placements of a phase, and
    k moves. Why at most k moves: let T_i be the traffic between the phase's start and its i-th move, from x_{i-1} to
    x_i. Both x_i and x_{i+1} have counted less than K/q then, so T_i D(x_i, x_{i+1}) < 2K/q, and
    T_{i+1} D(x_i, x_{i+1}) > K - K/q, as x_i has counted K by the next move. So T_{i+1} > g T_i, while
    T_1 > (K - K/q)/Dmax and T_{k-1} < 2K/(q Dmin): g^(k-1) < Dmax/Dmin. For n = 1 this is the bound known for server
    migration (Bienkowski et al. 2014; Schneider and Schmid 2013).
(C) ``spending_limit`` costs at most (1 + eps) times the rule it is measured against plus ``allowance`` at every moment,
    for any two rules, costs and prices, if ``reserve[t]`` covers what step t can cost at most over that rule and the
    price of a move at step t + 1; both follow from the users present if only so many can arrive per step. Let
    H = (1 + eps) theirs + allowance - own cost. A step on the followed rule starts only if H covers the move there and
    the reserve, so after it H still covers the next move. Returning costs that one move, so H >= 0. While both sit in
    the same place both pay the same and H cannot fall. Measured against ``lazy`` the cost is, by (A), within
    (1 + eps)(2R - 1) times the optimum plus the allowance, whatever the forecast that is followed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOL = 1e-9


@dataclass
class Session:
    cost: np.ndarray      # (steps, placements): what distance costs the users present in each step
    price: np.ndarray     # (steps,): what changing the placement before each step costs
    first: np.ndarray     # (steps,): the placement next to the first user of a step that began empty, else -1

    def __post_init__(self):
        self.low = self.cost.min(axis=1)
        self.best = self.cost.argmin(axis=1)

    def serving(self, path) -> np.ndarray:
        return self.cost[np.arange(len(self.cost)), np.asarray(path)]

    def moving(self, path) -> np.ndarray:
        path = np.asarray(path)
        paid = np.zeros(len(path))
        paid[1:] = self.price[1:] * (path[1:] != path[:-1])
        return paid

    def total(self, path) -> float:
        return float(self.serving(path).sum() + self.moving(path).sum())


def presence(users, steps: int, step: float, places: int):
    """User-minutes per step and place, users present when each step begins, and the place of the first to arrive in a
    step that began empty (else -1), for users given as (start, end, place) in minutes."""
    minutes, present, first = np.zeros((steps, places)), np.zeros(steps), np.full(steps, -1)
    when = np.full(steps, np.inf)
    for start, end, place in users:
        end = min(end, steps * step)
        if end <= start:
            continue
        i, j = int(start // step), min(int(np.ceil(end / step)) - 1, steps - 1)
        minutes[i, place] += min(end, (i + 1) * step) - start
        if j > i:
            minutes[i + 1:j, place] += step
            minutes[j, place] += end - j * step
            present[i + 1:j + 1] += 1
        if start < when[i]:
            when[i], first[i] = start, place
    first[present > 0] = -1
    return minutes, present, first


def optimum(s: Session) -> tuple[float, np.ndarray]:
    """The least cost with every step known in advance, and its placements; the first placement is free."""
    steps, placements = s.cost.shape
    value, stay, source = s.cost[0].copy(), np.zeros((steps, placements), dtype=bool), np.zeros(steps, dtype=int)
    for t in range(1, steps):
        k = int(np.argmin(value))
        jump = value[k] + s.price[t]
        stay[t], source[t] = value <= jump, k
        value = np.minimum(value, jump) + s.cost[t]
    x = int(np.argmin(value))
    total, path = float(value[x]), [x]
    for t in range(steps - 1, 0, -1):
        if not stay[t, x]:
            x = int(source[t])
        path.append(x)
    return total, np.array(path[::-1])


def best_fixed(s: Session) -> int:
    """The best placement that never changes, in hindsight."""
    return int(s.cost.sum(axis=0).argmin())


def first_joiner(s: Session, start: int = 0, correct_after: int = 0) -> list[int]:
    """Today's practice: next to the first user of every busy period, never moved while somebody is present. With
    ``correct_after`` the choice is corrected once per period, that many steps after its start, to the best placement
    for the traffic since then."""
    total = np.vstack([np.zeros(s.cost.shape[1]), np.cumsum(s.cost, axis=0)])
    path, x, opened = [], start, -1
    for t, f in enumerate(s.first.tolist()):
        if f >= 0:
            x, opened = f, t
        elif correct_after and opened >= 0 and t == opened + correct_after:
            counted = total[t] - total[opened]
            x = int(counted.argmin()) if counted.min() < counted[x] - TOL else x
        path.append(x)
    return path


def _reactive(s: Session, start: int, move) -> list[int]:
    """Next to the first user of a busy period; before any other step t at ``move(t, x)``, x being the last one."""
    path, x = [], start
    for t, f in enumerate(s.first.tolist()):
        x = f if f >= 0 else move(t, x) if t else x
        path.append(x)
    return path


def follow(s: Session, start: int = 0) -> list[int]:
    """Always at the best placement for the last step."""
    return _reactive(s, start, lambda t, x: int(s.best[t - 1]) if s.low[t - 1] < s.cost[t - 1, x] - TOL else x)


def payback(s: Session, steps: float, start: int = 0) -> list[int]:
    """To the last step's best placement if ``steps`` more steps like the last one would repay the move."""
    def move(t, x):
        gain = s.cost[t - 1, x] - s.low[t - 1]
        return int(s.best[t - 1]) if gain > TOL and gain * steps >= s.price[t] - TOL else x
    return _reactive(s, start, move)


def lazy(s: Session, tolerance: float = 1.0, start: int = 0) -> list[int]:
    """Rent or buy: to the last step's best placement once the cost lost since the last move covers the move."""
    path, x, lost = [], start, 0.0
    for t, f in enumerate(s.first.tolist()):
        if t:
            lost += s.cost[t - 1, x] - s.low[t - 1]
        if f >= 0:
            x, lost = f, 0.0
        elif t and s.low[t - 1] < s.cost[t - 1, x] - TOL and lost >= tolerance * s.price[t] - TOL:
            x, lost = int(s.best[t - 1]), 0.0
        path.append(x)
    return path


def follower(s: Session, start: int = 0) -> list[int]:
    """Schneider and Schmid's rule: once the cost since the last reset reaches the price, to the best placement for that
    traffic, and start counting again."""
    total = np.vstack([np.zeros(s.cost.shape[1]), np.cumsum(s.cost, axis=0)])
    path, x, since = [], start, 0
    for t, f in enumerate(s.first.tolist()):
        if f >= 0:
            x, since = f, t
        elif t:
            counted = total[t] - total[since]
            if counted[x] > TOL and counted[x] >= s.price[t] - TOL:
                x, since = int(counted.argmin()), t
        path.append(x)
    return path


def loss_phases(s: Session, q: float = 5.0, start: int = 0) -> list[int]:
    """Counts what every placement would have cost since the phase began. Leaves a placement once its count reaches the
    price, for the least count; the phase ends once every count reaches price / q."""
    total = np.vstack([np.zeros(s.cost.shape[1]), np.cumsum(s.cost, axis=0)])
    path, x, begin = [], start, 0
    for t, f in enumerate(s.first.tolist()):
        if f >= 0:
            x, begin = f, t
        elif t:
            counted = total[t] - total[begin]
            if counted.min() * q >= s.price[t] - TOL:
                begin = t
            elif counted[x] >= s.price[t] - TOL:
                x = int(counted.argmin())
        path.append(x)
    return path


def plan_ahead(s: Session, blocks, cost_ahead, price_ahead, start: int = 0, move: bool = True) -> list[int]:
    """Before every step the optimum of the forecast from there on, and its first move. ``blocks`` are the lengths of
    the forecast's blocks, ``cost_ahead[t, k, x]`` the cost expected in block k per unit of time and
    ``price_ahead[t, k]`` the price of a move at its beginning, both as expected before step t. Without ``move`` it
    only chooses where to open."""
    value = np.zeros((len(s.cost), s.cost.shape[1]))
    for k in reversed(range(len(blocks))):                               # value: from block k on, being there in it
        value = value + blocks[k] * cost_ahead[:, k]
        if k and move:                                                   # ... or having to move there for it
            value = np.minimum(value, value.min(axis=1, keepdims=True) + price_ahead[:, k, None])
    low, best, path, x = value.min(axis=1), value.argmin(axis=1).tolist(), [], start
    for t, f in enumerate(s.first.tolist()):
        if f >= 0 or (move and t and value[t, x] > low[t] + s.price[t] + TOL):
            x = best[t]
        path.append(x)
    return path


def spending_limit(s: Session, followed, today, eps: float, reserve, allowance: float) -> tuple[list[int], int]:
    """Follows the placements ``followed`` as long as the own cost stays within (1 + eps) times that of ``today`` plus
    ``allowance``; otherwise sits where ``today`` sits. Returns the placements and the number of changes between the
    two.

    Before a step on ``followed`` the budget must cover the move there and ``reserve`` (one number, or one per step),
    and to come back to it one move more. Both rules run side by side and see only the past."""
    reserve = np.broadcast_to(reserve, len(s.price)).tolist()
    path, own, other, using, changes, x = [], 0.0, 0.0, True, 0, today[0]
    for t, (f, r) in enumerate(zip(followed, today)):
        price = float(s.price[t]) if t else 0.0
        budget = (1 + eps) * other + allowance - own
        ok = budget >= price * ((f != x) + (not using)) + reserve[t] - TOL
        changes += ok != using
        using, y = ok, f if ok else r
        own += price * (y != x) + s.cost[t, y]
        other += price * (t > 0 and r != today[t - 1]) + s.cost[t, r]
        path.append(y)
        x = y
    return path, changes


def daily_plan(cost: np.ndarray, price: np.ndarray, day: int, rounds: int = 3) -> np.ndarray:
    """A timetable from earlier traffic: the optimum of the mean day, repeated until it closes on itself."""
    days = len(cost) // day
    mean = cost[:days * day].reshape(days, day, -1).mean(axis=0)
    fee = price[:days * day].reshape(days, day).mean(axis=0)
    _, path = optimum(Session(np.tile(mean, (rounds, 1)), np.tile(fee, rounds), np.full(rounds * day, -1)))
    return path[(rounds // 2) * day:(rounds // 2 + 1) * day]
