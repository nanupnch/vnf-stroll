"""Lagrangian lower bound for several chains sharing switch capacity.

Relaxing the capacity constraints sum_l load_l(v) <= cap(v) with prices mu(v) >= 0 splits the joint
problem into one chain per subproblem:

    L(mu) = sum_l min_p [ C_l(p) + sum_j mu(p_j) ] - sum_v mu(v) cap(v)  <=  OPT   for every mu >= 0.

Each priced chain is solved by a dynamic program over (previous switch, current switch) that forbids a
switch from following itself or the switch before it. That allows some placements with a repeated
switch, so it is a relaxation of the chain problem and L(mu) computed with it is still a lower bound.
When its minimizer has distinct switches it is the exact chain optimum. The prices are improved by
subgradient steps; the bound is the largest L(mu) seen. Optional final iterations price the chains
whose minimizer repeats a switch exactly (``chain_bnb.place_chain``), which can only raise L(mu).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..instance import ChainInstance
from .chain_bnb import place_chain


def priced_chain(inst: ChainInstance, price: np.ndarray) -> tuple[float, np.ndarray]:
    """Minimum of C(p) + sum_j price[p_j] over placements p with p_j != p_(j+1) and p_j != p_(j+2),
    and a minimizing placement (candidate indices). A lower bound on the priced chain optimum, equal to
    it when the placement has distinct switches."""
    m, n, lam = inst.m, inst.n, inst.total_rate
    if inst.node_cost is not None:
        raise ValueError("priced_chain adds its own node costs")
    if n == 1:
        total = inst.A + inst.B + price
        i = int(np.argmin(total))
        return float(total[i]), np.array([i])
    step = lam * inst.D + price[None, :]  # step[u, w]: move from u to w and pay w's price
    np.fill_diagonal(step, np.inf)
    V = (inst.A + price)[:, None] + step  # V[prev, cur] after two positions
    back = []
    for _ in range(n - 2):
        # best and second-best predecessor of each cur, so that prev != next can be enforced
        order = np.argsort(V, axis=0)
        first, second = order[0], order[1]
        cols = np.arange(m)
        best1, best2 = V[first, cols], V[second, cols]
        # new[cur, w] = min_{prev != w} V[prev, cur] + step[cur, w]
        use_second = first[:, None] == cols[None, :]
        base = np.where(use_second, best2[:, None], best1[:, None])
        new = base + step
        back.append(np.where(use_second, second[:, None], first[:, None]))
        V = new
    total = V + inst.B[None, :]
    prev, cur = np.unravel_index(int(np.argmin(total)), total.shape)
    value = float(total[prev, cur])
    path = [int(cur), int(prev)]
    for b in reversed(back):
        path.append(int(b[path[-1], path[-2]]))
    return value, np.array(path[::-1])


@dataclass
class LagrangianResult:
    bound: float
    price: np.ndarray
    iterations: int
    seconds: float
    exact_chains: int  # chains whose priced minimizer had distinct switches at the best prices
    history: list = field(default_factory=list)


def lagrangian_bound(chains: list[ChainInstance], capacity, upper: float, iterations: int = 300,
                     theta: float = 1.0, patience: int = 20, time_limit: float | None = None,
                     equality: bool | None = None, exact_iterations: int = 0) -> LagrangianResult:
    """Subgradient ascent on L(mu) with Polyak steps towards ``upper`` (a known solution's cost).
    theta is halved after ``patience`` iterations without improvement.

    When the chains need every slot (sum of n_l == sum of cap), every feasible placement fills every
    switch exactly, so the capacity constraints hold with equality and the prices may be negative
    (``equality``, chosen automatically by default). This can only raise the bound.

    After the main iterations (and outside ``time_limit``), ``exact_iterations`` more start from the
    best prices with each chain priced exactly whenever the dynamic program's minimizer repeats a
    switch; ``exact_chains`` then counts the chains priced exactly by either method."""
    start = time.perf_counter()
    m = chains[0].m
    cap = np.broadcast_to(np.asarray(capacity, dtype=float), (m,))
    if equality is None:
        equality = sum(ch.n for ch in chains) == cap.sum()
    price = np.zeros(m)
    best, best_price, best_exact, since = -np.inf, price.copy(), 0, 0
    history = []
    it = done = 0
    polishing = False
    while True:
        if not polishing and (done >= iterations or (time_limit and time.perf_counter() - start > time_limit)):
            if not exact_iterations:
                break
            polishing, done = True, 0
            price, since, theta = best_price.copy(), 0, max(theta, 0.25)
        if polishing and done >= exact_iterations:
            break
        it += 1
        done += 1
        load = np.zeros(m)
        value, exact = -float(price @ cap), 0
        for ch in chains:
            v, p = priced_chain(ch, price)
            if len(set(p.tolist())) == len(p):
                exact += 1
            elif polishing:
                v, p = place_chain(ch, None, price=price)
                exact += 1
            value += v
            np.add.at(load, p, 1.0)
        history.append(value)
        if value > best + 1e-9 * abs(best if np.isfinite(best) else 1.0):
            best, best_price, best_exact, since = value, price.copy(), exact, 0
        else:
            since += 1
            if since >= patience:
                theta, since = theta / 2, 0
        g = load - cap
        if not equality:
            g[(price <= 0) & (g < 0)] = 0.0  # prices stay non-negative
        norm = float(g @ g)
        if norm == 0 or theta < 1e-4:
            if polishing or not exact_iterations:
                break
            done = iterations  # go on to the exact iterations
            continue
        price = price + theta * (upper - value) / norm * g
        if not equality:
            price = np.maximum(0.0, price)
    return LagrangianResult(best, best_price, it, time.perf_counter() - start, best_exact, history)
