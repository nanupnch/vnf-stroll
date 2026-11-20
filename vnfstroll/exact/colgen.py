"""Column generation for several chains sharing switch capacity.

Master problem: every chain picks one of its placements (a column) and a switch holds at most cap(v)
VNFs. Its linear relaxation is solved over a growing set of columns. The capacity duals are prices,
and a chain's new column is its cheapest placement under those prices, found exactly by
``chain_bnb.place_chain``. For any prices,

    sum_l min_p [ C_l(p) + sum_j price(p_j) ] - sum_v price(v) cap(v)

is a lower bound on the joint optimum (the Lagrangian bound of ``lagrangian.py``, here with every
chain priced exactly); when no column prices out, the value of the relaxation equals it and is the best
such bound. ``restricted_master`` then solves the master with integer variables over the columns
found, which gives a feasible joint placement (price and branch).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from ..instance import ChainInstance, MultiSolution
from .chain_bnb import place_chain


@dataclass
class ColgenResult:
    bound: float  # best lower bound seen
    lp_value: float  # value of the relaxation over the columns generated (an upper bound on the bound)
    converged: bool  # no column priced out: bound == lp_value up to the tolerance
    columns: list  # per chain, a list of placements (tuples of candidate indices)
    price: np.ndarray  # capacity prices at the best bound
    iterations: int
    seconds: float
    history: list = field(default_factory=list)  # (lp value, bound) per iteration


def _matrix(columns, m: int):
    """Constraint matrices of the master over ``columns``: one row per chain (pick one column), one per
    switch (capacity)."""
    owner, rows, cols = [], [], []
    k = 0
    for i, cols_i in enumerate(columns):
        for p in cols_i:
            owner.append(i)
            rows += list(p)
            cols += [k] * len(p)
            k += 1
    owner = np.array(owner)
    pick = coo_matrix((np.ones(k), (owner, np.arange(k))), shape=(len(columns), k)).tocsr()
    use = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, k)).tocsr()
    return owner, pick, use


def column_generation(chains: list[ChainInstance], capacity, start, max_iterations: int = 1000,
                      time_limit: float | None = None, tol: float = 1e-7, extra=None) -> ColgenResult:
    """``start``: a feasible joint placement (one tuple of node ids per chain), so the first master is
    feasible. ``extra``: further placements per chain (candidate indices) to start with, for example
    those met during a search. Stops when no chain has a column with reduced cost below -tol (relative
    to the mean chain cost), or at the iteration or time limit; the bound is valid in every case."""
    t0 = time.perf_counter()
    m, L = chains[0].m, len(chains)
    cap = np.broadcast_to(np.asarray(capacity, dtype=float), (m,))
    columns = [[tuple(int(x) for x in ch.index_of(p))] for ch, p in zip(chains, start)]
    if extra is not None:
        for i, more in enumerate(extra):
            columns[i] += [tuple(int(x) for x in p) for p in more if tuple(int(x) for x in p) not in columns[i]]
    cost = [[ch.cost(list(p)) for p in cols] for ch, cols in zip(chains, columns)]
    scale = float(np.mean([c[0] for c in cost]))
    best, best_price, lp_value, converged = -np.inf, np.zeros(m), np.inf, False
    history = []
    it = 0
    for it in range(1, max_iterations + 1):
        owner, pick, use = _matrix(columns, m)
        c = np.concatenate([np.asarray(ci) for ci in cost]) / scale
        res = linprog(c, A_ub=use, b_ub=cap, A_eq=pick, b_eq=np.ones(L), bounds=(0, None), method="highs")
        if res.status != 0:
            raise RuntimeError(f"master LP failed: {res.message}")
        lp_value = float(res.fun) * scale
        price = np.maximum(0.0, -np.asarray(res.ineqlin.marginals)) * scale
        pi = np.asarray(res.eqlin.marginals) * scale
        value, added = -float(price @ cap), 0
        for i, ch in enumerate(chains):
            v, p = place_chain(ch, None, price=price)
            value += v
            p = tuple(int(x) for x in p)
            if v - pi[i] < -tol * scale and p not in columns[i]:
                columns[i].append(p)
                cost[i].append(ch.cost(list(p)))
                added += 1
        if value > best:
            best, best_price = value, price.copy()
        history.append((lp_value, best))
        if added == 0:
            converged = True
            break
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            break
    return ColgenResult(best, lp_value, converged, columns, best_price, it, time.perf_counter() - t0, history)


def restricted_master(chains: list[ChainInstance], capacity, columns, time_limit: float | None = None) -> MultiSolution:
    """The master with integer variables over ``columns``: the best joint placement that uses only these
    placements. Feasible whenever the columns contain a feasible joint placement."""
    t0 = time.perf_counter()
    m, L = chains[0].m, len(chains)
    cap = np.broadcast_to(np.asarray(capacity, dtype=float), (m,))
    owner, pick, use = _matrix(columns, m)
    c = np.concatenate([np.asarray([ch.cost(list(p)) for p in cols]) for ch, cols in zip(chains, columns)])
    scale = float(c.mean())
    options = {"mip_rel_gap": 1e-9}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    res = milp(c / scale, constraints=[LinearConstraint(pick, np.ones(L), np.ones(L)), LinearConstraint(use, -np.inf, cap)],
               integrality=np.ones(len(c)), bounds=Bounds(0, 1), options=options)
    if res.x is None:
        return MultiSolution(np.inf, [], "restricted master", False, seconds=time.perf_counter() - t0)
    flat = [p for cols in columns for p in cols]
    chosen = np.flatnonzero(res.x > 0.5)
    placements = [None] * L
    for k in chosen:
        placements[owner[k]] = tuple(int(chains[owner[k]].candidates[x]) for x in flat[k])
    total = float(sum(ch.cost(ch.index_of(p)) for ch, p in zip(chains, placements)))
    return MultiSolution(total, placements, "restricted master", res.status == 0, seconds=time.perf_counter() - t0,
                         info={"columns": len(c), "status": int(res.status)})
