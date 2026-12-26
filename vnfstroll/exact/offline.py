"""Exact offline optimum of TOM over epochs.

With the traffic of every epoch known in advance, the best sequence of placements p^1, ..., p^T from a
start placement p^0 minimizes

    sum_t [ mu * sum_j c(p^{t-1}_j, p^t_j) + C_t(p^t) ],

where C_t is the Eq. 1 cost of epoch t. A dynamic program over epochs keeps, for every placement, the
least cost of ending the current epoch there. Going from one epoch to the next is a min-plus product of
that table with mu * c along one VNF's coordinate at a time, which is exact because the moving cost is
a sum over the VNFs. The table has m^n entries for m candidate switches, so the method is for small n:
n = 3 on a k = 8 fat-tree is 512,000 entries and takes seconds for 48 epochs.
"""

from __future__ import annotations

import numpy as np

from ..instance import ChainInstance


def _along(values: np.ndarray, axes: list[int], n: int) -> np.ndarray:
    """View ``values`` as an n-dimensional table that varies only along ``axes``."""
    shape = [1] * n
    for axis, size in zip(axes, values.shape):
        shape[axis] = size
    return values.reshape(shape)


def placement_table(inst: ChainInstance) -> np.ndarray:
    """Cost of every placement as an n-dimensional table over candidate indices (including
    ``node_cost``); infinite where two VNFs share a switch."""
    n, m = inst.n, inst.m
    table = _along(inst.A, [0], n) + _along(inst.B, [n - 1], n)
    rates = np.broadcast_to(np.asarray(inst.hop_rates, dtype=float), (max(n - 1, 0),))
    for j in range(n - 1):
        table = table + rates[j] * _along(inst.D, [j, j + 1], n)
    if inst.node_cost is not None:
        for j in range(n):
            table = table + _along(inst.node_cost[j], [j], n)
    table = np.broadcast_to(table, (m,) * n).copy()
    index = [_along(np.arange(m), [j], n) for j in range(n)]
    for j in range(n):
        for i in range(j + 1, n):
            table[np.broadcast_to(index[j] == index[i], table.shape)] = np.inf
    return table


def _move(table: np.ndarray, cost: np.ndarray, axis: int) -> np.ndarray:
    """out[..., y, ...] = min over x of table[..., x, ...] + cost[x, y], along one axis."""
    t = np.moveaxis(table, axis, 0)
    out = np.full(t.shape, np.inf)
    for x in range(t.shape[0]):
        np.minimum(out, t[x][None] + cost[x].reshape((-1,) + (1,) * (t.ndim - 1)), out=out)
    return np.moveaxis(out, 0, axis)


def offline_optimum(epochs: list[ChainInstance], start, mu: float) -> tuple[float, list[tuple[int, ...]]]:
    """Least total cost over the epochs (moving plus Eq. 1 costs) and a sequence of placements that
    attains it, one per epoch, as candidate indices. ``start`` is the placement before the first epoch
    (candidate indices). All instances must share the candidates and distances of the first. ``mu`` is
    one moving cost per unit of distance for every function, or an (n,) array of them."""
    n = epochs[0].n
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    moves = [mus[j] * epochs[0].D for j in range(n)]
    tables: dict[int, np.ndarray] = {}

    def cost_of(inst: ChainInstance) -> np.ndarray:
        if id(inst) not in tables:
            tables[id(inst)] = placement_table(inst)
        return tables[id(inst)]

    start = [int(x) for x in start]
    value = sum(_along(moves[j][start[j]], [j], n) for j in range(n)) + cost_of(epochs[0])
    values = [value]
    for inst in epochs[1:]:
        for j in range(n):
            value = _move(value, moves[j], j)
        value = value + cost_of(inst)
        values.append(value)
    # Walk back: the placement before p is the one from which p is reached most cheaply.
    p = np.unravel_index(int(np.argmin(values[-1])), values[-1].shape)
    path = [tuple(int(x) for x in p)]
    for value in reversed(values[:-1]):
        reach = value + sum(_along(moves[j][:, p[j]], [j], n) for j in range(n))
        p = np.unravel_index(int(np.argmin(reach)), reach.shape)
        path.append(tuple(int(x) for x in p))
    path.reverse()
    return float(values[-1].min()), path
