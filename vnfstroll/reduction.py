"""Chains that follow pages: the shapes, and chain migration compared with migrating one heavy page.

Setting (PLAN.md, Step 2): a chain of n functions on distinct candidates, any two of them at least one
link apart, and per interval t the serving cost C_t(p) = A_t(p_1) + B_t(p_n) + Lambda_t * len(p),
len(p) = sum_j c(p_j, p_{j+1}); moving costs mu * sum_j c(p_j, q_j).

The heavy page is one point x that pays F_t(x) = A_t(x) + B_t(x) per interval and n * mu per link moved.
P is its offline optimum and L = (n - 1) * sum_t Lambda_t is a floor that every chain pays.

- Lemma 1. C_t(p) >= F_t(p_j) for every j (A and B are Lambda-Lipschitz) and C_t(p) >= Lambda_t (n - 1)
  (distinct candidates are at least one link apart). Averaging the n pages that follow p_1, ..., p_n
  gives: the chain optimum is at least P (from the best start p^0_j) and at least L.
- Lemma 2 (unit links). ``shape(x)``: the first n candidates of a breadth-first search from x, in
  depth-first preorder of the search tree, has S_1 = x, len(S) + c(x, S_n) <= 2 (n - 1) and
  sum_j c(x, S_j) <= n (n - 1) / 2.
- Reduction theorem. ``lift`` follows a page path x^t with the chain S(y^t), where the anchor y^t jumps to
  x^t once c(x^t, y) >= n. Its cost is at most the page's serving cost + (2 - 1/n) times the page's moving
  cost + 4 L, plus mu * sum_j c(p^0_j, S_j(x^0)) for the first move.

``split_table`` and ``multi_split_place`` place the blocks of a chain that is split at its light hops, each
near its own anchor (Theorem 5 and Proposition 5k of ``bounds.py``). ``fattree_tree_node`` and
``fattree_tree_distance`` give the three-level tree (cores - pods - edge switches) behind the n = 1 analysis
on fat-trees.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np

from .exact.pruned import best_chain
from .fattree import AGG, CORE, FatTree
from .instance import ChainInstance

_FAR = 1e12       # node cost of a candidate that must not be used


def _links(D: np.ndarray) -> list[list[int]]:
    return [np.flatnonzero(row == 1).tolist() for row in D]


def shape(D: np.ndarray, x: int, n: int) -> list[int]:
    """Lemma 2: n candidates starting at x, as candidate indices. ``D`` holds the distances between
    candidates on unit links; candidates one link apart are adjacent, and the candidates must induce a
    connected subgraph with the same distances (true for all nodes, and for the switches of a
    fat-tree)."""
    if n > len(D):
        raise ValueError("more functions than candidates")
    adj = _links(D)
    parent, depth, order = {x: -1}, {x: 0}, [x]
    queue = deque([x])
    while queue and len(order) < n:
        u = queue.popleft()
        for v in adj[u]:
            if v not in parent and len(order) < n:
                parent[v], depth[v] = u, depth[u] + 1
                order.append(v)
                queue.append(v)
    if len(order) < n:
        raise ValueError("the candidates one link apart do not connect n of them")
    if any(depth[v] != D[x, v] for v in order):
        raise ValueError("candidate subgraph does not preserve distances")
    children = {v: [] for v in order}
    for v in order[1:]:
        children[parent[v]].append(v)
    out, stack = [], [x]
    while stack:
        u = stack.pop()
        out.append(u)
        stack.extend(reversed(children[u]))
    return out


def path_shape(D: np.ndarray, x: int, n: int) -> list[int]:
    """A simple path of n candidates from x with every hop one link long, if there is one (the first
    found by depth-first search, neighbours in index order); otherwise ``shape(x)``, whose hops may
    be longer. Function j lies at most j - 1 links from x either way."""
    adj = _links(D)
    path, seen = [x], {x}

    def extend() -> bool:
        if len(path) == n:
            return True
        for v in adj[path[-1]]:
            if v not in seen:
                path.append(v)
                seen.add(v)
                if extend():
                    return True
                seen.discard(path.pop())
        return False

    return list(path) if extend() else shape(D, x, n)


def shape_table(D: np.ndarray, n: int) -> np.ndarray:
    """``shape(x)`` for every candidate x, as an (m, n) array."""
    return np.array([shape(D, x, n) for x in range(len(D))], dtype=np.int64)


def path_shape_table(D: np.ndarray, n: int) -> np.ndarray:
    """``path_shape(x)`` for every candidate x, as an (m, n) array."""
    return np.array([path_shape(D, x, n) for x in range(len(D))], dtype=np.int64)


def page_instances(epochs: list[ChainInstance]) -> list[ChainInstance]:
    """The heavy page's intervals: cost A + B at each candidate (an n = 1 instance)."""
    return [replace(inst, n=1, weights=None, node_cost=None) for inst in epochs]


def floor_cost(epochs: list[ChainInstance]) -> float:
    """L = (n - 1) * sum_t Lambda_t."""
    return float(sum((inst.n - 1) * inst.total_rate for inst in epochs))


def lift(page_path, x0: int, shapes: np.ndarray, D: np.ndarray) -> list[tuple[int, ...]]:
    """The reduction theorem's chain placements (candidate indices) that follow the page path x^1, ..., x^T
    from x^0. The anchor starts at x^0 and jumps to the page once the page is n or more links away."""
    n = shapes.shape[1]
    y, out = int(x0), []
    for x in page_path:
        x = int(np.atleast_1d(x)[0])
        if D[x, y] >= n:
            y = x
        out.append(tuple(int(v) for v in shapes[y]))
    return out


def sequence_cost(epochs: list[ChainInstance], path, start, mu) -> tuple[float, float]:
    """Serving cost and moving cost of a sequence of placements from ``start``; ``mu`` is one moving cost
    per link or one per function."""
    D, mu = epochs[0].D, np.asarray(mu, dtype=float)
    serve, move, previous = 0.0, 0.0, np.asarray(start, dtype=np.int64)
    for inst, p in zip(epochs, path):
        p = np.asarray(p, dtype=np.int64)
        move += float((mu * D[previous, p]).sum())
        serve += inst.cost(p)
        previous = p
    return serve, move


# Chains split at light hops: blocks of functions, each placed near its own anchor.

def split_offsets(w, h: int, D: np.ndarray, x: np.ndarray, yl, yr) -> np.ndarray:
    """nu(y) of Theorem 5 for placements x (rows) with anchors yl, yr: the chain's cost per unit of traffic
    from yl to yr with hop h replaced by its detours c(x_h, y_L) + c(x_{h+1}, y_R)."""
    w = np.asarray(w, dtype=float)
    n = len(w) - 1
    out = w[0] * D[yl, x[..., 0]] + w[n] * D[x[..., n - 1], yr]
    out = out + w[h] * (D[x[..., h - 1], yl] + D[x[..., h], yr])
    for i in range(1, n):
        if i != h:
            out = out + w[i] * D[x[..., i - 1], x[..., i]]
    return out


def _block_near(D: np.ndarray, anchor: int, taken, reach: int, entry: float, hops, exit: float) -> np.ndarray:
    """The cheapest chain with hop weights ``hops`` on free candidates within ``reach`` of ``anchor``, its first
    and last function pulled to the anchor with weights ``entry`` and ``exit``, and every function with 1e-6 to
    break ties."""
    W = np.tile(np.where(D[anchor] <= reach, 1e-6 * D[anchor], _FAR), (len(hops) + 1, 1))
    W[:, taken] = _FAR
    W[0] += entry * D[anchor]
    W[-1] += exit * D[anchor]
    return best_chain(W, np.asarray(hops, dtype=float), D)[1]


def split_table(D: np.ndarray, w, h: int, mu=1.0) -> np.ndarray:
    """Theorem 5's chains T(y_L, y_R), an (m, m, n) array: functions 1..h on a path of unit hops from y_L
    (``path_shape``) and h + 1..n on one ending at y_R. Where the two paths meet, the group that costs more to
    move (by ``mu``; on a tie the left one) keeps its path and the other takes the placement of least nu(y)
    (``split_offsets``) on the free candidates within n - 1 of its anchor, so an anchor's jump moves the other
    group only when the paths meet."""
    w = np.asarray(w, dtype=float)
    n, m = len(w) - 1, len(D)
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    keep_left = float(mus[:h].sum()) >= float(mus[h:].sum())
    left, right = path_shape_table(D, h), path_shape_table(D, n - h)[:, ::-1]
    table = np.empty((m, m, n), dtype=np.int64)
    table[:, :, :h] = left[:, None, :]
    table[:, :, h:] = right[None, :, :]
    for a in range(m):
        for b in np.flatnonzero(D[a] <= n - 2):
            if not set(left[a].tolist()) & set(right[b].tolist()):
                continue
            if keep_left:     # functions h + 1..n are pulled to y_R by hop h's detour and the exit
                table[a, b, h:] = _block_near(D, b, left[a], n - 1, w[h], w[h + 1:n], w[n])
            else:             # functions 1..h are pulled to y_L by the entry and hop h's detour
                table[a, b, :h] = _block_near(D, a, right[b], n - 1, w[0], w[1:h], w[h])
    return table


def split_blocks(w, splits) -> tuple[tuple[int, ...], list[list[int]], list[tuple[float, float]]]:
    """The split hops in order, the blocks of functions (0-based) between them, and the (entry, exit) weights of
    each block's page: (w_0 + w_{h_1}, 0) for the first, (0, w_n + w_{h_k}) for the last and
    (w_{h_r}, w_{h_{r+1}}) in between."""
    w = np.asarray(w, dtype=float)
    n = len(w) - 1
    splits = tuple(sorted(int(h) for h in splits))
    if not splits or splits[0] < 1 or splits[-1] >= n or len(set(splits)) != len(splits):
        raise ValueError(f"splits must be distinct integers in 1..{n - 1}")
    ends = (0, *splits, n)
    blocks = [list(range(a, b)) for a, b in zip(ends, ends[1:])]
    weights = [(float(w[a]), float(w[b])) for a, b in zip(splits, splits[1:])]
    return splits, blocks, [(float(w[0] + w[splits[0]]), 0.0), *weights, (0.0, float(w[n] + w[splits[-1]]))]


def multi_split_place(D: np.ndarray, w, splits, mu, anchors, paths: dict | None = None) -> tuple[int, ...]:
    """Proposition 5k's chain T(y_0, ..., y_k): the blocks, in decreasing order of moving cost, each on a path
    of unit hops from its anchor (the last block: ending there), or on the best free candidates within n - 1 of
    it when the path is taken. ``paths`` caches the path tables by block size."""
    w = np.asarray(w, dtype=float)
    n = len(w) - 1
    splits, blocks, _ = split_blocks(w, splits)
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    paths = {} if paths is None else paths
    ends = (0, *splits, n)
    out = np.empty(n, dtype=np.int64)
    taken = np.zeros(len(D), dtype=bool)
    for r in sorted(range(len(blocks)), key=lambda r: (-float(mus[blocks[r]].sum()), r)):
        a, b = ends[r], ends[r + 1]
        if b - a not in paths:
            paths[b - a] = path_shape_table(D, b - a)
        chain = paths[b - a][int(anchors[r])]
        if r == len(splits):
            chain = chain[::-1]
        if taken[chain].any():
            chain = _block_near(D, int(anchors[r]), taken, n - 1, w[a], w[a + 1:b], w[b])
        out[a:b] = chain
        taken[chain] = True
    return tuple(int(v) for v in out)


# One function on a fat-tree: the three-level tree.

def fattree_tree_node(ft: FatTree, v: int) -> int:
    """Node of the three-level tree that switch v belongs to: 0 for every core switch, 1 + p for the
    aggregation switches of pod p, and the edge switch itself (shifted past the pods) otherwise."""
    layer = int(ft.layer[v])
    if layer == CORE:
        return 0
    if layer == AGG:
        return 1 + int(ft.pod[v])
    return 1 + ft.k + int(v)


def fattree_tree_distance(ft: FatTree, a: int, b: int) -> int:
    """Distance between two nodes of the three-level tree (unit edges root - pod - edge switch)."""
    def level_and_pod(x):
        if x == 0:
            return 0, -1
        return (1, x - 1) if x <= ft.k else (2, int(ft.pod[x - 1 - ft.k]))

    if a == b:
        return 0
    (la, pa), (lb, pb) = level_and_pod(a), level_and_pod(b)
    if pa == pb:                              # an edge switch and its pod, or two edge switches of one pod
        return 1 if la != lb else 2
    return la + lb
