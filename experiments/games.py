"""Small graphs and request types for the exact games (R26, R30, R32, R33, R34).

A request type (s, t) is an interval with traffic 1 that enters at node s and leaves at node t. The ratios
that ``vnfstroll.game`` computes are exact for the graph and the listed request types only: more types or
unequal volumes can only raise them, a longer graph can also lower them (R26, a page at n rho = 2 and 4).
"""

from __future__ import annotations

import numpy as np

from vnfstroll import Graph
from vnfstroll.bounds import two_groups


def path(m: int) -> Graph:
    return Graph(m, [(i, i + 1) for i in range(m - 1)])


def cycle(m: int) -> Graph:
    return Graph(m, [(i, (i + 1) % m) for i in range(m)])


def star(leaves: int) -> Graph:
    """Node 0 is the centre."""
    return Graph(leaves + 1, [(0, i) for i in range(1, leaves + 1)])


def small_graph(name: str) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Distances and request types: "path5", "cycle6" or "star3" (three leaves) with traffic that enters and
    leaves at any one node, or "two groups", Theorem 1's network for n = 2 and d = 3 with traffic at the
    first node of either group."""
    if name == "two groups":
        return two_groups(2, 3.0), [(0, 0), (2, 2)]
    kind = name.rstrip("0123456789")
    D = dict(path=path, cycle=cycle, star=star)[kind](int(name[len(kind):])).distances()
    return D, [(v, v) for v in range(len(D))]


def family(name: str, m: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Distances and request types of the larger graphs:

    - ends: a path of m nodes, traffic at its two ends;
    - ends + flips: the same and the traffic (0, 1), (1, 0), (m - 1, m - 2), (m - 2, m - 1), which rewards
      either orientation of a chain at either end;
    - quarters: a cycle of m nodes, traffic at four equally spaced nodes;
    - thirds: a cycle of m nodes, traffic at the nodes 0, m / 2 and 2 m / 3."""
    e = m - 1
    if name == "ends":
        return path(m).distances(), [(0, 0), (e, e)]
    if name == "ends + flips":
        return path(m).distances(), [(0, 0), (e, e), (0, 1), (1, 0), (e, e - 1), (e - 1, e)]
    nodes = {"quarters": [k * m // 4 for k in range(4)], "thirds": [0, m // 2, 2 * m // 3]}[name]
    return cycle(m).distances(), [(v, v) for v in nodes]
