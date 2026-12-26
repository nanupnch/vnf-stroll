"""Small networks and random traffic, shared by the tests."""

import numpy as np

from vnfstroll import Flows, Graph, chain_instance, paper_rates, weighted_instance


def path(m):
    return Graph(m, [(i, i + 1) for i in range(m - 1)])


def ring(m):
    return Graph(m, [(i, (i + 1) % m) for i in range(m)])


def mesh(rows, cols):
    links = [(i * cols + j, i * cols + j + 1) for i in range(rows) for j in range(cols - 1)]
    return Graph(rows * cols,
                 links + [(i * cols + j, (i + 1) * cols + j) for i in range(rows - 1) for j in range(cols)])


def random_graph(rng, low=7, high=11):
    """A random tree with up to 3 more links."""
    m = int(rng.integers(low, high + 1))
    links = {(int(rng.integers(v)), v) for v in range(1, m)}
    for _ in range(int(rng.integers(0, 4))):
        links.add(tuple(sorted(int(x) for x in rng.choice(m, 2, replace=False))))
    return Graph(m, sorted(links))


def small_graphs(rng, count=4):
    """Two rings, a path, a mesh and ``count`` random graphs, all links of length 1."""
    yield from (ring(8), ring(11), path(9), mesh(3, 4))
    for _ in range(count):
        yield random_graph(rng)


def hotspot_flows(dist, rng, T, jump=0.2):
    """T intervals of up to 3 flows between the neighbourhoods of two hotspots that jump now and then."""
    m = len(dist)
    hot, out = rng.integers(0, m, 2), []
    for _ in range(T):
        if rng.random() < jump:
            hot = rng.integers(0, m, 2)
        size = int(rng.integers(1, 4))
        ends = [rng.choice(np.flatnonzero(dist[h] <= 1), size) for h in hot]
        out.append(Flows(*ends, rng.random(size) + 0.2))
    return out


def concentrated_flows(ft, rng, size=300):
    """VM pairs on a fat-tree; a random share of the sources lies in one pod or one rack, and likewise for the
    destinations (sometimes in the same pod)."""
    pods = rng.integers(0, ft.k, 2)
    if rng.random() < 0.3:
        pods[1] = pods[0]
    ends = []
    for pod in pods:
        nodes, inside = rng.choice(ft.hosts, size), ft.hosts[ft.pod[ft.hosts] == pod]
        if rng.random() < 0.5:
            inside = inside[ft.rack[inside] == ft.edge_id(int(pod), int(rng.integers(ft.half)))]
        near = rng.random(size) < rng.random()
        nodes[near] = rng.choice(inside, int(near.sum()))
        ends.append(nodes)
    return Flows(*ends, paper_rates(rng, size))


def instances(graph, dist, flows, n, w=None):
    return [chain_instance(graph, f, n, dist) if w is None else weighted_instance(graph, f, n, w, dist) for f in flows]


def intervals_on(graph, dist, n, rng, T, w=None):
    return instances(graph, dist, hotspot_flows(dist, rng, T), n, w)


def mean_rate(intervals):
    return float(np.mean([inst.total_rate for inst in intervals]))


def random_placement(m, n, rng):
    return tuple(int(v) for v in rng.choice(m, n, replace=False))
