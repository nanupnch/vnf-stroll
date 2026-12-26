"""Small networks, random traffic and the step-by-step check of Theorem 2, shared by the tests."""

import numpy as np
import pytest

from vnfstroll import Flows, Graph, chain_instance, paper_rates, weighted_instance
from vnfstroll.bounds import phase_alpha, phase_constants, potential, potential_scale
from vnfstroll.exact import offline_optimum
from vnfstroll.instance import ChainInstance
from vnfstroll.online import move_cost, run


def path(m):
    return Graph(m, [(i, i + 1) for i in range(m - 1)])


def ring(m):
    return Graph(m, [(i, (i + 1) % m) for i in range(m)])


def mesh(rows, cols):
    links = [(i * cols + j, i * cols + j + 1) for i in range(rows) for j in range(cols - 1)]
    return Graph(rows * cols,
                 links + [(i * cols + j, (i + 1) * cols + j) for i in range(rows - 1) for j in range(cols)])


def groups_apart(n, between):
    """Distances for groups of n nodes each: 1 inside a group, ``between[g][h]`` from group g to group h."""
    between = np.asarray(between, dtype=float)
    return np.kron(between, np.ones((n, n))) + np.kron(np.eye(len(between)), 1.0 - np.eye(n))


def traffic_at(D, node, n, rate=1.0):
    """An interval whose traffic all starts and ends at ``node``."""
    return ChainInstance(D=D, A=rate * D[node], B=rate * D[node], total_rate=rate, n=n, candidates=np.arange(len(D)))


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


def hop_cost(inst, p):
    p = np.asarray(p)
    return float((np.asarray(inst.hop_rates) * inst.D[p[:-1], p[1:]]).sum())


def check_theorem_2(policy, intervals, c, beta, theta, weigh=False):
    """Every step of the proof of Theorem 2 (2b with ``weigh``) in ``bounds.py`` for one run of a phase
    policy against the exact offline optimum, with ``c`` the constants K, S, lam, zeta, chi and pi."""
    start, mu, D = policy.cur, policy.mu, policy.D
    K, S, lam, zeta, chi, pi = (c[k] for k in ("K", "S", "lam", "zeta", "chi", "pi"))
    kappa = 1 + max(inst.total_rate for inst in intervals) / theta
    a, b = phase_constants(beta, kappa, chi, lam, zeta, weigh)
    cp = potential_scale(beta, kappa, chi, weigh)
    value, opt = offline_optimum(intervals, start, mu)
    serve_opt = np.array([inst.cost(o) for inst, o in zip(intervals, opt)])
    hop_opt = np.array([hop_cost(inst, o) for inst, o in zip(intervals, opt)])
    move_opt = np.array([move_cost(mu, D, x, y) for x, y in zip([start, *opt], opt)])
    assert serve_opt.sum() + move_opt.sum() == pytest.approx(value)
    _, serve, move = run(policy, intervals)

    before, first, tol = start, 0, 1e-7 * max(1.0, value)
    for f, last, after in [*policy.phases,
                           (policy.phases[-1][1] + 1 if policy.phases else 0, len(intervals) - 1, None)]:
        assert f == first
        part = slice(f, last + 1)
        rates = np.array([inst.total_rate for inst in intervals[part]])
        T, s, s_hop, v = rates.sum(), serve_opt[part].sum(), hop_opt[part].sum(), move_opt[part].sum()
        upto = np.cumsum(move_opt[part])                                     # OPT's moves up to each interval
        X = potential(D, before, opt[f - 1] if f else start, mu, pi)
        served = sum(inst.cost(before) for inst in intervals[part])
        assert served <= s + lam * s_hop + K * float(rates @ (X + upto)) + tol                               # step 1
        if after is None:
            assert T < theta + tol
            assert served - cp * X <= (1 + lam) * s + 2 * beta * v + tol                       # the unfinished phase
            break
        assert theta - tol <= T <= kappa * theta + tol
        moved = move_cost(mu, D, before, after)
        F = sum(inst.cost(after) for inst in intervals[part])
        Y, Yt = potential(D, after, opt[last], mu, pi), np.array([potential(D, after, o, mu, pi) for o in opt[part]])
        assert np.all(moved + cp * Y <= X + upto + (1 + cp) * Yt + cp * (v - upto) + tol)                    # step 2
        assert float(rates @ Yt) <= S * (F + s) + tol
        gain = X + v + zeta / beta * s_hop if weigh else 0.0
        assert F <= s + (lam + 2 * zeta) * s_hop + K * T * v + gain + tol                                    # step 3
        assert served + moved + cp * (Y - X) <= a * s + b * v + tol
        before, first = after, last + 1
    total = a * serve_opt.sum() + b * move_opt.sum() + phase_alpha(beta, kappa, D, start, mu, pi, chi, weigh)
    assert serve + move <= total + tol
    return serve + move, value
