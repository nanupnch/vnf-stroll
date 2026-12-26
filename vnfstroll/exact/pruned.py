"""Exact offline optimum of TOM over epochs for chains too long for ``offline.py``.

The dense dynamic program of ``offline.py`` keeps a table over all m^n placements (80^5 entries, 13 GB
in single precision, for n = 5 on a k = 8 fat-tree). Here the same optimum is found on a small part of
that table, chosen by a lower bound.

Split the cost of a sequence p^1, ..., p^T two ways, with prices price[t, j, v]:
- a row per epoch t: the epoch's Eq. 1 cost of p^t plus sum_j price[t, j, p^t_j];
- a column per function j: its moving cost mu * sum_t c(p^{t-1}_j, p^t_j) minus sum_t price[t, j, p^t_j].
The prices cancel, so rows and columns add up to the cost of the sequence, and the sum of each row's
and each column's own minimum, L(price), is a lower bound on the optimum. A row is solved exactly with
every function on a distinct candidate; with only neighbouring functions kept apart the chain can fold
back (first and last function on one switch) and the bound loses several per cent. A column is a page
migration over the T epochs (m states per epoch).

If a sequence costs at most U, then at every epoch t its placement p^t has reduced cost
    row_t(p^t) - min row_t + sum_j (best column j through p^t_j at epoch t - min column j)
at most U - L(price). So with U the cost of a known sequence, the dynamic program restricted, epoch by
epoch, to the placements whose reduced cost is at most U - L(price) finds the exact optimum. The prices
come from subgradient ascent on L; the known sequence from the same dynamic program with a smaller
threshold, raised until it reaches U - L(price). Even the best prices can leave L below the optimum (59
against 61 in ``tests/test_pruned.py``); that costs time, not exactness.
"""

from __future__ import annotations

import time

import numpy as np

from ..instance import ChainInstance


# Rows: one chain per epoch, all functions on distinct candidates.

def _hop_rates(lam_t, n: int) -> np.ndarray:
    """The rate on each of the n - 1 hops: ``lam_t`` is one rate for every hop or an (n - 1,) array."""
    return np.broadcast_to(np.asarray(lam_t, dtype=float), (max(n - 1, 0),))


def _completion_bounds(W: np.ndarray, lam_t, D: np.ndarray):
    """h[j][a, b]: least cost of x_{j+1}, ..., x_{n-1} after (x_{j-1}, x_j) = (a, b), with any three
    consecutive entries distinct; h0[a]: least cost of a whole chain starting at a. ``lam_t`` is the
    rate of every hop, or one rate per hop."""
    n, m = W.shape
    if n == 1:
        return [None], W[0].copy()
    rates = _hop_rates(lam_t, n)
    h = [None] * n
    h[n - 1] = np.zeros((m, m))
    diag = np.eye(m, dtype=bool)
    hops = [np.where(diag, np.inf, r * D) for r in rates]
    for j in range(n - 2, 0, -1):
        step = hops[j] + W[j + 1][None, :] + h[j + 1]       # (b, c)
        two = np.argsort(step, axis=1)[:, :2]
        v1 = step[np.arange(m), two[:, 0]]
        v2 = step[np.arange(m), two[:, 1]]
        hj = np.where(two[None, :, 0] == np.arange(m)[:, None], v2[None, :], v1[None, :])   # c != a
        np.fill_diagonal(hj, np.inf)
        h[j] = hj
    first = W[0][:, None] + hops[0] + W[1][None, :] + h[1]
    return h, first.min(axis=1)


def chains_under(W: np.ndarray, lam_t, D: np.ndarray, threshold: float, cap: int | None = None):
    """Every placement x of distinct candidates with sum_j W[j, x_j] + sum_j lam_j c(x_j, x_{j+1}) <=
    threshold (lam_j = lam_t, or lam_t[j] for one rate per hop), as a (k, n) array with their costs;
    (None, None) if more than ``cap`` partial chains of one length >= 2 survive."""
    n = len(W)
    rates = _hop_rates(lam_t, n)
    h, h0 = _completion_bounds(W, lam_t, D)
    keep = np.flatnonzero(h0 <= threshold)
    P, cost = keep[:, None], W[0, keep]
    for j in range(1, n):
        new = cost[:, None] + rates[j - 1] * D[P[:, -1]] + W[j][None, :]
        bound = new + h[j][P[:, -1]] if j < n - 1 else new
        ok = bound <= threshold
        rows = np.arange(len(P))
        for i in range(j):
            ok[rows, P[:, i]] = False
        r, v = np.nonzero(ok)
        P, cost = np.concatenate([P[r], v[:, None]], axis=1), new[r, v]
        if cap is not None and len(P) > cap:
            return None, None
    return P, cost


def best_chain(W: np.ndarray, lam_t, D: np.ndarray) -> tuple[float, np.ndarray]:
    """Least sum_j W[j, x_j] + lam_t * len(x) over placements of distinct candidates, and a minimizer.
    ``lam_t`` may also hold one rate per hop."""
    n, m = W.shape
    if m >= n and not np.any(W) and not np.any(lam_t):
        return 0.0, np.arange(n)                 # everything is free: do not list every placement
    _, h0 = _completion_bounds(W, lam_t, D)
    low = float(h0.min())
    if not np.isfinite(low):
        raise ValueError("no finite placement exists")
    slack = 1e-6 * abs(low) or 1e-9
    while True:
        threshold = low + slack
        if not np.isfinite(threshold):
            raise ValueError("no finite distinct placement exists")
        P, cost = chains_under(W, lam_t, D, threshold)
        if len(P):
            k = int(np.argmin(cost))
            return float(cost[k]), P[k]
        slack *= 4


def _pair_rows(W: np.ndarray, hop_rates: np.ndarray, D: np.ndarray):
    """Per epoch t, least sum_j W[t, j, x_j] + sum_j hop_rates[t, j] c(x_j, x_{j+1}) over x with any
    three consecutive entries distinct (all entries for n <= 3), and a minimizer; vectorized over epochs."""
    T, n, m = W.shape
    if n == 1:
        x = W[:, 0].argmin(axis=1)
        return W[np.arange(T), 0, x], x[:, None]
    diag = np.eye(m, dtype=bool)[None]
    hop0 = np.where(diag, np.inf, hop_rates[:, 0, None, None] * D[None])
    f = W[:, 0][:, :, None] + hop0 + W[:, 1][:, None, :]   # (t, a, b)
    backs = []
    for j in range(2, n):
        two = np.argsort(f, axis=1)[:, :2, :]                                 # two best a per b
        a1, a2 = two[:, 0, :], two[:, 1, :]
        v1 = np.take_along_axis(f, a1[:, None, :], axis=1)[:, 0]
        v2 = np.take_along_axis(f, a2[:, None, :], axis=1)[:, 0]
        clash = a1[:, :, None] == np.arange(m)[None, None, :]                  # a1 == c: use a2
        backs.append(np.where(clash, a2[:, :, None], a1[:, :, None]))
        hop = np.where(diag, np.inf, hop_rates[:, j - 1, None, None] * D[None])
        f = np.where(clash, v2[:, :, None], v1[:, :, None]) + hop + W[:, j][:, None, :]
    flat = f.reshape(T, -1)
    k = flat.argmin(axis=1)
    x = np.empty((T, n), dtype=np.int64)
    x[:, n - 2], x[:, n - 1] = np.divmod(k, m)
    for j in range(n - 1, 1, -1):
        x[:, j - 2] = backs[j - 2][np.arange(T), x[:, j - 1], x[:, j]]
    return flat[np.arange(T), k], x


# Columns: one page migration per function.

def _columns(price: np.ndarray, mu, D: np.ndarray, start: np.ndarray, marginals: bool = False):
    """Per function j: least mu_j * moves - sum_t price[t, j, x_t] from start, a minimizing trajectory
    (T, n), and if asked the min-marginals (T, n, m)."""
    T, n, m = price.shape
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    MD = mus[:, None, None] * D[None]
    g = MD[np.arange(n), start] - price[0]
    forward, args = [g], np.empty((T, n, m), dtype=np.int64)
    for t in range(1, T):
        total = g[:, :, None] + MD
        a = total.argmin(axis=1)
        g = np.take_along_axis(total, a[:, None, :], axis=1)[:, 0] - price[t]
        args[t] = a
        forward.append(g)
    best = g.min(axis=1)
    x = np.empty((T, n), dtype=np.int64)
    x[T - 1] = g.argmin(axis=1)
    for t in range(T - 1, 0, -1):
        x[t - 1] = args[t, np.arange(n), x[t]]
    if not marginals:
        return best, x, None
    after = np.zeros((n, m))
    marg = np.empty((T, n, m))
    marg[T - 1] = forward[T - 1]
    for t in range(T - 1, 0, -1):
        after = (MD + (after - price[t])[:, None, :]).min(axis=2)
        marg[t - 1] = forward[t - 1] + after
    return best, x, marg


class _Problem:
    def __init__(self, epochs: list[ChainInstance], start, mu):
        self.T, self.n, self.m = len(epochs), epochs[0].n, epochs[0].m
        self.D = epochs[0].D.astype(float)
        self.U = np.zeros((self.T, self.n, self.m))
        for t, inst in enumerate(epochs):
            self.U[t, 0] += inst.A
            self.U[t, self.n - 1] += inst.B
            if inst.node_cost is not None:
                self.U[t] += inst.node_cost
        self.hop_rates = np.array([_hop_rates(inst.hop_rates, self.n) for inst in epochs])
        self.start = np.asarray(start, dtype=np.int64)
        self.mu = np.broadcast_to(np.asarray(mu, dtype=float), (self.n,)).astype(float)

    def rows(self, price, hint=None):
        """Each epoch's least row cost and a minimizer: all epochs at once by the dynamic program over
        consecutive pairs; an epoch whose minimizer still repeats a candidate is enumerated under the
        cost of ``hint[t]`` (a placement of distinct candidates, e.g. the previous minimizer)."""
        W, hop_rates = self.U + price, self.hop_rates
        vals, xs = _pair_rows(W, hop_rates, self.D)
        if self.n >= 4:
            ordered = np.sort(xs, axis=1)
            for t in np.flatnonzero((ordered[:, 1:] == ordered[:, :-1]).any(axis=1)):
                if hint is None:
                    vals[t], xs[t] = best_chain(W[t], hop_rates[t], self.D)
                    continue
                h = hint[t]
                known = float(W[t, np.arange(self.n), h].sum() + (hop_rates[t] * self.D[h[:-1], h[1:]]).sum())
                rounding = 1e-9 * (np.abs(W[t][np.isfinite(W[t])]).max() + abs(known))
                P, cost = chains_under(W[t], hop_rates[t], self.D, known + rounding)
                k = int(np.argmin(cost))
                vals[t], xs[t] = cost[k], P[k]
        return vals, xs

    def serving(self, t: int, P: np.ndarray) -> np.ndarray:
        c = self.U[t, np.arange(self.n)[None, :], P].sum(axis=1)
        if self.n > 1:
            c = c + (self.hop_rates[t] * self.D[P[:, :-1], P[:, 1:]]).sum(axis=1)
        return c

    def ascend(self, target: float, iterations: int, price=None, patience: int = 60, stop: float = 0.0):
        """Subgradient ascent on L with Polyak steps towards ``target``, until L is within ``stop``
        (relative) of it; returns the best (L, prices)."""
        T, n, m = self.T, self.n, self.m
        price = np.zeros((T, n, m)) if price is None else price.copy()
        best, best_price, theta, stall = -np.inf, price.copy(), 2.0, 0
        tt, jj = np.meshgrid(np.arange(T), np.arange(n), indexing="ij")
        rx = None
        for _ in range(iterations):
            rv, rx = self.rows(price, rx)
            cv, cx, _ = _columns(price, self.mu, self.D, self.start)
            value = float(rv.sum() + cv.sum())
            if value > best + 1e-12 * abs(value):
                best, best_price, stall = value, price.copy(), 0
            else:
                stall += 1
                if stall >= patience:
                    theta, stall, price = theta / 1.5, 0, best_price.copy()
            g = np.zeros((T, n, m))
            np.add.at(g, (tt, jj, rx), 1.0)
            np.add.at(g, (tt, jj, cx), -1.0)
            norm = float((g ** 2).sum())
            if norm == 0 or theta < 1e-6 or target - best <= stop * abs(target):
                break
            price = price + theta * max(target - value, 1e-9 * abs(target)) / norm * g
        return best, best_price

    def survivors(self, price, tau: float, cap: int | None):
        """Per epoch, every placement with reduced cost at most tau (see the module docstring)."""
        rv, _ = self.rows(price)
        cv, _, marg = _columns(price, self.mu, self.D, self.start, marginals=True)
        W = self.U + price + marg - cv[None, :, None]
        sets = []
        for t in range(self.T):
            P, _ = chains_under(W[t], self.hop_rates[t], self.D, rv[t] + tau, cap)
            if P is None:
                return None
            sets.append(P)
        return sets

    def restricted(self, sets, block: int = 2 ** 24):
        """Exact dynamic program over the given placements per epoch: (cost, path)."""
        D, mu = self.D, self.mu
        V = (mu[None, :] * D[self.start[None, :], sets[0]]).sum(axis=1) + self.serving(0, sets[0])
        back = [None]
        for t in range(1, self.T):
            Q, P = sets[t - 1], sets[t]
            best, arg = np.empty(len(P)), np.empty(len(P), dtype=np.int64)
            step = max(1, block // max(1, len(Q)))
            for s in range(0, len(P), step):
                Pc = P[s:s + step]
                M = np.zeros((len(Q), len(Pc)))
                for j in range(self.n):
                    M += mu[j] * D[Q[:, j][:, None], Pc[:, j][None, :]]
                total = V[:, None] + M
                a = total.argmin(axis=0)
                arg[s:s + step] = a
                best[s:s + step] = total[a, np.arange(len(Pc))]
            V = best + self.serving(t, P)
            back.append(arg)
        i = int(np.argmin(V))
        value, path = float(V[i]), []
        for t in range(self.T - 1, -1, -1):
            path.append(tuple(int(v) for v in sets[t][i]))
            if t > 0:
                i = int(back[t][i])
        path.reverse()
        return value, path


def offline_optimum_pruned(epochs: list[ChainInstance], start, mu, iterations: int = 800,
                           cap: int = 150_000, stop: float = 1e-4) -> tuple[float, list[tuple[int, ...]], dict]:
    """Least total cost over the epochs (moving plus Eq. 1 costs), a sequence of placements attaining
    it (candidate indices, one per epoch) and details: the lower bound L, the largest number of
    placements kept in an epoch, and timings. Same contract as ``offline_optimum``, but the start must be
    a placement of distinct candidates. Raises RuntimeError if more than ``cap`` partial
    chains of one length >= 2 survive in an epoch (the bound is too weak to prune).
    The ascent stops once the bound is within ``stop`` (relative) of the best known cost; the result is
    exact either way, a looser bound only keeps more placements."""
    t0 = time.perf_counter()
    pb = _Problem(epochs, start, mu)
    if len(set(pb.start.tolist())) != pb.n:
        raise ValueError(f"the start puts two functions on one candidate: {tuple(start)}")
    T = pb.T
    upper = float(sum(pb.serving(t, pb.start[None])[0] for t in range(T)))     # never move
    path = [tuple(int(v) for v in pb.start)] * T
    low, price = pb.ascend(upper, iterations // 4)
    sets = pb.survivors(price, (upper - low) / 64, cap)
    if sets is not None:
        value, p = pb.restricted([np.unique(np.concatenate([S, pb.start[None]]), axis=0) for S in sets])
        if value < upper:
            upper, path = value, p
    low2, price2 = pb.ascend(upper, iterations, price, stop=stop)
    if low2 > low:
        low, price = low2, price2
    t1 = time.perf_counter()
    tau, rounds = (upper - low) / 16, 0
    while True:
        rounds += 1
        last = tau >= upper - low
        sets = pb.survivors(price, (upper - low if last else tau) + 1e-9 * abs(upper), cap)
        if sets is None:
            raise RuntimeError(f"more than {cap} partial chains survive in an epoch: bound {low}, best {upper}")
        value, p = pb.restricted([np.unique(np.concatenate([S, np.asarray(path[t])[None]]), axis=0)
                                  for t, S in enumerate(sets)])
        if value < upper - 1e-12 * abs(upper):
            upper, path = value, p
        if last:
            break
        tau *= 2
    kept = [len(S) for S in sets]
    info = dict(bound=low, kept_max=max(kept), kept_mean=float(np.mean(kept)), rounds=rounds,
                seconds_bound=t1 - t0, seconds_dp=time.perf_counter() - t1)
    return upper, path, info
