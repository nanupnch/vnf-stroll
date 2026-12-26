"""R34: which potentials certify phase TOM's ratio on small graphs?

Phase TOM sits at m during a phase of theta intervals (traffic 1 each, one request type per interval),
then moves to the optimum m' for the phase's summed traffic. A potential Phi(m, o) of the algorithm's and
OPT's placements at phase boundaries certifies the ratio c when
    alg(m, k) + M(m, m') + Phi(m', o') - Phi(m, o) <= c OPT_phase(o -> o' | k)
for every phase traffic k (a multiset of theta request types) and every o, o', with M the cost of moving and
OPT_phase the cheapest way to serve k, in the adversary's best order, from o to o'. Compared with the exact
ratio (R30's ``policy_ratio``) and with Theorem 2's bound:

- the potential of Theorem 2's proof itself, c_p Phi with c_p = 1 + 2 beta; for n = 2 it is
  c_p mu (H(m, o) + len(m)) with H(m, o) = (1/2) sum_j (c(m_1, o_j) + c(m_2, o_j)), for n = 1 c_p mu c(m, o);
- the best combination of H and len(m) (n = 1: the best multiple of c(m, o)), by linear programming;
- the best combination of the cheaper matching of m to o, min(c(m_1, o_1) + c(m_2, o_2), c(m_1, o_2) +
  c(m_2, o_1)), and len(m);
- the best combination of all eight features: matching, crossed matching, their min and max, len(m), len(o),
  c(m_1, o_1) and c(m_2, o_2).

Traffic enters and leaves at one node.
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
from scipy.optimize import linprog

from experiments.common import md_table, run_tasks, save
from experiments.games import small_graph
from vnfstroll.bounds import phase_constants, potential_scale
from vnfstroll.game import PhaseAutomaton, build_game, build_policy_game, policy_ratio
from vnfstroll.online import best_placement, chain_cost

CASES = [("path5", 1, 2.0, 2), ("cycle6", 1, 2.0, 2), ("path5", 1, 4.0, 2),
         ("path5", 2, 2.0, 2), ("cycle5", 2, 2.0, 2), ("cycle6", 2, 2.0, 2), ("two groups", 2, 2.0, 2),
         ("path5", 2, 4.0, 4), ("path6", 2, 4.0, 4), ("cycle6", 2, 2.0, 4)]
SETS = {1: {"H + len(m)": ("first",)},
        2: {"H + len(m)": ("H", "len m"), "matching + len(m)": ("min", "len m"),
            "all eight": ("match", "cross", "min", "max", "len m", "len o", "first", "last")}}


def phase_table(D, n, mu, theta, requests):
    """The placements, and arrays over (phase traffic, m): the index of m, the index of m', the algorithm's cost,
    and the matrix of OPT_phase over (o, o')."""
    X = np.array(list(itertools.permutations(range(len(D)), n)))
    index, hop = {tuple(p): i for i, p in enumerate(X.tolist())}, np.ones(n - 1)
    A, B = np.array([D[s] for s, _ in requests]), np.array([D[:, t] for _, t in requests])
    C = np.array([[chain_cost(a, b, hop, D, p) for p in X] for a, b in zip(A, B)])
    move = mu * sum(D[X[:, j][:, None], X[:, j][None, :]] for j in range(n))
    now, then, alg, opt = [], [], [], []
    for phase in itertools.combinations_with_replacement(range(len(requests)), theta):
        best = np.full((len(X), len(X)), np.inf)
        for order in set(itertools.permutations(phase)):
            V = move + C[order[0]]
            for r in order[1:]:
                V = (V[:, :, None] + move[None, :, :]).min(axis=1) + C[r]
            best = np.minimum(best, V)
        chosen, serve = list(phase), C[list(phase)].sum(axis=0)
        for i, p in enumerate(X.tolist()):
            j = index[best_placement(A[chosen].sum(axis=0), B[chosen].sum(axis=0), theta * hop, D, n, p)]
            now.append(i), then.append(j), alg.append(serve[i] + move[i, j]), opt.append(best)
    return X, np.array(now), np.array(then), np.array(alg), np.array(opt)


def features(D, X) -> dict:
    """Matrices over (m, o)."""
    def d(a, b):
        return D[a[:, None], b[None, :]]
    m1, m2 = X[:, 0], X[:, -1]
    match, cross = d(m1, m1) + d(m2, m2), d(m1, m2) + d(m2, m1)
    length = np.repeat(D[m1, m2][:, None], len(X), axis=1)
    return {"H": 0.5 * (match + cross), "match": match, "cross": cross, "min": np.minimum(match, cross),
            "max": np.maximum(match, cross), "len m": length, "len o": length.T, "first": d(m1, m1), "last": d(m2, m2)}


def certified(table, Phi) -> float:
    """The smallest c that the potential ``Phi`` certifies."""
    _, now, then, alg, opt = table
    paid = alg[:, None, None] + Phi[then][:, None, :] - Phi[now][:, :, None]
    if (paid[opt <= 1e-12] > 1e-9).any():
        return np.inf
    return float((paid[opt > 1e-12] / opt[opt > 1e-12]).max())


def best_combination(table, parts) -> np.ndarray:
    """The smallest c that a combination of the ``parts`` certifies, and its coefficients: a linear program that
    starts without inequalities and receives the most violated ones until none is left."""
    _, now, then, alg, opt = table
    change = np.stack([F[then][:, None, :] - F[now][:, :, None] for F in parts]).reshape(len(parts), len(now), -1)
    flat, rows = opt.reshape(len(now), -1), np.arange(len(now))
    x, A, b = np.zeros(1 + len(parts)), [], []
    while True:
        gap = alg[:, None] + np.tensordot(x[1:], change, axes=1) - x[0] * flat
        worst = gap.argmax(axis=1)
        new = rows[gap[rows, worst] > 1e-7]
        if len(new) == 0:
            return x
        A.append(np.column_stack([-flat[new, worst[new]], change[:, new, worst[new]].T]))
        b.append(-alg[new])
        found = linprog(np.eye(1, len(x))[0], A_ub=np.concatenate(A), b_ub=np.concatenate(b),
                        bounds=[(0, None)] + [(None, None)] * len(parts), method="highs")
        if found.status != 0:
            raise RuntimeError(found.message)
        x = found.x


def task(name, n, n_rho, theta):
    (D, requests), mu, beta = small_graph(name), n_rho / n, theta / n_rho
    game = build_game(D, n, mu, requests, scale=12)
    exact, _ = policy_ratio(build_policy_game(game, PhaseAutomaton(D, n, mu, requests, theta)))
    table = phase_table(D, n, mu, theta, requests)
    F = features(D, table[0])
    own = potential_scale(beta, 1.0) * mu * (F["first"] if n == 1 else F["H"] + F["len m"])
    row = dict(graph=name, n=n, n_rho=n_rho, theta=theta, beta=beta, exact=round(exact, 4),
               bound=round(max(phase_constants(beta, 1.0, zeta=float(n > 1))), 4), own=round(certified(table, own), 4))
    for label, keys in SETS[n].items():
        c, *coefficients = best_combination(table, [F[k] for k in keys])
        row[label] = round(float(c), 4)
        if len(keys) <= 2:
            row[label + ", coefficients / mu"] = " ".join(f"{v / mu:.2f}" for v in coefficients)
    return [row]


def report(rows) -> str:
    def cell(r, label):
        if label not in r:
            return ""
        coefficients = r.get(label + ", coefficients / mu")
        return f"{r[label]:.2f}" + (f" ({coefficients})" if coefficients else "")
    labels = list(SETS[2])
    return "\n".join([
        "The smallest ratio that a potential at phase boundaries certifies, against phase TOM's exact ratio and the "
        "bound of Theorem 2 for phases that hold exactly θ of traffic. `proof's potential`: the potential of Theorem "
        "2's proof, with its own coefficients. The other columns: the best combination of the features, with its "
        "coefficients over μ in parentheses (n = 1: of c(m, o) alone).", "",
        md_table(["graph", "n", "nρ", "θ", "β", "exact", "proof's potential", *labels, "Theorem 2"],
                 [[r["graph"], r["n"], f"{r['n_rho']:g}", r["theta"], f"{r['beta']:g}", f"{r['exact']:.2f}",
                   f"{r['own']:.2f}"]
                  + [cell(r, label) for label in labels] + [f"{r['bound']:.1f}"] for r in rows])])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    rows = run_tasks(task, CASES, args.workers)
    save("r34_potential", "R34: potentials that certify phase TOM's ratio", report(rows), rows, started)


if __name__ == "__main__":
    main()
