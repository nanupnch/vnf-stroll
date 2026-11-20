"""Algo. 3 of Tran, Sun, Tang and Pan (IPDPS 2022): TOP by trying ingress and egress switch pairs.

For n >= 3, a pair of switches (s_i, s_j) is tried as ingress p_1 and egress p_n; the n - 2 middle VNFs
follow the DP-Stroll (Algo. 2) from s_i to s_j through n - 2 distinct other switches, and the pair that
minimizes a + b is kept, where a = A(s_i) + B(s_j) and b is the inner stroll cost, scaled by Lambda
because every flow traverses the inner chain. As printed, the loops run over i < j only, so each pair
of switches is tried in one orientation (the text says all pairs are checked); ``orientations="both"``
tries both. Line 6 is printed as ``if (a + b) <= C_a(p)``, which keeps the last of several pairs with
the same a + b; ``pair_ties`` chooses between that ("last") and the first such pair ("first", the
default: every reported result used it, and the two give the same costs on the workloads of R5).
For n = 1 and 2 the paper notes simple exact solutions, which are used here.
"""

from __future__ import annotations

import time

import numpy as np

from ..exact.search import first_distinct, stroll_search
from ..instance import ChainInstance, Solution
from .dp_stroll import StrollTable


def top_dp(
    inst: ChainInstance,
    order=None,
    orientations: str = "printed",
    inner: str = "dp",
    ties: str = "first",
    rule: str = "no-backtrack",
    rng=None,
    inner_table=None,
    max_extra: int = 60,
    pair_ties: str = "first",
) -> Solution:
    """Algo. 3. ``order`` lists the candidate switches (node ids) in loop order (default: candidate order).
    ``inner="exact"`` replaces the DP-Stroll by exact inner strolls from an ``InnerTable`` (unweighted
    fat-trees only), which isolates the effect of the loop bounds. ``cost`` is the Eq. 1 cost of the
    returned placement; ``info['estimate']`` is the value a + b that Algo. 3 minimizes."""
    if orientations not in ("printed", "both"):
        raise ValueError("orientations must be 'printed' or 'both'")
    if inner not in ("dp", "exact"):
        raise ValueError("inner must be 'dp' or 'exact'")
    if pair_ties not in ("first", "last"):
        raise ValueError("pair_ties must be 'first' or 'last'")
    if inst.node_cost is not None:
        raise ValueError("Algo. 3 solves TOP")
    start = time.perf_counter()
    m, n, lam = inst.m, inst.n, inst.total_rate
    if n <= 2:
        total = inst.A[:, None] + inst.B[None, :]
        if n == 1:
            idx = (int(np.argmin(np.diag(total))),)
        else:
            total = total + lam * inst.D
            np.fill_diagonal(total, np.inf)
            idx = tuple(int(x) for x in np.unravel_index(np.argmin(total), total.shape))
        return Solution(inst.cost(idx), tuple(int(inst.candidates[i]) for i in idx), "algo3", True,
                        seconds=time.perf_counter() - start)

    perm = np.arange(m) if order is None else inst.index_of(order)
    W = inst.D[np.ix_(perm, perm)]
    if inner == "exact":
        if inner_table is None:
            raise ValueError("inner='exact' needs an InnerTable")
        H = inner_table.matrix(n - 2)
    counted = np.ones(m, dtype=bool)
    results = {}
    without_stroll = 0
    for pj in range(m):
        table = StrollTable(W, pj, ties, rule, rng) if inner == "dp" else None
        for pi in range(m):
            if pi == pj or (orientations == "printed" and pi > pj):
                continue
            i, j = perm[pi], perm[pj]
            a = inst.A[i] + inst.B[j]
            if inner == "exact":
                results[pi, pj] = (a + lam * H[i, j], None)
                continue
            found = None
            for r in range(n - 1, n + max_extra):
                walk = table.trace(pi, r)
                if walk is None:
                    continue
                mid = first_distinct(walk[1:-1], counted, n - 2, exclude=(pi, pj))
                if len(mid) == n - 2:
                    found = (a + lam * table.cost[r][pi], mid)
                    break
            if found is None:
                without_stroll += 1
            else:
                results[pi, pj] = found

    best, best_pair = np.inf, None
    for pair in sorted(results):  # i outer, j inner, as in the printed loops
        value = results[pair][0]
        if value < best or (pair_ties == "last" and value <= best):
            best, best_pair = value, pair
    info = {"pairs_tried": len(results) + without_stroll, "pairs_without_stroll": without_stroll, "estimate": best}
    if best_pair is None:
        info["failed"] = True
        return Solution(np.inf, (), "algo3", False, seconds=time.perf_counter() - start, info=info)

    pi, pj = best_pair
    i, j = int(perm[pi]), int(perm[pj])
    if inner == "exact":
        ft = inner_table.ft
        _, walk = stroll_search(ft, int(inst.candidates[i]), int(inst.candidates[j]), n - 2, counted=inner_table.switch_mask)
        middle = list(inst.index_of(first_distinct(walk[1:-1], inner_table.switch_mask, n - 2, exclude=(walk[0], walk[-1]))))
    else:
        middle = [int(perm[x]) for x in results[best_pair][1]]
    idx = [i, *middle, j]
    return Solution(
        cost=inst.cost(idx),
        placement=tuple(int(inst.candidates[x]) for x in idx),
        method="algo3",
        optimal=False,
        seconds=time.perf_counter() - start,
        info=info,
    )
