"""The constants of Theorems 1 to 5 and of Proposition 5k (``vnfstroll/bounds.py``) against the formulas of their
statements, written out a second time, and the searches that choose their parameters against plain grids. The other
tests check the theorems themselves as inequalities, which are too loose to notice a wrong constant."""

import itertools

import numpy as np
import pytest

from tests.helpers import path, ring
from vnfstroll import Flows, weighted_instance
from vnfstroll.bounds import (best_beta, best_split, end_bottlenecks, heavy_interior, lift_beta, lift_constants,
                              lift_ratio, lower_bound_ratio, multi_split_bound, multi_split_constants,
                              multi_split_theta, page_beta, page_lift_bound, page_theta, phase_alpha,
                              phase_constants, pulls, split_constants, split_lift_bound, split_theta, tune_pi,
                              weighted_constants)
from vnfstroll.online import move_cost
from vnfstroll.reduction import path_shape_table, shape_table, split_offsets, split_table


def test_lower_bound_ratio_is_the_least_ratio_of_the_proof():
    """Theorem 1: the closed form is the minimum over x >= 1 / D of (x (eps + r) + 1) / (x eps + min(x / 2, 1)),
    for D below 1/4, between 1/4 and 1/2 and above."""
    for n, d, rho in ((1, 40, 0.3), (1, 40, 0.8), (1, 40, 3.0), (2, 5, 0.3), (2, 5, 2.0), (3, 10, 0.1), (3, 10, 0.25)):
        b, u, u2 = (n, 2 * d - 2, 2 * d - 1) if n > 1 else (0, 2 * d, 2 * d)
        eps, r, Dn = b / u2, u / u2, n * rho * d / u2
        x = np.concatenate([np.linspace(1, 60, 5901) / Dn, [max(2.0, 1 / Dn)]])
        ratio = (x * (eps + r) + 1) / (x * eps + np.minimum(x / 2, 1))
        assert lower_bound_ratio(n, d, rho) == pytest.approx(ratio.min(), rel=1e-12)


def test_end_bottlenecks_on_both_sides():
    left, right = end_bottlenecks([1.0, 0.5, 2.0, 3.0])
    assert left.tolist() == [1.0, 0.5, 0.5] and right.tolist() == [0.5, 2.0, 3.0]


def test_weighted_constants_are_the_formulas_of_theorem_2():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 4, 4):
        w, mu, pi = rng.uniform(0.2, 3, n + 1), rng.uniform(0.2, 2, n), rng.uniform(0.05, 0.95, n)
        for given in (pi, None):
            if given is None:                                            # the default shares nu^L / (nu^L + nu^R)
                pi = np.array([min(w[:j]) / (min(w[:j]) + min(w[j:])) for j in range(1, n + 1)])
            PL, PR, hops = sum(mu * pi), sum(mu * (1 - pi)), range(1, n)
            psi = {h: sum(mu[h:] * pi[h:]) + sum(mu[:h] * (1 - pi[:h])) for h in hops}
            K = max([w[0] / PL, w[n] / PR] + [w[h] / psi[h] for h in hops])
            S = sum(mu[j - 1] * max(pi[j - 1] / min(w[:j]), (1 - pi[j - 1]) / min(w[j:])) for j in range(1, n + 1))
            through = {h: w[0] * sum(mu[h:] * pi[h:]) / PL + w[n] * sum(mu[:h] * (1 - pi[:h])) / PR for h in hops}
            lam = max([1.0] + [through[h] / w[h] for h in hops]) - 1
            zeta = max([K * psi[h] / w[h] for h in hops], default=0.0)
            c = weighted_constants(w, mu, given)
            assert [c[k] for k in ("K", "S", "lam", "zeta", "chi")] == pytest.approx([K, S, lam, zeta, S * K])
            assert c["pi"] == pytest.approx(pi)


def test_phase_constants_are_the_formulas_of_theorem_2():
    """With chi, lam and zeta away from Eq. 1's 1, 0 and 1."""
    for beta, kappa, chi, lam, zeta in ((0.8, 1.3, 1.4, 0.6, 2.5), (2.0, 1.1, 3.0, 1.5, 4.0)):
        a = 1 + lam + chi * (kappa + 1 / beta) * (2 + lam + 2 * zeta)
        b = 1 + 2 * beta * kappa + chi * (2 + 2 * beta * kappa)
        assert phase_constants(beta, kappa, chi, lam, zeta) == pytest.approx((a, b))
        rho_c = chi / (2 * beta)
        cp = (1 + 2 * beta * kappa + rho_c) / (1 - rho_c)
        a = 1 + lam + (1 + cp) * rho_c * (2 + lam + 2 * zeta + zeta / beta)
        b = cp + (1 + cp) * chi * (1 + 1 / (2 * beta))
        assert phase_constants(beta, kappa, chi, lam, zeta, weigh_moves=True) == pytest.approx((a, b))


def test_best_beta_is_the_best_of_a_grid():
    for chi, lam, zeta, load in ((1.0, 0.0, 1.0, 0.0), (2.5, 1.5, 3.0, 0.4), (1.2, 4.0, 0.0, 2.0)):
        for weigh in (False, True):
            def value(beta):
                return np.maximum(*phase_constants(beta, 1 + load / beta, chi, lam, zeta, weigh))
            beta, least = best_beta(chi, lam, zeta, load, weigh)
            grid = value(np.geomspace(0.501 * chi if weigh else 0.01, 60.0, 20001)).min()
            assert value(beta) == pytest.approx(least) and grid * (1 - 1e-3) <= least <= grid * (1 + 1e-9)


def test_tune_pi_searches_from_every_split_and_for_the_given_beta():
    """Least values found over all starts. From the default shares alone the first profile stays at 31232 and
    the second one at 2006, the shares that suit the best beta give 345 at beta = 5 for the third one, and the last
    one stays at 25164 without the starts farthest from 1/2."""
    for w, mu, beta, least in (([0.1, 0.1, 16.0, 0.25], [5.0, 1.0, 0.2], None, 5224.3),
                               ([4.0, 0.1, 0.2], [1.0, 5.0], None, 590.2),
                               ([1.0, 0.2, 2.0, 0.2], [0.5, 0.5, 1.0], 5.0, 177.7),
                               ([1.0, 1.0, 0.01, 1.0], [1000.0, 1.0, 1.0], None, 5954.2)):
        c = tune_pi(w, mu, beta=beta)
        assert max(c["a"], c["b"]) <= least * 1.01 and (beta is None or c["beta"] == beta)
    with pytest.raises(ValueError):
        tune_pi([0.0, 1.0, 1.0], 1.0)


def test_one_light_hop_needs_moving_costs_of_one_size():
    """Theorem 2's remark on weighted hops: with w = (1, 1, eps, 1) and moving costs (1, 1, delta), no shares give a chi
    below min(1 / (2 eps), 1 / delta - 1 / 2); with equal moving costs the bound stays put as eps falls."""
    rng = np.random.default_rng(3)
    for eps, delta in ((0.1, 0.1), (0.01, 0.1), (0.1, 0.01), (0.001, 0.02)):
        chi = min(weighted_constants([1, 1, eps, 1], [1, 1, delta], pi)["chi"] for pi in rng.random((400, 3)) ** 3)
        assert chi >= min(1 / (2 * eps), 1 / delta - 0.5)
    assert max(tune_pi([1, 1, eps, 1], 1.0)["b"] for eps in (0.1, 0.01, 0.001)) < 21


def test_phase_alpha_on_a_path():
    """Theorem 2's constant c_p Phi(p0, p0): for the chain 0..n-1 on a path and pi = 1/2, Phi = mu n (n - 1)."""
    n, mu, D = 4, 0.7, path(6).distances()
    phi, start = mu * n * (n - 1), tuple(range(n))
    assert phase_alpha(1.5, 1.2, D, start, mu) == pytest.approx((1 + 2 * 1.5 * 1.2) * phi)
    assert phase_alpha(1.5, 1.2, D, start, mu, weigh_moves=True) == pytest.approx((1 + 3.6 + 1 / 3) / (1 - 1 / 3) * phi)


def test_pulls_of_a_weighted_chain():
    inst = weighted_instance(path(5), Flows.single(0, 4, 2.0), 3, [1.0, 2.0, 3.0, 4.0])
    assert pulls(inst) == pytest.approx([2 * (1 + 2), 2 * (2 + 3), 2 * (3 + 4)])


def test_theorem_4_constants_are_its_formulas():
    """Unequal ends, unequal moving costs and an interior hop lighter than the exit."""
    w, mu, D = np.array([0.5, 1.0, 4.0, 2.0]), np.array([1.0, 5.0, 2.0]), path(7).distances()
    assert not heavy_interior(w) and heavy_interior([0.5, 2.0, 4.0, 2.0]) and heavy_interior([1.0, 2.0])
    r = [min(1, 1.0 / 2, 4.0 / 2), min(1, 1.0 / 0.5, 4.0 / 2), min(1, 1.0 / 0.5, 4.0 / 0.5)]
    assert lift_ratio(w, mu) == pytest.approx(sum(m / 8 / x for m, x in zip(mu, r)))
    assert page_theta(w, mu, 0.7, 1.6) == pytest.approx(2 * 0.7 * 1.6 * 8 / 2.5)
    for shapes in (shape_table(D, 3), path_shape_table(D, 3)):
        depth = [max(D[S[0], S[j]] for S in shapes) for j in range(3)]
        omega = max(0.5 * 2 + 2.0 * (2 + D[S[0], S[2]]) + 1.0 * D[S[0], S[1]] + 4.0 * D[S[1], S[2]] for S in shapes) / 5
        assert lift_constants(w, mu, shapes, D) == pytest.approx(dict(ell=1 + 2 * (mu @ depth) / (3 * 8), omega=omega))
    assert lift_constants([1.0, 2.0], 3.0, shape_table(D, 1), D) == dict(ell=1.0, omega=0.0)


def test_theorem_5_constants_are_its_formulas():
    """The split hop is not the lightest weight, the ends differ and each side has its own beta and kappa."""
    w, mu, h, tau, D = np.array([2.0, 3.0, 1.0, 0.5]), np.array([1.0, 2.0, 4.0]), 2, (2, 1), path(6).distances()
    table, m = split_table(D, w, h, mu), 6
    c = split_constants(w, mu, h, table, D, tau)
    cl, cr, g = 1 + 1.0 / 2, 1 + 1.0 / 0.5, 1.0 / 0.5
    nu = max(float(split_offsets(w, h, D, table[a, b], a, b)) for a in range(m) for b in range(m))
    omega = (nu + cl * 2.0 * (2 - 1) + cr * 0.5 * (1 - 1)) / 4.0
    ell = [max([1.0] + [move_cost(mu, D, p, q) / (M * D[a, b]) for a in range(m) for b in range(m) if D[a, b] >= t
                        for p, q in zip(chains[a], chains[b])])
           for chains, t, M in ((table, 2, 3.0), (table.swapaxes(0, 1), 1, 4.0))]
    assert [c[k] for k in ("cL", "cR", "g", "omega", "ell_L", "ell_R")] == pytest.approx([cl, cr, g, omega, *ell])
    theta = 2 * 0.6 * 1.2 * 3 / (2.0 + 1.0), 2 * 0.9 * 1.7 * 4 / (0.5 + 1.0)
    assert split_theta(w, mu, h, (0.6, 0.9), (1.2, 1.7)) == pytest.approx(theta)
    for beta, kappa in (((0.6, 0.9), (1.5, 1.2)), ((0.2, 6.0), (1.1, 1.3)), ((6.0, 0.2), (1.3, 1.1))):
        (al, bl), (ar, br) = (phase_constants(b, k, zeta=0.0) for b, k in zip(beta, kappa))
        ratio = max(max(al * cl * c["R_L"], ar * cr * c["R_R"]) + g + omega, ell[0] * bl, ell[1] * br)
        assert split_lift_bound(w, mu, h, table, D, beta, kappa, tau) == pytest.approx(ratio)


def test_the_best_phase_lengths_of_the_lifts():
    """``lift_beta`` is where the two sides of max(a_1 R + extra, ell b_1) meet, far above 1 when R is large, and
    ``page_beta`` puts it into Theorem 4."""
    grid = np.geomspace(0.05, 500, 4001)
    a, b = phase_constants(grid, 1.0, zeta=0.0)
    for R, extra, ell in ((1.0, 0.0, 1.0), (1.0, 5.0, 1.7), (200.0, 30.0, 2.2), (3.0, 0.5, 9.0)):
        beta = lift_beta(R, extra, ell)
        a1, b1 = phase_constants(beta, 1.0, zeta=0.0)
        assert a1 * R + extra == pytest.approx(ell * b1)
        assert ell * b1 <= np.maximum(a * R + extra, ell * b).min() <= ell * b1 * 1.01
    assert lift_beta(1.0, 0.0, 1.0) == pytest.approx(0.5 ** 0.5) and lift_beta(200.0, 30.0, 2.2) > 50
    w, mu, D = [1.0, 0.1, 2.0, 1.0], [1.0, 2.0, 0.5], ring(8).distances()
    shapes = path_shape_table(D, 3)
    least = min(page_lift_bound(w, mu, shapes, D, beta, 1.0) for beta in grid)
    assert least == pytest.approx(page_lift_bound(w, mu, shapes, D, page_beta(w, mu, shapes, D), 1.0), rel=0.01)


def test_best_split_is_the_best_of_all_choices():
    """Against every split hop, pair of thresholds and pair of phase lengths of a fine grid, where the best choice is
    the second hop, a threshold above its group's size and a phase length of its own for each side."""
    w, mu, D, betas = [0.5, 4.0, 0.2, 1.0], [1.0, 0.2, 6.0], ring(6).distances(), np.geomspace(0.2, 5.0, 25)
    found, least = best_split(w, mu, D), np.inf
    for h in (1, 2):
        table = split_table(D, w, h, mu)
        for tau in itertools.product(range(h, 4), range(3 - h, 4)):
            for beta in itertools.product(betas, betas):
                least = min(least, split_lift_bound(w, mu, h, table, D, beta, 1.0, tau))
    assert found["bound"] <= least <= 1.05 * found["bound"] and (found["h"], found["tau"]) == (2, (3, 1))
    assert found["beta"] == pytest.approx((1.418, 0.952), abs=0.001)
    assert split_lift_bound(w, mu, 2, found["table"], D, found["beta"], 1.0,
                            found["tau"]) == pytest.approx(found["bound"])


def test_proposition_5k_constants_are_its_formulas():
    """Six functions split at four hops, with thresholds, moving costs, betas and kappas that differ by block."""
    w, mu = np.array([1.0, 0.3, 2.0, 0.5, 0.2, 0.4, 3.0]), np.array([1.0, 2.0, 0.5, 3.0, 1.5, 6.0])
    splits, tau, W = (1, 3, 4, 5), (6, 5, 4, 3, 2), 3.4
    blocks, page = [[1], [2, 3], [4], [5], [6]], [(1.3, 0), (0.3, 0.5), (0.5, 0.2), (0.2, 0.4), (0, 3.4)]
    M = [1.0, 2.5, 3.0, 1.5, 6.0]                                         # placed in the order 5, 3, 2, 4, 1
    later = [0.0, 1.0 + 1.5, 1.0 + 1.5 + 2.5, 1.0, 1.0 + 1.5 + 2.5 + 3.0]
    R = [sum(mu[j - 1] / m * max(a / min(w[:j]), b / min(w[j:])) for j in B) for B, m, (a, b) in zip(blocks, M, page)]
    ell = [1 + 2 * 5 / t * (1 + x / m) for t, x, m in zip(tau, later, M)]
    omega = (2 * 5 * 2.0 + sum((a + b) * (6 + t - 2) for (a, b), t in zip(page, tau))) / W
    g = (0.5 + 0.2) / 0.2
    c = multi_split_constants(w, mu, splits, tau)
    assert c["R"] == pytest.approx(R) and c["ell"] == pytest.approx(ell)
    assert (c["omega"], c["g"]) == pytest.approx((omega, g))
    theta = [2 * 0.7 * e * m / (a + b) for e, m, (a, b) in zip(ell, M, page)]
    assert multi_split_theta(w, mu, splits, 0.7, ell) == pytest.approx(theta)
    for beta in ([0.5, 0.6, 0.7, 0.8, 0.9], [2.0, 0.6, 0.7, 0.8, 0.1], [0.5, 0.6, 9.0, 0.8, 0.9]):
        a, b = zip(*(phase_constants(x, 1.2, zeta=0.0) for x in beta))
        s = [x * y for x, y in zip(a, R)]
        ratio = max(max(s[0], s[-1]) + sum(s[1:-1]) + g + omega, max(x * y for x, y in zip(ell, b)))
        assert multi_split_bound(w, mu, splits, beta, 1.2, tau) == pytest.approx(ratio)
