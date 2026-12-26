"""Exact worst-case ratios as games (``vnfstroll/game.py``): the work function tracks the offline optimum, the known
page-migration values come out, the values of R26 on unit links hold, and the products with phase TOM (R30), the lazy
rule (R32) and the work function algorithm (R33) reproduce the policies and their worst cases."""

import itertools

import numpy as np
import pytest

from tests.helpers import instances, path, ring
from vnfstroll import Flows, Graph, game as game_module
from vnfstroll.exact import offline_optimum
from vnfstroll.game import (LazyAutomaton, PhaseAutomaton, PolicyGame, WfaAutomaton, best_ratio, build_game,
                            build_policy_game, policy_ratio, verdict, witness)
from vnfstroll.online import Guarded, Lazy, PhaseTom, move_cost, run


def epochs_of(g, n, requests, seq):
    """One interval of traffic 1 per request type in ``seq``."""
    return instances(g, g.distances(), [Flows.single(*requests[r]) for r in seq], n)


def automaton_total(automaton, start, seq):
    state, total = automaton.init(start), 0.0
    for r in seq:
        state, cost = automaton.step(state, int(r))
        total += cost
    return total


def policy_total(policy, epochs):
    """A policy's cost, including the move that it decides after the last interval (``run`` charges a move when
    the next interval is served)."""
    placed, serve, move = run(policy, epochs)
    return serve + move + move_cost(policy.mu, policy.D, placed[-1], policy.cur)


def test_work_function_tracks_the_offline_optimum():
    """Summing OPT's increases along any request sequence gives the exact offline optimum."""
    rng = np.random.default_rng(7)
    for g, n, mu in ((path(6), 2, 0.5), (ring(5), 2, 1.0)):
        D = g.distances()
        m = len(D)
        requests = [(0, 0), (m - 1, m - 1), (0, m - 1), (2, 1)]
        game = build_game(D, n, mu, requests, start=tuple(range(n)))
        for _ in range(5):
            seq = rng.integers(0, len(requests), 12)
            state, total = 0, 0.0
            for r in seq:
                total += game.delta[state, r]
                state = game.nxt[state, r]
            opt, _ = offline_optimum(epochs_of(g, n, requests, seq), tuple(range(n)), mu)
            assert total == pytest.approx(opt, abs=1e-9)


@pytest.mark.parametrize("rho, value", [(0.5, 5.0), (1.0, 3.0), (2.0, 3.0)])
def test_page_on_two_nodes(rho, value):
    """Page migration on one link: max(3, 1 + 2 / rho) in model (a), Theorem 1 for n = 1."""
    game = build_game(path(2).distances(), 1, rho, [(0, 0), (1, 1)], start=(0,))
    assert value <= best_ratio(game) <= value + 1e-3
    assert verdict(game, value) == 1 and verdict(game, value - 1e-3) == -1


@pytest.mark.parametrize("n_rho, m, value", [(1.0, 8, 2.0), (1.0, 16, 2.5), (1.0, 24, 8 / 3), (0.5, 8, 14 / 5)])
def test_chain_of_two_on_a_path_with_traffic_at_the_ends(n_rho, m, value):
    """R26: against traffic at the two ends the best ratio at n rho = 1 is 3 - 8 / m for m = 8, 16 and 24."""
    game = build_game(path(m).distances(), 2, n_rho / 2, [(0, 0), (m - 1, m - 1)], start=(0, 1), scale=4)
    assert value <= best_ratio(game) <= value + 1e-3


def test_chain_of_two_with_orientation_flips():
    """R26: with the orientation flips (0, 1), (1, 0) and their mirror images at the far end as well, the best ratio at
    n rho = 1 is 3 - 2 / (m - 1) for m = 12."""
    m, e = 12, 11
    reqs = [(0, 0), (e, e), (0, 1), (1, 0), (e, e - 1), (e - 1, e)]
    game = build_game(path(m).distances(), 2, 0.5, reqs, start=(0, 1))
    assert 3 - 2 / e <= best_ratio(game) <= 3 - 2 / e + 1e-3


def test_phase_automaton_matches_phase_tom():
    """The automaton's costs along random sequences equal ``PhaseTom``'s, with and without moves weighed."""
    rng = np.random.default_rng(3)
    for g, n, mu in ((path(5), 1, 2.0), (ring(6), 2, 1.0)):
        D = g.distances()
        m = len(D)
        requests = [(v, v) for v in range(m)] + [(0, m - 1)]
        for theta, weigh in ((1, False), (3, False), (3, True), (4, True)):
            seq = rng.integers(0, len(requests), 30)
            automaton = PhaseAutomaton(D, n, mu, requests, theta, weigh_moves=weigh)
            policy = PhaseTom(tuple(range(n)), mu, D, n, weigh_moves=weigh, theta=theta)
            total = policy_total(policy, epochs_of(g, n, requests, seq))
            assert automaton_total(automaton, tuple(range(n)), seq) == pytest.approx(total, rel=1e-12)


def test_games_with_weighted_hops_match_the_weighted_instances():
    """OPT's increases, phase TOM and the lazy rule in a game with a volume profile, against the same traffic as
    weighted instances."""
    g, n, w, mu, start = path(5), 3, [0.5, 1.0, 3.0, 2.0], 0.5, (0, 1, 2)
    D, requests, rng = g.distances(), [(0, 4), (4, 0), (2, 2)], np.random.default_rng(2)
    game = build_game(D, n, mu, requests, start=start, weights=w)
    for seq in rng.integers(0, 3, (4, 10)):
        epochs = instances(g, D, [Flows.single(*requests[r]) for r in seq], n, w)
        state, opt = 0, 0.0
        for r in seq:
            state, opt = game.nxt[state, r], opt + game.delta[state, r]
        assert opt == pytest.approx(offline_optimum(epochs, start, mu)[0])
        for automaton, policy in ((PhaseAutomaton(D, n, mu, requests, 3, weights=w),
                                   PhaseTom(start, mu, D, n, theta=3)),
                                  (LazyAutomaton(D, n, mu, requests, weights=w), Lazy(start, mu, D, n))):
            at, total = automaton.init(start), 0.0
            for r in seq:
                at, cost = automaton.step(at, int(r))
                total += cost
            placed, serve, move = run(policy, epochs)
            assert total == pytest.approx(serve + move + move_cost(mu, D, placed[-1], policy.cur))


def replay(policy, g, requests, seq):
    """The policy's cost over the exact offline optimum on one interval of traffic 1 per request type of ``seq``."""
    epochs = epochs_of(g, policy.n, requests, seq)
    start, mu = policy.cur, policy.mu
    return policy_total(policy, epochs) / offline_optimum(epochs, start, mu)[0]


@pytest.mark.parametrize("g, n, n_rho, theta, value", [
    (path(5), 1, 2.0, 4, 7), (path(5), 1, 4.0, 4, 23 / 5), (ring(6), 1, 4.0, 2, 7), (ring(6), 2, 2.0, 2, 3),
    (path(6), 2, 2.0, 4, 41 / 13)])
def test_phase_tom_worst_case_has_a_witness(g, n, n_rho, theta, value):
    """R30's exact ratio of phase TOM, and a request sequence on which the real policy comes close to it."""
    D, mu, start = g.distances(), n_rho / n, tuple(range(n))
    requests = [(v, v) for v in range(len(D))]
    pg = build_policy_game(build_game(D, n, mu, requests, start=start, scale=12),
                           PhaseAutomaton(D, n, mu, requests, theta))
    ratio, cycle = policy_ratio(pg)
    assert ratio == pytest.approx(value, abs=1e-9)
    seq = witness(pg, cycle, 60)
    assert 0.95 * value <= replay(PhaseTom(start, mu, D, n, theta=theta), g, requests, seq) <= value + 1e-9


def test_lazy_automaton_matches_lazy():
    """The automaton's costs along random sequences equal ``Lazy``'s, for every tolerance."""
    rng = np.random.default_rng(5)
    for g, n, mu in ((path(5), 1, 2.0), (ring(6), 2, 1.0)):
        D = g.distances()
        m = len(D)
        requests = [(v, v) for v in range(m)] + [(0, m - 1)]
        for tolerance in (0.0, 1.0, 2.0):
            seq = rng.integers(0, len(requests), 30)
            automaton = LazyAutomaton(D, n, mu, requests, tolerance)
            total = policy_total(Lazy(tuple(range(n)), mu, D, n, tolerance), epochs_of(g, n, requests, seq))
            assert automaton_total(automaton, tuple(range(n)), seq) == pytest.approx(total, rel=1e-12)


def test_lazy_worst_case_grows_and_the_guard_stops_it():
    """R32: on a star with 3 leaves (n = 1) the lazy rule's exact ratio reaches n rho, by a decoy interval before each
    move; the lazy rule guarded by phase TOM stays near the optimum on the same sequence."""
    g = Graph(4, [(0, 1), (0, 2), (0, 3)])
    D, requests = g.distances(), [(v, v) for v in range(4)]
    for mu, value in ((1.0, 3), (2.0, 4), (4.0, 4.5), (8.0, 8), (16.0, 16)):
        pg = build_policy_game(build_game(D, 1, mu, requests, scale=4), LazyAutomaton(D, 1, mu, requests))
        ratio, cycle = policy_ratio(pg)
        assert ratio == pytest.approx(value, abs=1e-9)
    seq = witness(pg, cycle, 40)
    lazy, phases = Lazy((0,), mu, D, 1), PhaseTom((0,), mu, D, 1, 1.0)
    assert replay(lazy, g, requests, seq) > 0.9 * value
    assert replay(Guarded(Lazy((0,), mu, D, 1), phases, 1.0, floor="min"), g, requests, seq) < 3.0


def test_policy_ratio_equals_the_best_of_all_cycles():
    """Against every simple cycle of small random graphs; infinite when OPT can stand still and the policy pays."""
    rng = np.random.default_rng(11)
    for trial in range(40):
        size, kinds = 5, 2
        nxt = rng.integers(0, size, (size, kinds))
        pg = PolicyGame(nxt=nxt, alg=rng.integers(0, 6, (size, kinds)).astype(float),
                        delta=rng.integers(0 if trial % 4 == 0 else 1, 4, (size, kinds)).astype(float),
                        states=list(range(size)))
        best = 0.0

        def extend(u, first, cost, opt, seen):
            nonlocal best
            for r in range(kinds):
                v, c, o = int(nxt[u, r]), cost + pg.alg[u, r], opt + pg.delta[u, r]
                if v == first:
                    best = max(best, c / o if o else (np.inf if c else 0.0))
                elif v > first and v not in seen:
                    extend(v, first, c, o, seen | {v})

        for first in range(size):
            extend(first, first, 0.0, 0.0, {first})
        ratio, cycle = policy_ratio(pg)
        assert ratio == pytest.approx(best, abs=1e-9)
        for (u, r), (v, _) in zip(cycle, cycle[1:] + cycle[:1]):
            assert nxt[u, r] == v


def test_policy_ratio_tells_close_cycles_apart():
    """Two loops of ratio 1 and 1.005; the first costs more, so it is found first."""
    pg = PolicyGame(nxt=np.array([[0, 0]]), alg=np.array([[10.0, 1.005]]), delta=np.array([[10.0, 1.0]]), states=[0])
    ratio, cycle = policy_ratio(pg)
    assert ratio == pytest.approx(1.005) and cycle == [(0, 1)]


def test_wfa_automaton_matches_the_definition():
    """The work function algorithm from its definition: W_t(y) is the least cost of serving the first t intervals and
    ending at y; after each interval the chain moves to a y with the least W_t(y) + alpha M(x, y)."""
    g, n, mu, start = path(5), 2, 0.5, (0, 1)
    D = g.distances()
    requests = [(0, 4), (4, 0), (1, 3)]
    game = build_game(D, n, mu, requests, start=start, scale=4)
    places = list(itertools.permutations(range(5), n))
    move = np.array([[move_cost(mu, D, x, y) for y in places] for x in places])
    rng = np.random.default_rng(5)
    for alpha in (0.5, 1.0, 2.0):
        automaton = WfaAutomaton(game, alpha)
        for _ in range(3):
            state, at = automaton.init(start), places.index(start)
            work = move[at].copy()
            for r in rng.integers(0, len(requests), 12):
                served = np.array([epochs_of(g, n, requests, [r])[0].cost(y) for y in places])
                work = served + (work[:, None] + move).min(axis=0)
                scores = work + alpha * move[at]
                to = at if scores[at] <= scores.min() + 1e-9 else int(np.argmin(scores))
                state, cost = automaton.step(state, int(r))
                assert cost == pytest.approx(served[at] + move[at, to])
                assert tuple(game.X[state[0]]) == places[to]
                at = to


def test_build_game_needs_a_scale_that_makes_every_cost_whole():
    """The largest move costs 0.501, close to a multiple of 1/2 but not one."""
    with pytest.raises(ValueError, match="integer"):
        build_game(path(2).distances(), 1, 0.501, [(0, 1)], start=(0,), scale=2)


def test_a_ratio_that_is_not_settled_is_not_called_proved():
    game = build_game(path(2).distances(), 1, 1.0, [(0, 0), (1, 1)], start=(0,))
    assert verdict(game, 3.0, iterations=1) == 0 and verdict(game, 3.0) == 1
    with pytest.raises(RuntimeError, match="no proof"):
        best_ratio(game, high=2.0)


def test_best_ratio_refuses_a_step_that_is_not_settled(monkeypatch):
    game = build_game(path(2).distances(), 1, 1.0, [(0, 0), (1, 1)], start=(0,))
    monkeypatch.setattr(game_module, "verdict", lambda game, c: int(c == 9.0))
    with pytest.raises(RuntimeError, match="not settled"):
        best_ratio(game)
