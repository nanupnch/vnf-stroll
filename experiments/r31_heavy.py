"""R31: chains whose interior carries far more traffic than their ends (Theorem 4).

Networks and traffic as in R25: the 8 x 8 grid with R14's drifting or jumping hotspots (40 VM pairs) and
R23's 59-node WAN (30 VM pairs, regional demand); 48 epochs, each split into s decision intervals; the
exact offline optimum (on epochs) is the reference. Profiles (n = 3, w_0 + w_n = 2, nu of mean 1):

- uniform:          w = (1, 1, 1, 1), nu = (1, 1, 1) (control; Theorem 4 holds too)
- retrieval:        R25's retrieve -> rerank -> generate, w = (0.4, 16, 4.4, 1.2), nu = (15, 1, 1)
- expand-contract:  w = (1, 4, 4, 1), nu = (1, 2, 1): a function expands the traffic fourfold, the last
                    one contracts it back
- wide interior:    w = (1, 40, 40, 1), nu = (1, 1, 1)

Policies: never move, TOM on the last interval, lazy, NOM, phase TOM with the unweighted threshold
beta * sum_j mu_j, phase TOM with Theorem 2's threshold (pi tuned), the same with moves weighed (which
Theorem 2b covers at beta = 1 only for the uniform profile), the page lift of Theorem 4 (its page runs
phase TOM with beta = 1 / sqrt(2); the chain follows on BFS shapes or on paths of unit hops,
``reduction.path_shape``), and phase TOM guarded by the page lift on paths (Theorem 3 (ii), eps = 1). The
best fixed placement in hindsight is a reference.

Proven ratios: per profile, Theorem 2 (best pi and beta) and Theorem 4 (beta = 1 / sqrt(2)) on the grid in
the limit of short intervals (kappa -> 1); per run, the ratio at the run's own kappa = 1 + Lambda_max /
theta. A second table compares the two theorems on profiles with a hop lighter than an end.
"""

from __future__ import annotations

import argparse
import time

from experiments.common import guard_summary, md_table, mean_of, mean_only, policy_table, run_tasks, save, select
from experiments.measured import guarded
from experiments.scenarios import (BEST_FIXED, fixed_rows, grid, measure, move_share, normalized, profile, weighted_run,
                                   weighted_traffic)
from vnfstroll.bounds import (lift_constants, lift_ratio, page_beta, page_lift_bound, page_theta, phase_constants,
                              tune_pi, weighted_theta)
from vnfstroll.online import Lazy, NeverMove, Nom, PageLift, PhaseTom, TomLast, adjacency
from vnfstroll.reduction import path_shape_table, shape_table

PROFILES = ("uniform", "retrieval", "expand-contract", "wide interior")
POLICIES = ("never move", "TOM, last interval", "lazy", "NOM", "phase TOM, unweighted theta", "phase TOM, theta_w",
            "phase TOM, theta_w, moves weighed", "page lift, BFS shapes", "page lift, paths", "guarded phase TOM")
PROVEN = ("phase TOM, theta_w", "page lift, BFS shapes", "page lift, paths")
BETA_LIFT = 2 ** -0.5
MIXED = {   # (w, nu) with a hop lighter than an end
    "NFV": profile("NFV"),
    "transcode": profile("transcode"),
    "light hop": profile("light hop"),
    "heavy, light hop (n = 3), ε = 0.5": normalized((1, 16, 0.5, 1), (1, 1, 1)),
    "heavy, light middle (n = 4), ε = 0.5": normalized((1, 16, 0.5, 16, 1), (1, 1, 1, 1)),
    "retrieval, light rerank (n = 3), ε = 0.3": normalized((0.4, 16, 0.3, 1.2), (15, 1, 1)),
    "heavy, light middle (n = 4), ε = 0.25": normalized((1, 16, 0.25, 16, 1), (1, 1, 1, 1)),
}


def limit_rows() -> list[dict]:
    """The proven ratios on the grid as kappa -> 1: Theorem 2 at its best pi and beta, and Theorem 4 with BFS shapes
    and with paths at beta = 1 / sqrt(2), and with paths at its best beta."""
    D, rows = grid(8).distances(), []
    for name, (w, nu) in [(name, profile(name)) for name in PROFILES] + list(MIXED.items()):
        n = len(w) - 1
        paths, tuned = path_shape_table(D, n), tune_pi(w, nu)
        beta = page_beta(w, nu, paths, D)
        rows.append(dict(profile=name, R=lift_ratio(w, nu), thm2=max(tuned["a"], tuned["b"]),
                         thm4_bfs=page_lift_bound(w, nu, shape_table(D, n), D, BETA_LIFT, 1.0),
                         thm4_paths=page_lift_bound(w, nu, paths, D, BETA_LIFT, 1.0),
                         thm4_best=page_lift_bound(w, nu, paths, D, beta, 1.0), beta=beta))
    return rows


def task(network, seed, n_epochs, rhos, splits, beta):
    rows = []
    for g, dist, flows, process in weighted_traffic(network, seed, n_epochs):
        adj, bfs, paths = adjacency(dist), shape_table(dist, 3), path_shape_table(dist, 3)
        for name in PROFILES:
            w, nu = profile(name)
            run = weighted_run(g, dist, flows, w, dict(network=network, process=process, seed=seed, profile=name))
            start, D, n = run.start, run.D, run.n
            busiest = max(e.total_rate for e in run.epochs)
            for rho in rhos:
                mu = rho * run.lam * nu
                tuned = tune_pi(w, mu, beta)
                theta = weighted_theta(beta, tuned["K"])
                theta_bfs, theta_paths = (page_theta(w, mu, BETA_LIFT, lift_constants(w, mu, shapes, D)["ell"])
                                          for shapes in (bfs, paths))
                opt, path = run.optimum(mu)

                def make(s):
                    def page_lift():
                        return PageLift(start, mu, D, n, BETA_LIFT, paths, theta=theta_paths)
                    pols = [NeverMove(start, mu, D, n), TomLast(start, mu, D, n), Lazy(start, mu, D, n),
                            Nom(start, mu, D, n, adj=adj), PhaseTom(start, mu, D, n, beta),
                            PhaseTom(start, mu, D, n, beta, theta=theta),
                            PhaseTom(start, mu, D, n, beta, weigh_moves=True, theta=theta),
                            PageLift(start, mu, D, n, BETA_LIFT, bfs, theta=theta_bfs), page_lift(),
                            guarded(PhaseTom(start, mu, D, n, beta), page_lift(), POLICIES[-1])]
                    for policy, label in zip(pols, POLICIES):
                        policy.name = label
                    return pols

                def proven(policy, s):
                    """The ratio of Theorem 2 or 4 for intervals of the run's largest traffic."""
                    if policy not in PROVEN:
                        return ""
                    if policy == PROVEN[0]:
                        kappa = 1.0 + busiest / s / theta
                        return round(max(phase_constants(beta, kappa, tuned["chi"], tuned["lam"], tuned["zeta"])), 2)
                    shapes, length = (bfs, theta_bfs) if policy == PROVEN[1] else (paths, theta_paths)
                    return round(page_lift_bound(w, mu, shapes, D, BETA_LIFT, 1.0 + busiest / s / length), 2)

                columns = dict(rho=rho, opt_move_share=move_share(run, mu, opt, path))
                new = fixed_rows(run, mu, opt, splits, **columns) + measure(run, opt, make, splits, **columns)
                rows += [dict(r, proven=proven(r["policy"], r["s"])) for r in new]
    return rows


def report(rows, limits) -> str:
    of, names = {r["profile"]: r for r in limits}, (BEST_FIXED, *POLICIES)
    extra = [("Thm 2", lambda part: f"{of[part[0]['profile']]['thm2']:.1f}"),
             ("Thm 4 (BFS / paths)", lambda part: "{thm4_bfs:.1f} / {thm4_paths:.1f}".format(**of[part[0]["profile"]])),
             ("OPT move %", mean_of("opt_move_share"))]
    out = ["% above the exact offline optimum: mean over runs (worst run in parentheses). `Thm 2` and `Thm 4`: the "
           "proven ratios on the grid as κ → 1 (Theorem 2 at its best π and β; the page lift at β = 1/√2).", "",
           policy_table(rows, ("profile",), names, extra=extra), ""]
    for network in dict.fromkeys(r["network"] for r in rows):
        out += [f"## {network}", "", policy_table(select(rows, network=network), ("profile", "rho", "s"), names), ""]
    mixed = [r for r in limits if r["profile"] in MIXED]
    out += ["## The guard", "", guard_summary(rows), "",
            "## Proven ratios at the runs' own κ, mean over runs", "",
            policy_table(rows, ("profile", "rho", "s"), PROVEN, "proven", cell=mean_only), "",
            "## Proven ratios of profiles with a hop lighter than an end", "",
            "As κ → 1, on the grid: Theorem 2 (best π and β) against Theorem 4 with paths of unit hops (R = Σ_j (μ_j / "
            "M) / r_j), at β = 1/√2 and at its best β.", "",
            md_table(["profile", "R", "Thm 2", "Thm 4, β = 1/√2", "Thm 4, best β", "β"],
                     [[r["profile"], f"{r['R']:.2f}", f"{r['thm2']:.1f}", f"{r['thm4_paths']:.1f}",
                       f"{r['thm4_best']:.1f}", f"{r['beta']:.2f}"] for r in mixed])]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.3, 3.0])
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = [(net, seed, args.epochs, args.rho, args.splits, args.beta) for net in ("grid", "wan")
            for seed in range(args.seeds)]
    rows = run_tasks(task, jobs, args.workers)
    save("r31_heavy", "R31: heavy-interior chains (Theorem 4)", report(rows, limit_rows()), rows, started, **{
        "networks": "8 x 8 grid (drift, jump; 40 VM pairs) and 59-node WAN (regional; 30 VM pairs)",
        "runs": f"n = 3, {args.seeds} seeds, {args.epochs} epochs, rho = {args.rho}, splits = {args.splits}, "
                f"beta = {args.beta}"})


if __name__ == "__main__":
    main()
