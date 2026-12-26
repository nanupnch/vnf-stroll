"""R35: chains with a light hop between heavy groups (Theorem 5, the split lift).

1. Proven ratios on the 8 x 8 grid in the limit of short intervals (kappa -> 1): Theorem 2 (best pi and
   beta), Theorem 4 (paths of unit hops, best beta) and Theorem 5 (``best_split``: split hop, anchor
   thresholds and beta), for R25's and R31's profiles and, as the weight eps of the light hop falls, for

   - heavy, light hop (n = 3):          w = (1, 16, eps, 1)
   - heavy, light middle (n = 4):       w = (1, 16, eps, 16, 1)
   - uniform, light middle (n = 4):     w = (1, 1, eps, 1, 1)
   - retrieval, light rerank (n = 3):   w = (0.4, 16, eps, 1.2), nu = (15, 1, 1)
   - light hop (n = 2):                 w = (1, eps, 1), which fails Theorem 5's condition on the ends

   (w scaled to w_0 + w_n = 2, nu to mean 1), and Proposition 5k for the two light hops of
   w = (1, 16, eps, 16, eps, 16, 1).
2. Measured on R25's networks and traffic (48 epochs split into s intervals, the exact offline optimum on
   epochs as reference) for the two n = 3 profiles with a heavy group, at eps = 0.5, 0.1 and 0.02: never
   move, TOM on the last interval, the lazy rule, NOM, phase TOM (theta = beta sum_j mu_j), phase TOM with
   Theorem 2's threshold and moves weighed, the page lift on paths (Theorem 4), the split lift (Theorem 5,
   with ``best_split``'s choices), and phase TOM and the lazy rule each guarded by the split lift
   (Theorem 3 (ii), eps = 1); the best fixed placement in hindsight is a reference.
3. A guard that has to act: the lazy rule on a 5-node path against traffic that visits the far end every
   fifth interval, guarded by the split lift with a tenth of the default gamma.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import (RESULTS, guard_summary, md_table, mean_of, mean_only, policy_table, run_tasks, save,
                                select, write_csv)
from experiments.games import path
from experiments.measured import guarded
from experiments.scenarios import (BEST_FIXED, fixed_rows, grid, measure, move_share, normalized, profile, weighted_run,
                                   weighted_traffic)
from vnfstroll import Flows, weighted_instance
from vnfstroll.bounds import (best_split, lift_beta, lift_constants, multi_split_bound, multi_split_constants,
                              page_beta, page_lift_bound, page_theta, split_lift_bound, split_theta, tune_pi,
                              weighted_theta)
from vnfstroll.exact import offline_optimum
from vnfstroll.online import (Guarded, Lazy, NeverMove, Nom, PageLift, PhaseTom, SplitLift, TomLast, adjacency,
                              run as play)
from vnfstroll.reduction import path_shape_table

PROFILES = ("uniform", "NFV", "transcode", "light hop", "retrieval", "expand-contract", "wide interior")
FAMILIES = {   # name: (w with None for the light hop, nu)
    "heavy, light hop (n = 3)": ((1, 16, None, 1), (1, 1, 1)),
    "heavy, light middle (n = 4)": ((1, 16, None, 16, 1), (1, 1, 1, 1)),
    "uniform, light middle (n = 4)": ((1, 1, None, 1, 1), (1, 1, 1, 1)),
    "retrieval, light rerank (n = 3)": ((0.4, 16, None, 1.2), (15, 1, 1)),
    "light hop (n = 2)": ((1, None, 1), (1, 1)),
}
EPS_BOUNDS = (0.5, 0.25, 0.1, 0.03, 0.01)
MEASURED = ("heavy, light hop (n = 3)", "retrieval, light rerank (n = 3)")
EPS_MEASURED = (0.5, 0.1, 0.02)
POLICIES = ("never move", "TOM, last interval", "lazy", "NOM", "phase TOM", "phase TOM, theta_w, moves weighed",
            "page lift", "split lift", "phase TOM guarded by split", "lazy guarded by split")
BETA_LIFT = 2 ** -0.5


def family(name: str, eps: float):
    w, nu = FAMILIES[name]
    return normalized([eps if x is None else x for x in w], nu)


def bounds_of(w, nu, D) -> dict:
    """The proven ratios of Theorems 2, 4 and 5 as kappa -> 1, and ``best_split``'s choice."""
    tuned, paths, best = tune_pi(w, nu), path_shape_table(D, len(w) - 1), best_split(w, nu, D)
    return dict(thm2=max(tuned["a"], tuned["b"]),
                thm4=page_lift_bound(w, nu, paths, D, page_beta(w, nu, paths, D), 1.0),
                thm5=best["bound"]), best


def bound_task(name, eps):
    """One line of the table of proven ratios: a profile (``eps`` empty) or a family at one eps."""
    row, best = bounds_of(*(profile(name) if eps == "" else family(name, eps)), grid(8).distances())
    c, both = best["constants"], lambda a, b: f"{a:.3g} / {b:.3g}"
    return [dict(family=name, eps=eps, **{k: round(v, 4) for k, v in row.items()}, h=best["h"], tau=both(*best["tau"]),
                 beta=both(*best["beta"]), g=round(c["g"], 3), omega=round(c["omega"], 2),
                 ell=both(c["ell_L"], c["ell_R"]), cR=both(c["cL"] * c["R_L"], c["cR"] * c["R_R"]))]


def multi_task(eps):
    """Proposition 5k at the best beta common to its three pages."""
    w, nu = normalized((1, 16, eps, 16, eps, 16, 1), np.ones(6))
    row, _ = bounds_of(w, nu, grid(8).distances())
    c = multi_split_constants(w, nu, (2, 4))
    beta = lift_beta(max(c["R"][0], c["R"][-1]) + sum(c["R"][1:-1]), c["g"] + c["omega"], max(c["ell"]))
    return [dict(eps=eps, **{k: round(v, 4) for k, v in row.items()},
                 prop5k=round(multi_split_bound(w, nu, (2, 4), beta), 4))]


def stress_rows() -> list[dict]:
    g, n, w, mu = path(5), 3, np.array([1.0, 16.0, 0.05, 1.0]), np.full(3, 2.0)
    D = g.distances()
    best = best_split(w, mu, D)
    theta = split_theta(w, mu, best["h"], best["beta"], (best["constants"]["ell_L"], best["constants"]["ell_R"]))
    start = tuple(int(v) for v in best["table"][0, 0])
    intervals = [weighted_instance(g, Flows.single(4 if t % 5 == 0 else 0, 4 if t % 5 == 0 else 0), n, w, D)
                 for t in range(200)]
    opt = offline_optimum(intervals, start, mu)[0]

    def split_lift():
        return SplitLift(start, mu, D, n, best["table"], best["h"], theta, best["tau"])
    rows = []
    for policy in (Lazy(start, mu, D, n), split_lift(),
                   Guarded(Lazy(start, mu, D, n), split_lift(), 1.0, floor="min", gamma_scale=0.1)):
        cost = sum(play(policy, intervals)[1:])
        rows.append(dict(policy=policy.name, ratio=round(cost / opt, 3), switches=getattr(policy, "switches", "")))
    return rows


def task(network, seed, n_epochs, rhos, splits, beta):
    rows = []
    for g, dist, flows, process in weighted_traffic(network, seed, n_epochs):
        adj, paths = adjacency(dist), path_shape_table(dist, 3)
        for name in MEASURED:
            for eps in EPS_MEASURED:
                w, nu = family(name, eps)
                run = weighted_run(g, dist, flows, w,
                                   dict(network=network, process=process, seed=seed, family=name, eps=eps))
                start, D, n = run.start, run.D, run.n
                busiest = max(e.total_rate for e in run.epochs)
                for rho in rhos:
                    mu = rho * run.lam * nu
                    best = best_split(w, mu, D)
                    c = best["constants"]
                    theta = split_theta(w, mu, best["h"], best["beta"], (c["ell_L"], c["ell_R"]))
                    theta_page = page_theta(w, mu, BETA_LIFT, lift_constants(w, mu, paths, D)["ell"])
                    theta_w = weighted_theta(beta, tune_pi(w, mu, beta)["K"])
                    opt, path_ = run.optimum(mu)

                    def make(s):
                        def split_lift():
                            return SplitLift(start, mu, D, n, best["table"], best["h"], theta, best["tau"])
                        pols = [NeverMove(start, mu, D, n), TomLast(start, mu, D, n), Lazy(start, mu, D, n),
                                Nom(start, mu, D, n, adj=adj), PhaseTom(start, mu, D, n, beta),
                                PhaseTom(start, mu, D, n, beta, weigh_moves=True, theta=theta_w),
                                PageLift(start, mu, D, n, BETA_LIFT, paths, theta=theta_page), split_lift(),
                                guarded(PhaseTom(start, mu, D, n, beta), split_lift(), POLICIES[-2]),
                                guarded(Lazy(start, mu, D, n), split_lift(), POLICIES[-1])]
                        for policy, label in zip(pols, POLICIES):
                            policy.name = label
                        return pols

                    def proven(policy, s):
                        """The ratio of Theorem 4 or 5 for intervals of the run's largest traffic."""
                        load = busiest / s
                        if policy == "page lift":
                            return round(page_lift_bound(w, mu, paths, D, BETA_LIFT, 1.0 + load / theta_page), 2)
                        if policy == "split lift":
                            kappa = tuple(1.0 + load / x for x in theta)
                            return round(split_lift_bound(w, mu, best["h"], best["table"], D, best["beta"], kappa,
                                                          best["tau"]), 2)
                        return ""

                    columns = dict(rho=rho, opt_move_share=move_share(run, mu, opt, path_))
                    new = fixed_rows(run, mu, opt, splits, **columns) + measure(run, opt, make, splits, **columns)
                    rows += [dict(r, proven=proven(r["policy"], r["s"])) for r in new]
    return rows


def report(limits, multi, stress, rows) -> str:
    names = (BEST_FIXED, *POLICIES)
    out = ["## Proven ratios on the 8 × 8 grid as κ → 1", "",
           "`Thm 2`: best π and β; `Thm 4`: paths of unit hops, best β; `Thm 5`: the split lift with `best_split`'s "
           "split hop h, thresholds τ and phase lengths β (left / right), and its constants g, ω, ℓ and c R.", "",
           md_table(["profile", "ε", "Thm 2", "Thm 4", "Thm 5", "h", "τ", "β", "g", "ω", "ℓ", "c R"],
                    [[r["family"], r["eps"], *(f"{r[k]:.1f}" for k in ("thm2", "thm4", "thm5")),
                      *(r[k] for k in ("h", "tau", "beta", "g", "omega", "ell", "cR"))] for r in limits]), "",
           "Two light hops, w = (1, 16, ε, 16, ε, 16, 1), n = 6: Proposition 5k splits at both.", "",
           md_table(["ε", "Thm 2", "Thm 4", "Thm 5 (one split)", "Prop. 5k (two splits)"],
                    [[r["eps"], *(f"{r[k]:.1f}" for k in ("thm2", "thm4", "thm5", "prop5k"))] for r in multi]), "",
           "## Measured", "", "% above the exact offline optimum: mean over runs (worst run in parentheses).", "",
           policy_table(rows, ("family", "eps", "network"), names,
                        extra=[("OPT move %", mean_of("opt_move_share"))]), "",
           "The guards:", "", guard_summary(rows), "",
           "Proven ratios at the runs' own κ, mean over runs:", "",
           policy_table(rows, ("family", "eps", "network", "rho", "s"), ("page lift", "split lift"), "proven",
                        cell=mean_only), ""]
    for network in dict.fromkeys(r["network"] for r in rows):
        out += [f"### {network}, by ρ and s", "",
                policy_table(select(rows, network=network), ("family", "eps", "rho", "s"), names), ""]
    out += ["## A guard that has to act (5-node path, a tenth of the default γ)", "",
            md_table(["policy", "cost / OPT", "switches"], [[r["policy"], r["ratio"], r["switches"]] for r in stress])]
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
    limits = run_tasks(bound_task,
                       [(name, "") for name in PROFILES] + [(name, eps) for name in FAMILIES for eps in EPS_BOUNDS],
                       args.workers)
    multi = run_tasks(multi_task, [(eps,) for eps in EPS_BOUNDS], args.workers)
    jobs = [(net, seed, args.epochs, args.rho, args.splits, args.beta) for net in ("grid", "wan")
            for seed in range(args.seeds)]
    rows = run_tasks(task, jobs, args.workers)
    write_csv(RESULTS / "r35_split_bounds.csv", limits)
    save("r35_split", "R35: a light hop between heavy groups (Theorem 5)",
         report(limits, multi, stress_rows(), rows), rows, started, **{
        "networks": "8 x 8 grid (drift, jump; 40 VM pairs) and 59-node WAN (regional; 30 VM pairs)",
        "runs": f"n = 3, {args.seeds} seeds, {args.epochs} epochs, rho = {args.rho}, splits = {args.splits}, "
                f"beta = {args.beta}"})


if __name__ == "__main__":
    main()
