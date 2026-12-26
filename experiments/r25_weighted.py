"""R25: online migration of a chain whose functions change the traffic volume (weighted hops).

Each function scales the traffic it passes on, so hop j carries Lambda * w_j, the entry Lambda * w_0 and
the exit Lambda * w_n, and moving function j costs mu_j per hop (its state). Profiles (n = 3), each
normalized so that w_0 + w_n = 2 as in Eq. 1, with mu_j = rho * mean Lambda * nu_j (nu has mean 1):

- uniform:          w = (1, 1, 1, 1),               nu = (1, 1, 1)
- NFV:              firewall -> IDS -> NAT, w = (1, 0.95, 0.9, 0.9), nu = (1, 3, 1) normalized
- transcode:        decode -> transcode -> package, w = (1, 1, 0.3, 0.3), nu = (1, 4, 1) normalized
- light hop:        w = (1, 0.2, 1, 1), nu = (1, 1, 1)
- retrieval:        retrieve -> rerank -> generate with the byte sizes of PLAN.md Step 5,
                    w = (0.4, 16, 4.4, 1.2), nu = (15, 1, 1) normalized

Networks: the 8 x 8 grid with R14's drifting or jumping hotspots (40 VM pairs) and R23's 59-node WAN
(30 VM pairs, regional demand). 48 epochs, each split into s decision intervals; the exact offline
optimum (on epochs) is the reference.

Policies: never move, TOM on the last interval, lazy, NOM, phase TOM with the unweighted threshold
beta * sum_j mu_j, phase TOM with Theorem 2's threshold 2 beta / K (pi tuned by ``tune_pi``), and the
same with moves weighed, for which Theorem 2b proves a ratio only when beta > chi / 2: with beta = 1 that
is the uniform, NFV and transcode profiles, and not light hop or retrieval. The best fixed placement in
hindsight is a reference. The report gives Theorem 2's ratio max(a, b) for each profile in the limit of
short intervals (kappa -> 1).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.common import policy_table, run_tasks, save, select, values
from experiments.scenarios import BEST_FIXED, fixed_rows, measure, move_share, profile, weighted_run, weighted_traffic
from vnfstroll.bounds import tune_pi, weighted_theta
from vnfstroll.online import Lazy, NeverMove, Nom, PhaseTom, TomLast, adjacency

PROFILES = ("uniform", "NFV", "transcode", "light hop", "retrieval")
POLICIES = ("never move", "TOM, last interval", "lazy", "NOM", "phase TOM, unweighted theta",
            "phase TOM, theta_w", "phase TOM, theta_w, moves weighed")


def task(network, seed, n_epochs, rhos, splits, beta):
    rows = []
    for g, dist, flows, process in weighted_traffic(network, seed, n_epochs):
        adj = adjacency(dist)
        for name in PROFILES:
            w, nu = profile(name)
            run = weighted_run(g, dist, flows, w, dict(network=network, process=process, seed=seed, profile=name))
            start, D, n = run.start, run.D, run.n
            for rho in rhos:
                mu = rho * run.lam * nu
                tuned = tune_pi(w, mu, beta)
                theta = weighted_theta(beta, tuned["K"])
                opt, path = run.optimum(mu)

                def make(s):
                    pols = [NeverMove(start, mu, D, n), TomLast(start, mu, D, n), Lazy(start, mu, D, n),
                            Nom(start, mu, D, n, adj=adj), PhaseTom(start, mu, D, n, beta),
                            PhaseTom(start, mu, D, n, beta, theta=theta),
                            PhaseTom(start, mu, D, n, beta, weigh_moves=True, theta=theta)]
                    for policy, label in zip(pols, POLICIES):
                        policy.name = label
                    return pols
                columns = dict(rho=rho, bound=round(max(tuned["a"], tuned["b"]), 2), chi=round(tuned["chi"], 3),
                               opt_move_share=move_share(run, mu, opt, path),
                               theta_ratio=round(theta / (beta * float(mu.sum())), 4))
                rows += fixed_rows(run, mu, opt, splits, **columns) + measure(run, opt, make, splits, **columns)
    return rows


def report(rows) -> str:
    out = ["% above the exact offline optimum: mean over runs (worst run in parentheses). `bound` is Theorem 2's "
           "ratio max(a, b) at beta = 1 with tuned pi in the limit of short intervals (kappa -> 1); `theta_w / theta` "
           "is the weighted phase length relative to the unweighted beta * sum_j mu_j.", ""]
    extra = [("bound", lambda part: f"{np.mean(values(part, 'bound')):.1f}"),
             ("theta_w / theta", lambda part: f"{np.mean(values(part, 'theta_ratio')):.2f}"),
             ("OPT move %", lambda part: f"{np.mean(values(part, 'opt_move_share')):.1f}%")]
    names = (BEST_FIXED, *POLICIES)
    out += [policy_table(rows, ("profile",), names, extra=extra), ""]
    for network in dict.fromkeys(r["network"] for r in rows):
        sel = select(rows, network=network)
        out += [f"## {network}", "", policy_table(sel, ("profile", "rho", "s"), names), "",
                policy_table(sel, ("profile",), names), ""]
    out += ["## Over all runs: % above OPT after subtracting the floor (every hop at least one link) from both", "",
            policy_table(rows, ("profile",), names, "above_floor")]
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
    save("r25_weighted", "R25: weighted hops (functions that change the traffic volume)",
         report(rows), rows, started, **{
        "networks": "8 x 8 grid (drift, jump; 40 VM pairs) and 59-node WAN (regional; 30 VM pairs)",
        "runs": f"n = 3, {args.seeds} seeds, {args.epochs} epochs, rho = {args.rho}, splits = {args.splits}, "
                f"beta = {args.beta}"})


if __name__ == "__main__":
    main()
