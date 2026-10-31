"""R7c: a policy that runs on any fat-tree and on weighted links, against the R7 policy and classical methods.

R7's policy fails to transfer to weighted links (R7b) and cannot run on another k, since its switch
features include a one-hot pod index. The R7c policy differs in two ways:
- its switch features are the layer only, and its encoder attention is biased by the switch-to-switch
  distances (a learnable weight per layer and head), so the same weights run on any k;
- it is trained on a mix of unweighted and weighted k = 8 fat-trees: half the batches on unweighted
  links, half on four weighted trees (link delays U[0.275, 2.725]) that are not used for testing.
Everything else (chains of 5 VNFs, 200 VM pairs each, 1/8/12/16 chains, one VNF per switch, REINFORCE)
follows R7, except the learning rate (1e-4, as in Kool et al.; 3e-4 collapsed after about 2400 steps)
and that the checkpoint with the lowest summed validation cost is kept.

Status: deferred, not working. With four weighted training trees the policy fits those trees but not an
unseen one (worse than cheapest-next-step on the test tree), and with several chains it trails
cheapest-next-step even on its training trees; no result files are kept. Two questions come first: whether
R7's network adds anything over its built-in cost prior (an ablation), and lower bounds for 12-16 chains,
without which a transfer result can only be compared with the best known solution. Ideas still untried: a
fresh random weighted tree per batch, and a graph encoder in place of the distance-biased attention.

Evaluation:
U. unweighted k = 8: R7b's part D instances (its classical results are reused), single chains against
   the exact optimum and 8/12/16 chains;
W. weighted k = 8, the tree of R7b's part E (not in training): R7b's instances and classical results;
K. unweighted k = 16, never seen in training: single chains against the exact optimum, and 32, 48 and 64
   chains (50%, 75%, 100% of the switches) against greedy, multi-start (5 orders, at most 600 s per
   instance) and cheapest-next-step.
Gaps are % above the best solution any method found. --train trains and saves models/r7c_policy.pt.
"""

from __future__ import annotations

import argparse
import csv
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.common import RESULTS, ROOT, md_table, metadata, write_csv, write_report
from experiments.r7b_generalization import CSV as R7B_CSV
from experiments.r7b_generalization import SAMPLES, cheapest, learned_curve, multi_start_curve
from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.learn.env import NODE_FEATURES, Topology, make_pool, sample_batch
from vnfstroll.learn.model import AttentionPolicy, load, save
from vnfstroll.learn.train import TrainConfig, train
from vnfstroll.multi_sfc import chain_solver, greedy, independent

MODEL = ROOT / "models" / "r7c_policy.pt"
R7_MODEL = ROOT / "models" / "r7_policy.pt"
CSV = RESULTS / "r7c_transfer.csv"
N, FLOWS, CAPACITY = 5, 200, 1
TEST_TREE = [2026, 10]  # R7b's weighted test tree
TRAIN_TREES = [[s, 77] for s in range(4)]


def train_policy(args):
    unweighted = Topology(FatTree(8), static="layer")
    weighted = [Topology(FatTree.with_uniform_weights(8, np.random.default_rng(seed)), static="layer") for seed in TRAIN_TREES]
    rng = np.random.default_rng(args.seed)
    upool = make_pool(unweighted, args.pool, FLOWS, rng)
    wpools = [make_pool(t, args.pool // 4, FLOWS, rng) for t in weighted]
    topos = [unweighted] * len(weighted) + weighted
    pools = [upool] * len(weighted) + wpools
    test_w = Topology(FatTree.with_uniform_weights(8, np.random.default_rng(TEST_TREE)), static="layer")
    vrng = np.random.default_rng(args.seed + 1)
    vpool_u = make_pool(unweighted, 2000, FLOWS, vrng)
    vpool_w = make_pool(test_w, 2000, FLOWS, vrng)
    validation = [(f"{L}", sample_batch(unweighted, vpool_u, args.val_size, L, N, CAPACITY, np.random.default_rng([args.seed, L])))
                  for L in args.chains]
    validation += [(f"w{L}", sample_batch(test_w, vpool_w, args.val_size, L, N, CAPACITY, np.random.default_rng([args.seed, L, 1])))
                   for L in (1, 12)]
    config = TrainConfig(steps=args.steps, batch_size=args.batch, samples=args.samples, chains=tuple(args.chains), n=N,
                         capacity=CAPACITY, lr=args.lr, entropy=args.entropy, entropy_final=0.0, seed=args.seed, log_every=50)
    torch.manual_seed(args.seed)
    policy = AttentionPolicy(NODE_FEATURES(unweighted), distance_bias=True)
    history = []
    best = {"score": np.inf, "step": 0, "state": None}

    def log(record):
        # keep the checkpoint with the lowest summed validation cost (all validation sets are per unit of traffic)
        history.append(record)
        print(record, flush=True)
        write_csv(RESULTS / "r7c_training.csv", history)
        score = sum(v for k, v in record.items() if k.startswith("val_"))
        if score < best["score"]:
            best.update(score=score, step=record["step"], state={k: v.clone() for k, v in policy.state_dict().items()})
            save(policy, MODEL, {"config": vars(config), "history": history, "best step": best["step"]})

    started = time.perf_counter()
    train(policy, topos, pools, config, validation, log=log)
    policy.load_state_dict(best["state"])
    meta = {"config": vars(config), "history": history, "best step": best["step"],
            "training seconds": round(time.perf_counter() - started), "trained (UTC)": metadata()["date (UTC)"]}
    save(policy, MODEL, meta)
    return policy, meta


def r7b_rows():
    with R7B_CSV.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["chains"], r["instance"] = int(r["chains"]), int(r["instance"])
        r["budget"] = int(r["budget"]) if r["budget"] else ""
        r["seconds"], r["cost"], r["lower_bound"] = float(r["seconds"]), float(r["cost"]), float(r["lower_bound"])
    return rows


def chains_for(ft, topo, L, seed):
    rng = np.random.default_rng([seed, L, 5])
    return [chain_instance(ft, paper_workload(ft, FLOWS, rng), N, topo.dist) for _ in range(L)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--chains", type=int, nargs="+", default=[1, 8, 12, 16])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--entropy", type=float, default=0.02)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--val-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k16-single", type=int, default=10)
    ap.add_argument("--k16", type=int, default=3, help="instances per number of chains at k = 16")
    ap.add_argument("--k16-starts", type=int, default=5)
    ap.add_argument("--k16-budget", type=float, default=600, help="seconds per instance for multi-start at k = 16")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(4)
    if args.train:
        policy, meta = train_policy(args)
    else:
        policy, meta = load(MODEL)
    policy.eval()
    if args.report_only:
        rows = _read()
        return finish(rows, meta, started, True)

    r7, _ = load(R7_MODEL)
    r7.eval()
    old = r7b_rows()
    rows = []

    def add(part, L, seed, method, budget, seconds, cost, bound):
        rows.append({"part": part, "chains": L, "instance": seed, "method": method, "budget": budget,
                     "seconds": round(seconds, 4), "cost": round(cost, 4), "lower_bound": round(bound, 4)})

    # U and W: R7b's instances; its rows give the classical methods and the R7 policy
    for part, src, ft in (("U", "D", FatTree(8)), ("W", "E", FatTree.with_uniform_weights(8, np.random.default_rng(TEST_TREE)))):
        topo = Topology(ft, static="layer")
        keys = sorted({(r["chains"], r["instance"]) for r in old if r["part"] == src})
        if part == "U":
            keys = [(1, s) for s in range(400, 420)] + keys
        solver = chain_solver(ft)
        for L, seed in keys:
            chains = chains_for(ft, topo, L, seed)
            prior = [r for r in old if r["part"] == src and r["chains"] == L and r["instance"] == seed]
            if prior:
                bound = prior[0]["lower_bound"]
                for r in prior:
                    method = "R7 policy" if r["method"] == "learned" else r["method"]
                    add(part, L, seed, method, r["budget"], r["seconds"], r["cost"], bound)
            else:  # new single chains (R7b part D has none)
                exact = solver(chains[0], None)
                bound = exact.cost
                add(part, L, seed, "exact", "", exact.seconds, exact.cost, bound)
                c_cost, c_sec = cheapest(Topology(ft), chains)
                add(part, L, seed, "cheapest next step", "", c_sec, c_cost, bound)
                for s, sec, c in learned_curve(r7, Topology(ft), chains, seed):
                    add(part, L, seed, "R7 policy", s, sec, c, bound)
            for s, sec, c in learned_curve(policy, topo, chains, seed):
                add(part, L, seed, "R7c policy", s, sec, c, bound)
            print(f"{part}: {L} chains, instance {seed} done", flush=True)
        write_csv(CSV, _finalize(rows))

    # K: k = 16
    ft = FatTree(16)
    topo = Topology(ft, static="layer")
    # best-first search slows down sharply once few switches are free at k = 16; the MILP is faster there
    solver = chain_solver(ft, milp_below=100)
    for seed in range(500, 500 + args.k16_single):
        chains = chains_for(ft, topo, 1, seed)
        exact = solver(chains[0], None)
        add("K", 1, seed, "exact", "", exact.seconds, exact.cost, exact.cost)
        c_cost, c_sec = cheapest(topo, chains)
        add("K", 1, seed, "cheapest next step", "", c_sec, c_cost, exact.cost)
        for s, sec, c in learned_curve(policy, topo, chains, seed):
            add("K", 1, seed, "R7c policy", s, sec, c, exact.cost)
    print("K: single chains done", flush=True)
    write_csv(CSV, _finalize(rows))
    for L in (32, 48, 64):
        for seed in range(500, 500 + args.k16):
            t0 = time.perf_counter()
            chains = chains_for(ft, topo, L, seed)
            bound = independent(chains, solver).cost
            curve, (g_cost, g_sec) = multi_start_curve(chains, solver, args.k16_starts, seed, time_limit=args.k16_budget)
            add("K", L, seed, "greedy", "", g_sec, g_cost, bound)
            for s, sec, c in curve:
                add("K", L, seed, "multi-start", s, sec, c, bound)
            c_cost, c_sec = cheapest(topo, chains)
            add("K", L, seed, "cheapest next step", "", c_sec, c_cost, bound)
            for s, sec, c in learned_curve(policy, topo, chains, seed):
                add("K", L, seed, "R7c policy", s, sec, c, bound)
            print(f"K: {L} chains, instance {seed} done in {time.perf_counter() - t0:.0f} s", flush=True)
            write_csv(CSV, _finalize(rows))
    finish(_read(), meta, started, False)


def _finalize(rows):
    best = {}
    for r in rows:
        key = (r["part"], r["chains"], r["instance"])
        best[key] = min(best.get(key, np.inf), r["cost"])
    for r in rows:
        b = best[r["part"], r["chains"], r["instance"]]
        if b < r["lower_bound"] * (1 - 1e-9):
            raise AssertionError("a method beat the lower bound")
        r["best_known"] = round(b, 4)
        r["gap_best_pct"] = round(100 * (r["cost"] / b - 1), 4)
        r["gap_bound_pct"] = round(100 * (r["cost"] / r["lower_bound"] - 1), 4)
    return rows


def _read():
    with CSV.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["chains"], r["instance"] = int(r["chains"]), int(r["instance"])
        r["budget"] = int(r["budget"]) if r["budget"] else ""
        for k in ("seconds", "cost", "lower_bound", "best_known", "gap_best_pct", "gap_bound_pct"):
            r[k] = float(r[k])
    return rows


def finish(rows, meta, started, report_only):
    plot(rows, meta)
    run = metadata(**{
        "model": f"models/r7c_policy.pt, trained {meta['config']['steps']} steps in {meta.get('training seconds', '?')} s "
                 f"(kept the checkpoint of step {meta.get('best step', '?')}) "
                 f"on {meta.get('trained (UTC)', '?')}; compared with models/r7_policy.pt (R7)",
        "wall time": f"{time.perf_counter() - started:.0f} s" + (" (report only)" if report_only else ""),
    })
    write_report(RESULTS / "r7c_transfer.md", "R7c: one policy for any fat-tree and for weighted links", run, report(rows))
    print("wrote results/r7c_transfer.*")


def label(r) -> str:
    if r["method"] in ("R7 policy", "R7c policy"):
        return f"{r['method']}, " + ("greedy decoding" if r["budget"] == 1 else f"best of {r['budget']} samples")
    if r["method"] == "multi-start":
        return f"multi-start, {r['budget']} order{'s' if r['budget'] > 1 else ''}"
    return r["method"]


def stat(values, fmt="{:.2f}"):
    return f"{fmt.format(np.mean(values))} ({fmt.format(np.max(values))})" if values else "–"


TITLES = {"U": "U. Unweighted k = 8 (training setting)", "W": "W. Weighted k = 8, a tree not used in training",
          "K": "K. Unweighted k = 16, never seen in training"}


def report(rows) -> str:
    out = [
        "R7c's policy has layer-only switch features and a distance-biased encoder, so the same weights run",
        "on any k, and it is trained on unweighted and weighted k = 8 fat-trees. Gaps are % above the best",
        "solution any method found for the instance, mean (max); for single chains that is the exact optimum.",
        "",
        "## Finding",
        "",
    ]
    for part in ("U", "W", "K"):
        sel = [r for r in rows if r["part"] == part]
        if not sel:
            continue
        line = []
        for L in sorted({r["chains"] for r in sel}):
            def g(method, budget):
                return [r["gap_best_pct"] for r in sel if r["chains"] == L and r["method"] == method and r["budget"] == budget]
            parts = []
            for m in ("R7 policy", "R7c policy"):
                v = g(m, SAMPLES[-1])
                if v:
                    parts.append(f"{m.split()[0]} {np.mean(v):.2f}%")
            ms = [r for r in sel if r["chains"] == L and r["method"] == "multi-start"]
            if ms:
                top = max(r["budget"] for r in ms)
                parts.append(f"multi-start ({top} orders) {np.mean([r['gap_best_pct'] for r in ms if r['budget'] == top]):.2f}%")
            c = [r["gap_best_pct"] for r in sel if r["chains"] == L and r["method"] == "cheapest next step"]
            parts.append(f"cheapest next step {np.mean(c):.2f}%")
            line.append(f"{L} chain{'s' if L > 1 else ''}: " + ", ".join(parts))
        out.append(f"- **{TITLES[part][3:]}** (best of {SAMPLES[-1]} samples for the policies): " + "; ".join(line) + ".")
    for part in ("U", "W", "K"):
        sel = [r for r in rows if r["part"] == part]
        if not sel:
            continue
        sizes = sorted({r["chains"] for r in sel})
        methods = list(dict.fromkeys(label(r) for r in sel))
        out += ["", f"## {TITLES[part]}", ""]
        body = []
        for name in methods:
            line = [name]
            for L in sizes:
                rs = [r for r in sel if r["chains"] == L and label(r) == name]
                line.append(f"{stat([r['gap_best_pct'] for r in rs])} in {stat([r['seconds'] for r in rs], '{:.2f}')} s" if rs else "–")
            body.append(line)
        counts = [len({r["instance"] for r in sel if r["chains"] == L}) for L in sizes]
        out.append(md_table(["method", *[f"{L} chain{'s' if L > 1 else ''} ({c})" for L, c in zip(sizes, counts)]], body))
        out += ["", "Cells: % above the best known solution, mean (max), in seconds, mean (max); instances per column in brackets."]
    out += ["", "![training and transfer](r7c_transfer.png)"]
    return "\n".join(out)


def plot(rows, meta):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    history = meta.get("history", [])
    ax = axes[0]
    if history:
        steps = [h["step"] for h in history]
        for key in [k for k in history[-1] if k.startswith("val_")]:
            name = key[4:]
            ax.plot(steps, [h.get(key) for h in history],
                    label=(f"weighted test tree, {name[1:]} chain{'s' if name[1:] != '1' else ''}" if name.startswith("w")
                           else f"unweighted, {name} chain{'s' if name != '1' else ''}"))
        ax.set(xlabel="training step", ylabel="cost per unit of traffic (greedy decoding)", title="R7c training")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    ax = axes[1]
    groups = []
    for part in ("U", "W", "K"):
        for L in sorted({r["chains"] for r in rows if r["part"] == part}):
            groups.append((part, L))
    methods = ["R7 policy", "R7c policy", "multi-start", "cheapest next step"]
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        vals = []
        for part, L in groups:
            rs = [r for r in rows if r["part"] == part and r["chains"] == L and r["method"] == m]
            if m.endswith("policy"):
                rs = [r for r in rs if r["budget"] == SAMPLES[-1]]
            elif m == "multi-start" and rs:
                top = max(r["budget"] for r in rs)
                rs = [r for r in rs if r["budget"] == top]
            vals.append(np.mean([r["gap_best_pct"] for r in rs]) if rs else np.nan)
        ax.bar(np.arange(len(groups)) + i * width, vals, width, label=m)
    ax.set_xticks(np.arange(len(groups)) + 0.4 - width / 2, [f"{p}{L}" for p, L in groups], fontsize=7)
    ax.set(ylabel="% above best known (mean)", title="U = unweighted k=8, W = weighted k=8, K = k=16; number = chains")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "r7c_transfer.png", dpi=150)


if __name__ == "__main__":
    main()
