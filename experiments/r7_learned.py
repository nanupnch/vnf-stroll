"""R7: a learned placement policy (the attention model of Kool et al.) against exact and classical methods.

The policy is trained on random instances of the shared-capacity setting of R6: a k = 8 fat-tree, at
most one VNF per switch, chains of 5 VNFs serving 200 VM pairs each from the paper's workload, with 1, 8,
12 or 16 chains. It is then evaluated
A. on single chains (the paper's TOP) against the exact decomposition;
B. on the R6 instances, against greedy, greedy + improvement, multi-start and the joint MILP of R6;
C. on fresh instances, against the classical heuristics.
Run with --train to train and save a model; without it, the saved model is evaluated.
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
from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.exact import InnerTable, solve_top_decomposition
from vnfstroll.learn.env import NODE_FEATURES, Topology, batch_from_instances, cheapest_step, instances_from_batch, make_pool, sample_batch
from vnfstroll.learn.model import AttentionPolicy, load, rollout, save
from vnfstroll.learn.train import TrainConfig, train
from vnfstroll.multi_sfc import chain_solver, greedy, improve, independent, loads, multi_start

MODEL = ROOT / "models" / "r7_policy.pt"
N, FLOWS, CAPACITY = 5, 200, 1


def train_policy(args, topo, solver):
    config = TrainConfig(steps=args.steps, batch_size=args.batch, samples=args.samples, chains=tuple(args.chains),
                         n=N, capacity=CAPACITY, lr=args.lr, entropy=args.entropy, entropy_final=0.0,
                         seed=args.seed, log_every=args.log_every)
    pool = make_pool(topo, args.pool, FLOWS, np.random.default_rng(args.seed))
    val_pool = make_pool(topo, 4000, FLOWS, np.random.default_rng(args.seed + 1))
    validation = [(f"{L}", sample_batch(topo, val_pool, args.val_size, L, N, CAPACITY, np.random.default_rng([args.seed, L])))
                  for L in args.chains]
    references = {}
    for name, batch in validation:
        insts = instances_from_batch(batch)
        rate = [sum(ch.total_rate for ch in inst) for inst in insts]
        references[name] = {
            "greedy": float(np.mean([greedy(inst, CAPACITY, solver).cost / r for inst, r in zip(insts, rate)])),
            "lower bound": float(np.mean([independent(inst, solver).cost / r for inst, r in zip(insts, rate)])),
        }
    print("validation references (cost per unit rate):", references, flush=True)
    policy = AttentionPolicy(NODE_FEATURES(topo))
    MODEL.parent.mkdir(exist_ok=True)
    history = []

    def log(record):
        history.append(record)
        print(record, flush=True)
        write_csv(RESULTS / "r7_training.csv", history)
        save(policy, MODEL, {"config": vars(config), "references": references, "history": history})

    started = time.perf_counter()
    train(policy, topo, pool, config, validation, log=log)
    meta = {"config": vars(config), "references": references, "history": history,
            "training seconds": round(time.perf_counter() - started), "trained (UTC)": metadata()["date (UTC)"]}
    save(policy, MODEL, meta)
    return policy, meta


def learned(policy, topo, chains, samples, seed):
    """Greedy decoding and the best of ``samples`` sampled placements, with times and placements."""
    batch = batch_from_instances(topo, [chains], CAPACITY)
    out = {}
    t0 = time.perf_counter()
    state = cheapest_step(batch)
    out["cheapest next step"] = (sum(ch.cost(ch.index_of(p)) for ch, p in zip(chains, state.placements(0))),
                                 time.perf_counter() - t0)
    with torch.no_grad():
        for name, repeat, sample in (("learned, greedy decoding", 1, False), (f"learned, best of {samples} samples", samples, True)):
            t0 = time.perf_counter()
            state, _ = rollout(policy, batch, repeat=repeat, sample=sample, generator=torch.Generator().manual_seed(seed))
            r = int(torch.argmin(state.cost))
            seconds = time.perf_counter() - t0
            placements = state.placements(r)
            cost = sum(ch.cost(ch.index_of(p)) for ch, p in zip(chains, placements))
            if loads(chains, placements).max() > CAPACITY or any(len(set(p)) != N for p in placements):
                raise AssertionError("learned placement violates a constraint")
            out[name] = (cost, seconds)
    return out


def classical(chains, solver, starts, seed):
    gr = greedy(chains, CAPACITY, solver)
    im = improve(chains, gr, CAPACITY, solver)
    ms = multi_start(chains, CAPACITY, solver, starts=starts, rng=np.random.default_rng(seed))
    return {"greedy": (gr.cost, gr.seconds), "greedy + improvement": (im.cost, im.seconds),
            f"multi-start ({starts} orders)": (ms.cost, ms.seconds)}


def r6_reference():
    rows = list(csv.DictReader((RESULTS / "r6_hardness.csv").open()))
    out = {}
    for r in rows:
        if r["setting"] == "C" and r["method"] == "joint MILP":
            out[int(r["size"]), int(r["seed"])] = (float(r["cost"]) if r["cost"] else np.inf, float(r["seconds"]),
                                                   float(r["reference"]), r["optimal"] == "True")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="store_true", help="train a new model (saved to models/r7_policy.pt)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--samples", type=int, default=8, help="rollouts per instance during training")
    ap.add_argument("--chains", type=int, nargs="+", default=[1, 8, 12, 16])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--entropy", type=float, default=0.02, help="entropy bonus at the start, decaying to 0")
    ap.add_argument("--pool", type=int, default=20000, help="training chains to sample instances from")
    ap.add_argument("--val-size", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-samples", type=int, default=128)
    ap.add_argument("--single", type=int, default=100, help="single-chain test instances")
    ap.add_argument("--fresh", type=int, default=5, help="fresh test instances per number of chains")
    ap.add_argument("--starts", type=int, default=20, help="chain orders tried by multi-start")
    args = ap.parse_args()
    started = time.perf_counter()
    torch.manual_seed(args.seed)

    ft = FatTree(8)
    topo = Topology(ft)
    dist = topo.dist
    solver = chain_solver(ft)
    if args.train:
        policy, meta = train_policy(args, topo, solver)
    else:
        policy, meta = load(MODEL)
    policy.eval()
    rows = []

    table = InnerTable(ft, m_max=N - 2)
    for i in range(args.single):
        chain = chain_instance(ft, paper_workload(ft, FLOWS, np.random.default_rng([7, i])), N, dist)
        exact = solve_top_decomposition(ft, chain, table)
        for name, (cost, seconds) in learned(policy, topo, [chain], 16, i).items():
            rows.append({"part": "A", "chains": 1, "instance": i, "method": name, "cost": cost,
                         "seconds": seconds, "best_known": exact.cost, "lower_bound": exact.cost})
    print("A done", flush=True)

    reference = r6_reference()
    for part, seeds in (("B", range(3)), ("C", range(100, 100 + args.fresh))):
        for L in (8, 12, 16):
            for seed in seeds:
                rng = np.random.default_rng([seed, L, 3])
                chains = [chain_instance(ft, paper_workload(ft, FLOWS, rng), N, dist) for _ in range(L)]
                results = {**classical(chains, solver, args.starts, seed), **learned(policy, topo, chains, args.eval_samples, seed)}
                bound = independent(chains, solver).cost
                if part == "B":
                    milp_cost, milp_seconds, r6_bound, proven = reference[L, seed]
                    results["joint MILP, 300 s (R6)"] = (milp_cost, milp_seconds)
                    bound = max(bound, r6_bound)
                best = min(cost for cost, _ in results.values())
                for name, (cost, seconds) in results.items():
                    rows.append({"part": part, "chains": L, "instance": seed, "method": name, "cost": cost, "seconds": seconds,
                                 "best_known": best, "lower_bound": bound})
                print(f"{part}: {L} chains, instance {seed} done", flush=True)

    for r in rows:
        r["gap_best_pct"] = round(100 * (r["cost"] / r["best_known"] - 1), 4) if np.isfinite(r["cost"]) else ""
        r["gap_bound_pct"] = round(100 * (r["cost"] / r["lower_bound"] - 1), 4) if np.isfinite(r["cost"]) else ""
        r["cost"] = round(r["cost"], 3) if np.isfinite(r["cost"]) else ""
        r["seconds"] = round(r["seconds"], 4)
        r["best_known"] = round(r["best_known"], 3)
        r["lower_bound"] = round(r["lower_bound"], 3)
    write_csv(RESULTS / "r7_learned.csv", rows)
    plot(rows, meta, args)
    run = metadata(**{
        "model": f"models/r7_policy.pt, {sum(p.numel() for p in policy.parameters()):,} parameters, "
                 f"trained {meta['config']['steps']} steps in {meta.get('training seconds', '?')} s on {meta.get('trained (UTC)', '?')}",
        "evaluation wall time": f"{time.perf_counter() - started:.0f} s",
    })
    write_report(RESULTS / "r7_learned.md", "R7: a learned placement policy", run, report(rows, meta, args))
    print("wrote results/r7_learned.*")


def stat(values, fmt="{:.2f}"):
    v = [x for x in values if x != ""]
    return f"{fmt.format(np.mean(v))} ({fmt.format(np.max(v))})" if v else "–"


def report(rows, meta, args) -> str:
    cfg = meta["config"]
    out = [
        "The policy is the attention model of Kool et al. (ICLR 2019): a 3-layer attention encoder over the",
        "switches and a decoder that places one VNF per step with masking (full switches, switches the chain",
        "already uses), plus a small network over each switch's cost for the current step. It is trained with",
        f"REINFORCE ({cfg['steps']} steps of {cfg['batch_size']} instances × {cfg['samples']} sampled rollouts, the mean",
        f"rollout as baseline, learning rate {cfg['lr']:g}, entropy bonus {cfg['entropy']:g} decaying to 0) on random",
        "instances of R6's shared-capacity setting: k = 8, one VNF per switch,",
        f"chains of {N} VNFs, {FLOWS} VM pairs per chain, {', '.join(map(str, cfg['chains']))} chains. Chains are placed in",
        "decreasing order of total rate. Gaps are % above the best solution any method found for the same",
        "instance, mean (max); gaps to the lower bound are in the CSV. At 16 chains that reference is weak:",
        "the searches and bounds of R8 and R10 put every method of this report about 5% above the optimum there.",
        "",
        "## Finding",
        "",
        *findings(rows, args),
        "",
        "## A. Single chains (the paper's TOP) against the exact optimum",
        "",
    ]
    a = [r for r in rows if r["part"] == "A"]
    body = []
    for name in dict.fromkeys(r["method"] for r in a):
        sel = [r for r in a if r["method"] == name]
        body.append([name, len(sel), stat([r["gap_best_pct"] for r in sel]), f"{100 * np.mean([r['gap_best_pct'] < 1e-6 for r in sel]):.0f}%",
                     stat([1000 * r["seconds"] for r in sel], "{:.1f}")])
    out.append(md_table(["method", "instances", "% above optimum", "optimal", "ms"], body))
    for part, title in (("B", "B. The R6 instances (the joint MILP results are from R6)"), ("C", "C. Fresh instances")):
        sel_part = [r for r in rows if r["part"] == part]
        if not sel_part:
            continue
        methods = list(dict.fromkeys(r["method"] for r in sel_part))
        out += ["", f"## {title}", ""]
        body = []
        for name in methods:
            line = [name]
            for L in (8, 12, 16):
                sel = [r for r in sel_part if r["method"] == name and r["chains"] == L]
                line.append(f"{stat([r['gap_best_pct'] for r in sel])} in {stat([r['seconds'] for r in sel], '{:.1f}')} s")
            body.append(line)
        out.append(md_table(["method", "8 chains (50%)", "12 chains (75%)", "16 chains (100%)"], body))
        instances = len({(r["chains"], r["instance"]) for r in sel_part}) // 3
        out += ["", f"{instances} instance{'s' if instances > 1 else ''} per column; cells are % above the best known solution, mean (max), and seconds."]
    out += ["", "![training curve and gaps](r7_learned.png)"]
    return "\n".join(out)


def findings(rows, args) -> list[str]:
    def gaps(part, method_prefix, L=None):
        return [r["gap_best_pct"] for r in rows if r["part"] == part and r["method"].startswith(method_prefix)
                and (L is None or r["chains"] == L) and r["gap_best_pct"] != ""]

    out = []
    a_greedy = gaps("A", "learned, greedy")
    a_sample = gaps("A", "learned, best")
    out.append(f"- **Single chains:** greedy decoding is optimal on {100 * np.mean([g < 1e-6 for g in a_greedy]):.0f}% of the "
               f"instances (mean gap {np.mean(a_greedy):.2f}%), sampling 16 placements on {100 * np.mean([g < 1e-6 for g in a_sample]):.0f}% "
               f"(mean gap {np.mean(a_sample):.2f}%).")
    for L in (8, 12, 16):
        learn = gaps("B", "learned, best", L) + gaps("C", "learned, best", L)
        multi = gaps("B", "multi-start", L) + gaps("C", "multi-start", L)
        learn_t = np.mean([r["seconds"] for r in rows if r["part"] in "BC" and r["chains"] == L and r["method"].startswith("learned, best")])
        multi_t = np.mean([r["seconds"] for r in rows if r["part"] in "BC" and r["chains"] == L and r["method"].startswith("multi-start")])
        out.append(f"- **{L} chains:** the learned policy (best of {args.eval_samples} samples, {learn_t:.1f} s) is {np.mean(learn):.2f}% above "
                   f"the best known solution on average; multi-start ({multi_t:.0f} s) {np.mean(multi):.2f}%.")
    return out


def plot(rows, meta, args):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    history = meta.get("history", [])
    ax = axes[0]
    if history:
        steps = [h["step"] for h in history]
        for name, color in zip(meta["references"], plt.rcParams["axes.prop_cycle"].by_key()["color"]):
            values = [h.get(f"val_{name}") for h in history]
            ax.plot(steps, values, color=color, label=f"{name} chain{'s' if name != '1' else ''}: learned (greedy decoding)")
            ax.axhline(meta["references"][name]["greedy"], color=color, ls="--", lw=1)
            ax.axhline(meta["references"][name]["lower bound"], color=color, ls=":", lw=1)
        ax.set(xlabel="training step", ylabel="cost per unit of traffic", title="Training (dashed: greedy, dotted: lower bound)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    ax = axes[1]
    sel = [r for r in rows if r["part"] in "BC"]
    methods = list(dict.fromkeys(r["method"] for r in sel if r["method"] != "joint MILP, 300 s (R6)"))
    width = 0.8 / len(methods)
    for k, name in enumerate(methods):
        means = [np.mean([r["gap_best_pct"] for r in sel if r["method"] == name and r["chains"] == L]) for L in (8, 12, 16)]
        ax.bar(np.arange(3) + k * width, means, width, label=name)
    ax.set_xticks(np.arange(3) + 0.4 - width / 2, ["8 chains", "12 chains", "16 chains"])
    ax.set(ylabel="% above best known (mean)", title="Shared capacity, k = 8")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "r7_learned.png", dpi=150)


if __name__ == "__main__":
    main()
