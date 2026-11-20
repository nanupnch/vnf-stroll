# vnf-stroll

Exact solvers and reproducible experiments for placing and migrating a chain of virtual network
functions (VNFs) in fat-tree data centers. The problems are those of

> V. Tran, J. Sun, B. Tang and D. Pan, "Traffic-Optimal Virtual Network Function Placement and
> Migration in Dynamic Cloud Data Centers," IEEE IPDPS 2022, pp. 919–929,
> doi:10.1109/IPDPS53621.2022.00094.

The exact optima serve as ground truth for evaluating heuristics and learned solvers.

## Problems

VM pairs (s_i, t_i) communicate at rates λ_i, with Λ = Σ λ_i. Their traffic must traverse the service
function chain f_1 → … → f_n, and the n VNFs go on **n distinct switches** p_1, …, p_n. c(u, v) is
the shortest-path cost between two nodes (hops when links are unweighted).

| Problem | Objective |
|---|---|
| TOP-1 | one VM pair: λ · [c(s, p_1) + Σ_j c(p_j, p_{j+1}) + c(p_n, t)], equivalent to the n-stroll problem |
| TOP (Eq. 1) | l VM pairs share the chain: A(p_1) + B(p_n) + Λ · Σ_j c(p_j, p_{j+1}), with A(v) = Σ_i λ_i c(s_i, v) and B(v) = Σ_i λ_i c(v, t_i) |
| TOM (Eq. 8) | the chain sits at p and traffic changes: choose m minimizing μ · Σ_j c(p_j, m_j) + (Eq. 1 cost of m under the new rates) |

`n` always counts VNFs, i.e. distinct switches, not counting the two hosts.

## Layout

```
vnfstroll/
  graph.py           undirected weighted graph, shortest paths
  fattree.py         k-ary fat-tree; hosts numbered h1, h2, ... as in the paper; uniform link delays
  workload.py        VM pairs and rates as in the paper's experiments; diurnal model (Eq. 9)
  instance.py        Eq. 1 / Eq. 8 on the metric closure of the network
  checker.py         independent cost checker (own Dijkstra on the raw link list)
  exact/
    search.py        exact n-stroll search on unweighted graphs (iterative deepening, exhaustive DFS)
    milp.py          MILP for TOP-1, TOP and TOM on any weighted graph, and for several chains sharing
                     switch capacity (HiGHS through SciPy)
    decomposition.py exact TOP on unweighted fat-trees: best ingress/egress pair plus an exact inner stroll
    best_first.py    exact TOP on unweighted graphs when some switches are unavailable (best-first over
                     ingress/egress pairs)
    closed_form.py   closed forms: TOP-1 lower bound, TOP with traffic spread over the pods, and the
                     formula for TOP with any traffic (best pair of end switches, parity bound on the chain)
    brute_force.py   enumeration of all placements, for tests
    chain_bnb.py     exact placement of one chain on any distances, with some switches unavailable,
                     optional per-switch prices and per-VNF switch costs, so it also solves TOM
                     (vectorized branch and bound)
    lagrangian.py    Lagrangian lower bound for several chains sharing switch capacity (subgradient steps)
    colgen.py        column generation for several chains: the best Lagrangian bound, and the integer
                     master over the placements generated
  heuristics/
    dp_stroll.py     the paper's DP-Stroll (Algo. 2), with the choices its pseudocode leaves open as parameters
    top_dp.py        the paper's Algo. 3 for TOP
    mpareto.py       the paper's Algo. 5 for TOM (migration along parallel frontiers)
  multi_sfc.py       several SFCs sharing switch capacity: independent lower bound, greedy (keeping room
                     for the chains still to come), improvement, multi-start
  metaheuristics.py  several SFCs: simulated annealing, tabu search, pair re-solve (a dynamic program over
                     sets of switches) and pair descent, and large neighbourhood search over whole chains
                     (chain LNS)
  load.py            traffic on every link under equal-cost multipath routing
  replicas.py        several copies of the chain, every VM pair using the cheapest one
  learn/
    env.py           batched environment that places VNFs one at a time (PyTorch)
    model.py         the attention model of Kool et al. (ICLR 2019), adapted to switches
    train.py         REINFORCE training
experiments/         one script per result (R1–R12)
models/              the trained policy used in R7
results/             outputs of the scripts (Markdown reports, CSV, figures)
data/                values read from the paper's Fig. 9, and the benchmark instances with their optima
tests/               unit tests, including the paper's worked examples and Theorem 4
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

The tests take about a minute and a half. They cover the fat-tree's structure, the paper's Example 1
(migration on a k = 2 fat-tree: 410 → 1004 → 416), Example 2 (optimal 2-stroll of Fig. 4(a) = 6, and
DP-Stroll's stroll s, D, C, t on the complete graph of Fig. 4(b)), Example 3 (seven VNFs from h4 to h5
on a k = 4 fat-tree = 8 hops), Theorem 4 (TOM with μ = 0 equals TOP), agreement between the search,
the MILP, the decomposition, best-first search, brute force and the checker, the joint MILP for several
chains against enumeration, that the heuristics never beat the exact optimum, the formula for TOP
against the exact solvers, TOM by branch and bound against the MILP, link loads against Eq. 1, copies of
the chain against enumeration, and column generation against the joint MILP.

## Results

Each result is regenerated by one command, run from the repository root. Every reported optimum is
re-costed by the independent checker, and the reports list the command, code version and machine.

| | Command | Time (Apple M1) | Report |
|---|---|---|---|
| R1 | `.venv/bin/python -m experiments.r1_top1` | 1.5 min | [results/r1_top1.md](results/r1_top1.md) |
| R2 | `.venv/bin/python -m experiments.r2_top_fig9` | 6 min | [results/r2_top.md](results/r2_top.md) |
| R2b | `.venv/bin/python -m experiments.r2b_concentration` | 3 min | [results/r2b_concentration.md](results/r2b_concentration.md) |
| R3 | `.venv/bin/python -m experiments.r3_tom --day` | 7 min | [results/r3_tom.md](results/r3_tom.md) |
| R4 | `.venv/bin/python -m experiments.r4_dp_stroll` | 9 min | [results/r4_dp_stroll.md](results/r4_dp_stroll.md) |
| R5 | `.venv/bin/python -m experiments.r5_algo3` | 14 min | [results/r5_algo3.md](results/r5_algo3.md) |
| R6 | `.venv/bin/python -m experiments.r6_hardness` | 60 min | [results/r6_hardness.md](results/r6_hardness.md) |
| R7 | `.venv/bin/python -m experiments.r7_learned` (add `--train` to retrain) | 70 min (+52 min training) | [results/r7_learned.md](results/r7_learned.md) |
| R7b | `.venv/bin/python -m experiments.r7b_generalization` | 62 min | [results/r7b_generalization.md](results/r7b_generalization.md) |
| R8 | `.venv/bin/python -m experiments.r8_bounds`, then `--report-only --rebound F:64` | 2.5 h with its parts run in parallel (`--parts D --csv FILE`, then `--merge`), plus 95 min for the 64-chain re-bound | [results/r8_bounds.md](results/r8_bounds.md) |
| R9 | `.venv/bin/python -m experiments.r9_replicas` | 2 min | [results/r9_replicas.md](results/r9_replicas.md) |
| R10 | `.venv/bin/python -m experiments.r10_families --workers 4` | 50 min | [results/r10_families.md](results/r10_families.md) |
| R11 | `.venv/bin/python -m experiments.r11_migration` | 1 min | [results/r11_migration.md](results/r11_migration.md) |
| R12 | `.venv/bin/python -m experiments.r12_colgen --workers 4` (after R10) | 15 min | [results/r12_colgen.md](results/r12_colgen.md) |

Most of the time goes to MILP runs (cross-checks, and exact optima on weighted links); the exact
solvers for unweighted fat-trees take milliseconds. R6 saves its results after each of its three
parts; `--report-only` rebuilds its report and figure from the saved results without recomputing.

**Checking other implementations.** `python -m experiments.benchmark export` writes TOP-1 and TOP
instances at the settings of Figs. 7, 9 and 10, with their exact optima, to `data/benchmark/` as plain
CSV files (links, VM pairs, instances; node names as in the paper). `python -m experiments.benchmark
compare FILE` re-costs placements computed by other code (columns `id`, `placement`, optionally
`reported_cost`) with the independent checker and compares them with the exact optimum and with this
repository's DP-Stroll and Algo. 3.

**R1, TOP-1.** Exact optimum for every ordered pair of distinct hosts of k = 4, 6 and 8 fat-trees
(16,256 pairs at k = 8) and for one pair of each type up to k = 16, n = 1..13. The optimum depends
only on n and on whether the hosts share a rack, a pod or neither; for k ≥ 8 it equals a simple
counting and parity lower bound (`top1_lower_bound`). An exact solve takes about 0.03 ms.

**R2, TOP.** At the settings of the paper's Fig. 9 (k = 8, l = 500–2000 VM pairs, n = 3–11, the
paper's workload, 20 workloads per setting), the exact optimum is Λ·(n + 5) for every odd n and every
workload: the chain starts and ends at core switches, which are exactly 3 hops from every host. For
even n it is Λ·(n + 6 − 2·f_max), with f_max the busiest pod's share of the traffic. Relative to n = 3
the exact costs are (n + 5)/8, and the paper's plotted Optimal follows these ratios to within 0.2%
(`results/r2_fig9.png`). The decomposition solves each instance in about a millisecond, and the MILP
confirms every one of them.

**R2b, concentrated traffic.** VNFs may be placed on any switch, edge switches included. When a share
of the VM pairs has its source in one pod or one rack, the optimum for odd n stays Λ·(n + 5) as long as
no pod carries more than half of the traffic, as the closed form proves. Beyond that, chains on the
aggregation and edge switches of the busy pod can be cheaper: 6.36 instead of 8 per unit of traffic at
n = 3 when every source is in one pod. For any traffic the optimum is the smallest, over pairs of end
switches u and v, of A(u) + B(v) + Λ·L, where L is the larger of n − 1 and the distance from u to v,
raised to that distance's parity (`closed_form.top_formula`). The tests check this against the exact
solvers for n up to 13, and that every pair of switches is joined by a chain of that length for n up to
22; a k-ary fat-tree is contained in every larger one, so the check at k = 8 covers every k ≥ 8. The
entry cost A is smallest at a core switch unless one pod is the source of more than half of the
traffic, as for the median of a tree (hosts see the switches at the distances of a tree).

**R3, TOM.** On a k = 8 fat-tree with 1000 VM pairs, the chain starts at the exact TOP optimum and
the exact TOM optimum (μ = 10⁴ and 10⁵) is computed after the traffic changes. Under the paper's
diurnal model (Eq. 9) the traffic stays spread over the pods: migration saves 0% for odd n and under
1% for even n, and at most 0.16% over a whole day re-optimized hour by hour. When a pod-level hot spot
moves from one pod to another, migration saves 5.5–27%.

**R4, DP-Stroll (Algo. 2).** Implemented as printed, with the node order and the tie-breaking rule,
which the pseudocode leaves open, as parameters. With lowest-index tie-breaking it stops finding n
distinct switches as n grows: on k = 8 it fails on some pairs from n = 5–7, depending on the node
order, and on every pair from n = 9–11. With random tie-breaking it never fails and averages 3.6%
above the optimum; a stricter rule that is not in the paper (a stored stroll may not revisit a node)
never fails either and averages 2.7%. On weighted links the printed rule fails on up to 75% of the
instances, the stricter rule on none. Under the paper's VM-pair mix, the variants that complete return
1.00–1.05 times the optimum.

**R5, Algo. 3.** With the paper's workload (Fig. 9 settings), Algo. 3 as printed is optimal or within
0.23% for n ≤ 8 and 10–22% above the optimum at n = 9, 11, 12 and 13, where its inner DP-Stroll breaks
down; with an exact inner stroll it stays within 0.23%. The printed loops try each pair of switches in
one orientation only, which costs 12–25% at odd n under directional traffic (all sources in one pod,
all destinations in another); trying both orientations removes this up to n = 9. With both
orientations and R4's no-revisit rule in the inner DP-Stroll, which is not in the paper, Algo. 3 is
optimal at every n from 3 to 13 under both workloads. On weighted links (Fig. 10 setting) Algo. 3 is
within 0.6% of the optimum on average and 1.6% at most, and within 0.32% and 1.2% with both changes.

**R6, where exact solving gets hard.** For one SFC on unweighted links, the exact decomposition takes
at most 6 ms up to k = 32 (1,280 switches), less than Algo. 3, which ends up to 22% above the optimum:
a learned solver has nothing to add there. On weighted links the MILP needs up to 6 minutes at k = 16,
but Algo. 3 stays within 0.7% of the optimum in about a second. (The branch and bound of
`exact/chain_bnb.py`, written after this experiment, finds the same optima in 6–420 ms, also for 13
VNFs.) With several SFCs sharing switch
capacity (k = 8, one VNF per switch), the joint MILP proves the optimum within 15 s while at most half
of the VNF slots are used. At 75–100% it proves nothing within 5 minutes, the best solutions found are
up to 10% above the lower bound available then (R8's tighter bound and better searches narrow this gap
to at most 1.5%, and R12 narrows it further on k = 8), and the fast heuristics end up to 6% above the
best solution found.
That regime looked like the candidate for a learned solver; R8, R10 and R12 measure it.

**R7, a learned policy.** The attention model of Kool et al., trained with REINFORCE for 52 minutes on
the M1's CPU on random instances of the shared-capacity setting, places every single chain optimally
(100 of 100 instances of the paper's TOP), as does the cheapest-next-step rule. With several chains it
comes within 0.1% of the best known solution at 75% utilization in 0.2–0.3 s, and multi-start (greedy with improvement from 20 chain
orders) reaches similar quality in about a minute; greedy, its improvement step, the cheapest-next-step
rule and the 5-minute MILP do worse. At 100% the report gives 0.4–1.7% above the best known solution,
but that reference was weak: R8's lower bound puts the policy 5.0–5.4% above the optimum on these
16-chain instances, and multi-start 4.4–5.6%, while chain LNS finds solutions within 0.25% of the bound
in a minute. Two training choices mattered: plain REINFORCE collapsed onto one fixed placement pattern, and a
learnable cost prior in the decoder, which makes the untrained policy behave like the
cheapest-next-step rule, made training fast and stable.

**R7b, the R7 policy on more instances, against time, and on weighted links.** On 20 fresh instances per
size, the policy (best of 1024 samples, 1–2 s) is 0.00%, 0.04% and 0.65% above the best known solution
at 8, 12 and 16 chains; multi-start with 20 chain orders reaches 0.00%, 0.06% and 0.06% in up to a
minute. At the policy's time budget multi-start has usually not finished one order, and at 16 chains it
needs a median 7× as long to match the policy. R8 found solutions 4.5% cheaper than this best known
solution on the 16-chain instances, so there the policy and multi-start are both about 5% above the
optimum. On weighted links, which the policy never saw in
training, it is 3.8% above the optimum on single chains and 6.5–7.2% above the best known with several
chains, worse than the cheapest-next-step rule (2.4–7.4%): the R7 policy does not transfer.

**R8, a lower bound and all methods at equal time.** A Lagrangian bound (capacity priced, each chain
placed by a dynamic program, the chains that repeat a switch priced exactly in the last iterations)
shows the optimum is known closely: on every instance some method ends within 0.22% of the bound on
unweighted k = 8, 1.46% on weighted links and 1.53% on k = 16. Chain LNS, which removes a chain and its
neighbours and re-places each exactly by branch and bound with ties broken at random, is the one
method never far behind: at the full budget it ends 0.00–0.13% above the bound unweighted, 0.28–1.74%
weighted and 0.00–1.68% on k = 16. When every switch is used, annealing followed by pair descent is
best (0.04%, 1.54% and 1.25%); when switches are left free, re-placing whole chains is (multi-start and
chain LNS reach 0.00%). How much of the remaining weighted gap was the bound's and how much the
search's was left open here (a 30-minute joint MILP improved neither); R12 answers it.

**R9, the links, and several copies of the chain.** With all VM pairs on the cost-optimal chain
(k = 8, 1000 pairs), every link between two VNFs carries all of the traffic: the busiest link carries
1.13 Λ, 30–47 times the busiest link when the pairs talk directly, and the traffic volume is 2.9–5.1
times the direct volume (n = 3–9). Eq. 1 counts rate × distance and takes the links to have room for
this. With R copies of the chain on separate switches and every VM pair on the copy that is cheapest
for it, 8 copies lower the cost by 18% and 16 copies by 22% at n = 3 (15% and 16% at n = 5), where no
number of copies can save more than 25%; the busiest link falls to 0.29 Λ and 0.16 Λ. When a busy pod
moves from pod to pod, 8 copies left in place save 18%, against 3–12% for one chain re-placed optimally
every epoch at no migration cost. The costs for R copies come from a heuristic built on the exact
single-chain solver, so they are upper bounds on the best cost with R copies.

**R10, several chains on held-out instances.** R8 measured one family (chains of 5 VNFs, one VNF per
switch, every chain serving the whole data center) with one run per method, on the instances its
searches were developed on. R10 uses new instances of seven families on k = 8, three runs per method
and paired tests; gaps are to the larger of the subgradient and column-generation bounds. The best
solutions found are within 0.03% of the bound for chains of 5 VNFs that serve the data center (one or
two VNFs per switch) or one pod each (one VNF per switch), 0.2% for chains of 3, 5 and 7 VNFs mixed,
0.8–0.9% for pod chains with two VNFs per switch and for weighted links (R12 lowers these two), and
3.5% for chains of 7 VNFs. Annealing + pairs has the lower mean gap in every family, significantly so
in five of the seven, and chain LNS ends 0.04–0.8 points behind it; two runs of one method on one
instance differ by 0.02–0.7 points (standard deviation). For chains of 7 VNFs the subgradient bound of
R8 is 3.3% below the column-generation bound; elsewhere the two agree within 0.1%.

**R11, migration over many epochs.** Eq. 8 adds a one-off migration cost to a communication cost per
unit of time. Here time is explicit: the traffic is constant within an epoch, and ρ = μ/Λ is the cost of
moving one VNF one hop relative to carrying all of the traffic over one hop for one epoch (the paper's
μ = 10⁴–10⁵ is ρ ≈ 0.001–0.01). A busy pod holding 70% of the sources changes between epochs
(n = 3 and 5). At ρ = 0.002 the exact TOM optimum of every epoch, and Algo. 5, are within 0.1% of the
best sequence in hindsight, and never moving is 6–8% above it. That needs the epoch's traffic: solving
TOM for the previous epoch's traffic is 21–31% above hindsight when the busy pod changes every epoch,
worse than never moving, and 2% above when the pod usually stays. Solving it for the expected traffic
of the coming epoch is within 0.1% when the busy pod moves in a known order. At ρ = 0.1 and a pod that
usually stays, TOM with the epoch's traffic known is 4–6% above hindsight: Eq. 8 weighs a move against
one epoch of saving, and the pod stays about ten. The best sequence in hindsight stops moving at
ρ = 0.1 when the pod changes every epoch and at ρ = 3 when it usually stays. Every TOM instance is
solved exactly by branch and bound in 3–16 ms.

**R12, column generation.** `exact/colgen.py` computes the best Lagrangian bound by column generation,
with every chain priced exactly by branch and bound. It converges on all 68 instances of R8's weighted
part and of R10, in 2–26 s on average per family, and on the k = 4 instances of the tests its bound
equals the optimum the joint MILP proves. The integer master over the generated placements, followed by pair descent,
20 s of chain LNS and the integer master over all placements met, answers what R8 left open. On
weighted links the earlier best solutions were 0.2–1.2% above this bound and the method ends 0.03%,
0.03% and 0.24% above it on R8's instances (8, 12 and 16 chains) and 0.31% on R10's new trees: most of
that gap was the search's. For pod chains with two VNFs per switch it closes a gap of 0.87%. For
chains that serve the whole data center on unweighted links the generated placements do not combine
(many placements tie) and the search does the work; the best known solutions are within 0.01–0.09% of
the bound. Chains of 7 VNFs stay 3.5% above the bound. There, 11 chains with the fewest hops would need
33 aggregation switches and the network has 32, which the Lagrangian bound does not see; whether the
bound or the search is loose in that case is open.

## Assumptions

Where the paper leaves a detail open, the code makes the following choices:

- Rates are uniform within each of the paper's bands (25% in [0, 3000), 70% in [3000, 7000],
  5% in (7000, 10000]).
- 80% of VM pairs sit on two different hosts under the same edge switch; the other 20% have a
  uniformly random destination host different from the source.
- The diurnal model multiplies a flow's rate by 1 + τ_h (Eq. 9, as plotted in Fig. 8), with the
  east-coast day starting at 6 AM and the west-coast day at 9 AM.
- Weighted fat-trees draw link delays uniformly with mean 1.5 and variance 0.5, i.e. U[0.275, 2.725].
- DP-Stroll (Algo. 2) increases r up to n + 61 and then reports a failure; the pseudocode has no bound.
  Its default node order is core, aggregation, edge (the switch ids), with u_1 = s and u_|V''| = t.
- Several SFCs (R6): every chain serves its own VM pairs, drawn from the paper's workload, and a switch
  hosts at most one VNF over all chains, extending the paper's one-VNF-per-switch assumption.
- Algo. 3 builds its inner strolls on the switches only. The printed G'' also contains the hosts, but a
  detour through a host never shortens a stroll. The inner stroll cost is scaled by Λ, since every flow
  traverses the inner chain. Line 6 is printed with ≤, which keeps the last of several pairs of equal
  value; the code keeps the first by default (`pair_ties`), and the two give the same costs in R5.
- Algo. 5 (mPareto) follows one shortest path per VNF (SciPy's predecessors) and skips a frontier that
  would put two VNFs on one switch; the pseudocode covers neither case.
- Link loads (R9) assume equal-cost multipath routing: at every node a flow is split equally over the
  next hops on shortest paths. A link's load is the rate crossing it in both directions.
- Copies of the chain (R9) occupy separate switches, and every VM pair uses one copy, the cheapest
  for it.
- Several SFCs with more than one VNF per switch (R10): the VNFs of one chain still go on distinct
  switches; the capacity is shared between chains.
- Migration over epochs (R11): the traffic is constant within an epoch, and an epoch's communication
  cost is its Eq. 1 cost, so ρ = μ/Λ relates the paper's μ to the length of an epoch.
