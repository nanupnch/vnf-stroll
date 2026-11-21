# vnf-stroll: plan, decisions and results

Placing and migrating **one chain of virtual network functions (VNFs)** in a data center network.
The problems come from

> V. Tran, J. Sun, B. Tang and D. Pan, "Traffic-Optimal Virtual Network Function Placement and
> Migration in Dynamic Cloud Data Centers," IEEE IPDPS 2022, pp. 919–929,
> doi:10.1109/IPDPS53621.2022.00094.

The paper is used for its problem definitions and printed algorithms. All results here are our own,
measured against exact optima.

## 1. The problem

VM pairs (s_i, t_i) communicate at rates λ_i, with Λ = Σ λ_i. Their traffic traverses the chain
f_1 → … → f_n, and the n VNFs go on **n distinct switches** p_1, …, p_n. c(u, v) is the shortest-path
cost (hops on unweighted links).

| Problem | Objective |
|---|---|
| TOP-1 | one VM pair: λ · [c(s, p_1) + Σ_j c(p_j, p_{j+1}) + c(p_n, t)], equivalent to the n-stroll problem |
| TOP (Eq. 1) | A(p_1) + B(p_n) + Λ · Σ_j c(p_j, p_{j+1}), with A(v) = Σ_i λ_i c(s_i, v), B(v) = Σ_i λ_i c(v, t_i) |
| TOM (Eq. 8) | the chain sits at p and traffic changes: choose m minimizing μ · Σ_j c(p_j, m_j) + (Eq. 1 cost of m) |

**The current target is TOM over time, online:** traffic changes from epoch to epoch, moving VNF j
from u to v costs μ · c(u, v), and each move must be decided without knowing future traffic.
ρ = μ/Λ is the cost of moving one VNF one hop relative to carrying all traffic one hop for one epoch.

## 2. Decisions

| Date | Decision |
|---|---|
| 2026-10-12 | Build exact ground truth (TOP-1, TOP, TOM) before evaluating heuristics or learned solvers. |
| 2026-10-15 | A chain starts and ends at hosts (VM pairs), as in Eq. 1. |
| 2026-11-09 | Stop developing the learned placement policy; compare against recent placement and migration work instead (shortlist: Mao et al. ToN 2025 and FlexNF ToN 2024 for placement; Zhang, Liu and Zeng ToN 2021 and Cohen et al. ToN 2023 for migration). |
| 2026-11-20 | New direction: **TOM**. Find the classical problem TOM is equivalent to, as TOP-1 is equivalent to n-stroll, solve it from first principles in general, then apply it to KV-cache placement and migration in LLM serving. |
| 2026-11-20 | **One service chain only**; several chains sharing capacity are out of scope. |
| 2026-11-20 | **One function per node**: the VNFs of the chain occupy distinct nodes (one pipeline stage per GPU in the KV-cache setting). |
| 2026-11-20 | Learning comes back later as an extension of the online algorithm (traffic predictions), not as a placement policy. |
| 2026-11-20 | Work on several chains, several copies of a chain, the paper's placement heuristics and the learned policy is archived under the git tag `archive-2026-11`. |

## 3. Plan

**Step 1. State the general problem.** Any metric space (V, c) instead of the fat-tree; one chain of n
functions on distinct nodes; per-epoch cost A_t(p_1) + Λ_t · Σ_j c(p_j, p_{j+1}) + B_t(p_n); movement
cost μ · Σ_j c(p_j, p'_j); minimize the total over all epochs, online.

**Step 2. Find the classical equivalent.**
- n = 1 is **page (file) migration** (Black and Sleator 1989): one page, requests cost their distance
  to it, moving costs D times the distance. Here D corresponds to μ/Λ.
- n > 1 couples n "pages" through the chain-length term and the distinct-node rule. Open: is this a
  known problem (metrical task systems over chain placements, mobile servers, facility location with
  movement), or new?

**Step 3. Solve it.**
1. Offline (all traffic known): an exact algorithm. On fat-trees the optimal chain is fixed by its
   two end switches plus a shortest chain between them (Section 4), which may shrink the state space
   from all placements to pairs of end switches.
2. Online: a lower bound on the competitive ratio (at least that of page migration, 3 for
   deterministic algorithms), and an algorithm with a proven ratio, e.g. a counter-based
   "move to the best placement once the extra cost paid exceeds the move cost" rule, using the exact
   one-epoch solver for "best placement".
3. Test against the hindsight optimum, Algo. 5 (mPareto), per-epoch exact TOM and Zhang–Liu–Zeng.

**Step 4. Learning-augmented version.** Add traffic predictions with two guarantees: near-optimal when
predictions are good (consistency) and within a constant of the online ratio when they are bad
(robustness). R11 measures the room: 21–31% above hindsight without forecasts, 0.1% with them.

**Step 5. KV cache in LLM serving.** Pipeline-parallel serving with one stage per GPU: the stages are
the chain, moving a stage moves its weights and KV cache (GBs), so ρ is large, the regime where TOM is
hard. Alternative mapping: disaggregated prefill and decode (a chain of 2). Evaluate with realistic
request patterns.

**Open questions**
- Has page migration, or online migration with predictions, already been applied to KV-cache or
  pipeline-stage placement? (Literature search, before Step 3.)
- Which KV-cache setting is the target: pipeline stages (n ≥ 2) or prefill/decode (n = 2)?
- Do link loads matter? On the optimal chain the busiest link carries 1.13 Λ (R9); Eq. 1 assumes
  enough bandwidth.

## 4. Results so far

Code for R3 and R11 is in this tree; the rest is under tag `archive-2026-11` (`git checkout
archive-2026-11`, then the command in its README). All optima are re-costed by an independent checker.

**Single chain on a fat-tree (the foundation).**
- **R1, TOP-1:** the optimum depends only on n and on whether the hosts share a rack, a pod or neither;
  for k ≥ 8 it equals a counting and parity lower bound. An exact solve takes about 0.03 ms.
- **R2, TOP:** at k = 8 with the paper's workload, the optimum is Λ·(n + 5) for every odd n (the chain
  starts and ends at core switches, 3 hops from every host) and Λ·(n + 6 − 2·f_max) for even n.
- **R2b, closed form:** for any traffic, the optimum is min over end switches u ≠ v of
  A(u) + B(v) + Λ·L, with L = max(n − 1, c(u, v)) raised to the parity of c(u, v)
  (`exact/closed_form.top_formula`), checked for n ≤ 22 and every k ≥ 8. A and B follow the tree-median
  rule: the entry cost is smallest at a core switch unless one pod sources more than half the traffic.
- **R6:** exact single-chain solving takes at most 6 ms up to k = 32 on unweighted links; branch and
  bound (`exact/chain_bnb.py`) takes 6–420 ms on weighted links up to 13 VNFs.

**Migration (the starting point of the new direction).**
- **R3, TOM one-shot:** under the paper's diurnal model traffic stays spread over the pods and
  migration saves 0% (odd n) to under 1% (even n), at most 0.16% over a day. When a hot pod moves,
  migration saves 5.5–27%.
- **R11, TOM over epochs:** with the paper's μ, ρ ≈ 0.001–0.01, so migration is nearly free. At
  ρ = 0.002 with a busy pod (70% of sources) that changes:
  - per-epoch exact TOM and Algo. 5 are within 0.1% of the hindsight optimum; never moving is 6–8% above;
  - TOM on the previous epoch's traffic is 21–31% above hindsight when the pod changes every epoch
    (worse than never moving), 2% when it usually stays;
  - TOM on a forecast of the coming epoch is within 0.1%;
  - at ρ = 0.1, TOM with known traffic is 4–6% above hindsight (Eq. 8 weighs a move against one epoch
    of savings); hindsight stops moving at ρ = 0.1 (pod changes every epoch) or ρ = 3 (pod usually stays).
  - Every TOM instance is solved exactly in 3–16 ms.

**Archived (several chains, copies, the paper's placement heuristics, learning).**
- **R4, R5:** the paper's DP-Stroll and Algo. 3 as printed, with the open details (tie-breaking, node
  order, pair orientation) as parameters; with both orientations and a no-revisit rule, Algo. 3 is
  optimal for n = 3–13.
- **R7, R7b:** an attention policy trained with REINFORCE places single chains optimally; with several
  chains it is about 5% above the optimum at 16 chains and does not transfer to weighted links.
- **R8, R10, R12:** several chains sharing capacity: Lagrangian and column-generation bounds,
  metaheuristics; best solutions within 0.03–0.3% of the bound in most families, 3.5% for chains of 7.
- **R9:** the optimal chain's busiest link carries 1.13 Λ; 8 copies of the chain cut cost by 18%.

## 5. Layout and commands

```
vnfstroll/           graph, fat-tree, workloads, instances, independent checker
vnfstroll/exact/     closed forms, n-stroll search, TOP decomposition, MILP (HiGHS), branch and bound
vnfstroll/heuristics/mpareto.py   the paper's Algo. 5 for TOM
experiments/         r3_tom.py, r11_migration.py (write to results/, not committed)
tests/               66 tests
```

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                      # 66 tests, about 10 s
.venv/bin/python -m experiments.r11_migration      # about 15 s
.venv/bin/python -m experiments.r3_tom --day       # about 7 min
```

## 6. Assumptions

- Rates are uniform within the paper's bands (25% in [0, 3000), 70% in [3000, 7000], 5% in
  (7000, 10000]); 80% of VM pairs are under one edge switch, the rest have a random destination.
- The diurnal model multiplies a rate by 1 + τ_h (Eq. 9), the east-coast day starting at 6 AM and the
  west-coast day at 9 AM.
- Weighted fat-trees draw link delays uniformly from [0.275, 2.725] (mean 1.5, variance 0.5).
- Algo. 5 follows one shortest path per VNF and skips a frontier that would put two VNFs on one switch.
- Migration over epochs: traffic is constant within an epoch, and an epoch's communication cost is its
  Eq. 1 cost, so ρ = μ/Λ relates μ to the epoch length.
