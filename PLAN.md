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
How often decisions are made, and whether an interval's own traffic is known when its placement is
chosen, are part of the model (Step 1).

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
| 2026-11-21 | Literature search done (Section 4): the chain version is treated as a new problem; page migration is its n = 1 case; NOM (Tziritas et al.) and Gao et al. join the baselines. |

## 3. Plan

**Step 1. State the general problem.**
- A metric space (V, c) instead of the fat-tree; one chain of n functions on distinct nodes; per-epoch
  cost C_t(p) = A_t(p_1) + Λ_t · Σ_j c(p_j, p_{j+1}) + B_t(p_n); moving cost μ · Σ_j c(p_j, p'_j);
  minimize the total over all epochs, online.
- **Timing.** (a) *Decide, then see*: the placement for an interval is chosen before its traffic is
  known, as in page migration. (b) *See, then decide*: the interval's traffic is known first, as in
  metrical task systems. Per-epoch exact TOM is the greedy rule of (b). It matches the offline optimum
  when moves are cheap (R13), but it weighs a move against one interval of savings, so it can stay at a
  placement that is slightly worse in every interval (R11 at ρ = 0.1). In (a), an adversary that puts
  each interval's traffic far from the chain forces a ratio that grows as ρ shrinks (to prove), so
  guarantees need intervals whose traffic costs about as much as one move.
- **Decision interval.** Page-migration results allow a move after every request. With one unit of
  traffic as a request, D = μ, and ρ = μ/Λ is D divided by one interval's traffic. The interval is a
  design choice: with 16 decisions per R11 epoch and no forecast, reacting to the last interval is at
  most 2% above the offline optimum at ρ = 0.002, against up to 31% with one decision per epoch (R13).
- **Networks.** In a general metric one epoch is already NP-hard (it contains TOP-1, i.e. n-stroll),
  so an online algorithm must work with an approximate one-epoch solver, which enters its ratio. On
  fat-trees one epoch has a closed form (R2b).
- **What to report.** The ratio as a function of ρ and n. With the paper's traffic on fat-trees, never
  moving is within 8% of the offline optimum (R13), so also report the cost above a
  placement-independent floor, and test on networks where placements differ more.

**Step 2. Find the classical equivalent.**
- **One-shot TOM (Eq. 8)** is TOP with a cost μ · c(p_j, ·) on the position of each function. Without
  the distinct-node rule it is a labeling problem on a path, solved by dynamic programming in O(n m²)
  on m nodes, so that rule is the only source of hardness. With μ = 0 it is TOP, and with one VM pair
  TOP-1, i.e. n-stroll.
- **n = 1 over time** is page (file) migration (Black and Sleator 1989): one page, requests cost their
  distance to it, moving costs D = μ per unit of distance.
- **n > 1: one heavy page?** By compactness (R2c), some optimal chain has its ends at most n − 1 hops
  apart. Consequences to test:
  - on a large network the chain moves like one page of weight n: moving it a distance d costs about
    μ · n · d, up to an additive O(μ n²) for rearranging it locally, so chain migration may reduce to
    page migration of a heavy page;
  - on fat-trees switches are at most 4 hops apart, so for n ≥ 5 the chain has n − 1 or n hops
    whatever its ends (R2b), and the two ends decouple into two page migrations, linked only by that
    parity hop and by the cost of rearranging the chain between them.
- If the reduction holds, it is the classical equivalent, and the new structure lies where it breaks:
  functions that change the traffic volume (a weight per hop instead of Λ; Ma et al. place such
  middleboxes), functions pulled by their own demand (a cost per function), and link capacities (R9).
  If it fails, the chain is a metrical task system over injective placements with the ℓ1 moving cost,
  a coupled problem the literature search did not find under any name (Section 4).

**Step 3. Solve it.**
1. **Offline** (all traffic known): exact for small n by dynamic programming over all injective
   placements (`exact/offline.py`; n = 3 on k = 8 takes seconds per run, R13). For larger n,
   compactness limits the ends to pairs at most n − 1 hops apart; the next step is a state space of end
   pairs with the cost of rearranging the chain between them.
2. **Online.**
   - n = 1 on fat-trees (to write up): grouping the switches that look alike from every host (all
     cores; the aggregation switches of one pod; each edge switch) gives a three-level tree. From any
     switch the nearest member of a group is at the tree distance, and moving within a group never
     helps, so Black and Sleator's tree algorithm is 3-competitive (per-request model). Whether 3 is
     tight on fat-trees is open: every request pays at least one hop to its edge switch, which weakens
     the two-point lower bound.
   - A lower bound for a fixed n ≥ 2 with epochs needs its own argument; the bound of 3 covers the
     family that includes n = 1, per request.
   - Algorithm: page-migration designs that accumulate evidence before moving (per-edge counters on the
     tree view, as in Black and Sleator and NOM; move-to-min over the traffic since the last move; work
     functions), with the exact one-epoch solver choosing targets. R11's lazy rule (move to the previous
     epoch's optimum once the cost lost since the last move reaches the move cost) is the warning case:
     it keeps paying for moves when shifts are short-lived (R11, R13).
3. **Baselines** (table below), one list for Steps 3–5. A method that sees the coming traffic is a
   reference, not a competitor, unless the proposed method gets the same information.

| Baseline | Step | Knows | Status |
|---|---|---|---|
| Exact offline optimum | 3–5 | all traffic | `exact/offline.py`, n ≤ 3 |
| Per-epoch exact TOM; Algo. 5 (mPareto) | 3 | the epoch's traffic before deciding | R11 |
| Never move; TOM on the last interval; lazy rule | 3 | past traffic | R11, R13 |
| NOM (Tziritas et al.) on each function | 3 | past traffic | to build; needs a rule when two functions would share a node |
| Zhang, Liu and Zeng (ToN 2021) | 3 | past traffic (a lazy rent-or-buy rule) | to build |
| Cohen et al. (ToN 2023) | 3 | to check | to place |
| Indyk et al.; Antoniadis et al. (combining) | 4 | forecasts | to build |
| Gao et al. (INFOCOM 2025) | 5 | per-slot requests | to build if the target is a shared-prefix cache |

Of the 2026-11-09 shortlist, Mao et al. (ToN 2025) and FlexNF (ToN 2024) are placement methods: on one
chain Mao et al. reduce to a greedy n-stroll, and one-epoch placement is solved exactly here (R2b, R6),
so neither is a baseline for the online problem. Llumnix and Mell solve different problems (live
request migration, GPU count): related work, not baselines.

**Step 4. Learning-augmented version.**
- **Where predictions matter.** In R11's regime most of the loss without forecasts comes from deciding
  once per epoch (R13). Predictions matter when a move has to be repaid over several intervals (larger
  ρ, or short intervals): will a shift last long enough to repay the move (ski rental with
  predictions), and where does demand go next.
- **Headroom**, measured against the best policy without forecasts: in R11, TOM on the expected traffic
  of the coming epoch gains about 7 points on the cyclic pod, where the forecast is exact, and nothing
  on the sticky and random pods.
- **Guarantees**: near-optimal with good predictions (consistency), within a constant of the online
  ratio with bad ones (robustness). Starting points: page migration with predictions (Indyk et al.:
  1 + O(q), O(1/q) fallback), action predictions for any metrical task system (Antoniadis et al.), the
  bounded-distance trade-off of Christianson et al. (robustness O(1/ε) plus O(D/ε), where D grows with
  μ · n · diameter, so it is small only while moves are cheap), ski rental with predictions (Purohit,
  Svitkina and Kumar) and prediction windows (Chen et al.).
- **Evaluation**: controlled prediction errors first (consistency and robustness curves), then a
  predictor trained on traces.

**Step 5. KV cache in LLM serving.**
- **Fit check, before Step 3.** Eq. 1 assumes the same traffic on every hop of the chain; LLM stages
  change the volume. For a 70B model of the Llama 3 family (hidden size 8192, 16-bit values), an
  activation passed between pipeline stages is 16 KB per token, against a few bytes per token for the
  prompt and the output; the KV cache handed from prefill to decode is about 320 KB per token (80
  layers, 8 KV heads of dimension 128). In both mappings considered so far, pipeline stages (n ≥ 2) and
  prefill/decode (n = 2), the chain term exceeds the end terms by three orders of magnitude or more, so
  a change in where requests come from never justifies a move by itself.
- For each candidate, write down which traffic is conserved along the chain, what pulls the ends, what
  a move costs, how fast demand shifts and the resulting ρ for a stated decision interval, with a real
  model and a public trace (Section 4).
- **A third candidate** has the "data follows demand" structure directly: the KV cache of a shared
  prefix or of a conversation, requested from different GPUs. It is n = 1, and because it is
  read-only, copies are allowed, which makes it page replication (file allocation) rather than
  migration; Gao et al. study this setting with copies.
- Then evaluate the chosen mapping with realistic request patterns.

**Order of work**
1. Fix the timing model and decision interval (Step 1) and do the KV fit check (Step 5). Done when both
   are written here, with the chosen mapping.
2. Prove or refute the heavy-page reduction (Step 2) and write up n = 1 on fat-trees (Step 3.2). Done
   when there is a proof with constants, or a family of instances on which no heavy page matches the
   chain.
3. Exact offline optimum at the sizes of the experiments (Step 3.1). Done when n = 5 on k = 8 is solved
   exactly.
4. An online algorithm with a proven ratio, and a lower bound, for one class of networks (Step 3.2).
5. Predictions (Step 4), then the application (Step 5).

Next check-in: items 1 and 2, with R13.

**Open questions**
- Which timing model and decision interval are the target (Step 1)?
- Which KV-cache setting: pipeline stages, prefill/decode, or a shared-prefix cache (Step 5)?
- Does chain migration reduce to page migration of one heavy page (Step 2)?
- Do link loads matter? On the optimal chain the busiest link carries 1.13 Λ (R9); Eq. 1 assumes
  enough bandwidth.

## 4. Literature (search of 2026-11-20/21)

Several hundred papers screened; about 20 core papers read in full.

**In short.** Moving one object to follow changing demand (page migration) is well understood.
Moving several independent objects is studied. A chain of functions that must stay close together on
distinct nodes was not found anywhere. Forecast-aided versions exist only for one object or in
generic form. LLM-serving systems move KV caches constantly, but none uses this theory to decide
when and where.

**One object: page migration.**
- Black and Sleator (1989): no deterministic algorithm is better than 3-competitive; 3 is achieved
  on trees.
- Westbrook (SIAM J. Comput. 1994): randomized 3 (adaptive adversary) and 2.618 (oblivious);
  deterministic Move-To-Min, 7.
- Bartal, Charikar and Indyk (SODA 1997 / TCS 2001): page migration as a D-relaxed task system; a
  c-competitive algorithm for a metrical task system gives a 9c²-competitive one for its relaxed
  version; Move-To-Local-Min ≈ 4.086; k-page migration O(k²) deterministic, lower bound 2k + 1,
  optimal 2k + 1 on uniform networks, (2k + 1)(1 + 1/k) on discrete trees.
- Bienkowski, Byrka and Mucha (TALG 2019): deterministic 4-competitive, the best known.
- Matsubayashi (Algorithmica 2020): no deterministic algorithm is (3 + o(1))-competitive.
- Variants: dynamic networks (Bienkowski et al. 2009), migration cost set by path bandwidth
  (Schneider and Schmid, INFOCOM 2013), speed-limited mobile server (Feldkord and Meyer auf der
  Heide, TOPC 2019); survey: Bienkowski 2012.
- Copies allowed (page replication, file allocation): Black and Sleator (1989); Bartal, Fiat and
  Rabani (STOC 1992); Awerbuch, Bartal and Fiat (STOC 1993).
- Service migration: Bienkowski et al. (ToN 2014), O(log n) in a simplified wide-area model.
  Tziritas et al. (TCC 2020): one service on a tree of datacenters; per-neighbour traffic counters,
  move one hop when the saving reaches twice the migration cost, reset the counters at 3.5 times the
  migration cost; 3.8-competitive under an assumed overhead before a migration completes
  (one tenth of its cost); lower bound 3; O(log |V|) on general graphs through tree embedding.
  Evaluation in NS2 against a static offline placement and Bienkowski et al.'s MIG; no dynamic
  hindsight optimum.

**Several objects.**
- k mobile servers, each request served by the nearest (Feldkord et al., TOCS 2021): bounded ratio
  only with locality of requests and extra speed; polynomial in k.
- Online clustering with movement cost (Coester, Huang and Mitzenmacher, 2026): O(k)-competitive on
  any metric, optimal, by reduction to k-server.
- Mobile facility location (Ghodselahi and Kuhn; Feldkord and Meyer auf der Heide, SPAA 2018);
  offline reallocation on the line is polynomial (Fotakis et al., IJCAI 2019).
- None couples the objects through a chain-length cost or a distinct-node rule.

**Generic framework.** Each chain placement is one state of a metrical task system (Borodin, Linial
and Saks, JACM 1992). On N states the deterministic ratio is 2N − 1; randomized O(log² N) (Bubeck et
al., SODA 2019; Coester and Lee, COLT 2019). With N ≈ mⁿ placements on m nodes this is
O(n² log² m), but computing it over all placements is impractical and ignores the chain structure.

**Predictions.**
- Page migration with ML advice (Indyk, Mallmann-Trenn, Mitrović and Rubinfeld, 2020): follow the
  offline optimum of the predicted sequence; (1 + ε)(1 + O(q)) at error rate q when errors are spread
  out; fallback O(1/q) on any input.
- Any metrical task system with action predictions (Antoniadis et al., TALG 2023):
  9 · min{α, 1 + 4η/OFF}; combining several predictors (Antoniadis et al. 2023b).
- Christianson, Shen and Wierman (AISTATS 2023): (1 + ε)-consistency forces 2^Ω(1/ε) robustness in
  general (tight); with bounded distance D between advice and robust algorithm, O(1/ε) robustness
  plus O(D/ε); k-server O(k/ε).
- Ski rental with predictions (Purohit, Svitkina and Kumar, NeurIPS 2018): the rent-or-buy decision
  that a move poses when it is unknown how long a shift in demand will last.
- Prediction windows with switching costs: averaging fixed horizon control (Chen, Agarwal, Wierman,
  Barman and Andrew, SIGMETRICS 2015).
- Related: convex body and function chasing with advice (Christianson et al., COLT 2022), smoothed
  online optimization with unreliable predictions (Rutten et al., POMACS 2023), rent-or-buy with
  experts (Gollapudi and Panigrahi, ICML 2019), caching with predictions (Lykouris and
  Vassilvitskii, ICML 2018).
- Our exact one-epoch solver run on forecast traffic is an action prediction in the Antoniadis
  sense.

**VNF and service migration with guarantees.** Online scaling of one chain e/(e − 1) (Wang et al.,
CLOUD 2016); geo-distributed chains by regularization and rounding (Jia et al., ToN 2018); lazy VNF
migration (Zhang, Liu and Zeng, ToN 2021); online convex optimization with switching and ramp limits
(Shi et al., ToN 2021); placement with a forecast window, O(1) (Wang et al., TPDS 2017); co-locating
communicating VMs as dynamic balanced graph partitioning (Avin et al. 2020; Pacut et al., INFOCOM
2021); service migration that follows a moving user, as a Markov decision process (Wang et al., ToN
2019); placement of middleboxes that change the traffic volume (Ma et al., INFOCOM 2017 and TNSM
2017). None treats one ordered chain with traffic-weighted path cost and a competitive guarantee for
movement.

**KV cache in LLM serving.**
- Systems that move KV state: Splitwise (ISCA 2024) and DistServe (OSDI 2024) hand it from prefill to
  decode; Llumnix (OSDI 2024) migrates running requests live (20–30 ms downtime, about constant in
  sequence length; recomputing 8k tokens of LLaMA-30B takes 3.5 s); Mooncake (FAST 2025) and
  LMCache (2025) pool it across a cluster; Preble (ICLR 2025) routes by cached prefix; Helix (ASPLOS
  2025) places models on heterogeneous GPUs by max-flow; PipeLive (2026) moves pipeline stages and
  their KV cache live with under 10 ms overhead and leaves when and where to reconfigure open.
- Theory: online batch scheduling under KV memory, Ω(√n) lower bound (Jaillet et al. 2025); GPU
  count with migration, 4/3 (Mell, INFOCOM 2025); eviction plus routing (Wu, Silwal and Zhang 2026);
  one-shot prefix placement, 1/2-approximation (PrefixPlace 2026).
- Gao et al. (INFOCOM 2025), the only KV paper with a competitive ratio over time: per-slot request
  routing and host-memory placement of prefix KV caches on 8 instances; migration is a fetch from
  local disk, with no network distance; entropy regularization, LP relaxation and dependent rounding;
  ratio CR₁ · CR₂ with CR₁ = 1 + (1 + ε) ln(1 + 1/ε) and CR₂ depending on the spread of prefix
  lengths and the cost units, so not a constant; baselines round-robin and cache-affinity routing.
- No paper applies page migration or metrical task system theory to KV-cache or pipeline-stage
  placement.
- Public request traces: Azure LLM inference traces (released with Splitwise), BurstGPT (2024), and
  the Mooncake trace, which records hashes of shared prefix blocks.

**What this leaves for us.**
1. Define online chain migration on distinct nodes, with the timing and the decision interval stated;
   the n = 1 bounds (lower 3 + Ω(1), upper 4) are the anchors.
2. Settle whether it reduces to page migration of one heavy page (R2c). If it does, the reduction is
   the equivalence, and the new structure lies in the cost models where it breaks.
3. An exact offline algorithm beyond n = 3, using end pairs at most n − 1 hops apart.
4. An online algorithm with a proven ratio for the chain.
5. A forecast-aided version with consistency and robustness, aimed at whether a shift in demand lasts
   long enough to repay a move.
6. A KV-cache application that passes the fit check of Step 5, compared with NOM and Gao et al.

## 5. Results so far

Experiments R3, R11 and R13 are in this tree, and the checks behind R2b and R2c are in
`tests/test_theory.py`; the rest is under tag `archive-2026-11` (`git checkout archive-2026-11`, then
the command in its README). All optima are re-costed by an independent checker.

**Single chain on a fat-tree (the foundation).**
- **R1, TOP-1:** the optimum depends only on n and on whether the hosts share a rack, a pod or neither;
  for k ≥ 8 it equals a counting and parity lower bound. An exact solve takes about 0.03 ms.
- **R2, TOP:** at k = 8 with the paper's workload, the optimum is Λ·(n + 5) for every odd n (the chain
  starts and ends at core switches, 3 hops from every host) and Λ·(n + 6 − 2·f_max) for even n.
- **R2b, closed form:** for any traffic, the optimum is min over end switches u ≠ v of
  A(u) + B(v) + Λ·L, with L = max(n − 1, c(u, v)) raised to the parity of c(u, v)
  (`exact/closed_form.top_formula`), checked for n ≤ 22 and every k ≥ 8. A and B follow the tree-median
  rule: the entry cost is smallest at a core switch unless one pod sources more than half the traffic.
- **R2c, compactness:** on unit links, for any traffic, some optimal chain has its two ends at most
  n − 1 hops apart. A is Λ-Lipschitz, so if the ends are farther apart, the last n nodes of a shortest
  path between them form a chain that costs no more. Checked by enumerating every chain on 384
  instances (rings, grids, random graphs, n ≤ 4;
  `.venv/bin/python -m pytest tests/test_theory.py -k within_n_minus_1`).
- **R6:** exact single-chain solving takes at most 6 ms up to k = 32 on unweighted links; branch and
  bound (`exact/chain_bnb.py`) takes 6–420 ms on weighted links up to 13 VNFs.

**Migration (the starting point of the new direction).**
- **R3, TOM one-shot:** under the paper's diurnal model traffic stays spread over the pods and
  migration saves 0% (odd n) to under 1% (even n), at most 0.16% over a day. When a hot pod moves,
  migration saves 5.5–27%.
- **R11, TOM over epochs:** with the paper's μ, ρ ≈ 0.001–0.01, so migration is nearly free. The
  policies decide once per epoch. "Hindsight" is the best sequence over nine placements (the optimum
  for the mean traffic and for each busy pod), at most 1.6% above the exact offline optimum (R13). At
  ρ = 0.002 with a busy pod (70% of sources) that changes:
  - per-epoch exact TOM and Algo. 5, which see the epoch's traffic before deciding, are within 0.1% of
    hindsight; never moving is 6–8% above;
  - TOM on the previous epoch's traffic is 21–31% above hindsight when the pod changes every epoch
    (worse than never moving), 2% when it usually stays;
  - TOM on the expected traffic of the coming epoch, with the pod's process known, is within 0.1% on
    the cyclic pod (an exact forecast), and about 2% (sticky) and 6–8% (random) above hindsight, the
    same as the best policy without forecasts;
  - the lazy rule (move to the previous epoch's optimum once the cost lost since the last move reaches
    the move cost) is 20–39% above hindsight for ρ ≤ 1 when the pod changes every epoch, where never
    moving is at most 7.5% above; it beats never moving only on the sticky pod for ρ ≤ 0.1;
  - at ρ = 0.1, TOM with known traffic is 4–6% above hindsight (Eq. 8 weighs a move against one epoch
    of savings); hindsight stops moving at ρ = 0.1 (pod changes every epoch) or ρ = 3 (pod usually stays).
  - Every TOM instance is solved exactly in 3–16 ms.
- **R13, exact offline optimum and decision interval (n = 3):** a dynamic program over all 492,960
  placements (`exact/offline.py`), its sequence re-costed by the checker, takes about 5 s per run.
  Over R11's workloads, busy-pod processes and values of ρ:
  - R11's hindsight is at most 1.6% above the exact optimum (mean 0.2%); the free bound is up to 7.5%
    below it, too loose to certify a policy;
  - per-epoch exact TOM equals the optimum for ρ ≤ 0.02 and is 1–6% above it at ρ = 0.1;
  - the optimum stops moving at ρ = 0.1 on the cyclic pod and at ρ = 0.3 on the random pod; on the
    sticky pod it still moves at ρ = 1;
  - never moving is at most 8% above the optimum, which bounds what any policy can save here;
  - with 16 decision intervals per epoch and no forecast, TOM on the last interval is 0.1–2% above the
    optimum at ρ = 0.002, against 27–31% with one decision per epoch when the pod changes every epoch;
    at ρ = 0.02 with 16 intervals it no longer moves, since a move costs more than one interval saves;
  - the lazy rule with 16 intervals at ρ = 0.1 is 1.5% above the optimum on the sticky pod, where never
    moving is 6.8% above, and 17–20% above on the cyclic and random pods, where never moving is within
    0.2%.

**Archived (several chains, copies, the paper's placement heuristics, learning).**
- **R4, R5:** the paper's DP-Stroll and Algo. 3 as printed, with the open details (tie-breaking, node
  order, pair orientation) as parameters; with both orientations and a no-revisit rule, Algo. 3 is
  optimal for n = 3–13.
- **R7, R7b:** an attention policy trained with REINFORCE places single chains optimally; with several
  chains it is about 5% above the optimum at 16 chains and does not transfer to weighted links.
- **R8, R10, R12:** several chains sharing capacity: Lagrangian and column-generation bounds,
  metaheuristics; best solutions within 0.03–0.3% of the bound in most families, 3.5% for chains of 7.
- **R9:** the optimal chain's busiest link carries 1.13 Λ; 8 copies of the chain cut cost by 18%.

## 6. Layout and commands

```
vnfstroll/           graph, fat-tree, workloads, instances, independent checker
vnfstroll/exact/     closed forms, n-stroll search, TOP decomposition, MILP (HiGHS), branch and bound,
                     offline optimum over epochs (offline.py)
vnfstroll/heuristics/mpareto.py   the paper's Algo. 5 for TOM
experiments/         r3_tom.py, r11_migration.py, r13_offline.py (write to results/, not committed)
tests/               68 tests
```

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                      # 68 tests, about 10 s
.venv/bin/python -m experiments.r11_migration      # about 15 s
.venv/bin/python -m experiments.r13_offline        # about 8 min
.venv/bin/python -m experiments.r3_tom --day       # about 7 min
```

## 7. Assumptions

- Rates are uniform within the paper's bands (25% in [0, 3000), 70% in [3000, 7000], 5% in
  (7000, 10000]); 80% of VM pairs are under one edge switch, the rest have a random destination.
- The diurnal model multiplies a rate by 1 + τ_h (Eq. 9), the east-coast day starting at 6 AM and the
  west-coast day at 9 AM.
- Weighted fat-trees draw link delays uniformly from [0.275, 2.725] (mean 1.5, variance 0.5).
- Algo. 5 follows one shortest path per VNF and skips a frontier that would put two VNFs on one switch.
- Migration over epochs: traffic is constant within an epoch, and an epoch's communication cost is its
  Eq. 1 cost, so ρ = μ/Λ relates μ to the epoch length.
- R13 splits each R11 epoch into s equal decision intervals. The traffic still changes only at epoch
  boundaries, so the offline optimum is the same for every s: moving within an epoch never helps.
