# vnf-stroll: plan, decisions and results

Placing and migrating **one chain of virtual network functions (VNFs)** in a network. The problems come
from

> V. Tran, J. Sun, B. Tang and D. Pan, "Traffic-Optimal Virtual Network Function Placement and
> Migration in Dynamic Cloud Data Centers," IEEE IPDPS 2022, pp. 919–929,
> doi:10.1109/IPDPS53621.2022.00094.

The paper is used for its problem definitions and printed algorithms. All results here are our own, measured against
exact optima (for several chains, Section 5.10, against lower bounds). Theorems 1 to 5 are stated and proved in the
docstring of `vnfstroll/bounds.py`, statements (A) to (C) on live sessions in that of `vnfstroll/live.py`, the
reduction of Step 2 in this file and `vnfstroll/reduction.py`. This file says what they mean, what was measured
(Section 5) and how to repeat it (Section 6).

## 1. The problem

VM pairs (s_i, t_i) communicate at rates λ_i, with Λ = Σ λ_i. Their traffic traverses the chain
f_1 → … → f_n, and the n VNFs go on **n distinct switches** p_1, …, p_n. c(u, v) is the shortest-path
cost (hops on unweighted links).

| Problem | Objective |
|---|---|
| TOP-1 | one VM pair: λ · [c(s, p_1) + Σ_j c(p_j, p_{j+1}) + c(p_n, t)], equivalent to the n-stroll problem |
| TOP (Eq. 1) | A(p_1) + B(p_n) + Λ · Σ_j c(p_j, p_{j+1}), with A(v) = Σ_i λ_i c(s_i, v), B(v) = Σ_i λ_i c(v, t_i) |
| TOM (Eq. 8) | the chain sits at p and traffic changes: choose m minimizing μ · Σ_j c(p_j, m_j) + (Eq. 1 cost of m) |

TOP is traffic-optimal placement, TOM traffic-optimal migration; the numbers of equations and algorithms are the
paper's. The n-stroll problem asks for the shortest walk from s to t that visits at least n distinct nodes other than s
and t.

**The current target is TOM over time, online:** traffic changes, moving VNF j from u to v costs
μ · c(u, v), and each move must be decided without knowing future traffic.

Terms used below:
- **Interval:** the time between two decisions. **Epoch:** in the synthetic runs, a stretch of constant
  traffic, split into s intervals.
- **ρ = μ/Λ:** the cost of moving one VNF one hop, relative to carrying the traffic one hop. nρ is the same
  for the whole chain. The theorems take Λ per interval, that of the heaviest interval if the volume varies. The
  synthetic runs give ρ per epoch, so that nρ per interval is n·ρ·s; the measured ones (Section 5.8) per interval,
  against the mean Λ.
- **Ratio:** a rule is c-competitive if on every input it costs at most c times the offline optimum plus a
  constant; its ratio is the least such c.
- **% above the optimum:** total cost against the exact offline optimum, which knows all traffic.
- **Excess cost:** a policy's cost above a floor that no placement avoids (used by the guard, Theorem 3).
- **Detour (R28, R29):** a run's cost, moves included, above the part that no placement avoids: every flow on its
  shortest path, at the chain's smallest volume. In R27 the detour is the whole cost, as the traffic returns to its
  site.
- **R1 to R39:** the numbered results of Section 5. *Fat-tree* (k pods; k = 8, with 80 switches and 128 hosts,
  unless another k is given), *grid* (8 × 8) and *WAN* (59 nodes: six clusters of six and the paths that join them)
  are its synthetic networks.
- **Phase TOM**, the **lazy rule**, the **page lift** and **split lift** are online rules, defined in Step 3.2, as
  are a *heavy interior* and a *light hop*; the **guard**, with its margin γ and its ε, and a forecast's error η are
  defined in Step 4. In a volume profile ε is the weight of a light hop (Step 3.2).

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
| 2026-12-03 | Timing model for the online problem: (a) *decide, then see*, with decision intervals short enough that nρ ≥ 2 per interval; ratios are reported as functions of nρ (Step 1). |
| 2026-12-04 | Step 5: drop in-datacenter LLM KV-cache as a direct mapping (the byte counts differ by factors of 4,000 to 80,000); keep the n-chain theory for chains that conserve flow (edge and 5G NFV, stream pipelines, geo-distributed microservices), extended to weighted hops for retrieval and multimodal pipelines; n = 1 KV-cache replication and eviction under memory limits is a separate alternative. |
| 2026-12-04 | The guard subtracts an observable floor per interval (`min_p C_t(p)`), sets its margin γ on the first interval, without knowing future traffic, and uses ε ∈ (0, 1]; prediction errors are measured by an η that does not depend on how epochs are split; the learned forecast uses no knowledge of how the traffic is generated or how long the run is. |
| 2026-12-04 | Next work: Step 5 on 5G/edge traffic with real data (the Telecom Italia Milan week), Theorems 1–3 extended to weighted hops and per-function moving costs, and the lower bound on unit links. |
| 2026-12-04 | Step 5 setting after R27: a **wide-area** network, where demand moves far relative to the chain, rather than several chains in one metro area; data: SNDlib's measured traffic matrices for Abilene (US) and GEANT (Europe). |
| 2026-12-04 | The Milan and SNDlib data are not committed; the condensing scripts name their sources and licences (Section 6). |
| 2026-12-05 | Scope confirmed: a **single chain** only; several chains or copies stay out of scope. |
| 2026-12-05 | Next work, in order: the surge chain without hindsight (R29), a tighter constant for phase TOM (R30), and chains with a heavy interior (Theorem 4, R31); then the lazy rule's worst case (R32), exact worst cases on longer graphs (R33), where the proof loses (R34), and the light hop left open by Theorems 2 and 4 (Theorem 5, R35). |
| 2026-12-18 | The KV-cache question is open again as a search for a setting where moving pays (for example, many requests shifting to a new location); the 2026-12-03 fit check still stands for serving inside one datacenter. Next: read the existing KV-cache migration papers. |
| 2026-12-23 | Audit before any new research: every file, proof, experiment and number re-checked, statements corrected to what is proven or measured, code and documents consolidated. The data and the earlier material move into the working folder, outside version control. |
| 2026-12-26 | The search for a KV-cache setting is done broadly and with experiments on measured demand; the setting that comes out must be defended against objections, and the text must say where it fails (Step 5, R36 to R39). |
| 2026-12-30 | A README gives the short way in; this file stays the full record. R36 to R39 were run again from the final code: R36, R37 and R39 gave the same numbers, R38's times changed by about 3% or less per entry of its first table and by about 1 ms per request. |

## 3. Plan

**Step 1. State the general problem.**
- A metric space (V, c) instead of the fat-tree; one chain of n functions on distinct nodes; per interval
  the cost C_t(p) = A_t(p_1) + Λ_t · Σ_j c(p_j, p_{j+1}) + B_t(p_n); moving cost μ · Σ_j c(p_j, p'_j);
  minimize the total over all intervals, online.
- **Timing.** (a) *Decide, then see*: the placement for an interval is chosen before its traffic is
  known, as in page migration. (b) *See, then decide*: the interval's traffic is known first, as in
  metrical task systems. Per-epoch exact TOM is the greedy rule of (b). The target is (a).
  - In (a), no deterministic rule beats max(3, 1 + 2/(nρ)), for any n (Theorem 1). The network is two
    groups of n nodes, d apart; the adversary keeps the traffic in one group until the chain lies wholly
    in it, then switches. This is page migration's bound of 3 carried over to chains: a chain only partly
    in the traffic's group pays, up to one hop, as much as one in the wrong group. The two groups have no
    nodes in between; R26 studies graphs of unit links, where a chain can wait half-way.
  - Chance does not help when intervals are long: if every interval's traffic falls in one of the two groups
    at random, a rule pays at least Λd per interval on average and the optimum at most nΛ + nμd/2, so no randomized
    rule beats 2/(nρ).
  - In (a), a page-migration rule that may move after every request, sampled at interval boundaries, loses
    at most a factor 1 + 2/(nρ): within an interval its extra serving cost is the interval's traffic (2Λ,
    entries plus exits) times the distance it moved, which the moving cost nμ per hop pays for. With the
    reduction of Step 2 the best ratio in (a) is Θ(1 + 1/(nρ)).
  - In (b), the greedy rule matches the offline optimum when moves are cheap (R13), but it weighs a move
    against one interval of savings. Once nρ > 2 it can stay for ever on the wrong side of the network and
    pay (2d + n − 1)/n times the optimum (n ≥ 2; R16), unbounded in the distance d.
- **Decision interval.** With nρ ≥ 2 per interval, i.e. one interval's traffic (2Λ) costs at most one hop
  of the whole chain (nμ), sampling costs at most a factor 2; longer intervals lose a factor that grows
  as 1/(nρ). On R11's benign traffic the loss is far smaller: with 16 decisions per epoch (nρ ≈ 0.1 per
  interval at ρ = 0.002) and no forecast, reacting to the last interval is at most 2.0% above the offline
  optimum, against up to 31.6% with one decision per epoch (R13).
- **Target:** model (a), intervals with nρ ≥ 2, and the ratio reported as a function of nρ.
- **Networks.** In a general metric one epoch is already NP-hard (it contains TOP-1, i.e. n-stroll). Phase
  TOM (Step 3.2) needs an exact one-epoch solver, which is fast at the sizes used here (R6); for Eq. 1
  on unit links `ShapePhase` keeps the same guarantee while choosing among 2m fixed shapes and the current placement in
  O(nm) time per phase (m: the number of nodes). On fat-trees with k ≥ 8 one epoch has a closed form for n ≤ 22 (R2b).
- **Where never moving is enough.** On unit links every chain pays at least Λ(n − 1) per interval, so for n ≥ 2 on a
  network of small diameter, or with host links as on a fat-tree, never moving is within a constant factor of the
  optimum. On the fat-tree with a busy pod, a chain that stays at the best placement for the mean traffic is at
  most 8.1% above the optimum (R13): a chain between two core switches costs 8Λ whatever the traffic (n = 3), the
  busy pod's own optimum 7.3–7.5Λ. So networks on which placements differ more are measured as well, and on the
  backbones costs are compared in the detour, that is above a floor that no placement avoids (R28, R29).

**Step 2. The classical equivalent: page migration.**
- **One-shot TOM (Eq. 8)** is TOP with a cost μ · c(p_j, ·) on the position of each function. Without
  the distinct-node rule it is a labeling problem on a path, solved by dynamic programming in O(n m²) on m nodes, so
  that rule is the only source of hardness. With μ = 0 it is TOP, and with one VM pair TOP-1, i.e. n-stroll.
- **n = 1 over time** is page (file) migration (Black and Sleator 1989): one page, requests cost their
  distance to it, moving costs D = μ per unit of distance.
- **n > 1: page migration of one heavy page, up to constant factors (R14).** Take unit links, or any set of
  candidates (nodes that may hold a function) at least a distance 1 apart that contains the shortest paths between
  its members and satisfies Lemma 2 of `reduction.py`. The heavy page pays F_t(x) = A_t(x) + B_t(x) per interval and
  nμ per hop moved; P is its offline optimum, and L = (n − 1) Σ_t Λ_t.
  - *Lower bounds.* OPT ≥ L, since distinct nodes are at least a distance 1 apart. OPT ≥ P if the page starts at the
    best of the chain's own starting nodes: C_t(p) ≥ F_t(p_j) for every j because A and B are Λ-Lipschitz, and the n
    pages that follow p_1, …, p_n pay nμ per hop each, which averages to the chain's own moving cost.
  - *Lift.* A page path lifts to a chain that keeps a fixed shape around an anchor (the first n nodes of a
    breadth-first search from the anchor, in depth-first order: length plus distance back to the anchor at most
    2(n − 1), total distance from the anchor at most n(n − 1)/2) and moves the anchor to the page once the page is n
    or more hops away. Serving: the anchor lags by at most n − 1 at both ends, which with the shape's length adds at
    most 4Λ(n − 1) per interval. Moving: a jump of δ ≥ n moves the chain by at most nδ + n(n − 1) ≤ (2 − 1/n) nδ.
    Hence OPT ≤ (2 − 1/n) P + 4L + O(1), and a c-competitive page algorithm gives a ((2 − 1/n) c + 4)-competitive
    chain algorithm: 12 on any network with Bienkowski, Byrka and Mucha's c = 4, 10 on trees with c = 3; with
    intervals, c is multiplied by 1 + 2/(nρ) (Step 1). Theorem 2 below gives 8.12 in the same limit of light traffic
    per decision, directly and not by way of a page.
  - *Where it is loose.* Sources at a and destinations at b, n − 1 hops apart on a path, swapped every τ intervals:
    the heavy page pays the same on the whole segment a..b and never moves, and every fixed placement pays at least
    2Λ(n − 1) per interval on average, while for τ long enough to repay a reversal the optimum reverses the chain
    and pays about Λ(n − 1). The chain has an orientation that the page lacks, which can cost a factor close to 2
    (1.9 in `tests/test_reduction.py`).
  - *Measured.* On the fat-tree with R11's traffic, OPT is within 2% of P + L. On a grid, where sources and
    destinations lie apart, OPT is 4–19% below P + L and 3–29% above max(P, L), because the chain stretches from the
    sources towards the destinations; following the page optimum with a fixed shape costs 3–61% more than OPT.
- What the page misses is the chain's shape: two ends pulled by A and B and joined by a band that costs
  Λ · max(n − 1, c(p_1, p_n)) or more (a lower bound on every chain, tight on fat-trees up to parity,
  R2b), and the chain's orientation. Functions that change the traffic volume give a weight per hop
  (Theorems 2, 4 and 5); functions pulled by their own demand (a cost per function) and link capacities
  (R9) are not treated.

**Step 3. Solve it.**
1. **Offline** (all traffic known): exact for small n by dynamic programming over all injective
   placements (`exact/offline.py`; n = 3 on k = 8 takes seconds per run, R13). For n = 5 on k = 8 the
   table would need 80^5 entries (13 GB in single precision), so the same program runs only on the
   placements that a lower bound cannot rule out (`exact/pruned.py`, R17):
   - *Bound.* Split a sequence's cost into a row per epoch (the epoch's Eq. 1 cost of the chain, plus
     prices on where each function sits) and a column per function (its moving cost, minus the same
     prices). The prices cancel, so the rows' and columns' own minima add up to a lower bound for any
     prices. A row keeps all n functions on distinct switches.
   - *Pruning.* A sequence that costs at most U uses, at every epoch, a chain whose reduced cost (its row
     above the row's minimum, plus each function's column through that switch above the column's
     minimum) is at most U minus the bound. So the program restricted to those chains is exact, whether or
     not the bound is tight. Prices come from subgradient ascent; U from the same program with a smaller
     threshold, raised until it covers U minus the bound. Even the best prices can leave a gap of a few per
     cent (59 against 61 in `tests/test_pruned.py`); it costs time, not exactness.
2. **Online.**
   - *One function on a fat-tree (R15).* Group the switches that look alike from every host (all cores;
     the aggregation switches of one pod; each edge switch) into a three-level tree, root – pods – edge
     switches. A host sees every switch at the tree distance from its edge switch, plus its own link; a move
     between two switches costs at least the tree distance between their groups, and from any switch the
     nearest switch of any group is exactly at that distance. So the fat-tree's optimum equals the tree's,
     and Black and Sleator's 3-competitive tree algorithm carries over. Per request, for requests light
     against μ, it is even 7/3-competitive: host links add 2Λ to both sides, the tree's optimum is at most
     the 4Λ of a page at a core, and (2 + 3·4)/(2 + 4) = 7/3. Sampled at interval boundaries (Step 1) this
     becomes 7/3 + 4/ρ. A page that never leaves a core switch is 3-competitive for every ρ (6Λ against at
     least 2Λ), so the tree rule is proven better only for ρ > 6. For cheap moves 3 is nearly the best
     possible: traffic that always goes to the farther of two racks in different pods costs every
     deterministic rule at least 6Λ per interval and the optimum at most 2Λ + 4μ, a ratio of at least 3/(1 + 2ρ).
   - *Never moving on a fat-tree.* A chain of unit hops between two core switches costs (n + 5)Λ whatever the
     traffic, and every chain at least (n + 1)Λ, so staying there is (n + 5)/(n + 1)-competitive for odd n ≤ k²/2 +
     k − 3 (37 at k = 8): 3 for n = 1, 2 for n = 3. For even n ≤ k²/2 + k − 2 (38 at k = 8) a chain of unit hops
     from an aggregation to a core switch costs at most (n + 6)Λ and every chain at least (n + 2)Λ, as a walk
     between hosts has even length: ratio (n + 6)/(n + 2). From a bad start, never moving costs more.
   - **Phase TOM** (`PhaseTom`), move-to-min for the chain: sum the traffic since the last phase ended; once
     it reaches θ = βnμ (β times the cost of moving the whole chain one hop), move to the exact Eq. 1
     optimum for the phase's summed traffic.
     *Theorem 2:* on every metric space and for every n it is max(a, b)-competitive with
     (a, b) = (1 + 4κ + 4/β, 3 + 4βκ), κ = 1 + Λ_max/θ, Λ_max the largest traffic of any interval; for n = 1,
     a = 1 + 2κ + 2/β. `ShapePhase` has the same constants on unit links.
     *Theorem 2b:* the same rule with the move weighed in its target (`weigh_moves`, Eq. 8 on the phase's
     traffic) is competitive if β > 1/2, with larger constants; for β ≤ 1/2 it can stay in the wrong
     place for ever. Weighing the moves costs less on average on every network of Section 5.4, but more where moves
     are nearly free (fat-tree at ρ ≤ 0.02, grid at ρ = 0.03). Proven ratios by interval length, nρ taken in the
     heaviest interval, at the best β (at β = 1):

     | nρ per interval | 0.5 | 1 | 2 | 4 | 8 | → ∞ |
     |---|---|---|---|---|---|---|
     | no deterministic rule beats (Theorem 1) | 5 | 3 | 3 | 3 | 3 | 3 |
     | phase TOM, n = 1 | 13.3 (15) | 9.5 (11) | 7.6 (9) | 6.7 (8) | 6.3 (7.5) | 5.83 (7) |
     | phase TOM, n ≥ 2 | 15.5 (17) | 11.7 (13) | 9.9 (11) | 9.0 (10) | 8.6 (9.5) | 8.12 (9) |
     | moves weighed, n ≥ 2 | 29.0 (41) | 23.0 (31) | 19.8 (26) | 18.2 (23.5) | 17.3 (22.3) | 16.5 (21) |

   - **How bad the rules can be made** (every n, long distances, short intervals; proofs in `bounds.py`): phase TOM
     at least max(3 + 2/β, 3β + 1), i.e. 5 at β = 1 and never below 2 + √7 ≈ 4.65. So at β = 1 its true ratio lies
     between 5 and the proven 9, and for one function at β ≤ 1/√2 it is exactly 3 + 2/β. The **lazy rule** (move to
     the last interval's optimum once the cost lost since the last move, against each interval's own optimum,
     reaches the cost of moving there) has no constant ratio at all: an adversary that shows a decoy just before
     each move pushes it towards nρ. Guarded by phase TOM (Step 4) it has one, at most 2.67 times phase TOM's.
     Always following the last interval's optimum is phase TOM with phases of one interval (β = 1/(nρ)), so it can
     be forced to at least 3 + 2nρ.
   - **Weighted hops.** Functions that change the traffic volume (a filter drops packets, a retriever
     expands a query into passages) give a volume profile w = (w_0, …, w_n): the entry carries Λw_0, hop j
     carries Λw_j and the exit Λw_n, and function j moves at μ_j per unit of distance (its state). The exact
     solvers take both.
     - *Theorem 1 with weights:* on two far groups no deterministic rule beats 1 + r · max(2, (w_0 + w_n)Λ/Σ_j μ_j),
       r the two smallest weights' sum over w_0 + w_n.
     - *Theorem 2 with weights* (threshold θ_w = 2β/K, K from the profile): for a fixed n and moving costs within
       constant factors of each other, the proven ratio is bounded by a constant when all weights but at most one
       light one are within constant factors of each other, however light that one is. It grows at least in
       proportion to how much heavier the heaviest hop is than the ends, and faster with two or more *light hops*
       (hops much lighter than the chain's heaviest weight): like H for (1, H, H, 1), H² for (1, 1, H, 1, 1), H³ for
       (1, H, H², H, 1) and 1/ε² for (1, ε, ε, 1).
     - *Theorem 4, the page lift* (`PageLift`, on unit links): the chain follows one page of moving cost Σ_j μ_j
       that runs phase TOM, its phases lengthened by a factor ℓ ≤ 3 − 2/n, the most that the chain moves per move
       of the page. For a heavy interior (every hop at least as heavy as both ends) the ratio does not grow with
       the interior's weight. For other profiles it grows with how much lighter than the ends the lightest hops
       are, and without bound when an end is heavy against the hops together.
     - *Theorem 5, the split lift* (`SplitLift`, on unit links): cut the chain at a light hop h; the left group
       follows a page that serves the entry traffic, the right group one that serves the exit traffic, each in
       phases of its own. For a fixed n the ratio stays below a constant, however light the cut hop and however
       heavy the groups, if the cut hop is the lightest of all weights, the ends included, no end is heavier than
       the hops inside its group, and each end is at most a constant times the hops together. (1, ε, 1) fails the
       last condition: there Theorem 2 is the better bound.
     - *Proposition 5k* (`MultiSplitLift`, on unit links) cuts at several light hops. Two cuts keep the ratio
       bounded if neither cut hop is heavier than any weight left uncut, the ends included, and the ends meet
       Theorem 5's conditions (at most 36 on (1, H, ε, H, ε, H, 1) for all H ≥ 1 and ε ≤ 1, 27 to 29 for the H = 16
       of R35); three or more do so only if the inner cut hops are also at most a constant times the lightest hop of
       all.
     - Proven ratios for short intervals (κ → 1), each at its best β, Theorems 4 and 5 with paths of unit hops on
       the 8 × 8 grid, Theorem 5 also at the best cut and the best distances (from the group's size to n) at which a
       group follows its page (R35); at the intervals of the runs they are larger (R31, R35). ε is the weight of the
       light hop, and three numbers in a cell are for ε = 0.5 / 0.1 / 0.01:

       | profile | w; moving costs if unequal | Theorem 2 | Theorem 4 | Theorem 5 |
       |---|---|---|---|---|
       | uniform | (1, 1, 1, 1) | 8.1 | 9.8 | 13.6 |
       | NFV | (1, 0.95, 0.9, 0.9); (1, 3, 1) | 8.4 | 10.0 | 13.6 |
       | transcode | (1, 1, 0.3, 0.3); (1, 4, 1) | 10.6 | 10.8 | 12.8 |
       | light hop | (1, 0.2, 1, 1) | 16.5 | 24.4 | 10.9 |
       | retrieval | (0.4, 16, 4.4, 1.2); (15, 1, 1) | 166 | 6.8 | 50.6 |
       | expand-contract | (1, 4, 4, 1); (1, 2, 1) | 26.3 | 8.5 | 24.8 |
       | wide interior | (1, 40, 40, 1) | 242 | 8.2 | 169 |
       | light hop in a heavy chain | (1, 16, ε, 1) | 278 / 288 / 290 | 11.5 / 35.7 / 306 | 9.7 / 8.3 / 8.0 |
       | light hop between heavy halves | (1, 16, ε, 16, 1) | 371 / 383 / 386 | 11.7 / 35.9 / 306 | 10.1 / 8.7 / 8.4 |
       | light hop between even halves | (1, 1, ε, 1, 1) | 13.6 / 23.3 / 26.0 | 13.9 / 39.4 / 310 | 12.3 / 10.6 / 10.2 |
       | retrieval with a light rerank hop | (0.4, 16, ε, 1.2); (15, 1, 1) | 2071 / 3896 / 3920 | 11.0 / 38.8 / 350 | 11.5 / 8.2 / 8.0 |
       | two functions, light hop | (1, ε, 1) | 11.2 / 13.6 / 14.2 | 15.2 / 63.0 / 603 | 12.3 / 16.9 / 105 |

3. **Baselines.** A method that sees the coming traffic is a reference, not a competitor, unless the
   proposed method gets the same information.

| Baseline | Step | Knows | Status |
|---|---|---|---|
| Exact offline optimum | 3–5 | all traffic | `exact/offline.py`, n ≤ 3, and n = 4 on Theorem 1's 8 nodes; `exact/pruned.py`, n = 5 (R17) |
| Best fixed placement in hindsight | 3–5 | all traffic | R18–R35 where online rules are measured |
| Per-epoch exact TOM; Algo. 5 (mPareto) | 3 | the epoch's traffic before deciding | R11, R13 |
| Never move; TOM on the last interval; lazy rule | 3 | past traffic | R11, R13, R18 |
| Phase TOM and ShapePhase (Theorem 2); page lift (Theorem 4); split lift (Theorem 5) | 3 | past traffic | `online.py`, R18, R20, R23, R31, R35 |
| NOM (Tziritas et al.) for a chain: every function moves at most one link at a time | 3 | past traffic | `online.py`, R20, R23 |
| Lazy rule with a tolerance: it moves once the loss reaches the tolerance times the move cost (1 is the lazy rule). The trigger has the form used by Zhang et al. (JSAC 2013) and Zhang, Liu and Zeng (ToN 2021), the loss and the target are our own. No constant ratio (R32); guarded by phase TOM it has one | 3 | past traffic | `online.py`, R20, R32 |
| Follow the forecast (Indyk et al.), guarded by phase TOM (Theorem 3) | 4 | forecasts | `online.py`, R19, R21–R23 |
| Gao et al. (INFOCOM 2025) | 5 | per-slot requests | relevant only for n = 1 shared-prefix caching |

Of the 2026-11-09 shortlist, Mao et al. (ToN 2025) and FlexNF (ToN 2024) are placement methods (on one
chain Mao et al. reduce to a greedy n-stroll, and one-epoch placement is solved exactly here, R2b, R6);
Cohen et al. (ToN 2023, *Dynamic Service Provisioning in the Edge-Cloud Continuum With Bounded Resources*)
studies multi-chain capacity-constrained provisioning via resource augmentation. From the KV-cache literature
(Section 4), Llumnix solves live request migration and Mell the number of GPUs. All are related work rather than
single-chain migration baselines.

**Step 4. Forecasts.**
- **Where they can help.** On R11's traffic with nearly free moves (ρ ≤ 0.02) most of the lazy rule's loss comes
  from deciding once per epoch (R13). A forecast matters when a move has to be repaid over several intervals: will a
  shift last long enough to repay the move (ski rental with predictions), and where does demand go next. On the
  fat-tree at ρ = 0.3 and n = 3, with a busy pod that changes every epoch or at random, phase TOM is on average
  28–47% above the optimum (depending on s), for moves that are never repaid, while never moving is optimal (R18).
- **Theorem 3.** Write F for the policy that plays a predicted placement in every interval and R for a policy with
  a proven ratio (phase TOM).
  - *(i) Follow the forecast.* F costs at most OPT + η. η sums, over the intervals, how far each predicted
    function is from the optimum's times the traffic that pulls on it, plus twice the same distances times
    μ_j at the intervals where the prediction moves (once at its last move). It does not change when an epoch
    is split into intervals, and an exact forecast has η = 0.
  - *(ii) The guard* (`Guarded`) runs F and R side by side, follows F first, and compares F' and R', their costs
    above an observable floor per interval (`min_p C_t(p)`). It switches to R once F' > R'/ε + γ and back once
    F' ≤ R'/ε. With Δ the most one move can cost, c' the most one interval adds to F' or R', and B the sum of
    the floors, it costs at most B + (1 + ε + 2Δ/γ) F' + c' and at most B + (1 + 1/ε + 2Δ/(εγ)) R' + γ + c' + Δ.
  - *What this gives.* The default margin γ = span_0 + 3Δ, set on the first interval with traffic or a move (span_0:
    an upper bound on what that interval can cost above its best placement), makes both factors at most 2.67 at
    ε = 1: the guarded policy is within 2.67 times the better of the two policies' excess costs, plus the constants.
    The factors approach 1 + ε and 1 + 1/ε only for γ large against Δ, and γ is itself an additive cost below which
    the guard cannot act. No deterministic rule does better than (1 + ε, 1 + 1/ε) on two arbitrary cost streams: an
    adversary that charges 1 per interval to whichever policy the rule follows makes it pay F + R.
  - *(iii) Good forecasts.* With ε ≤ 1 and γ ≥ Δ + η (2Δ + η with restarts) the guard never leaves F and costs at
    most OPT + η. So with the default γ an exact forecast is always followed to the end.
  - *(iv) Restarts.* F' and R' can be counted afresh in rounds: a round ends once each has grown by at least Kγ
    (K = 4 in R22), and the next one starts on F. Each round is bounded by the smaller of (ii)'s two bounds, plus Δ per
    restart.
- **What R19 to R23 show.** An exact forecast gives the optimum by construction, and errors cost quickly: with 10%
  of the epochs wrong the followed forecast is 1–2% above the optimum on average, with 30% wrong 5%, with all wrong
  15–17%; the guard brings the last to 4–9%. The learned forecast averages the traffic since the last change
  (recent epochs count more) and fades it into the average of all traffic seen, as fast as changes have come so far.
  On the fat-tree, guarded, it is the best policy without an oracle (2.1% above the optimum on average, never moving
  3.7%). On the grid it does not beat the lazy rule (6.1% against 5.7%); a forecaster that knows how the hotspots
  move is slightly ahead (5.1%, R21). In R19 and R21 to R23 the learned forecast is told when an epoch begins; R19
  and R23 also give the version that is not told.
- **Starting points in the literature.** Page migration with predictions (Indyk et al.: 1 + O(q) at error rate q,
  with an O(1/q) fallback), action predictions for any metrical task system (Antoniadis et al.), the
  bounded-distance trade-off of Christianson et al. (robustness O(1/ε) plus O(D/ε), where D grows with
  μ · n · diameter), ski rental with predictions (Purohit, Svitkina and Kumar) and prediction windows
  (Lin, Liu, Wierman and Andrew; Chen et al.).

**Step 5. Applications.**
- **KV-cache fit check (2026-12-03).** Eq. 1 needs the same traffic on every hop of the chain, ends that
  are pulled by where requests come from, and a move worth a moderate number of requests, so that a
  shift in demand that lasts a while repays it. Bytes per request for a 70B model of the Llama 3 family
  (80 layers, hidden size 8,192, 8 KV heads of dimension 128, 16-bit values: 16 KiB of activations and
  320 KiB of KV cache per token) with the averages of Mooncake's tool-and-agent trace as published at FAST
  2025 (8,596 input and 182 output tokens; 23,608 requests in one hour; prefix blocks of 512 tokens), counting 4
  bytes per token on the ends:

  | Mapping | Chain hop per request | Ends per request | A move | Verdict |
  |---|---|---|---|---|
  | Pipeline stages (n ≥ 2) | activations, about 144 MB | prompt and output, about 35 KB | a stage's weights, 35 GB for 4 stages | ends 4,096 times lighter than one chain hop: demand never moves the chain |
  | Prefill/decode (n = 2) | KV cache of the prompt, about 2.8 GB | about 35 KB | an instance with its weights | about 80,000 times: the same |
  | Shared prefix, requests routed to its KV (n = 1) | – | new tokens and output, about 10.5 KB | the prefix's KV, 2.0 GB for 12 blocks | a move is worth about 2 × 10⁵ requests, 8 hours of the whole trace |
  | Shared prefix, KV fetched by each request (n = 1) | – | the whole KV | the same | a request costs as much as a move (D = 1): copy on demand; a caching problem under memory limits, not migration |

  Neither the Azure nor the Mooncake trace records where requests come from in the network (Azure: times and
  lengths; Mooncake: times, lengths and prefix-block hashes), so how fast demand shifts in space cannot be read
  from them.
- **Consequence.** Inside one datacenter none of the four mappings gives a migration problem. The n-chain
  theory is kept for chains that conserve flow at moderate migration cost (stateful 5G and edge chains, stream
  pipelines, geo-distributed microservices) and, with weighted hops, for retrieval pipelines, whose moves are dear
  when the index is large (below). KV-cache replication and eviction under memory limits (n = 1, cf. Gao et al.) is
  a different problem.
- **Byte counts across sites (2026-12-18).** Two estimates for geo-distributed serving, on assumptions and without a
  trace:
  - A shared prefix's KV cache (2.0 GB, as above) at one of several sites: a move is worth about 2 × 10⁵
    requests, so within a 3-hour shift in demand it repays only for a prefix that serves about 18 requests per
    second or more, 2.7 times the whole tool-and-agent trace's rate. Across sites the cost of a request is mostly
    latency, so distance would be round-trip time and ρ a weight to choose.
  - A retrieval pipeline (retriever, reranker, model, filter) with a 100-token query, 20 retrieved
    passages of 200 tokens, the top 5 passed on and a 300-token answer, at 4 bytes per token: hops of
    about 16, 4.4 and 1.2 KB and user-facing ends of 0.4 and 1.2 KB. Together the ends (1.6 KB) outweigh the lightest
    hop (1.2 KB), so demand does pull on the chain, with a weight per hop. The retriever's index (10 million passages
    of 768 16-bit values, about 15 GB) over the 1.6 KB of both ends makes a move worth about 10⁷ requests,
    roughly 11 hours at 250 requests per second, not counting 140 GB of model weights, which every site would
    hold rather than move. R25 and R31 run this pipeline without the filter: n = 3, w = (0.4, 16, 4.4, 1.2).
- **Measured traffic (R27 to R29).** One chain that serves all the traffic of a city or of a wide-area backbone has no
  reason to move: the sum of many demands hardly shifts, and the best fixed placement is within 1% of the optimum's
  cost on average. What shifts is the *overflow*, the traffic above what a base deployment is provisioned for. One extra
  chain that serves it sees bursts at a few places that change.
  - Between edge sites 2–4 km apart (Milan) the best fixed placement for the overflow above the last day's 90th
    percentile is 10, 7 and 2% above the optimum at ρ = 0.03, 0.3 and 3 (all of this cost is detour). An online rule
    closes part of that gap when moves are cheap and none of it when they are dear (R27).
  - On the US backbone Abilene the best fixed placement is 8–43% above the optimum in the chain's detour and the lazy
    rule 4–17%; on the European GEANT 3–10% and 2–5% (R29, by level, means over the three prices of a move).
  - So moving pays for a stateful service chain that takes the overflow of a wide-area network with bursts like
    Abilene's, clearly with moves that cost no more than carrying an interval's mean volume Λ over the same distance
    (nρ ≤ 1 here); at nρ = 9 the lazy rule closes 0–25% of the gap on Abilene and none on GEANT.
  - Such cheap moves lie below the target nρ ≥ 2 of Step 1, so what can be guaranteed on every network is weak where
    moving pays most. With intervals of equal volume no deterministic rule gets below 3.2 at nρ = 0.9 and 23 at
    nρ = 0.09, and phase TOM's proven ratios at the best β are 12.2 and 52 (13.4 and 53.4 at the β = 1 of the runs).
    With R29's bursts they are 22–76 and above 150 (medians over the weeks), as κ uses the heaviest interval, 3 to
    15 times the mean one. (On one given network of small diameter even never moving has a constant ratio, Step 1.)
    What speaks for the rules there is what they cost in the runs, not the theorems.
  - The traffic is measured; the chain, its volumes and the price of a move are assumed.
- **Which KV cache should follow its users? (search of 2026-12-25 and 26)** Moving a cache costs at most what reading
  its history again costs, and it can be copied ahead while the old site still answers. So the question is rarely
  whether a move is affordable. It is whether distance matters to the service, and for how long. A move pays only if
  four conditions hold together:
  1. *Crossings:* the users' distance is crossed so often that the round trip is a large share of the response time.
  2. *Exclusive state:* the cache is read and extended at every step, so copies at several sites do not help.
  3. *One copy,* by nature or because a second one costs too much.
  4. *A lasting shift:* the users' place changes, and stays changed for longer than a move takes to pay back.

  | Setting | Fails at | Why |
  |---|---|---|
  | Chat or coding agent, one user | 1, 4 | one round trip per streamed answer or model call, and the user stays in one place (half of the coding sessions in arXiv 2608.00101 last under 4 minutes) |
  | A prefix shared by many requests whose origins follow the sun | 1, 2, 3 | it is only read: a copy at each of 15 sites cuts the mean round trip of a whole chat log from 95–105 ms to 2, while one copy that is at the best site of every hour, moved for free in hindsight, leaves 80–91 (R36) |
  | Stages, or prefill and decode, in one datacenter | 1, 4 | the byte counts above |
  | One model split by layers over the wide area, its first and last layers at the user | 4 | a true chain, and the network is 64% of a step over an 80 ms path (arXiv 2602.16760). But the user stays in one place, the next session can open on a better chain, and sampling next to the last stage takes the user out of the loop, which saves more than a move |
  | The answer to a phone that changes cells | 1 | the next cell is one backhaul hop away, milliseconds; a prepared move interrupts for 0.15 to 0.3 s (arXiv 2608.16477), and the radio network decides when and where |
  | Sessions held by satellites | 1 | the motion is real but known in advance, and about 5 ms per turn are at stake (from the constants of arXiv 2611.40049) |
  | **One live session that several people on different continents share** | – | below |

- **The case: one live session that a few people on different continents share.** A model generates picture or speech
  step by step and answers everyone present: a generated game world, or a speech model that listens to a group and
  talks with it. Its attention cache exists once. Every person's action or voice enters the next step, so everyone's
  distance counts, and people come and go by their own clocks.
  - *Systems.* The one public system we found in which several people share one model's cache is MIRA (arXiv 2607.05352,
    demo at mira-wm.com): 5 billion parameters, four players, one accelerator, 20 frames a second. Such a cache holds
    0.2 to 0.8 GB for MIRA's window of two seconds (computed from the paper's tables), 1.7 GB for a one-player world
    model, of which 71–78% change at every step (WorldMove, arXiv 2607.10389), and 3.5 to 10 GB after 20 minutes of
    speech (DuplexKV, arXiv 2612.29415).
  - *Practice.* Such sessions open next to the first person and stay there. Cloudflare's Durable Objects are created
    near the first request and do not move afterwards (documentation of June 2026). Microsoft's Switchboard places a
    call by its first participant and corrects the choice at most once, within minutes (SIGCOMM 2023). Live accelerator
    sessions are moved in production, 9,927 on one day in one service, but for load, maintenance and failures, not
    for distance (DHSched, arXiv 2609.26363).
  - *Spread groups exist.* 30% of the meetings in Microsoft 365 span several time zones (Work Trend Index, June 2025;
    neighbouring zones count); 11 of the 48 software projects of R37 have at most 60% of their working time in one
    part of the world.
  - *The chain is one block.* Mixer, model stages and decoder sit in one region, as spreading them over regions would
    add a crossing to every step. So n = 1, and the classical problem behind the case is page migration.
- **Two costs of that session, two kinds of guarantee.**
  - *Network load,* traffic times distance, is Eq. 1 with n = 1 and half of the users' traffic at each end; a move costs
    the size of the state times the distance. What is proven for TOM applies as it stands: no deterministic rule can
    guarantee less than 3 (Theorem 1), and phase TOM guarantees 5.83 when a decision covers little traffic compared
    with a move (Theorem 2).
  - *Delay.* A pause, or a second accelerator while the model loads, costs the same however far the state moves. So
    the constants of Theorems 2, 4 and 5 do not apply. `vnfstroll/live.py` proves for chains of any length: (A) the
    lazy rule costs at most 2R − 1 times the optimum and never moving at most R times, if in every step the worst
    placement costs at most R times the best; (B) with a constant price, phases that count losses have a ratio that
    is logarithmic in the spread of the distances, within one busy period (for n = 1 the bound known for server
    migration); (C) a *spending limit*: a rule that follows another one only while its own cost stays within
    (1 + ε) times that of a third, plus an allowance, never costs more than that.
  - *The rule that comes out* is a **plan with a spending limit**. Before every step it computes the optimum of a
    one-day forecast and makes its first move. The forecast knows last week's log and who is present: how much longer
    people stay who have stayed as long, and who usually comes at this hour. It also chooses where a session opens. The
    limit keeps the cost within 5% of today's practice plus a fixed allowance, however wrong the forecast is.
- **What R36 to R39 show** (Section 5.9).
  - *Moves that cost next to nothing* (the cache is copied ahead to a ready accelerator, a pause of 3 s): in the
    simulated groups a person's mean round trip falls by 13 to 49 ms against today's practice, except where nearly
    everybody lives in one place (0 to 27). Part of that needs no move, only a better place to open: moving itself
    brings 14 to 35 ms for strangers, 4 to 30 for friends with up to 75% in one home, 0 to 5 with 90%. In the 11
    measured projects that are spread over the world it falls from 21 to 12 ms, in the 37 others from 7 to 4. Any
    rule that follows the users does this; the lazy rule is within 1 ms of the plan.
  - *Dear moves* (five minutes without an answer, or half an hour of a second accelerator): simple rules turn a gain
    into a loss, the lazy rule in 11 and 18 of the 21 scenarios. The plan keeps a third of what is possible at five
    minutes and nothing at half an hour, and is never far from the best rule: at most 1 ms in any scenario at any
    price, 5 with the spending limit.
  - *Network load,* with a state as large as 22 minutes of one user's stream (1.65 GB at 10 Mbit/s): 23–37% less than
    staying at the first user's site in the simulated groups and 54% less for the spread projects; against the best
    single site, known only in hindsight, 3–27% and 38% less. With a state worth days of traffic, as for speech, nobody
    should move it for the sake of the load.
  - *A prototype* (R38) moves a real cache between processes with measured delays between them: the answers after a copy
    are the same to the bit, copying ahead stops the session for 0.05 s whatever the size of the cache, and over
    twelve hours of the busiest project the time per request is the round trip plus the computing, within 0.3 ms.
- **Objections, and what is left of the case.**

  | Objection | Answer |
  |---|---|
  | Choose the right site at the start and never move. | Opening where a forecast says closes a third of the gap between today's practice and the optimum in the simulated groups and none of it in the measured projects; correcting the first choice once, after five minutes, closes 2% and none. Moving closes nearly all of the rest if moves are cheap. |
  | Keep a copy at every site. | Every step writes the cache, so the copies would have to agree at every step, which takes the round trip that they should save. |
  | Rebuild the cache instead of moving it. | Possible where the window is short (MIRA's two seconds are under 1 MB of encoded frames). That is a cheap move, the case in which moving pays most. A rebuilt cache differs in the last bits (R38). |
  | Keep the shared state small and render each person's picture next to them. | The strongest objection. Odyssey's Agora-2 and research systems (Khora, WorldCast) do so, and then no shared cache has to follow anyone. The case stands only for a model that generates one joint world or voice. |
  | Predict the input to hide the delay. | It works for a user's own input (920 to 452 ms in arXiv 2612.38546) and lowers what a millisecond is worth. |
  | Move only in natural breaks. | True where there are any: with a free move every 15 minutes, moving only then is within 4 ms of the optimum on average. The method then chooses the site at each break. |
  | Accelerators cost more in some regions than distance matters. | With the full gaps of on-demand prices the limited plan saves 7 to 8 ms over the best rule that never moves, with equal prices 8 to 20 (two scenarios). |
  | The gain is small. | In delay, yes: 10 to 30 ms are one to three points of 100 in experience, if 100 ms cost 11% as measured in one game (Xu et al. 2022). In network load it is not. |

- **What is not shown.** There is no public log of such sessions: R36 draws its users from a chat log's hours and
  countries, R37 takes them from commits. We found no system that moves a live session's cache between regions because
  its users moved, and none in which people join a running joint world. Public world models end a session after one
  to five minutes today (WorldMove). Delay is priced by a straight line through measurements up to 100 ms. Cloud
  customers pay for traffic between regions by the byte, not by distance, so the load measure matters to those who run
  the network. The case is a plausible use with one public demo, not today's practice.

**Work items so far**

| | Item | Outcome | Where |
|---|---|---|---|
| 1 | Timing model and decision interval; KV-cache fit check | model (a), nρ ≥ 2 per interval; no in-datacenter mapping fits | Steps 1 and 5, R16 |
| 2 | Is the chain one heavy page? | yes up to constant factors; the page misses the chain's shape and orientation | Step 2, R14, R15 |
| 3 | Exact offline optimum for n = 5 on k = 8 | solved by pruning | Step 3.1, R17, R24 |
| 4 | An online rule with a proven ratio, and a lower bound | phase TOM at its best β: 8.12 for short intervals, 9.9 at nρ = 2 (at β = 1: 9 and 11); no deterministic rule can guarantee less than 3 on all networks | Theorems 1 and 2, R18, R20 |
| 5 | Forecasts and a network where the optimum moves often | Theorem 3; the learned forecast helps on the fat-tree, ties with the lazy rule on the grid and is ahead of it on the WAN if it may re-plan inside an epoch | Step 4, R19, R21–R23 |
| 6 | Weighted hops; unit links; 5G/edge traffic | Theorems 1–3 with weights; Theorem 1's bound is approached on long unit-link paths for nρ ≤ 1 (computed, not proven); one chain in one city gains little | R25–R27 |
| 7 | Wide-area traffic | overflow traffic moves enough to repay cheap moves on both backbones, with a larger gain on Abilene than on GEANT | R28, R29 |
| 8 | Tighter constants, heavy interiors, light hops | Theorem 2's present constants, Theorems 4 and 5 | R30, R31, R35 |
| 9 | Worst cases | the lazy rule has no constant ratio; phase TOM's lies between 5 and 9 at β = 1, for n ≥ 2 and short intervals | R30, R32–R34 |
| 10 | Audit (2026-12-23) | statements, code, tests and numbers of this file re-checked | all |
| 11 | A KV cache that should follow its users | one live session shared by a few people on different continents; Theorem 2 covers its network load, statements (A) to (C) its delay; plausible, not today's practice | Step 5, R36–R39 |

**Open questions**
- The best deterministic ratio on graphs of unit links. Against traffic at the ends of a path it approaches
  max(3, 1 + 2/(nρ)) for nρ ≤ 1 and 2 + 1/(nρ) above (R26; computed values up to 64 nodes, no proof of the
  limits). Does another adversary force 3 for nρ > 1 and n ≥ 2? For one function the two ends of a single link do.
  With four traffic points on a cycle the value for n = 2 is 2.45 at nρ = 2 and 16 nodes, and still rising. Can
  randomized rules beat deterministic ones for n ≥ 2 and short intervals?
- Phase TOM's true ratio for n ≥ 2 and short intervals: between 5 and 9 at β = 1, and between 4.84 and 8.12 at
  β = 1.28, where Theorem 2's bound is least (Step 3.2; the exact games of R30 and R33 reach 4.37 at β = 1). Since
  phase TOM cannot do better than 4.65 for any β, a constant below that needs another rule. The work function
  algorithm (after every interval move to the placement y with the least W(y) + cost of moving to y, W(y) the least
  cost of serving all intervals so far and ending at y) does better in some of R33's games and worse in others, and
  has no proven constant for chains here.
- Three or more light hops around heavy groups when an inner one is much heavier than the lightest, as in
  (1, 16, ε³, 16, ε², 16, ε, 16, 1): Proposition 5k covers two cuts and, for three or more, only inner cuts about as
  light as the lightest hop (a light hop at least as heavy as the cuts on both sides of it can stay uncut).
- Ends that are heavy against all the hops together. For two functions Theorem 2 has a constant when the ends, and
  the moving costs, are of similar size (14.2 for (1, ε, 1)). One heavy end is covered by Theorem 5 if the hop next
  to it is about as light as the lightest weight, the function at that end is not much cheaper to move than the
  others, and the other end meets the theorem's conditions: cut at that hop, with a table that keeps this function
  in place (`split_table` builds it only if the function costs at least as much to move as all the others together,
  at the exit strictly more). Open in general: any other heavy end; two of them, as in (1, ε, ε, 1); and a light hop
  between a lighter end and a heavier one, as in (ε², ε, 1, 1).
- A guard margin γ that adapts to the costs seen, with a proof.
- Live sessions (Step 5): a log of where the participants of real shared sessions are; the best ratio when the price of
  a move depends on who is present and not on the distance; a rule with a guarantee against the optimum that also
  keeps the plan's savings when moves are dear.
- Link capacities. Eq. 1 assumes enough bandwidth, while on the fat-tree with spread traffic the optimal chain's
  busiest link carries 1.13 Λ (R9, k = 8, n = 3 to 9). Which of the guarantees survive when links are limited?

## 4. Literature

Searches of 2026-11-20/21, refreshed on 2026-12-05 and 2026-12-24: several hundred papers screened, about 20
core papers read in full, every record below checked against its publisher's entry in the last pass. The search for a
KV-cache setting (2026-12-25 and 26) added the items marked "live sessions"; of those papers the relevant parts were
read, not always the whole.

**In short.** Moving one object to follow changing demand (page migration) is well understood. Moving several
independent objects is studied. We found no paper that moves a chain of functions which must stay close together
on distinct nodes, with a competitive ratio for the moves. Forecast-aided versions exist for one object or in
generic form. LLM-serving systems move KV caches constantly; we found none that uses this theory to decide when
and where.

**One object: page migration.**
- Black and Sleator (1989): no deterministic algorithm is better than 3-competitive; 3 is achieved on trees.
- Awerbuch, Bartal and Fiat (STOC 1993): deterministic Move-To-Min, 7-competitive.
- Westbrook (SIAM J. Comput. 1994): randomized 3 (adaptive adversary) and 2.618 (oblivious, large pages).
- Chrobak, Larmore, Reingold and Westbrook (J. Algorithms 1997): work functions for page migration, and the
  first lower bound above 3 (85/27).
- Bartal, Charikar and Indyk (SODA 1997, TCS 2001): page migration as a D-relaxed task system; a c-competitive
  algorithm for a metrical task system gives a 9c²-competitive one for its relaxed version; Move-To-Local-Min,
  4.086; k-page migration O(k²) deterministic, lower bound 2k + 1, attained on uniform networks, and
  (2k + 1)(1 + 1/D) on discrete trees, D the page size. Phase TOM with moves weighed is, for one page,
  Move-To-Local-Min with the move at its full weight; theirs weighs it by 0.65, with phases of 1.84 page sizes.
  Their proof for algorithms with fixed phases is also where phase TOM's lower bound comes from (Step 3.2).
- Bienkowski, Byrka and Mucha (TALG 2019): deterministic 4-competitive, the best known.
- Matsubayashi (Algorithmica 2020): no deterministic algorithm is (3 + o(1))-competitive.
- Variants: dynamic networks (Bienkowski et al. 2009), migration cost set by the path's bandwidth (Schneider and
  Schmid, INFOCOM 2013), a mobile server with limited speed (Feldkord and Meyer auf der Heide, TOPC 2019);
  survey: Bienkowski 2012.
- Copies allowed (page replication, file allocation): Black and Sleator (1989); Bartal, Fiat and Rabani (STOC
  1992); Awerbuch, Bartal and Fiat (STOC 1993).
- Service migration: Bienkowski et al. (ToN 2014), O(log m) on m nodes in a simplified wide-area model; Schneider and
  Schmid settle that model's ratio at Θ(log m / log log m). Tziritas et al. (TCC 2020): one service on a tree of
  datacenters; per-neighbour traffic counters, move one hop when the saving reaches twice the migration cost,
  reset the counters at 3.5 times the migration cost; 3.8-competitive under an assumed overhead before a
  migration completes (one tenth of its cost); lower bound 3; O(log |V|) on general graphs through tree
  embedding. Evaluated in NS2 against a static offline placement and Bienkowski et al.'s MIG, not against the dynamic
  optimum.

**Several objects.**
- k mobile servers, each request served by the nearest (Feldkord et al., TOCS 2021): a bounded ratio only with
  locality of requests and extra speed; polynomial in k.
- Online clustering with movement cost (Coester, Huang and Mitzenmacher, arXiv 2610.22824, SODA 2027): a
  randomized O(k)-competitive algorithm on any metric against an adaptive online adversary, optimal up to a
  constant, by reduction to k-server.
- Mobile facility location (Ghodselahi and Kuhn, TOCS 2023; Feldkord and Meyer auf der Heide, SPAA 2018); offline
  reallocation on the line is polynomial (Fotakis et al., IJCAI 2019).
- None couples the objects through the length of a chain or a distinct-node rule.

**Generic framework and continuous analogues.** Each chain placement is one state of a metrical task system
(Borodin, Linial and Saks, JACM 1992). On N states the deterministic ratio is 2N − 1; randomized O(log² N)
(Bubeck et al., SODA 2019; Coester and Lee, COLT 2019). With N ≈ mⁿ placements on m nodes this is O(n² log² m), but
computing it over all placements is impractical and ignores the chain. In continuous spaces, smoothed online
convex optimization (Lin, Wierman, Andrew and Thereska, INFOCOM 2011 and ToN 2013; Chen et al., SIGMETRICS 2015;
Goel and Wierman, AISTATS 2019) studies convex hitting costs plus switching costs. Chain migration adds distinct
nodes and shortest-path hops, which are not convex; whether randomized rules beat deterministic ones for
n ≥ 2 and short intervals is open.

**Predictions.**
- Page migration with ML advice (Indyk, Mallmann-Trenn, Mitrović and Rubinfeld, AISTATS 2022): follow the offline
  optimum of the predicted sequence; (1 + ε)(1 + O(q)) at error rate q when errors are spread out; fallback O(1/q)
  on any input.
- Any metrical task system with action predictions (Antoniadis et al., TALG 2023): 9 · min{α, 1 + 4η/OFF}, α the
  ratio of a given rule without predictions, η the distance between predicted and offline states, OFF the offline
  cost; combining several predictors (Antoniadis et al., ICML 2023). The exact one-epoch solver run on forecast
  traffic is an action prediction in this sense.
- Christianson, Shen and Wierman (AISTATS 2023): (1 + ε)-consistency forces 2^Ω(1/ε) robustness in general; with a
  bounded distance D between advice and robust algorithm, O(1/ε) robustness plus O(D/ε); k-server O(k/ε).
- Ski rental with predictions (Purohit, Svitkina and Kumar, NeurIPS 2018): the rent-or-buy decision that a move
  poses when it is unknown how long a shift in demand will last.
- Prediction windows with switching costs: averaging fixed horizon control (Lin, Liu, Wierman and Andrew, IGCC 2012;
  with noisy predictions, Chen, Agarwal, Wierman, Barman and Andrew, SIGMETRICS 2015).
- An expert as a safety net: a learned policy kept at every step within a chosen factor of an expert's cost, for online
  optimization with memory costs (Li, Yang and Ren, INFOCOM 2023, arXiv 2305.00677). Statement (C) of
  `vnfstroll/live.py` does this for placements with priced moves and an additive allowance.
- Related: convex body and function chasing with advice (Christianson, Handina and Wierman, COLT 2022), smoothed
  online optimization with unreliable predictions (Rutten et al., POMACS 2023), rent-or-buy with experts
  (Gollapudi and Panigrahi, ICML 2019), caching with predictions (Lykouris and Vassilvitskii, ICML 2018).

**VNF and service migration with guarantees.** Online scaling of one chain, e/(e − 1) (Wang et al., CLOUD 2016); lazy
migration of whole services across clouds (Zhang et al., JSAC 2013) and of single VNFs (Zhang, Liu and Zeng, ToN
2021); geo-distributed chains by regularization and rounding (Jia et al., ToN 2018); online convex optimization with
switching and ramp limits (Shi, Lin and Fahmy, ToN 2021); placement with a forecast window, O(1) (Wang et al., TPDS
2017); co-locating communicating VMs as dynamic balanced graph partitioning (Avin et al., SIAM J. Discrete Math. 2020;
Pacut, Parham and Schmid, INFOCOM 2021); service migration that follows a moving user, as a Markov decision process
(Wang et al., ToN 2019); placement of middleboxes that change the traffic volume (Ma et al., INFOCOM 2017 and TNSM
2017). Without a competitive ratio for the moves: Eramo et al. (ToN 2017), Cohen et al. (ToN 2023). None treats one
ordered chain with traffic-weighted path cost and a competitive ratio for its moves.

**KV cache in LLM serving.**
- Systems that move KV state: Splitwise (ISCA 2024) and DistServe (OSDI 2024) hand it from prefill to decode; Llumnix
  (OSDI 2024) migrates running requests live (20–30 ms downtime, about constant in sequence length; recomputing 8k
  tokens of LLaMA-30B takes 3.5 s); Mooncake (FAST 2025) and LMCache (2025) pool it across a cluster; Preble (ICLR 2025)
  routes by cached prefix; Helix (ASPLOS 2025) places models on heterogeneous GPUs by max-flow; PipeLive (2026) moves
  pipeline stages and their KV cache live with under 10 ms overhead and leaves when and where to reconfigure open.
- Theory: online batch scheduling under KV memory, no deterministic ratio below Ω(√r) for r requests
  (Jaillet et al. 2025) and, since 2026, linear in r (D'Ambrosio, arXiv 2608.16944); GPU count with migration, 4/3
  (Mell, INFOCOM 2025); eviction plus routing (Wu, Silwal and Zhang, ICLR 2026); one-shot prefix placement,
  1/2-approximation (PrefixPlace 2026).
- Gao et al. (INFOCOM 2025): the only one we found with a competitive ratio for placing prefix KV caches on instances
  and routing requests to them over time. Per-slot routing and host-memory placement on 8 instances; migration is a
  fetch from local disk, with no network distance. Method: entropy regularization, an LP relaxation and dependent
  rounding; the ratio is CR₁ · CR₂ with CR₁ = 1 + (1 + ε) ln(1 + 1/ε) and CR₂ depending on the spread of prefix lengths
  and the cost units, so it is not a constant. Compared with round-robin and cache-affinity routing.
- Near neighbours: reassigning GPUs between experts of a mixture-of-experts model as an online problem (Huang, Lou
  and Xiao, arXiv 2607.17880; D'Ambrosio, arXiv 2608.16947), without network distance; one-shot migration of KV
  caches between edge servers (EdgeFlow, arXiv 2610.22172); KV transfer when a phone changes cell (Pallas, arXiv
  2608.16477; arXiv 2603.28018 and 2612.33777); model replicas on leases that can be recalled
  (Sublet, arXiv 2612.32187); blocks of one model on servers across the Internet
  (Sun, He, Ji and Parag, arXiv 2512.21884).
- Live sessions, world models: MIRA (arXiv 2607.05352), one model for four players; WorldMove (arXiv 2607.10389), moves
  the cache of a running one-player world between accelerators of one node, bit for bit, and says when a move is in
  time, not when it is worth making; WorldKV (arXiv 2605.22718), a persistent memory of 3.4 GB per chunk; shared
  worlds with a small explicit state and one renderer per person: Khora, MASS, WorldCast (arXiv 2610.12412) and
  Odyssey's Agora-2; hiding delay by predicted input (arXiv 2612.38546; Reflex, arXiv 2612.05223).
- Live sessions, speech and avatars: DuplexKV (arXiv 2612.29415), the growth of a speech session's cache; TurboServe
  (arXiv 2606.19271) and DHSched (arXiv 2609.26363), moves between accelerators for load, price, maintenance and
  failures.
- Live sessions, placement by participants: Switchboard for conference calls (Bothra et al., SIGCOMM 2023); game servers
  whose players' centre moves over the day (Feng and Feng, NetGames 2003); Akkio, small data shards that follow their
  accesses between datacenters (Annamalai et al., OSDI 2018).
- We found no paper that applies page migration or metrical task systems to the placement of KV caches or pipeline
  stages, and no worst-case guarantee for moving one exclusive cache because its users moved.
- Public request traces: the Azure LLM inference traces (released with Splitwise), BurstGPT (2024), and the Mooncake
  trace, which records hashes of shared prefix blocks.

## 5. Results

**How to read the numbers.** Every optimum is exact, and a run's offline optimum is re-costed from the list of links
by an independent checker (`checker.py`), except in the games and adversarial sequences of Section 5.6. Unless
stated otherwise a number is % above the exact offline optimum, the mean over the runs with the worst run in
parentheses. Runs that differ only in ρ, s or the chain's profile share their traffic, so each entry names its
number of independent traffic traces; it is small, and a difference of a point or two between rules means little. An
online rule sees an interval's traffic only after choosing the placement for it, and starts where the optimum
starts: at the best placement for the mean traffic on the fat-tree (the mean over the eight positions of the busy
pod, not over the run), for the first epoch or interval elsewhere. That start flatters never moving on the fat-tree.
The *best fixed placement in hindsight* is the single placement that serves the whole run at the least cost, the
move to it from that start included. Experiment Rk is run by `.venv/bin/python -m experiments.NAME`, NAME given with
each entry; its full tables go to `results/`. R1 to R2c, R15 and R16 are closed forms and proofs, checked in
`tests/` (`test_exact.py`, `test_theory.py`, `test_reduction.py`).

**In short**
1. One epoch is solved exactly at the sizes used here (in general it is NP-hard), on fat-trees with k ≥ 8 and n ≤ 22
   by a formula. The offline optimum over many epochs is computed exactly for n ≤ 3 (all placements) and n = 5
   (pruned). So every online rule is measured against the true optimum.
2. With decision intervals short enough (nρ ≥ 2 even in the heaviest interval), phase TOM costs at most 9.9 times
   the optimum plus a constant at its best phase length (β = 1.22 at nρ = 2), and 11 times plus a constant at the β = 1
   of the runs, on every network and for every n. A guarantee for every network cannot be below 3 for any
   deterministic rule, nor below 4.65 for phase TOM, and with longer intervals it must grow like 1/(nρ). A given
   network can be easier: on a fat-tree a chain of three that stays between two core switches is always within twice
   the optimum (Step 3.2).
3. Where moving pays, the lazy rule or phase TOM with moves weighed usually has the lowest mean cost of the rules
   without a forecast, but neither has item 2's guarantee. With moves weighed the proven ratio at nρ = 2 is 19.8
   (26 at β = 1); the lazy rule has no constant one, as an adversary can push it towards nρ. Guarded by phase TOM it
   has one, at most 2.67 times phase TOM's (Step 4); the guard cost next to nothing on average and rarely had to
   act.
4. How much moving is worth depends on the network and on ρ. On the fat-tree with R11's traffic, starting at the
   best placement for the mean traffic, no rule can save more than 7.5% over never moving. On the grid and the WAN
   cheap moves save much more; when a move is dear there (ρ = 3 per epoch) the best fixed placement in hindsight
   beats every online rule on average, except on R35's retrieval chain: with a light hop of 0.1 or less the split
   lift is ahead of it and, with one decision per epoch, TOM on the last interval by more. On the overflow of the
   backbone Abilene the lazy rule and moves weighed are ahead of that placement on average even at ρ = 3 per
   interval, though in only about half of the runs (R29).
5. An exact forecast gives the optimum. On the synthetic networks a learned one is the best rule on the fat-tree,
   level with the lazy rule on the grid and, if it may re-plan inside an epoch, the best on average on the WAN. It
   was not run on measured traffic; for the overflow there, repeating yesterday or last week, guarded or not, is on
   average behind the best rule without a forecast (R27, R29).
6. Hops of unequal volume: the exact solvers carry over; guarantees depend on the profile. Phase TOM's grows with
   how much heavier the hops are than the ends (166 instead of 8.1 on a retrieval pipeline, short intervals). On
   unit links the page lift avoids that for a heavy interior and the split lift for one light hop, under the
   conditions of Theorems 4 and 5; some profiles are open. In the runs no single rule is best: the split lift wins
   only where a light hop separates an expensive function, moves are dear and decisions frequent.
7. Measured traffic: one chain for all the traffic of a city or a backbone has no reason to move. One that takes the
   overflow above a level set from earlier traffic does, mostly if moves are cheap: a little in the city, more on
   the European backbone GEANT, most on the US backbone Abilene. Moves that cheap (nρ < 1) are outside item 2's
   range, so the proven ratios are weak there (Step 5). The chain, its volumes and the price of a move are assumed.
8. A live model session that a few people on different continents share has a KV cache worth moving. In delay, moving
   pays if a move takes seconds, and then every rule that follows the users will do; if it takes minutes only a plan
   from last week's log gains, and little. In network load, item 2's guarantee holds, and the plan needs a quarter to a
   half less than the first user's site. For chat, shared prefixes and split models moving does not pay (Step 5).

### 5.1 One epoch

- **R1, TOP-1.** On a fat-tree with k ≥ 8 and for n ≤ 2k − 1 the optimum depends only on n and on whether the two
  hosts share a rack, a pod or neither, and equals a counting and parity bound (`closed_form.top1_closed_form`).
  k = 4 and 6 have exceptions.
- **R2, TOP with spread traffic.** If no pod sources or receives more than half of the traffic, the optimum is
  Λ(n + 5) for odd n, from core to core (every core is 3 hops from every host), and Λ(n + 6 − 2 f_max) for even n,
  f_max the largest share that one pod sources or receives (`closed_form.top_spread_cost`, up to n = 38 at k = 8).
- **R2b, any traffic.** The optimum is min over end switches u ≠ v of A(u) + B(v) + Λ·L, L = max(n − 1, c(u, v))
  raised to the parity of c(u, v) (`closed_form.top_formula`), for k ≥ 8 and n ≤ 22: checked for every pair of
  switches at k = 8, which every larger fat-tree contains with the same distances. Taken alone, A is least at a core
  switch unless one pod sources more than half of the traffic; for even n the optimal chain can still have one end
  at an aggregation switch (R2).
- **R2c, compactness.** If every node may hold a function, some optimal chain has its ends joined by a shortest path
  of at most n − 1 hops, whatever the traffic and the link lengths: A is Λ-Lipschitz, so if every shortest path
  between them is longer, the last n nodes of one form a chain that costs no more. It is enough that every node on a
  shortest path between two candidates is a candidate, as on a fat-tree. Checked against every chain on 252
  unit-link and 264 weighted instances (`.venv/bin/python -m pytest tests/test_theory.py -k within_n_minus_1_hops`).
- **R6, solver times** (archived measurement): at most 6 ms per chain up to k = 32 on unit links; 6–420 ms by branch and
  bound (`exact/chain_bnb.py`) on weighted links at k ≤ 16, with up to 13 VNFs.
- **R3, one change of traffic** (`r3_tom`; k = 8, n = 3, 4, 5, 7 and 8, μ = 10⁴ and 10⁵, 5 workloads). Under the
  paper's diurnal model the traffic stays spread over the pods, and re-optimizing from 10:00 to 16:00 saves nothing
  for odd n and at most 0.94% for even n; over a day at most 0.16% (3 workloads, n = 7 and 8). When a busy pod that
  sources 60% or 80% of the traffic moves to another pod, migration saves 10–27% for odd n and 5.5–14.5% for even n.

### 5.2 Many epochs, all traffic known

R11's traffic, used throughout for the fat-tree: 1000 VM pairs at k = 8, 48 epochs, a busy pod that sources 70% of
the traffic. In every epoch the next pod is busy (cyclic) or a random one (random), or the busy pod changes with
probability 0.1 (sticky); the same 5 workloads (VM pairs and their rates) under each process. With the paper's μ, ρ
≈ 0.001–0.01: moves are nearly free.

- **R13, the exact optimum for n = 3** (`r13_offline`). A dynamic program over all 492,960 placements, a few seconds per
  run. Means, with s decisions per epoch; the last four columns do not know the coming traffic:

  | busy pod | ρ | never move | TOM, traffic known | TOM on the last interval, s = 1 | s = 16 | lazy, s = 1 | s = 16 |
  |---|---|---|---|---|---|---|---|
  | cyclic | 0.002 | 7.5 | 0.0 | 31.3 | 2.0 | 31.4 | 2.0 |
  | cyclic | 0.02 | 5.5 | 0.0 | 30.7 | 5.5 | 31.4 | 4.6 |
  | cyclic | 0.1 | 0.0 | 2.5 | 29.3 | 0.0 | 34.5 | 20.1 |
  | cyclic | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 39.0 | 31.9 |
  | random | 0.002 | 7.5 | 0.0 | 27.0 | 1.7 | 27.1 | 1.8 |
  | random | 0.02 | 5.8 | 0.0 | 26.5 | 5.8 | 27.2 | 4.0 |
  | random | 0.1 | 0.2 | 1.3 | 23.2 | 0.2 | 29.0 | 16.9 |
  | random | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 34.2 | 27.7 |
  | sticky | 0.002 | 7.7 | 0.0 | 2.3 | 0.1 | 2.3 | 0.1 |
  | sticky | 0.02 | 7.6 | 0.0 | 2.3 | 7.6 | 2.3 | 0.4 |
  | sticky | 0.1 | 6.8 | 6.1 | 6.6 | 6.8 | 2.5 | 1.5 |
  | sticky | 0.3 | 5.2 | 5.2 | 5.2 | 5.2 | 4.5 | 3.6 |
  | sticky | 1 | 1.7 | 1.7 | 1.7 | 1.7 | 8.1 | 7.5 |

  - Never moving is at most 8.1% above the optimum: that is all a policy can lose by never moving here.
  - Seeing the traffic first is optimal while moves are cheap (ρ ≤ 0.02). At ρ = 0.1 it is up to 7.2% above, because
    Eq. 8 weighs a move against one epoch of savings.
  - Reacting to the last epoch costs up to 31.6% when the pod changes every epoch, more than never moving. Most of
    that is the price of deciding once per epoch: with 16 decisions it is at most 2.0% at ρ = 0.002. But TOM on the last
    interval stops moving once an interval no longer repays a move (ρ = 0.02 with s = 16).
  - The lazy rule gains where the pod stays (sticky, ρ ≤ 0.3) and is 17–39% above the optimum for ρ from 0.1 to 1
    where it does not. These figures depend on which of the fat-tree's equally good placements it moves to: R18 and
    R20 use another implementation on the same runs and give 13.5 and 10.8 where this table says 20.1 and 16.9
    (ρ = 0.1, s = 16), and 11–38% instead of 17–39%.
  - Cheap moves, one decision per epoch (ρ ≤ 0.02, s = 1): knowing only the odds of the next pod does not help. TOM for
    the *expected* traffic of the coming epoch (`TOM, forecast` in `results/`) is no better than never moving on the
    random pod (7.5 and 5.8%) and than TOM on the last epoch on the sticky one (2.3%). On the cyclic pod, where that
    forecast is exact, it is within 0.2% of the optimum.
- **R17, the same for n = 5** (`r13_offline --n 5`), solved by the pruned program of Step 3.1. It equals the dense
  program on random small instances and at n = 3 (`tests/test_pruned.py`). The picture holds, with smaller gaps for
  most rules: never moving is at most 6.4% above the optimum, since the ends are a smaller part of a longer chain.
  The main exception is the lazy rule at ρ = 0.1: with 16 decisions it is 31.0 and 24.6% above on the cyclic and the
  random pod (20.1 and 16.9% at n = 3). **R24** (`r24_diagnostics`) looks inside six of these runs: the bound is
  within 0.04% of the optimum and leaves at most 1,219 of the 2.88 × 10⁹ chains per epoch.
- **R11, references that need no exact optimum** (`r11_migration`; compared with the optimum in R13 and R17). The
  best sequence over nine placements (the optimum for the mean traffic and for each busy pod) is within 1.6% of the
  optimum, 0.2% on average. The bound that re-places the chain in every epoch for free is up to 7.5% below the
  optimum: too loose to judge a policy. The paper's Algo. 5, which sees the epoch's traffic, is within 0.9% of the
  optimum at ρ ≤ 0.02 (1.2% for n = 5).

### 5.3 The chain as one heavy page

- **R14, the reduction of Step 2** (`r14_heavy_page`; its inequalities on 72 random instances in
  `tests/test_reduction.py`). Every run:

  | network | traces | n | OPT above max(P, L) | OPT against P + L | lifted page optimum above OPT |
  |---|---|---|---|---|---|
  | fat-tree, R11's traffic | 9 (3 workloads) | 3 | 33–38% | 0–2% above | 18–33% |
  | 8 × 8 grid | 10 | 2 | 3–10% | 4–12% below | 3–31% |
  | 8 × 8 grid | 10 | 3 | 6–29% | 4–19% below | 20–61% |

  The grid's traffic, used throughout below: 40 VM pairs, about four in five of them from near a source hotspot to
  near a destination hotspot, both of which drift or jump; the rest are uniform. Moves are at most 11.5% of the
  optimum's cost in these runs, so they test the serving side of the reduction more than its moving side.
- **R15, one function on a fat-tree.** The properties behind Step 3.2's three-level tree hold for every switch and group
  at k = 4, 6 and 8 (`tests/test_reduction.py`).
- **R16, see-then-decide.** Per-interval exact TOM never leaves the wrong one of two groups once nρ > 2 and pays
  (2d + n − 1)/n times the optimum as the horizon grows, n ≥ 2 (`tests/test_reduction.py`).

### 5.4 Online rules, hops of equal volume

- **Against Theorem 1's adversary** (R18, R20): cost over the optimum, the worst of n = 1–4 at d = 1000. A run of 400
  intervals can end just below the bound, which holds in the limit.

  | nρ per interval | 0.25 | 1 | 2 | 8 |
  |---|---|---|---|---|
  | no deterministic rule beats (Theorem 1) | 9.00 | 3.00 | 3.00 | 3.00 |
  | phase TOM, also with moves weighed; ShapePhase; page lift | 9.00 | 3.00 | 3.00 | 2.98 |
  | phase TOM with β = 4 | 9.00 | 8.99 | 8.98 | 8.62 |
  | lazy | 9.00 | 3.00 | 4.00 | 3.98 |
  | NOM; lazy with tolerance 2 | 9.00 | 4.98 | 3.97 | 3.19 |
  | lazy with tolerance 4 | 9.00 | 6.92 | 5.96 | 5.11 |
  | TOM on the last interval | 9.00 | 3.00 | 400 | 100 |
  | never move | 3200 | 800 | 400 | 100 |

- **R18, R20 and R23, synthetic traffic** (`r18_online`, `r20_baselines`, `r23_wan`). Fat-tree: R11's traffic,
  n = 3, 5 workloads (15 traces). Grid: R14's traffic, n = 2 and 3, 20 traces. WAN: 59 nodes, six clusters of six
  joined by paths of 4 and 6 hops, diameter 20; 30 VM pairs, drawn anew in every epoch, each inside the active
  cluster with probability 0.85 and anywhere in the six clusters otherwise; the active cluster changes with
  probability 0.15 per epoch; n = 2 and 3, 10 traces; there the optimum spends 11–44% of its cost on moving. 48
  epochs, s = 1, 4, 16, 64 (WAN 1, 16); ρ per epoch:

  | network | ρ | never move | best fixed, hindsight | TOM, last interval | NOM | ShapePhase | lazy | phase TOM | moves weighed |
  |---|---|---|---|---|---|---|---|---|---|
  | fat-tree | 0.002 | 7.6 (8.1) | 7.6 (8.1) | 8.3 (31.6) | 7.6 (8.1) | 7.6 (8.1) | 6.7 (31.6) | 6.7 (31.6) | 8.3 (31.6) |
  | fat-tree | 0.02 | 6.3 (7.9) | 6.3 (7.9) | 9.3 (31.0) | 6.3 (7.9) | 6.3 (7.9) | 7.2 (31.0) | 6.8 (31.0) | 9.3 (31.0) |
  | fat-tree | 0.1 | 2.3 (7.2) | 2.3 (7.2) | 6.7 (31.0) | 2.3 (7.2) | 2.3 (7.2) | 11.7 (31.1) | 12.1 (31.8) | 6.7 (31.0) |
  | fat-tree | 0.3 | 1.7 (5.4) | 1.7 (5.4) | 1.7 (5.4) | 1.7 (5.4) | 1.7 (5.4) | 20.1 (41.8) | 26.0 (51.4) | 1.7 (5.4) |
  | fat-tree | 1 | 0.6 (3.1) | 0.6 (3.1) | 0.6 (3.1) | 0.6 (3.1) | 0.6 (3.1) | 23.0 (37.9) | 2.4 (11.2) | 0.6 (3.1) |
  | fat-tree | 3 | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 10.9 (19.2) | 5.5 (26.2) | 0.0 (0.0) |
  | fat-tree | all | 3.1 (8.1) | 3.1 (8.1) | 4.4 (31.6) | 3.1 (8.1) | 3.1 (8.1) | 13.3 (41.8) | 9.9 (51.4) | 4.4 (31.6) |
  | grid | 0.03 | 34.1 (83.9) | 13.7 (33.2) | 11.8 (83.9) | 4.4 (16.7) | 12.6 (33.5) | 1.8 (9.0) | 1.7 (9.5) | 3.6 (9.3) |
  | grid | 0.3 | 30.8 (76.5) | 11.4 (27.4) | 24.5 (76.5) | 9.6 (28.1) | 17.9 (37.0) | 3.7 (10.5) | 8.4 (16.8) | 5.7 (13.0) |
  | grid | 3 | 18.6 (48.0) | 4.9 (14.0) | 18.6 (48.0) | 13.7 (32.3) | 19.6 (43.4) | 11.6 (38.2) | 15.8 (31.2) | 11.1 (25.5) |
  | grid | all | 27.8 (83.9) | 10.0 (33.2) | 18.3 (83.9) | 9.3 (32.3) | 16.7 (43.4) | 5.7 (38.2) | 8.6 (31.2) | 6.8 (25.5) |
  | WAN | 0.5 | 128.6 (190.1) | 86.3 (128.7) | 82.2 (190.1) | 108.4 (154.9) | 52.7 (74.3) | 34.9 (59.4) | 49.6 (74.9) | 45.0 (71.8) |
  | WAN | 1.5 | 78.3 (126.6) | 48.6 (69.2) | 78.3 (126.6) | 72.8 (121.1) | 69.6 (103.0) | 46.9 (83.7) | 68.4 (103.0) | 55.3 (77.4) |
  | WAN | 3 | 47.3 (91.3) | 27.2 (48.7) | 47.3 (91.3) | 46.1 (88.7) | 60.9 (99.1) | 53.6 (76.3) | 59.7 (99.1) | 50.1 (92.3) |
  | WAN | all | 84.7 (190.1) | 54.0 (128.7) | 69.3 (190.1) | 75.8 (154.9) | 61.1 (103.0) | 45.1 (83.7) | 59.2 (103.0) | 50.1 (92.3) |

  - *Fat-tree.* The start is also the best fixed placement in every run, so never moving is hard to beat: no rule
    can save more than 7.5% of its cost. Moving pays for cheap moves with many decisions (ρ ≤ 0.02, s ≥ 16: phase
    TOM 1.0%, lazy 1.4%, never moving 6.9%) and when the pod stays (sticky, ρ ≤ 0.3: phase TOM 1.3%, lazy 1.4%,
    never moving 6.8%). On the other two processes at ρ ≥ 0.1 nothing beats never moving, and phase TOM and the lazy
    rule lose up to 51% and 42% by following each pod. NOM and ShapePhase never move here.
  - *Grid.* The lazy rule has the lowest mean, ahead of phase TOM in 18 of the 20 traces and of moves weighed in 14.
    Moves weighed has the smallest worst run. ShapePhase is close to phase TOM for n = 2 (8.5% against 7.7%) and far
    behind for n = 3 (25.0% against 9.6%): its breadth-first shapes are 3 hops long where 2 would do.
  - *WAN.* All rules lose more. At ρ = 3 never moving and NOM do as well as any moving rule.
  - *Dear moves.* At ρ = 3 the best fixed placement in hindsight has a lower mean than every online rule on the grid and
    the WAN: with moves that dear, where the chain starts matters more than how it reacts.
  - For n = 5 on the fat-tree (one workload, 3 traces): never moving 2.2 (6.1), moves weighed 2.8 (24.9), phase TOM
    6.4 (31.3), lazy 11.2 (33.5).
  - *Variants.* Slower rules help on the fat-tree and not on the grid: phase TOM with β = 4 has means of 5.1 and
    8.6%, the lazy rule with tolerance 2 has 10.0 and 6.9%, with tolerance 4 7.6 and 8.6%. The page lift, which
    ignores the chain's own shape, is far behind phase TOM on the fat-tree (24.0 against 9.9%) and the grid
    (30.4 against 8.6%) and level with it on the WAN (60.2 against 59.2%).
  - The fat-tree has many equally good placements, and what the lazy rule and phase TOM pay there depends on which
    one the solver returns: phase TOM's mean ranges from 9.7% (worst run 51%), if the nearest is always taken, to
    12.3% (66%), if the farthest is (a separate check, not one of the scripts). The numbers of never moving, TOM on
    the last interval and moves weighed do not depend on it.
- **R24, a random search for bad inputs on small graphs** (`r24_diagnostics`: hill climbing over 40 intervals on a
  path, a ring, a star and a grid of 7–9 nodes). The worst ratios found for phase TOM at nρ = 0.5, 1, 2 are 2.93,
  2.50, 2.14 for n = 1; 2.50, 2.41, 2.31 for n = 2; 2.33, 2.19, 1.82 for n = 3. Another seed finds others; the exact
  games of Section 5.6 find worse ones.

### 5.5 Forecasts

- **R19, following and guarding a forecast** (`r19_predictions`). R18's runs, on the fat-tree only 3 workloads
  (9 traces) and ρ ≤ 1. The followed plan is the offline optimum of a forecast made in advance, in which each epoch
  is wrong with probability q. The *learned* forecast averages the traffic since the last change it noticed and
  looks ahead to the next change it expects, at most 16 epochs; it is told when an epoch begins. Its *online*
  version is not told: it re-plans when it notices a change, and otherwise after every quarter of the stay it
  expects. The guard is Theorem 3's, with phase TOM, ε = 1 and the default γ. R23 runs only the learned forecasts on
  the WAN.

  |  | fat-tree, followed | guarded | grid, followed | guarded | WAN (R23), followed | guarded |
  |---|---|---|---|---|---|---|
  | never move | 3.7 (8.1) |  | 27.8 (83.9) |  | 84.7 (190.1) |  |
  | phase TOM | 10.5 (51.3) |  | 8.6 (31.2) |  | 59.2 (103.0) |  |
  | forecast, q = 0 | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | – | – |
  | forecast, q = 0.1 | 1.6 (5.1) | 1.2 (5.3) | 1.3 (8.5) | 1.2 (8.5) | – | – |
  | forecast, q = 0.3 | 4.9 (14.5) | 2.5 (14.5) | 4.7 (24.3) | 3.5 (16.8) | – | – |
  | forecast, q = 1 | 14.7 (34.2) | 4.4 (32.3) | 16.7 (49.5) | 8.7 (44.5) | – | – |
  | learned forecast | 3.1 (10.0) | 2.1 (10.0) | 6.5 (38.1) | 6.1 (38.1) | 44.7 (86.3) | 44.7 (86.3) |
  | online learned forecast | 3.4 (12.0) | 2.4 (12.0) | 5.9 (40.1) | 5.9 (40.1) | 37.1 (86.3) | 37.1 (86.3) |

  - Errors cost quickly, and the guard limits the damage only when the margin γ is small against the run: on the
    fat-tree γ is about 3% of the optimum's cost, on the grid 54% (R22), where the guard acts late or never.
  - Theorem 3 (i) is loose here: at q = 0.1, 0.3 and 1, η averages 26, 58 and 139% of the optimum's cost on the fat-tree
    and 14, 41 and 105% on the grid, 6 to 16 times what following the forecast loses.
  - On the fat-tree the guarded learned forecast is the best rule without an oracle: ahead of never moving in 9 of 9
    traces, by 1.7 points on average. At ρ = 0.3 (the case that opens Step 4) it never moves on the cyclic and the
    random pod, where no move is repaid and phase TOM is 40 and 34% above the optimum; on the sticky pod it is at
    2.6%, between phase TOM (1.9) and never moving (5.3). The online version is level with never moving at this ρ
    (1.7 against 1.8).
  - On the grid it is behind the lazy rule (5.7) and the difference is within the noise.
  - *Against Theorem 1's adversary*, guarding a forecast that never moves costs 4.7–6.0 times the optimum for nρ ≥ 1 and
    14.1 at nρ = 0.25 (phase TOM 3.0 and 9.0): the price of trusting a useless forecast.
  - *The parameter ε* (`--sweep`, on part of these runs: 3 fat-tree and 6 grid traces, averaged together): between
    0.5 and 1 it makes hardly any difference (10.1 to 9.8% for the fully wrong forecast); at 0.1 that forecast costs
    12.1%. An exact forecast costs nothing at any ε, so these runs show no price for robustness.
- **R21, forecasting where the hotspots go** (`r21_hotspot_forecast`, the grid's 20 traces), all guarded. The
  hotspot model knows how hotspots drift and jump. *Until a jump* plans over the next 64 epochs, each weighted by
  the chance that its hotspot has not jumped by then; *4 epochs ahead* plans over the next four epochs, jumps
  included:

  |  | all | drift | jump |
  |---|---|---|---|
  | hotspot model, until a jump | 5.1 (20.5) | 3.8 (18.0) | 6.3 (20.5) |
  | hotspot model, 4 epochs ahead | 6.7 (41.6) | 4.5 (30.6) | 8.9 (41.6) |
  | last epoch repeats | 5.8 (31.1) | 4.7 (25.4) | 6.9 (31.1) |
  | learned forecast | 6.1 (38.1) | 3.3 (9.4) | 9.0 (38.1) |
  | lazy rule, no forecast | 5.7 (38.2) | 3.6 (14.2) | 7.8 (38.2) |
  | phase TOM, no forecast | 8.6 (31.2) | 6.8 (21.7) | 10.5 (31.2) |

  - The model of how hotspots move has the lowest mean, 0.6 points below the lazy rule and ahead in 12 of 20 traces: not
    a clear lead, and it knows the form of the generator.
- **R22, the guard's margin** (`r22_guard_margin`, part of R19's runs, 9 fat-tree (3 workloads) and 12 grid traces).
  With ε = 1 and no restarts, subtracting the floor changes nothing (it cancels in the test). It matters with
  restarts: on raw costs the guard restarts 9.4 times per run, on costs above the floor 0.2 times. A quarter of the
  default γ cuts the cost of a fully wrong forecast on the grid from 10.0 (41.3) to 7.6 (23.9) and changes little
  else; a sixteenth makes the guard leave exact forecasts (up to 14.1% above the optimum). Restarts gain nothing on
  average.

### 5.6 Exact worst cases on small graphs

`vnfstroll/game.py` computes the best ratio any deterministic rule can guarantee, and a given rule's exact ratio,
against an adversary that chooses among a finite set of request types on a small graph. The values are exact for
those request types only; a richer adversary can force more (for example 3.18 instead of 2.22 for phase TOM at β = 1
on two groups, n = 2 and nρ = 2, when traffic may enter and leave at any two of the four nodes; a separate check).
`policy_ratio` also returns the adversary's worst cycle, and `witness` turns it into a request sequence, on which
the real policy comes as close to that ratio as the number of repeats allows (`tests/test_game.py`).

- **R26, the best possible ratio on unit links** (`r26_game`), traffic at the two ends of a path of m nodes. At
  nρ = 1 the best ratio for a page is 3.00 on every path computed (m = 8 to 64); at nρ = 2 and 4 it is lower, 2.57
  and 2.36 for m = 8 and 2.51 and 2.26 for m = 64, since the page can wait half-way, which two far groups forbid. A
  chain's own hops blunt the adversary on short paths: n = 2 rises from 2.00 (m = 8) to 2.88 (m = 64) at nρ = 1 and
  from 2.80 to 4.49 at nρ = 0.5; n = 3 from 1.67 to 2.59 and from 2.00 to 3.83 (m = 48). With *flips* added (traffic
  in both directions between each end and its neighbour, as in R33) n = 2 reaches 2.87 at nρ = 1 already for m = 16.
  At nρ = 1 the values for n = 2 are 3 − 8/m (m ≥ 8), with *flips* 3 − 2/(m − 1); for nρ > 1 they approach 2 +
  1/(nρ). These are fits to the computed values, not proofs. With traffic at four equally spaced nodes of a cycle
  the values for n = 2 are still rising at m = 16 (2.57 at nρ = 1, 2.45 at nρ = 2).
- **R30, phase TOM's exact ratio** (`r30_phase_game`), nρ = 2 and 4, traffic at any one node of graphs of 4 to 6
  nodes, or at the first node of either of two groups:

  | | best any rule | β = 1/2 | β = 1 | β = 2 | moves weighed, β = 1 | Theorem 2, β = 1 |
  |---|---|---|---|---|---|---|
  | n = 1 | 3.00 | 4.0–7.0 | 4.0–5.0 | 7.0 | 4.0–4.5 | 7.0 |
  | n = 2 | 2.0–2.1 | 2.9–4.0 | 2.2–3.1 | 2.4–3.2 | 2.2–2.8 | 9.0 |

  In these games and in R33's a phase holds exactly θ of traffic, so Theorem 2 applies with κ = 1. For a page it is
  tight at β = 1/2: 7 is reached on the cycles at nρ = 4 (4 at nρ = 2).
- **R33, longer graphs** (`r33_chain_game`), nρ = 2; m nodes; the columns β = 1/2 to 2 are phase TOM's, and moves
  are weighed at β = 1. *Ends* has traffic at the two ends of a path, *flips* adds traffic in both directions
  between each end and its neighbour; *quarters* has traffic at four equally spaced nodes of a cycle, *thirds* at
  its nodes 0, m/2 and 2m/3.

  | adversary | n | m | best any rule | β = 1/2 | β = 1 | β = 2 | moves weighed | work function | lazy |
  |---|---|---|---|---|---|---|---|---|---|
  | ends | 1 | 8, 16 | 2.5–2.6 | 4.00 | 4.00 | 7.00 | 4.00 | 4.00 | 4.00 |
  | ends | 2 | 8 | 2.00 | 3.25 | 2.80 | 3.57 | 2.80 | 3.00 | 3.25 |
  | ends | 2 | 16 | 2.12 | 3.62 | 3.33 | 4.82 | 3.33 | 3.47 | 3.62 |
  | ends | 3 | 12 | 1.85 | 3.08 | 2.59 | 3.16 | 2.69 | 2.80 | 3.08 |
  | flips | 2 | 12 | 2.36 | 3.73 | 4.15 | 5.29 | 3.50 | 3.61 | 3.73 |
  | quarters | 2 | 12 | 2.29 | 4.00 | 3.11 | 3.38 | 2.69 | 2.88 | 3.25 |
  | thirds | 2 | 24 | 2.08 | 4.00 | 3.87 | 4.47 | 3.20 | 3.36 | 3.93 |
  | thirds | 2 | 48 | 2.28 | 4.00 | 4.37 | 5.45 | 3.56 | 3.65 | 4.27 |

  For n ≥ 2 the ratios at β = 1 grow with the graph: they pass 4 on a path of 12 nodes with *flips* (4.15) and on
  a cycle of 48 (4.37). The limit is at least 5 (Step 3.2); with only the two request types of *ends* they stay at or
  below 4.
- **R34, where Theorem 2 loses** (`r34_potential`). A linear program finds the smallest ratio that a potential of a
  given form certifies phase by phase. The proof's own potential certifies 5 for a page at β = 1
  (exact 4.6 and 5.0), 7 at β = 1/2 (exact 5.8), and 2.5–3.4 for n = 2 at β = 1 (exact 2.2–3.1); Theorem 2 says 7, 7
  and 9. So on these small graphs the proof loses in its triangle inequalities, not in its potential.
- **R32, the lazy rule** (`r32_lazy`). *Exact:* for one function on a star of 3 leaves 3, 4, 6, 4.5, 8 and 16 at
  nρ = 1, 2, 3, 4, 8 and 16; the adversary keeps the traffic where the optimum sits and shows a decoy just before
  the loss would pay for the right move. With three far groups the same trick gives, for n = 1 to 3, about 8, 16 and
  30 at nρ = 8, 16 and 32, where phase TOM stays below 1.2 and the guarded lazy rule below 1.5. Moving instead to
  the best placement for all traffic since the last move escapes the decoy but remembers too much: 130 times the
  optimum on a sequence of 528 intervals. *Measured* on R25's grid and WAN and in R29: guarded by phase TOM, the
  rule never switched on the 72 synthetic runs and switched in 11 of R29's 522, all on Abilene. Guarded by phase TOM
  with moves weighed it switched in 139 of the 522 and cost slightly less than the lazy rule alone
  (16.0 against 16.7% at level 90 on Abilene). So the guarantee cost next to nothing on average (in the detour 0.01
  points in R29 and 0.04 in R28), though 16 points in one of R28's 792 runs.

### 5.7 Hops of unequal volume

Profiles w = (w_0, …, w_n), scaled so that w_0 + w_n = 2; moving costs average ρΛ per function. n = 3, ρ = 0.3 and
3, s = 1 and 16, on the grid (6 traces) and R23's WAN (3). θ_w is phase TOM with Theorem 2's threshold for the
profile, instead of β Σ_j μ_j.

- **R25 and R31** (`r25_weighted`, `r31_heavy`), means over all runs; the page lift is measured on R31's four
  profiles only:

  | profile | never move | best fixed | TOM, last | NOM | lazy | phase TOM | θ_w | θ_w, moves weighed | page lift, breadth-first | page lift, paths |
  |---|---|---|---|---|---|---|---|---|---|---|
  | uniform | 48.2 | 24.1 | 33.8 | 33.4 | 17.6 | 24.9 | 24.9 | 18.7 | 48.1 | 36.2 |
  | NFV | 47.8 | 25.1 | 33.7 | 34.4 | 18.6 | 25.7 | 25.7 | 19.2 | – | – |
  | transcode | 55.7 | 28.2 | 39.4 | 37.3 | 21.0 | 28.0 | 25.8 | 19.8 | – | – |
  | light hop | 80.5 | 33.4 | 56.9 | 48.4 | 25.4 | 32.5 | 33.4 | 24.1 | – | – |
  | retrieval | 18.3 | 7.9 | 11.2 | 12.1 | 6.8 | 9.4 | 17.6 | 9.1 | 27.2 | 12.9 |
  | expand-contract | 28.1 | 14.0 | 20.0 | 19.9 | 10.9 | 15.1 | 19.4 | 18.4 | 47.6 | 21.2 |
  | wide interior | 4.7 | 2.3 | 3.4 | 3.4 | 2.0 | 2.7 | 5.4 | 3.4 | 45.0 | 3.7 |

  - The lazy rule has the lowest mean of the online rules on five of the seven profiles; on the transcoding chain
    and the light hop moves weighed is about a point ahead. At ρ = 3 the best fixed placement is ahead of the lazy
    rule on every profile.
  - Theorem 2's threshold θ_w helps on the transcoding chain, hurts on the light hop and is far too short for a
    heavy interior. With moves weighed at β = 1 the rule has no guarantee on the last four profiles: Theorem 2b
    needs β > χ/2 (χ from `weighted_constants`), and χ/2 is 1.19, 7.1, 2 and 20 there.
  - The page lift keeps a guarantee whatever the interior weighs, but follows the traffic less closely: with paths of
    unit hops it beats phase TOM in 54 of 144 runs, with breadth-first shapes in 4.
  - Phase TOM guarded by the page lift cost the same as phase TOM in all 144 runs: the guard never switched. It has
    Theorem 4's bound times at most 2.67, plus constants (Step 4).
- **R35, a light hop between heavy parts** (`r35_split`), the hop's weight ε = 0.5, 0.1, 0.02 (0.5, 0.1, 0.01 in the
  table of proven ratios in Step 3.2). Retrieval chain w = (0.4, 16, ε, 1.2), whose first function costs 15 times as
  much to move as each of the others, ε = 0.1 and 0.02 together:

  | network | ρ | s | never move | best fixed | TOM, last | NOM | lazy | phase TOM | θ_w, moves weighed | page lift | split lift |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | grid | 0.3 | 1 | 23.8 | 7.6 | 4.7 | 6.2 | 2.8 | 3.4 | 4.7 | 15.6 | 4.5 |
  | grid | 0.3 | 16 | 23.8 | 7.6 | 4.4 | 4.0 | 1.4 | 2.8 | 4.4 | 15.7 | 3.2 |
  | grid | 3 | 1 | 20.3 | 5.7 | 2.7 | 5.4 | 6.2 | 11.8 | 2.7 | 18.5 | 4.3 |
  | grid | 3 | 16 | 20.3 | 5.7 | 20.3 | 4.9 | 5.5 | 11.8 | 20.3 | 20.3 | 4.7 |
  | WAN | 0.3 | 1 | 43.7 | 27.6 | 16.0 | 30.8 | 9.1 | 12.3 | 16.0 | 9.3 | 13.7 |
  | WAN | 0.3 | 16 | 43.7 | 27.6 | 11.9 | 17.1 | 6.0 | 10.5 | 11.9 | 7.2 | 7.3 |
  | WAN | 3 | 1 | 30.1 | 18.7 | 6.9 | 29.0 | 37.8 | 38.5 | 6.9 | 45.0 | 9.8 |
  | WAN | 3 | 16 | 30.1 | 18.7 | 30.1 | 28.6 | 35.5 | 33.6 | 30.1 | 36.9 | 8.6 |

  - The split lift moves the two halves at different rhythms: the cheap half follows the exit traffic, the dear one
    waits. That wins on the WAN when moves are dear and decisions frequent (ρ = 3, s = 16): it is ahead of every
    other online rule in 6 of 6 runs (3 traces, 2 values of ε) and of the best fixed placement in 5. With one
    decision per epoch TOM on the last interval does the same by itself, and with cheap moves the lazy rule is
    ahead.
  - On the chain with equal moving costs, w = (1, 16, ε, 1), the lazy rule is on average ahead of the split lift at
    every ε on both networks, and phase TOM is level with the split lift or ahead of it.
  - Guarded by the split lift (216 runs each), phase TOM and the lazy rule never switched to it. They have Theorem 5's
    bound times at most 2.67, plus constants, but not the split lift's gain (retrieval chain on the WAN, ρ = 3,
    s = 16: 33.6 and 35.5% against 8.6%): γ grows with Δ, the most that one move can cost, and is about 40% of the
    optimum's cost there.

### 5.8 Measured traffic

The three data sets are real; the chain, its volumes and the prices of its moves are not. In each run the chain
starts at the best placement for the first interval with traffic, and ρ is per interval, against the mean interval's
traffic; the heaviest interval carries 3 to 15 times as much in R29's median weeks, so Theorem 2's constants are
larger than ρ suggests. A *surge* workload is the load that a provisioned base deployment leaves to one extra chain:
in every interval the traffic of a zone, or of a router pair, above its q-th percentile (q = 50, 75, 90). In R27 and
R28 the percentile is that of the same week, which is known only afterwards. `surge 90, last day` and R29 take it
from earlier traffic, so they are the numbers to quote. *Day-ahead* plans, at the start of each day, the offline
optimum for the last observed day's traffic from the current placement, and follows it (TOM on the last interval
until a day has been observed); *week-ahead* does the same with the traffic of one week earlier above the same
percentiles. Guarded, both fall back on phase TOM.

- **R27, a city** (`r27_milan`). The Telecom Italia Milan week, 1,008 intervals of ten minutes. The central squares
  (97% of the activity) form 6 × 6 edge sites 3.8 km apart (n = 3, uniform and NFV volumes) or 12 × 12 sites 1.9 km
  apart (n = 2), joined as a grid of unit links; the traffic of a zone enters at its site and returns there. One
  week, so the nine runs behind each line of the table (three behind each of the last lines) are not independent:

  | workload | ρ | best fixed, hindsight | never move | TOM, last | lazy | NOM | phase TOM | moves weighed | day-ahead | day-ahead, guarded |
  |---|---|---|---|---|---|---|---|---|---|---|
  | city | all | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.1) | 0.0 (0.0) | 0.5 (1.4) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) |
  | surge 50 | all | 1.2 (1.7) | 78.6 (92.4) | 19.9 (60.8) | 0.9 (2.0) | 2.0 (5.8) | 1.7 (4.2) | 1.8 (5.8) | 4.6 (14.0) | 3.4 (9.5) |
  | surge 75 | all | 4.1 (5.4) | 85.9 (92.4) | 3.5 (9.4) | 2.7 (4.8) | 2.9 (5.7) | 4.4 (7.9) | 2.5 (6.1) | 4.0 (7.0) | 3.5 (7.0) |
  | surge 90 | all | 9.2 (13.3) | 80.5 (88.4) | 6.1 (9.2) | 8.1 (11.9) | 5.6 (7.4) | 9.7 (15.0) | 4.8 (6.5) | 9.4 (12.5) | 7.4 (9.3) |
  | surge 90, last day | 0.03 | 10.2 (10.9) | 70.7 (71.3) | 7.7 (7.8) | 8.3 (8.4) | 7.8 (8.4) | 8.6 (8.9) | 7.7 (7.8) | 14.0 (14.6) | 8.8 (9.1) |
  | surge 90, last day | 0.3 | 6.7 (7.5) | 65.3 (66.0) | 5.8 (6.5) | 9.9 (10.9) | 6.1 (7.4) | 11.4 (12.0) | 5.6 (6.1) | 9.3 (10.2) | 9.3 (10.2) |
  | surge 90, last day | 3 | 2.1 (2.5) | 57.6 (58.8) | 7.5 (9.4) | 12.6 (14.1) | 5.6 (6.8) | 18.9 (21.8) | 4.0 (5.3) | 7.4 (8.6) | 7.4 (8.6) |

  - *All of the city's traffic* gives no reason to move: the best fixed placement is within 0.04% of the optimum.
  - *Its overflow* does. It is 11–13%, 2–3% and below 1% of the traffic, and the higher the level, the more often
    the optimum moves (18–461 times in the week at level 90), for at most 2.2% of its cost. The best fixed placement
    is 1.2, 4.1 and 9.2% above the optimum.
  - An online rule beats that placement when moves are cheap: every rule that reacts to the traffic does so in every
    surge run at ρ = 0.03, and almost none at ρ = 3. With levels from the last day, moves weighed is 7.7% above the
    optimum against 10.2% for the best fixed placement at ρ = 0.03, 5.6 against 6.7 at 0.3 and 4.0 against 2.1 at 3.
  - Moves weighed has the lowest mean over the 36 surge runs, 3.7 (7.8), then NOM, 4.3 (8.4). At level 90 phase TOM
    is on average the worst of the rules that move and use no forecast: it goes to each finished phase's best
    placement, whether or not the move repays.
  - Repeating yesterday (day-ahead) is behind moves weighed at every level and price, guarded or not.
  - Never moving is 53–92% above the optimum on the surge workloads: it stays where the first overflow happened to be.
  - Overflow at a few sites leaves several equally good placements in most intervals, so the lazy rule's and phase
    TOM's numbers depend on which one the solver returns: with random choices by up to about 4 points in a run and 2
    points in a mean of this table; if phase TOM always took the nearest of them, its mean at ρ = 3 in the last line
    would be 16.5% instead of 18.9% (a separate check). TOM on the last interval and moves weighed change by about
    0.1 at most.
  - The guard switched in 3 of the 45 runs of the guarded lazy rule and in 17 of the 45 runs of the guarded forecast.
- **R28 and R29, two wide-area backbones** (`r28_backbone`, `r29_surge`). Every router pair's traffic passes through
  a chain of n = 3 (uniform and NFV volumes) on Abilene (US, 12 routers, a matrix every 5 minutes, March to
  September 2004) or GEANT (Europe, 22 routers, every 15 minutes, May to August 2005; 705 of its 11,460 matrices,
  nearly all of them empty, are left out). Distances are great-circle lengths along the links, in units of the mean
  link. The weeks are calendar weeks with at least 95% of their matrices, 20 and 13 in R28; R29 also needs 70% of
  the seven days before, which leaves 18 and 11. On average the flows' own shortest paths, at the chain's smallest
  volume, are 54–73% of the optimum's cost, and no placement avoids them, so the numbers are % above the optimum in
  the detour that the chain adds.
  - *All of the traffic* (R28): the best fixed placement is within 1.3% (Abilene) and 0.5% (GEANT) of the optimum's
    detour on average, which is 0.6% and 0.2% of the whole cost. Again no reason to move: phase TOM, which does not
    weigh its moves, is 3.5% (worst run 24.8%) above the optimum on GEANT and 0.9% (7.2%) on Abilene, the lazy rule
    0.4% (4.1%) and 0.5% (3.3%).
  - *The overflow above last week's levels* (R29), 26, 15–16 and 9–10% of the traffic; means over 36 runs (Abilene: 18
    weeks, 2 volume profiles) and 22 runs (GEANT: 11 weeks, 2 profiles):

  | network | level | ρ | best fixed, hindsight | never move | TOM, last | lazy | phase TOM | moves weighed | week-ahead | week-ahead, guarded |
  |---|---|---|---|---|---|---|---|---|---|---|
  | Abilene | 50 | 0.03 | 10.4 | 16.1 | 2.2 | 2.4 | 2.8 | 2.2 | 24.5 | 3.0 |
  | Abilene | 50 | 0.3 | 8.9 | 14.5 | 7.2 | 3.0 | 5.7 | 5.0 | 22.7 | 6.2 |
  | Abilene | 50 | 3 | 5.6 | 11.0 | 9.3 | 5.6 | 11.2 | 4.8 | 15.7 | 11.8 |
  | Abilene | 75 | 0.03 | 24.6 | 67.3 | 5.8 | 6.2 | 7.1 | 5.8 | 55.4 | 7.3 |
  | Abilene | 75 | 0.3 | 21.3 | 62.9 | 10.5 | 6.8 | 10.8 | 7.4 | 49.7 | 11.4 |
  | Abilene | 75 | 3 | 13.9 | 52.8 | 30.7 | 11.2 | 19.2 | 13.7 | 33.5 | 21.6 |
  | Abilene | 90 | 0.03 | 53.3 | 143.0 | 12.9 | 13.9 | 15.7 | 12.9 | 126.2 | 16.0 |
  | Abilene | 90 | 0.3 | 45.3 | 130.7 | 17.0 | 14.5 | 20.6 | 13.0 | 101.3 | 21.9 |
  | Abilene | 90 | 3 | 29.2 | 105.8 | 46.9 | 21.8 | 32.2 | 20.8 | 58.1 | 36.2 |
  | GEANT | 50 | 0.03 | 4.6 | 10.3 | 0.7 | 0.7 | 1.2 | 0.7 | 10.6 | 2.8 |
  | GEANT | 50 | 0.3 | 3.7 | 9.3 | 5.4 | 1.5 | 6.2 | 4.0 | 9.5 | 7.2 |
  | GEANT | 50 | 3 | 2.1 | 7.2 | 7.2 | 3.0 | 12.5 | 5.6 | 6.5 | 6.5 |
  | GEANT | 75 | 0.03 | 8.4 | 24.5 | 1.3 | 1.4 | 2.0 | 1.3 | 18.2 | 3.7 |
  | GEANT | 75 | 0.3 | 6.9 | 22.7 | 6.2 | 2.3 | 7.1 | 4.5 | 15.1 | 10.0 |
  | GEANT | 75 | 3 | 4.2 | 19.1 | 18.5 | 5.6 | 15.4 | 12.8 | 9.8 | 9.8 |
  | GEANT | 90 | 0.03 | 12.5 | 53.6 | 2.5 | 2.6 | 3.5 | 2.5 | 38.3 | 5.7 |
  | GEANT | 90 | 0.3 | 10.5 | 50.7 | 7.4 | 3.6 | 8.2 | 5.4 | 30.7 | 13.4 |
  | GEANT | 90 | 3 | 6.8 | 44.4 | 38.2 | 7.5 | 14.9 | 13.1 | 20.7 | 20.7 |

  - Worst runs at level 90, over the three prices: on Abilene the best fixed placement 172%, the lazy rule 48%,
    phase TOM and moves weighed 61%, never moving 304%; on GEANT 38, 14, 30, 40 and 153% in the same order.
  - Overflow comes in bursts at few places: in an average week the five largest of Abilene's 132 router pairs carry
    59% of it at level 90, and of GEANT's 462 pairs 49%. No fixed placement fits all bursts. Moves take
    1.8% of the optimum's detour on average, at most 22% (Abilene, level 90, ρ = 3).
  - With cheap moves the lazy rule closes most of the best fixed placement's gap: 74–85% of it at ρ = 0.03 and
    60–68% at 0.3. At ρ = 3 it closes 0–25% on Abilene and is behind that placement on GEANT.
  - Moves weighed is level with the lazy rule at ρ = 0.03, about a point ahead of it at level 90 on Abilene, and
    behind it on GEANT at ρ ≥ 0.3. Phase TOM moves 2 to 4 times as often as the optimum at ρ = 0.03 and 3 to 12
    times at ρ ≥ 0.3.
  - NOM, second best in the city (R27) and not in this table, is behind the lazy rule in every row: as means over
    the three prices 8.9, 17.3 and 30.6% on Abilene at the three levels against 3.7, 8.1 and 16.7%, and 5.2, 12.5
    and 20.9% on GEANT against 1.7, 3.1 and 4.6%.
  - Last week's traffic is a poor forecast. On average its part above the same levels amounts to 0.87–0.95 of the
    actual overflow on Abilene (0.23–2.06 in single weeks) and 0.49–0.91 on GEANT (0.16–1.35), but only 6–34% of the
    overflow falls on the router pair and interval it was forecast for. Following it is worse than the best fixed
    placement in every row, and guarded it is still behind the lazy rule everywhere. The day before is a better one
    on average (followed 15.6, 37.6 and 83.9% on Abilene at the three levels, 3.6, 6.8 and 12.7% on GEANT), but in
    these means it too is behind the best fixed placement when followed and behind the lazy rule when guarded; only
    in two of GEANT's nine rows each is it ahead.
  - In the whole cost the best fixed placement is 2.9, 5.8 and 9.4% above the optimum on Abilene at the three levels
    (1.4, 2.5 and 3.6% on GEANT), the lazy rule 1.4, 2.5 and 4.0% (0.7, 1.2 and 1.6%).
  - R28, with levels from the same week, gives the same picture on Abilene (best fixed 9.6, 23.2 and 50.2% in the
    detour, lazy 3.8, 8.6 and 21.8%). On GEANT, where this overflow is smaller
    (3% of the traffic at level 90, 9% in R29), moving pays only when it is cheap: best fixed 3.1, 2.9 and 5.5%,
    lazy 1.7, 3.7 and 8.3%, ahead at every level at ρ = 0.03 and behind at every level at ρ = 3.

### 5.9 Live sessions that several people share

No public log says where the participants of such sessions are. R36 draws them from the hours and countries of a public
chat log, R37 takes them from the working hours of public software projects; the round trips between 15 regions of one
cloud are measured. One step is a minute (R37: five). Everyone present pays the round trip to the session's site; a
result is the mean over all user-minutes in ms, the moves included. The price of a move is counted in units of 100 ms of
delay for one user for one minute: *pause b* costs b units for every user present, *fixed g* costs g units in all, and
nothing if nobody is there. If 100 ms take 11% off the experience (Xu et al. 2022, one game, measured up to 100 ms), a
silence of 0.3 s, 3 s, 30 s and 5 minutes is about pause 0.05, 0.5, 5 and 45; if a user-hour is worth $2, a second
accelerator at $7 an hour for 18 s, 3 and 31 minutes is about fixed 10, 100 and 1000.

*Today* is the rule "next to the first person of every busy period, then stay"; *corrected once* moves the session after
its first five minutes to the best site for those minutes. *Planned opening* lets the forecast choose where to open and
then stays. *Follow* sits at the last minute's best site, *payback* moves if some number of minutes like the last one
would repay the move (the number is tuned on the time before), *Follower* is the rule of Schneider and Schmid (2013),
*loss phases* the rule of statement (B), the *plan* and its spending limit are those of Step 5. Whatever a rule knows in
advance comes from the week (R37: the 8 weeks) before the time that is judged. The optimum is exact.

- **R36, simulated groups** (`r36_live`). 21 scenarios: *strangers* who join an open world, 1 to 64 present on average
  and staying for 15 minutes, with the log's mix of places in every hour; and groups of *friends*, four times as many
  members as are present on average (1, 2 or 4), staying for an hour, who live in two regions or of whom 0, 50, 75 or
  90% live in one and the others anywhere, each with the daily rhythm of their own place. Two fortnights of the log,
  ten draws of the users each; the second week is judged. So there are two independent demand patterns. In ms above
  the optimum, the mean over the scenarios (the worst scenario); in the last column the most that a rule loses in any
  scenario at any price against the best online rule there:

  | rule | pause 0.05 | pause 0.5 | pause 5 | pause 45 | fixed 10 | fixed 100 | fixed 1000 | largest loss |
  |---|---|---|---|---|---|---|---|---|
  | best site, hindsight | 23.5 (62) | 22.8 (60) | 20.4 (55) | 15.5 (44) | 20.7 (53) | 15.4 (43) | 11.8 (42) | |
  | today | 29.2 (53) | 28.5 (51) | 26.1 (49) | 21.1 (47) | 26.4 (49) | 21.1 (47) | 17.5 (46) | 52 |
  | today, corrected once | 28.5 (51) | 27.8 (49) | 25.5 (48) | 21.1 (46) | 25.8 (48) | 21.1 (46) | 23.6 (86) | 67 |
  | planned opening | 19.4 (38) | 18.7 (37) | 16.3 (31) | 11.4 (23) | 16.6 (29) | 11.3 (24) | 7.7 (19) | 37 |
  | follow | 0.5 (2) | 2.0 (7) | 21.8 (78) | 213.9 (743) | 9.0 (35) | 107.6 (411) | 1143.2 (4285) | 4269 |
  | payback, tuned | 0.5 (2) | 0.9 (3) | 3.5 (12) | 12.8 (34) | 2.2 (9) | 10.1 (20) | 14.5 (28) | 23 |
  | Follower | 0.5 (2) | 2.1 (7) | 10.9 (30) | 26.5 (63) | 6.9 (21) | 20.4 (51) | 26.7 (68) | 60 |
  | loss phases | 15.1 (41) | 13.4 (35) | 10.6 (23) | 12.9 (27) | 11.6 (26) | 12.6 (23) | 15.0 (28) | 40 |
  | lazy | 0.5 (2) | 1.2 (4) | 4.5 (13) | 13.7 (35) | 3.2 (11) | 10.1 (28) | 16.3 (36) | 28 |
  | plan | 0.4 (1) | 0.9 (3) | 3.4 (11) | 7.4 (21) | 2.3 (9) | 6.7 (18) | 7.3 (19) | 1 |
  | plan, limited | 0.4 (1) | 0.9 (3) | 3.4 (11) | 8.0 (21) | 2.4 (9) | 7.8 (18) | 7.4 (19) | 5 |
  | plan, forecast of a wrong group | 0.4 (1) | 1.0 (3) | 4.3 (11) | 22.5 (58) | 2.7 (9) | 16.0 (33) | 37.0 (105) | 102 |
  | the same, limited | 0.4 (1) | 1.0 (3) | 4.3 (12) | 15.6 (41) | 2.8 (9) | 13.1 (20) | 17.5 (47) | 46 |

  What moving adds to the best of three rules that never move a running session (today, last week's best site, planned
  opening), for the limited plan, ± one standard error over the 20 draws:

  | group, number present on average | today | best rule that never moves | pause 0.5 | pause 5 | pause 45 | fixed 100 |
  |---|---|---|---|---|---|---|
  | strangers, 1 | 81 | 80 | +35 ± 1 | +23 ± 1 | +0 ± 1 | +1 ± 1 |
  | strangers, 8 | 114 | 103 | +20 ± 0 | +11 ± 0 | +3 ± 0 | +7 ± 0 |
  | strangers, 64 | 103 | 103 | +14 ± 0 | +9 ± 0 | +3 ± 0 | +12 ± 0 |
  | friends, two homes, 4 | 73 | 73 | +30 ± 4 | +25 ± 4 | +14 ± 3 | +17 ± 4 |
  | friends, 0% in one home, 2 | 95 | 84 | +28 ± 3 | +22 ± 3 | +6 ± 3 | +3 ± 3 |
  | friends, 50% in one home, 2 | 75 | 60 | +16 ± 2 | +12 ± 1 | +1 ± 1 | −2 ± 1 |
  | friends, 75% in one home, 4 | 80 | 35 | +4 ± 1 | +3 ± 1 | +1 ± 0 | +0 ± 1 |
  | friends, 90% in one home, 4 | 43 | 18 | +2 ± 0 | +1 ± 0 | +0 ± 0 | −2 ± 1 |

  - *Few people, not many.* The more people share the session, the less their centre moves: 35 ms for one present on
    average, 14 for 64. For the whole chat log as one crowd, no schedule of moves saves more than 14 to 15 ms of 95 to
    105, although the share of East and Southeast Asia runs from 2–4 to 40–56% over the day.
  - *Cheap moves* (up to pause 0.5): follow, payback, lazy and the plan all keep 89–98% of what moving can save.
  - *Dear moves:* at pause 45 the plan keeps 35% of it (29% with the limit), at fixed 100 40% (30%), at fixed 1000 5%
    (3%), while tuned payback, lazy and Follower are at −248 to 10%, worse than never moving in most cases. On average
    the plan's lead over the best simple rule there is 3 to 7 ms, less than one point of 100 in experience.
  - *A forecast of the wrong group* does harm when moves are dear, 37 ms above the optimum at fixed 1000 against 17.5
    for today's rule. The spending limit brings it down to 17.5. With the right forecast the limit costs up to 1.1 ms.
  - *Natural breaks:* if a move is free every 15 minutes, moving only then is 3.4 ms above the optimum at pause 0.5 and
    below it at pause 45 (the optimum may not use the breaks). With breaks every hour it is 10.6 above.
  - *Variants:* longer or heavy-tailed stays, three sites instead of 15 and "all wait for the farthest user" keep the
    order of the rules. With on-demand accelerator prices, which differ by up to $4.68 an hour between nine regions, the
    limited plan's lead over planned opening shrinks from 20 to 8 ms (strangers, 4) and stays at 7 to 8 (friends, 50%).
- **R37, measured teams** (`r37_teams`). 48 public projects on four GitLab servers with at least 200 commits and 5
  authors whose region is known from their clock, June to November 2026; one session per project, used by whoever is at
  work (from an hour before the first commit to the last, gaps up to four hours). The first 8 weeks are the log, the
  next 18 are judged. Every project is one independent measurement. In ms:

  | projects | today | last week's site | rule | pause 0.05 | pause 0.5 | pause 5 | pause 45 | fixed 10 | fixed 100 | fixed 1000 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 11 spread over the world | 21 | 82 | lazy | 12 | 12 | 13 | 18 | 14 | 20 | 21 |
  | | | | plan, limited | 12 | 12 | 13 | 17 | 14 | 18 | 21 |
  | | | | optimum | 11 | 12 | 12 | 14 | 12 | 15 | 16 |
  | 37 mostly in one part | 7 | 34 | lazy | 4 | 4 | 4 | 6 | 5 | 6 | 7 |
  | | | | plan, limited | 4 | 4 | 4 | 6 | 5 | 6 | 7 |
  | | | | optimum | 4 | 4 | 4 | 5 | 4 | 5 | 5 |

  - "Spread": at most 60% of the working time of the first 8 weeks in one of three parts of the world. The limited plan
    saves 8 ± 3 ms per person there at pause 0.5 (at least half a ms in 9 of the 11), 2 ± 2 at fixed 100. In the busier
    ones it is more: 42 to 18 ms (gstreamer), 41 to 19 (www-gitlab-com), 39 to 27 (cli).
  - Today's rule is good here, because most of the time only one person is there (0.12 on average). Commits show only
    part of the time people work: if work begins four hours before the first commit and gaps of up to twelve hours
    count, today's rule is at 45 ms and the plan at 24.
  - A forecast adds nothing to the choice of where to open: the first person tells it.
- **R38, a prototype** (`r38_prototype`). Five processes stand for five regions, each with the weights of a small
  transformer (12 layers, width 512, random weights); messages wait for half the measured round trip, and a cache for
  its bytes at 4.2 Gbit/s. Virginia to Frankfurt (round trip 92 ms), the time in which nobody can be answered, in ms:

  | words in the cache | MB | stop and copy | copy ahead | recompute |
  |---|---|---|---|---|
  | 250 | 12 | 71 | 47 | 65 |
  | 1000 | 49 | 144 | 47 | 348 |
  | 3900 | 192 | 430 | 48 | 3167 |

  After a copy the next 20 words and all their scores are those of a session that never moved, bit for bit; after a
  recomputation the words are the same and the scores differ by up to 9 · 10⁻⁵. In the busiest twelve hours of
  gstreamer (R37), with one request per person and minute, today's rule takes 51.7 ms per request and the limited plan
  43.0 with 3 moves; the round trip plus the computing explains both within 0.3 ms.
- **R39, network load** (`r39_load`). The same sessions in the project's own cost model (n = 1), with round trips made a
  metric and a state that is kept when nobody is there, so that no move is free; at the start it sits next to the first
  user. The size of the state is given in minutes of one user's stream. Load per user-minute above the optimum in %,
  means over 20 runs (teams: the 11 spread projects); guards as in Step 4, phase TOM at its best β:

  | size of the state | group | first user's site | best site, hindsight | lazy | phase TOM | plan, guarded | proven for phase TOM |
  |---|---|---|---|---|---|---|---|
  | 3 minutes | strangers, 4 | 60 | 39 | 7 | 9 | 6 | 15.4 |
  | | friends, two homes, 2 | 106 | 85 | 5 | 4 | 4 | 10.1 |
  | | friends, 50% in one home, 2 | 102 | 38 | 5 | 5 | 3 | 9.8 |
  | | measured teams | 620 | 434 | 34 | 35 | 32 | 19.4 |
  | 22 minutes | strangers, 4 | 44 | 25 | 16 | 31 | 11 | 7.0 |
  | | friends, two homes, 2 | 78 | 60 | 17 | 25 | 17 | 6.4 |
  | | friends, 50% in one home, 2 | 77 | 21 | 18 | 27 | 12 | 6.3 |
  | | measured teams | 226 | 142 | 73 | 89 | 51 | 7.6 |
  | 90 minutes | strangers, 4 | 30 | 13 | 23 | 45 | 8 | 6.1 |
  | | friends, two homes, 2 | 47 | 32 | 30 | 54 | 25 | 6.0 |
  | | friends, 50% in one home, 2 | 56 | 7 | 29 | 49 | 6 | 6.0 |
  | | measured teams | 87 | 40 | 86 | 102 | 42 | 6.2 |

  - Twenty-two minutes of a 10 Mbit/s stream are 1.65 GB. With a state worth five days of one user's stream (3.5 GB of a
    speech model's cache against 64 kbit/s) staying is within 11% of the optimum in four of the six groups, and lazy
    and phase TOM are worse.
  - The last column is Theorem 2's ratio for traffic with as many users at once as this has at its peak, the mean over
    the runs. In the runs phase TOM never exceeds 2.4 times the optimum, nor does any of the guarded rules.

### 5.10 Archived results

Code, tables and reports are under the tag `archive-2026-11`. They answer questions that the current one no longer asks.
- **R4, R5, the paper's algorithms for placing one chain.** The details that the pseudocode leaves open are parameters,
  measured against the exact optimum. With both orientations of the chain and no revisits, Algo. 3 is optimal on unit
  links in every run with n = 3 to 13.
- **R7, R7b, a learned placement policy.** An attention model trained with REINFORCE places a single chain optimally in
  all 100 test cases (k = 8, n = 5, unit links). With 16 chains that fill every switch it is 5% above the lower
  bound (R8), and it does not carry over to weighted links.
- **R8, R10, R12, several chains that share capacity.** Lagrangian and column-generation bounds against metaheuristics:
  at k = 8 the best solutions are within 0.3% of the bound on average in every family but one, chains of 7 VNFs (3.5%).
- **R9, links and copies.** With spread traffic (k = 8, n = 3 to 9) the optimal chain sends 1.13 Λ over its busiest
  link, about 40 times as much as without a chain. Eight copies of the chain lower the cost by 18% at n = 3.

## 6. Layout, data and commands

```
vnfstroll/              graph, fat-tree, workloads, instances, independent cost checker
  exact/                closed forms, n-stroll search, TOP decomposition, MILP (HiGHS), branch and bound, and the
                        offline optimum over epochs (offline.py, dense; pruned.py, bounded and pruned)
  heuristics/           the paper's Algo. 5 for TOM
  reduction.py          chains that follow pages: shapes, paths of unit hops, the lift; the fat-tree as a tree
  online.py             the online policies of model (a) and the guard
  bounds.py             Theorems 1 to 5 and Proposition 5k: statements, proofs, constants, Theorem 1's adversary
  live.py               one session shared by a changing group, moves priced without distance: rules, exact optimum,
                        statements (A) to (C) with proofs
  game.py               best possible and worst-case ratios on small graphs, as games over work functions
experiments/            one script per experiment (r3_tom.py to r39_load.py), which writes its tables to results/;
                        shared: common.py, scenarios.py (synthetic runs), forecasts.py, measured.py, games.py,
                        live_demand.py (who is present in a live session, and the forecast of it); milan.py, sndlib.py
                        and live_data.py condense the measured inputs
tests/                  259 tests; test_bounds.py, test_online.py, test_predictions.py, test_weighted.py and
                        test_lifts.py check the theorems against the exact optimum, step by step where a proof has
                        steps; test_live.py statements (A) to (C); test_game.py the games; test_experiments.py runs
                        every experiment on small cases;
                        test_measures.py checks what the experiments compute themselves (traffic, forecasts, tables)
data/                   measured traffic (not in git)
```

**Set-up and tests** (Python 3.12 or later; run everything from the repository root):

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                       # about 85 s; five tests need data/ and are skipped without it
```

**Data.** R27 to R29 and R36 to R39 need `data/`, which is not in the repository. The sources ask for attribution,
given here and in the scripts.
- *Milan* (R27): Telecom Italia, "Telecommunications - SMS, Call, Internet - MI" (doi:10.7910/DVN/EGZHFV) and "Milano
  Grid" (doi:10.7910/DVN/QJWLFU), Harvard Dataverse, version 1.3, [from BigDataChallenge
  contest](http://www.telecomitalia.com/tit/en/bigdatachallenge.html), [ODI node Trento](http://theodi.fbk.eu/);
  described by Barlacchi et al., Scientific Data 2:150055, 2015. Open Database License 1.0, which also covers a
  published database derived from it, such as the condensed week. The values are numbers of records times a hidden
  constant, not bytes. Download the seven daily files `sms-call-internet-mi-2013-11-04.txt` to `-10.txt` (2.5 GB)
  and `milano-grid.geojson` into one folder RAW_DIR and run the first of the commands below.
- *Backbones* (R28, R29): SNDlib (Orlowski, Wessäly, Pióro and Tomaszewski, "SNDlib 1.0", Networks 55(3):276–286,
  2010), https://sndlib.put.poznan.pl: Abilene, from Y. Zhang's measurements, and GEANT, from Uhlig, Quoitin,
  Lepropre and Balon, ACM SIGCOMM CCR 36(1):83–86, 2006. No licence is stated; the site asks for the citation.
  `experiments/sndlib.py` names the four files to download.
- *Live sessions* (R36 to R39), counts and times only, collected by `experiments/live_data.py`: how many conversations
  of WildChat-1M (Zhao et al., ICLR 2024, https://huggingface.co/datasets/allenai/WildChat-1M, Open Data Commons
  Attribution License 1.0) end in each hour of the fortnights from 2023-05-15 and 2024-02-12, by country (42,507 of
  49,560 and 19,508 of 21,359 come from the countries used); the median round trips between the regions of one cloud
  (https://www.cloudping.co, 2026-12-26); and the times and UTC offsets of the commits of 100 public projects on
  gitlab.com, gitlab.gnome.org, gitlab.freedesktop.org and invent.kde.org from June to November 2026, read through the
  servers' public interface, without names. Prices of accelerators by region (R36's variants): one H100 on demand
  (p5.4xlarge), from $6.88 to $11.56 an hour, https://www.devzero.io/instances/aws/p5.4xlarge, seen on 2026-12-26.

```
.venv/bin/python -m experiments.milan RAW_DIR data/milan-week.npz                              # 30 s
.venv/bin/python -m experiments.sndlib abilene.txt ABILENE_MATRICES.tgz data/sndlib/abilene.npz  # 12 s each
.venv/bin/python -m experiments.sndlib geant.txt GEANT_MATRICES.tgz data/sndlib/geant.npz
.venv/bin/python -m experiments.live_data chat                    # over an hour; then the same with rtt and teams
```

  SHA-256 of the condensed files used here (they depend on the numpy version that writes them):

```
2a2a93de8f0841b70f98255740b38aeecb4307b6c912dee1a145d6e71902299b  data/milan-week.npz
4d868d17160f8e19a506ce64bc426fab61f1d6a63ebd2ef23baf9bd4e4f03206  data/sndlib/abilene.npz
f4e5e75770f6d8d1cf3ca19b6088eada9cbab01288e57ff569e5274a57a5c469  data/sndlib/geant.npz
46a6bba3f46c4199c1b68efb2a0838f458c68b3f80358f52ccf383191ef23fc6  data/live/chat_hours.json
67e3b314c77f89f37333adb864a0fed3ce5962762bd5aa81e0a21a916ea1408f  data/live/rtt.csv
624926dd6195bf31a2d312ae93ea129e2142dd137cc6809bd9d40dc048f1042a  data/live/teams.jsonl
```

**Experiments.** `.venv/bin/python -m experiments.NAME --workers 5`; times on an 8-core Apple M1 with 16 GB and 5
worker processes. The results do not depend on the number of workers; only R24's and R38's tables contain run times,
so these two must run alone (R38 takes no `--workers`).

All of them together take a little under 3 hours: R19 39 min (and 2 min with `--sweep`), R18 25 min, R13 5 min
(31 min with `--n 5`), R29 13 min, R28 and R22 10 min each, R20 and R21 7 min each, R36 5 min, R27, R24, R3, R35, R14
and R37 to R39 2 to 4 min each, the others at most 90 s.

**Archived work.** Several chains, copies, the paper's placement heuristics and the learned policy are under the tag
`archive-2026-11`. Check it out into a folder of its own; a plain `git checkout` in this folder would overwrite recorded
results:

```
git worktree add ../vnf-stroll-2026-11 archive-2026-11
```

## 7. Assumptions

- Rates are uniform within the paper's bands (25% in [0, 3000), 70% in [3000, 7000], 5% in (7000, 10000]); 80% of the
  VM pairs are under one edge switch, the rest have a random destination.
- The diurnal model multiplies a rate by 1 + τ_h (Eq. 9), the east-coast day starting at 6 AM and the west-coast day at
  9 AM.
- Weighted fat-trees draw link delays uniformly from [0.275, 2.725] (mean 1.5, variance 0.5).
- Algo. 5 follows one shortest path per VNF and skips a frontier that would put two VNFs on one switch.
- Traffic is constant within an epoch, and an epoch's communication cost is its Eq. 1 cost, so ρ = μ/Λ relates μ to the
  epoch's length. Splitting an epoch into s intervals does not change the offline optimum: moving within an epoch never
  helps.
- Links have enough bandwidth, nodes enough capacity for one function each, and moving costs are proportional to the
  distance moved (in R36 to R38 they do not depend on it); a move takes effect at the start of an interval.
- In R36 to R39 a user is as far from a site as the cloud region that stands for their country, US state or UTC offset,
  and every user-minute counts the same.
