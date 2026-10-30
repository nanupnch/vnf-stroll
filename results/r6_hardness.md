# R6: where exact solving gets hard

Each size is solved for several workloads; times are in seconds on one machine, shown as mean
(max). Gaps are cost over the reference minus 1, in %, mean (max). The reference is the exact
optimum when one is proven; otherwise it is the best lower bound, and the gap is an upper bound
on the true gap (marked ≤).

## Finding

- **A, the paper's setting.** The exact decomposition takes at most 5.9 ms up to k = 32; the generic MILP takes up to 82 s; Algo. 3 takes up to 21.5 s and is up to 21.6% above the optimum. Exact solving is faster than the heuristic, so a learned solver has nothing to add here.
- **B, weighted links.** The MILP needs up to 351 s (k = 16, n = 9), proving 18 of 18 instances optimal. Algo. 3 stays within 0.72% in at most 1.1 s; Algo. 3+ within 0.32%.
- **C, shared capacity.** Up to 8 chains (50% of the VNF slots) the joint MILP proves the optimum within 14 s, and greedy is at most 3.2% above it.
- With 12, 16 chains (75%, 100%) the joint MILP proves nothing within 300 s, and the best solutions found are up to 10.0% above the lower bound. Greedy + improvement ends up to 6.3% above the best solution found, the 300 s MILP up to 60.7%, and the 10 s MILP up to 76%: no method is both fast and reliably close to the optimum.
- **Where learning could help:** shared capacity at high utilization (12, 16 chains), where exact solving does not finish and the fast heuristics can be several percent off.

## A. One SFC, unweighted links (the paper's TOP)

1000 VM pairs with the paper's workload, 3 workloads per size.

| k | switches | n | decomposition ms | best-first ms | MILP s | Algo. 3 s | Algo. 3 gap % |
|---|---|---|---|---|---|---|---|
| 8 | 80 | 5 | 0.2 (0.2) | 0.3 (0.4) | 1.4 (1.5), proven 3/3 | 0.01 (0.01) | 0.00 (0.00) |
| 8 | 80 | 9 | 1.0 (1.0) | 0.7 (1.3) | 1.4 (1.6), proven 3/3 | 0.85 (0.85) | 10.26 (10.30) |
| 8 | 80 | 13 | 0.1 (0.2) | 0.4 (0.4) | 2.0 (2.5), proven 3/3 | 1.24 (1.24) | 20.94 (21.03) |
| 16 | 320 | 5 | 0.8 (1.0) | 5.1 (5.2) | 12.7 (13.0), proven 3/3 | 0.28 (0.30) | 0.00 (0.00) |
| 16 | 320 | 9 | 0.8 (0.8) | 5.4 (5.5) | 31.7 (34.2), proven 3/3 | 14.70 (14.78) | 12.14 (12.23) |
| 16 | 320 | 13 | 0.9 (1.0) | 5.3 (5.4) | 74.8 (81.5), proven 3/3 | 21.48 (21.49) | 21.55 (21.59) |
| 24 | 720 | 5 | 1.7 (1.8) | 26.9 (27.4) | – | – | – |
| 24 | 720 | 9 | 1.7 (1.8) | 28.0 (28.5) | – | – | – |
| 24 | 720 | 13 | 1.7 (1.8) | 28.1 (28.6) | – | – | – |
| 32 | 1280 | 5 | 5.5 (5.9) | 88.3 (88.8) | – | – | – |
| 32 | 1280 | 9 | 5.4 (5.4) | 91.2 (91.7) | – | – | – |
| 32 | 1280 | 13 | 5.4 (5.4) | 91.4 (92.2) | – | – | – |

## B. One SFC, weighted links (the delays of Fig. 10)

1000 VM pairs, 3 workloads per size, each on its own random delays.

| k | switches | n | MILP s | Algo. 3 s | Algo. 3 gap % | Algo. 3+ s | Algo. 3+ gap % |
|---|---|---|---|---|---|---|---|
| 8 | 80 | 5 | 2.2 (2.8), proven 3/3 | 0.02 (0.02) | 0.17 (0.35) | 0.02 (0.02) | 0.06 (0.17) |
| 8 | 80 | 9 | 14.4 (14.6), proven 3/3 | 0.17 (0.23) | 0.27 (0.72) | 0.06 (0.09) | 0.01 (0.03) |
| 12 | 180 | 5 | 10.5 (11.8), proven 3/3 | 0.07 (0.07) | 0.01 (0.02) | 0.12 (0.12) | 0.00 (0.00) |
| 12 | 180 | 9 | 70.8 (83.2), proven 3/3 | 0.53 (0.66) | 0.18 (0.55) | 0.24 (0.25) | 0.11 (0.32) |
| 16 | 320 | 5 | 40.6 (63.5), proven 3/3 | 0.28 (0.30) | 0.04 (0.11) | 0.47 (0.47) | 0.00 (0.00) |
| 16 | 320 | 9 | 224.3 (351.3), proven 3/3 | 0.92 (1.06) | 0.02 (0.06) | 0.89 (0.94) | 0.00 (0.00) |

Algo. 3+ is Algo. 3, both orientations, no-revisit inner stroll (not in the paper).

## C. Several SFCs sharing switch capacity

k = 8 (80 switches), at most 1 VNF per switch, chains of 5 VNFs, 200 VM pairs per chain with the paper's workload, 3 workloads per size. Utilization is
the share of all VNF slots that the chains need.

| chains | utilization | independent: max VNFs per switch | best known: % above lower bound | greedy | greedy + improvement | joint MILP, 10 s limit | joint MILP, 300 s limit |
|---|---|---|---|---|---|---|---|
| 1 | 6% | 1.0 (1.0) | 0.00 (0.00) | 0.00 (0.00) in 0.0 (0.0) s | 0.00 (0.00) in 0.0 (0.0) s | 0.00 (0.00) in 1.2 (1.7) s | 0.00 (0.00) in 1 (2) s, proven 3/3 |
| 2 | 12% | 1.7 (2.0) | 0.00 (0.00) | 0.00 (0.00) in 0.0 (0.0) s | 0.00 (0.00) in 0.0 (0.0) s | 0.00 (0.00) in 1.0 (1.0) s | 0.00 (0.00) in 1 (1) s, proven 3/3 |
| 4 | 25% | 3.3 (4.0) | 0.00 (0.00) | 0.00 (0.00) in 0.0 (0.0) s | 0.00 (0.00) in 0.0 (0.0) s | 0.00 (0.00) in 5.1 (7.3) s | 0.00 (0.00) in 5 (7) s, proven 3/3 |
| 8 | 50% | 6.7 (8.0) | 0.00 (0.00) | 1.05 (3.15) in 0.0 (0.0) s | 1.05 (3.15) in 0.0 (0.0) s | 34.46 (39.34) in 10.5 (10.6) s | 0.00 (0.00) in 13 (14) s, proven 3/3 |
| 12 | 75% | 10.7 (11.0) | 1.08 (1.59) | 0.93 (2.78) in 0.9 (1.3) s | 0.93 (2.78) in 3.2 (5.2) s | 57.81 (76.28) in 11.3 (11.5) s | 0.41 (0.92) in 301 (301) s, proven 0/3 |
| 16 | 100% | 14.0 (15.0) | 5.24 (10.04) | 5.29 (9.67) in 2.2 (2.7) s | 2.11 (6.33) in 2.5 (3.0) s | 61.40 (69.50) in 10.8 (10.8) s | 38.23 (60.73) in 301 (301) s, proven 0/3 |

The method columns give the % above the best solution any method found for the same workload,
mean (max), and the time taken. That is a lower bound on each method's true gap. Where the MILP
proves no optimum, the optimum lies between the lower bound (the MILP's dual bound or the
independent placement) and the best known solution; the fourth column gives that range.

*Independent* places every chain at its own optimum, ignoring capacity: a lower bound that
violates capacity once the chains compete (max VNFs per switch > capacity). *Greedy* places the
chains one at a time in decreasing order of total rate, each exactly on the switches with capacity
left. *Improvement* then alternates local search (moving one VNF to a free switch, or swapping two
VNFs) with re-placing each chain exactly around the others, until neither lowers the cost.

![exact solve time and heuristic gaps](r6_hardness.png)

## Run

- command: `python -m experiments.r6_hardness`
- date (UTC): 2026-10-30 19:02
- code version: 6304f22
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- workloads: 3 per size; 1000 VM pairs per SFC in A and B, 200 per SFC in C
- time limits: 900 s per single-chain MILP, 300 s per joint MILP
- wall time: 3599 s
