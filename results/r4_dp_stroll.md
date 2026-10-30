# R4: DP-Stroll (Algo. 2) against the exact TOP-1 optimum

Algo. 2 is implemented as printed (`vnfstroll/heuristics/dp_stroll.py`): on the complete graph of
shortest-path costs over {s, t} ∪ switches it keeps, for every node and stroll length, one cheapest
stroll to t that never traverses an edge twice in a row, and it increases r from n + 1 until the
traced stroll visits n distinct switches. The pseudocode leaves open the order of the switches, which
decides ties, and puts no bound on r. Here r stops at n + 61; a run that still has fewer than n
distinct switches counts as a failure. The no-revisit rule, which is not in the paper, also skips any
stroll that contains the current node anywhere.

The *gap* is the Eq. 1 cost of the returned placement over the exact optimum, minus 1. Algo. 2
itself returns c(s, t, r), the cost of the whole stroll; its gap is in the CSV and in the Fig. 7 table.

## Finding

- **Unweighted, k = 8, sampled pairs.**
  - as printed, first tie, core-agg-edge order: fails from n = 7 (up to 100% of runs at one n); successful runs are optimal 88% of the time, mean gap 3.14%, max 33.3%.
  - as printed, first tie, edge-agg-core order: fails from n = 5 (up to 100% of runs at one n); successful runs are optimal 76% of the time, mean gap 5.90%, max 66.7%.
  - as printed, random tie: never fails; successful runs are optimal 81% of the time, mean gap 3.61%, max 50.0%.
  - no-revisit rule (not in the paper): never fails; successful runs are optimal 86% of the time, mean gap 2.70%, max 33.3%.
- **Weighted, k = 8.**
  - as printed, first tie, core-agg-edge order: fails from n = 5 (up to 75% of runs at one n); successful runs are optimal 72% of the time, mean gap 1.70%, max 18.0%.
  - no-revisit rule (not in the paper): never fails; successful runs are optimal 74% of the time, mean gap 0.91%, max 9.0%.

## Unweighted, k = 4, all pairs (240 pairs)

Failures (% of runs):

| variant \ n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| printed, first tie, c-a-e | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 60 | 100 | 100 | 100 | 100 | 100 |
| printed, first tie, e-a-c | 0 | 0 | 0 | 0 | 3 | 5 | 5 | 47 | 47 | 47 | 100 | 100 | 100 |
| printed, random tie | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no-revisit (not in paper) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Mean gap of the returned placement (% above the optimum, successful runs):

| variant \ n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| printed, first tie, c-a-e | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | – | – | – | – | – |
| printed, first tie, e-a-c | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | 2.6 | 4.6 | 0.0 | 20.0 | 16.7 | – | – | – |
| printed, random tie | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 0.9 | 0.6 | 5.8 | 8.5 | 6.3 | 13.9 | 11.4 | 18.5 |
| no-revisit (not in paper) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.0 | 5.3 | 7.2 | 6.7 | 4.8 | 7.6 |

## Unweighted, k = 8, sampled pairs (150 pairs)

Failures (% of runs):

| variant \ n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| printed, first tie, c-a-e | 0 | 0 | 0 | 0 | 0 | 0 | 23 | 69 | 100 | 100 | 100 | 100 | 100 |
| printed, first tie, e-a-c | 0 | 0 | 0 | 0 | 5 | 11 | 12 | 31 | 69 | 72 | 100 | 100 | 100 |
| printed, random tie | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no-revisit (not in paper) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Mean gap of the returned placement (% above the optimum, successful runs):

| variant \ n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| printed, first tie, c-a-e | 0.0 | 0.0 | 0.0 | 0.0 | 5.6 | 8.3 | 10.9 | 0.0 | – | – | – | – | – |
| printed, first tie, e-a-c | 0.0 | 0.0 | 0.0 | 0.0 | 7.3 | 13.9 | 12.2 | 9.0 | 20.0 | 16.7 | – | – | – |
| printed, random tie | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5.0 | 7.7 | 6.0 | 6.5 | 3.4 | 5.9 | 5.0 | 7.4 |
| no-revisit (not in paper) | 0.0 | 0.0 | 0.0 | 0.0 | 5.6 | 0.0 | 6.2 | 0.0 | 6.7 | 8.3 | 5.6 | 0.0 | 2.8 |

## Weighted, k = 8 (12 pairs)

Failures (% of runs):

| variant \ n | 3 | 5 | 7 | 9 | 11 | 13 |
|---|---|---|---|---|---|---|
| printed, first tie, c-a-e | 0 | 8 | 17 | 58 | 58 | 75 |
| no-revisit (not in paper) | 0 | 0 | 0 | 0 | 0 | 0 |

Mean gap of the returned placement (% above the optimum, successful runs):

| variant \ n | 3 | 5 | 7 | 9 | 11 | 13 |
|---|---|---|---|---|---|---|
| printed, first tie, c-a-e | 0.0 | 2.7 | 1.9 | 3.6 | 0.8 | 2.5 |
| no-revisit (not in paper) | 0.0 | 0.8 | 1.1 | 0.4 | 0.8 | 2.4 |

## Fig. 7 setting: k = 8, the paper's VM-pair mix

Mean cost returned by Algo. 2, c(s, t, r), over the mean optimum, with pair types weighted as in the
paper's workload (same rack 0.805, same pod 0.019, cross pod 0.176).
A variant that fails on some pairs is shown with its failure probability instead.

| n | paper, DP-Stroll ÷ Optimal | printed, first tie, c-a-e | printed, first tie, e-a-c | printed, random tie | no-revisit (not in paper) |
|---|---|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 1.317 | 1.000 | 1.000 | 1.000 | 1.000 |
| 5 | 1.284 | 1.002 | fails 13% | 1.000 | 1.002 |
| 7 | 1.245 | fails 56% | fails 20% | 1.017 | 1.003 |
| 9 | 1.190 | fails 100% | fails 85% | 1.029 | 1.003 |
| 11 | 1.149 | fails 100% | fails 100% | 1.031 | 1.003 |
| 13 | 1.145 | fails 100% | fails 100% | 1.049 | 1.003 |

## Run

- command: `python -m experiments.r4_dp_stroll`
- date (UTC): 2026-10-30 18:02
- code version: 6304f22
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- pairs: k = 4: all 240; k = 8: 50 per type; weighted: 4 per type
- wall time: 557 s
- weighted MILP time: 0.3–88.7 s per instance
