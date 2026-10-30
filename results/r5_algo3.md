# R5: Algo. 3 against the exact TOP optimum (k = 8)

Algo. 3 is implemented as printed (`vnfstroll/heuristics/top_dp.py`): for each pair of switches
(s_i, s_j) with i < j it takes s_i as ingress and s_j as egress, joins them by the DP-Stroll
(Algo. 2: first tie, core-agg-edge order) through n − 2 distinct other switches, and keeps the pair
with the smallest A(s_i) + B(s_j) + Λ·(inner stroll cost). *Both orientations* also tries j < i;
*no-revisit, both orientations* also gives the DP-Stroll the no-revisit rule of R4, which is not in
the paper: it skips any stored stroll that already contains the current switch;
*exact inner stroll* keeps the printed loops but replaces the DP-Stroll by the exact inner stroll,
which isolates the effect of the loop bounds. Gaps are the Eq. 1 cost of the returned placement over
the exact optimum, minus 1, shown as mean (max) in %. Algo. 3 ranks pairs by the inner stroll's cost,
revisits included, so the placement it returns can cost less than the value it minimizes, and trying
more pairs does not always give a cheaper placement.

## Finding

- **The paper's workload on unweighted links (the settings of Fig. 9).**
  - as printed (i < j): mean gap above 1% at n = 9, 11, 12, 13 (up to 21.5%), at most 0.23% elsewhere.
  - both orientations: mean gap above 1% at n = 9, 11, 12, 13 (up to 21.5%), at most 0.14% elsewhere.
  - no-revisit, both orientations: optimal at every n.
  - i < j, exact inner stroll: within 0.23% at every n.
- **Directional traffic: sources in pod 7, destinations in pod 0, unweighted links.**
  - as printed (i < j): mean gap above 1% at n = 3, 5, 7, 9, 10, 11, 12, 13 (up to 25.0%), at most 0.28% elsewhere.
  - both orientations: mean gap above 1% at n = 10, 11, 12, 13 (up to 25.0%), at most 0.00% elsewhere.
  - no-revisit, both orientations: optimal at every n.
  - i < j, exact inner stroll: mean gap above 1% at n = 3, 5, 7, 9, 11, 13 (up to 24.4%), at most 0.28% elsewhere.
- **The paper's workload on weighted links (the setting of Fig. 10).**
  - as printed (i < j): within 1.57% at every n.
  - both orientations: within 1.20% at every n.
  - no-revisit, both orientations: within 1.20% at every n.

## The paper's workload on unweighted links (the settings of Fig. 9)

20 workloads.

| n | as printed (i < j): gap % | both orientations: gap % | no-revisit, both orientations: gap % | i < j, exact inner stroll: gap % | Algo. 3 s (printed) | exact s | paper Fig. 9(b), DP ÷ Optimal |
|---|---|---|---|---|---|---|---|
| 3 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.01 | 0.000 | 1.000 |
| 4 | 0.04 (0.23) | 0.00 (0.00) | 0.00 (0.00) | 0.04 (0.23) | 0.01 | 0.000 | – |
| 5 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.01 | 0.000 | 1.000 |
| 6 | 0.03 (0.19) | 0.00 (0.00) | 0.00 (0.00) | 0.03 (0.19) | 0.02 | 0.000 | – |
| 7 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.05 | 0.000 | 1.000 |
| 8 | 0.03 (0.16) | 0.00 (0.00) | 0.00 (0.00) | 0.03 (0.16) | 0.30 | 0.000 | – |
| 9 | 10.34 (10.60) | 10.24 (10.52) | 0.00 (0.00) | 0.00 (0.00) | 0.85 | 0.001 | 1.000 |
| 10 | 0.02 (0.14) | 0.02 (0.14) | 0.00 (0.00) | 0.02 (0.14) | 1.02 | 0.001 | – |
| 11 | 21.50 (21.71) | 21.46 (21.66) | 0.00 (0.00) | 0.00 (0.00) | 1.12 | 0.000 | 1.000 |
| 12 | 11.56 (11.92) | 21.23 (21.52) | 0.00 (0.00) | 0.02 (0.13) | 1.22 | 0.000 | – |
| 13 | 20.86 (21.07) | 19.43 (19.67) | 0.00 (0.00) | 0.00 (0.00) | 1.24 | 0.000 | – |

## Directional traffic: sources in pod 7, destinations in pod 0, unweighted links

10 workloads.

| n | as printed (i < j): gap % | both orientations: gap % | no-revisit, both orientations: gap % | i < j, exact inner stroll: gap % | Algo. 3 s (printed) | exact s |
|---|---|---|---|---|---|---|
| 3 | 24.40 (24.66) | 0.00 (0.00) | 0.00 (0.00) | 24.40 (24.66) | 0.01 | 0.000 |
| 4 | 0.07 (0.28) | 0.00 (0.00) | 0.00 (0.00) | 0.07 (0.28) | 0.01 | 0.000 |
| 5 | 18.30 (18.50) | 0.00 (0.00) | 0.00 (0.00) | 18.30 (18.50) | 0.01 | 0.000 |
| 6 | 0.05 (0.22) | 0.00 (0.00) | 0.00 (0.00) | 0.05 (0.22) | 0.02 | 0.000 |
| 7 | 14.64 (14.80) | 0.00 (0.00) | 0.00 (0.00) | 14.64 (14.80) | 0.05 | 0.000 |
| 8 | 0.04 (0.18) | 0.00 (0.00) | 0.00 (0.00) | 0.04 (0.18) | 0.30 | 0.000 |
| 9 | 12.20 (12.33) | 0.00 (0.00) | 0.00 (0.00) | 12.20 (12.33) | 0.85 | 0.000 |
| 10 | 4.02 (4.21) | 4.02 (4.21) | 0.00 (0.00) | 0.04 (0.16) | 1.02 | 0.000 |
| 11 | 24.74 (24.86) | 14.29 (14.29) | 0.00 (0.00) | 10.46 (10.57) | 1.12 | 0.000 |
| 12 | 16.44 (16.62) | 16.44 (16.62) | 0.00 (0.00) | 0.03 (0.14) | 1.21 | 0.000 |
| 13 | 25.00 (25.00) | 25.00 (25.00) | 0.00 (0.00) | 9.15 (9.25) | 1.24 | 0.000 |

## The paper's workload on weighted links (the setting of Fig. 10)

5 workloads.

| n | as printed (i < j): gap % | both orientations: gap % | no-revisit, both orientations: gap % | Algo. 3 s (printed) | exact s | paper Fig. 10(b), DP ÷ Optimal |
|---|---|---|---|---|---|---|
| 3 | 0.08 (0.19) | 0.00 (0.00) | 0.00 (0.00) | 0.01 | 0.511 | 1.067 |
| 5 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.01 | 2.192 | 1.125 |
| 7 | 0.01 (0.07) | 0.00 (0.00) | 0.00 (0.00) | 0.07 | 6.374 | 1.114 |
| 9 | 0.24 (1.04) | 0.19 (0.94) | 0.19 (0.94) | 0.18 | 13.974 | 1.095 |
| 11 | 0.60 (1.57) | 0.32 (1.20) | 0.32 (1.20) | 0.38 | 30.013 | 1.057 |

## Run

- command: `python -m experiments.r5_algo3`
- date (UTC): 2026-10-20 16:43
- code version: 1063afe-dirty
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- workloads: 1000 VM pairs; 20 paper, 10 directional, 5 weighted
- wall time: 808 s
