# R9: the links under the optimal chain, and several copies of the chain

Costs are per unit of traffic (hops, since links are unweighted). The load of a link is the total
rate crossing it in both directions under equal-cost multipath routing, as a share of the total
rate Λ of all VM pairs: a value of 1 means the link carries as much as all VM pairs send together.

## Findings

- **One chain concentrates the traffic on a few links.** Every link between two VNFs carries all of the traffic. The busiest link carries 1.13 Λ, 30–47 times the busiest link when the VM pairs talk directly (0.028 Λ), and the traffic volume is 2.9–5.1 times the direct volume (n = 3–9). Eq. 1 counts rate × distance and takes the links to have room for this.
- **Copies lower the cost and spread the load.** With the paper's workload, copies save n = 3: 18% with 8 copies, 22% with 16; no number of copies can save more than 25%; n = 5: 15% with 8 copies, 16% with 16; no number of copies can save more than 24%; n = 7: 11% with 8 copies, 11% with 11; no number of copies can save more than 20%. The busiest link falls from 1.13 Λ to 0.29 Λ with 8 copies and 0.16 Λ with 16 (n = 3), still 6 times direct routing: a copy that serves one pod still funnels that pod's traffic through its own links.
- **When a busy pod moves, copies that stay in place do better than a chain that follows it.** Against one chain left in place, re-placing the chain optimally every epoch, with migration free, and copies that never move: q = 0.6, n = 3: re-placing saves 2.6%, 8 copies 18.2%; q = 0.6, n = 5: re-placing saves 2.0%, 8 copies 14.4%; q = 0.8, n = 3: re-placing saves 11.5%, 8 copies 18.2%; q = 0.8, n = 5: re-placing saves 9.2%, 8 copies 14.4%.

## A. Links: direct routing against the optimal chain

|  | hops per unit of traffic | × direct | busiest link (share of Λ) | × the busiest link of direct routing | links busier than any link of direct routing |
|---|---|---|---|---|---|
| no chain (direct) | 2.75 | 1.0 | 0.0279 | 1 | 0 |
| optimal chain, n = 3 | 8.00 | 2.9 | 1.128 (1.101–1.154) | 41 (30–47) | 48 |
| optimal chain, n = 5 | 10.00 | 3.6 | 1.129 (1.101–1.151) | 41 (31–46) | 57 |
| optimal chain, n = 7 | 12.00 | 4.4 | 1.129 (1.111–1.147) | 41 (31–47) | 64 |
| optimal chain, n = 9 | 14.00 | 5.1 | 1.131 (1.113–1.143) | 41 (31–46) | 66 |

Mean (min–max) over 20 workloads; 384 links.

## B. Copies of the chain

### paper (80% of pairs in a rack)

| n | copies | cost per unit | saving % | bound for any number of copies | busiest link (share of Λ) | × the busiest link of direct routing |
|---|---|---|---|---|---|---|
| 3 | 1 | 8.000 | 0.0 | 5.964 | 1.128 | 41 |
| 3 | 2 | 7.759 | 3.0 | 5.964 | 0.994 | 36 |
| 3 | 4 | 7.317 | 8.5 | 5.964 | 0.763 | 27 |
| 3 | 8 | 6.526 | 18.4 | 5.964 | 0.288 | 10 |
| 3 | 16 | 6.231 | 22.1 | 5.964 | 0.159 | 6 |
| 5 | 1 | 10.000 | 0.0 | 7.611 | 1.131 | 41 |
| 5 | 2 | 9.764 | 2.4 | 7.611 | 1.012 | 36 |
| 5 | 4 | 9.325 | 6.8 | 7.611 | 0.782 | 28 |
| 5 | 8 | 8.550 | 14.5 | 7.611 | 0.370 | 13 |
| 5 | 16 | 8.364 | 16.4 | 7.611 | 0.229 | 8 |
| 7 | 1 | 12.000 | 0.0 | 9.611 | 1.128 | 40 |
| 7 | 2 | 11.759 | 2.0 | 9.611 | 1.003 | 36 |
| 7 | 4 | 11.317 | 5.7 | 9.611 | 0.757 | 27 |
| 7 | 8 | 10.657 | 11.2 | 9.611 | 0.410 | 15 |
| 7 | 11 | 10.656 | 11.2 | 9.611 | 0.409 | 15 |

### Facebook locality (Roy et al. 2015)

| n | copies | cost per unit | saving % | bound for any number of copies | busiest link (share of Λ) | × the busiest link of direct routing |
|---|---|---|---|---|---|---|
| 3 | 1 | 8.000 | 0.0 | 4.595 | 1.129 | 41 |
| 3 | 2 | 7.754 | 3.1 | 4.595 | 0.994 | 36 |
| 3 | 4 | 7.303 | 8.7 | 4.595 | 0.734 | 26 |
| 3 | 8 | 6.460 | 19.2 | 4.595 | 0.265 | 10 |
| 3 | 16 | 6.134 | 23.3 | 4.595 | 0.171 | 6 |
| 5 | 1 | 10.000 | 0.0 | 6.300 | 1.132 | 41 |
| 5 | 2 | 9.754 | 2.5 | 6.300 | 1.008 | 36 |
| 5 | 4 | 9.309 | 6.9 | 6.300 | 0.786 | 28 |
| 5 | 8 | 8.422 | 15.8 | 6.300 | 0.312 | 11 |
| 5 | 16 | 8.304 | 17.0 | 6.300 | 0.234 | 8 |
| 7 | 1 | 12.000 | 0.0 | 8.300 | 1.136 | 41 |
| 7 | 2 | 11.754 | 2.1 | 8.300 | 1.006 | 36 |
| 7 | 4 | 11.306 | 5.8 | 8.300 | 0.766 | 27 |
| 7 | 8 | 10.656 | 11.2 | 8.300 | 0.413 | 15 |
| 7 | 11 | 10.651 | 11.2 | 8.300 | 0.410 | 15 |

Mean over 10 workloads. Costs for R copies come from a heuristic (copies added one at a time, then
re-assignment and exact re-placement of each copy), so they are upper bounds on the best cost with R copies;
the bound is every VM pair on the best chain it could have alone.

![cost and busiest link against the number of copies](r9_replicas.png)

## C. A busy pod that moves: copies or migration

| policy | q = 0.6, n = 3: cost | q = 0.6, n = 5: cost | q = 0.8, n = 3: cost | q = 0.8, n = 5: cost | q = 0.6, n = 3: busiest link | q = 0.6, n = 5: busiest link | q = 0.8, n = 3: busiest link | q = 0.8, n = 5: busiest link |
|---|---|---|---|---|---|---|---|---|
| one chain, left in place | 8.000 | 10.000 | 8.000 | 10.000 | 1.60 | 1.60 | 1.80 | 1.80 |
| one chain, re-placed every epoch for free | 7.795 | 9.795 | 7.077 | 9.077 | 1.20 | 1.20 | 1.26 | 1.26 |
| 2 copies, left in place | 7.778 | 9.778 | 7.782 | 9.782 | 1.43 | 1.55 | 1.77 | 1.75 |
| 4 copies, left in place | 7.350 | 9.354 | 7.356 | 9.357 | 1.33 | 1.45 | 1.42 | 1.57 |
| 8 copies, left in place | 6.540 | 8.565 | 6.544 | 8.561 | 0.70 | 1.27 | 0.93 | 1.50 |

Each of the 8 pods is the busy one for one epoch: a share q of the traffic has its source there.
Cost: total over the epochs per unit of traffic; busiest link: the largest share of an epoch's Λ on one link.
Chains and copies that stay in place are placed for the mean traffic. Mean over 5 workloads.

## Run

- command: `python -m experiments.r9_replicas`
- date (UTC): 2026-11-16 03:46
- code version: 6f15c26-dirty
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- fat-tree: k = 8, unweighted, 1000 VM pairs
- workloads: A 20, B 10 per workload type, C 5 per q
- wall time: 127 s
