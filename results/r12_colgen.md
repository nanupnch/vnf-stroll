# R12: column generation for several chains

Gaps are % above the column-generation bound of the instance, mean (max) over the instances of a set.
*Earlier* refers to R8 (sets R8-E) or R10 (sets R10-…). R8's bound came from subgradient steps; R10's is
already the larger of that and a column-generation bound. The earlier best solutions came from
annealing + pairs or chain LNS (R8: also tabu search, multi-start and the learned policy), each within
a budget of 20 s (60 s on weighted links; R8's k = 8 weighted part: 60 s). The method here is not held
to those budgets; the last column gives its time.

## Findings

- **The bound.** Column generation converges on 68 of 68 instances. Against the earlier bound of the same instance it ranges from +0.000% to +0.080%. Mean time R10-A 7 s, R10-C 11 s, R10-D 5 s, R10-E 7 s, R10-F 13 s, R10-G 10 s, R10-H 26 s, R8-E, 12 chains 5 s, R8-E, 16 chains 22 s, R8-E, 8 chains 2 s.
- **Weighted links: most of the earlier gap was the search's.** Earlier best solutions were 0.78% (R10-H), 0.85% (R8-E, 12 chains), 1.19% (R8-E, 16 chains), 0.22% (R8-E, 8 chains) above this bound; the method here ends 0.31% (max 0.81%), 0.03% (max 0.07%), 0.24% (max 0.38%), 0.03% (max 0.07%) above it, +0.46%, +0.81%, +0.94%, +0.19% against the earlier best (positive: cheaper).
- **Unweighted links.** The integer master over the generated columns alone is R10-A 9.5%, R10-C 0.1% (a solution on 1 of 8), R10-D 9.2%, R10-E 0.0%, R10-F 13.5%, R10-G 10.0% above the bound (with equal link costs many placements tie). After the search the method ends 0.02%, 0.01%, 0.00%, 0.00%, 3.64%, 0.09% above the bound; the earlier best was 0.02%, 0.03%, 0.01%, 0.87%, 3.54%, 0.22%.
- **How close the best known solutions are now.** Above the bound, mean (max): R10-A 0.01% (0.03%); R10-C 0.01% (0.02%); R10-D 0.00% (0.02%); R10-E 0.00% (0.00%); R10-F 3.54% (3.60%); R10-G 0.09% (0.16%); R10-H 0.31% (0.81%); R8-E, 12 chains 0.03% (0.07%); R8-E, 16 chains 0.24% (0.38%); R8-E, 8 chains 0.03% (0.07%).

## Results

| instances | count | bound: % above the earlier bound | earlier best, above the earlier bound | earlier best, above this bound | integer master over the columns | after search and second master | best known now | this method against the earlier best (% cheaper) | column generation converged | bound (s) | whole method (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R10-A: data-center chains, 5 VNFs, 1 per switch, 16 chains | 8 | +0.000 (+0.000) | 0.02 (0.03) | 0.02 (0.03) | 9.51 (12.52) | 0.02 (0.04) | 0.01 (0.03) | +0.00 | 8/8 | 7 | 38 |
| R10-C: data-center chains, 5 VNFs, 2 per switch, 32 chains | 8 | +0.000 (+0.000) | 0.03 (0.08) | 0.03 (0.08) | 0.07 (0.07); found on 1 of 8 | 0.01 (0.02) | 0.01 (0.02) | +0.03 | 8/8 | 11 | 96 |
| R10-D: pod chains, 5 VNFs, 1 per switch, 16 chains | 8 | +0.000 (+0.000) | 0.01 (0.05) | 0.01 (0.05) | 9.24 (13.67) | 0.00 (0.02) | 0.00 (0.02) | +0.01 | 8/8 | 5 | 57 |
| R10-E: pod chains, 5 VNFs, 2 per switch, 32 chains | 8 | +0.000 (+0.000) | 0.87 (1.13) | 0.87 (1.13) | 0.01 (0.02) | 0.00 (0.00) | 0.00 (0.00) | +0.86 | 8/8 | 7 | 46 |
| R10-F: data-center chains, 7 VNFs, 1 per switch, 11 chains | 8 | +0.000 (+0.000) | 3.54 (3.60) | 3.54 (3.60) | 13.55 (15.76) | 3.64 (3.87) | 3.54 (3.60) | -0.10 | 8/8 | 13 | 49 |
| R10-G: data-center chains of 3, 5 and 7 VNFs, 1 per switch, 16 chains | 8 | +0.000 (+0.000) | 0.22 (0.33) | 0.22 (0.33) | 9.99 (11.68) | 0.09 (0.16) | 0.09 (0.16) | +0.13 | 8/8 | 10 | 52 |
| R10-H: weighted links (a tree per instance), data-center chains, 5 VNFs, 1 per switch, 16 chains | 8 | +0.000 (+0.000) | 0.78 (1.07) | 0.78 (1.07) | 0.36 (1.02) | 0.31 (0.81) | 0.31 (0.81) | +0.46 | 8/8 | 26 | 48 |
| R8-E, 12 chains | 4 | +0.014 (+0.018) | 0.87 (1.21) | 0.85 (1.19) | 0.03 (0.07) | 0.03 (0.07) | 0.03 (0.07) | +0.81 | 4/4 | 5 | 26 |
| R8-E, 16 chains | 4 | +0.058 (+0.080) | 1.25 (1.46) | 1.19 (1.41) | 0.38 (0.63) | 0.24 (0.38) | 0.24 (0.38) | +0.94 | 4/4 | 22 | 47 |
| R8-E, 8 chains | 4 | +0.024 (+0.038) | 0.24 (0.55) | 0.22 (0.53) | 0.03 (0.07) | 0.03 (0.07) | 0.03 (0.07) | +0.19 | 4/4 | 2 | 22 |

*Integer master over the columns*: the best joint placement that uses only placements generated while
computing the bound (60 s limit; the solver is not given a starting solution, and where it finds none the
greedy start is used instead). *After search and second master*: pair descent and 20 s of chain LNS from it,
then the integer master over all placements met. *Best known now*: the better of the earlier best and this method.

## Run

- command: `python -m experiments.r12_colgen --report-only`
- date (UTC): 2026-11-16 04:05
- code version: 6f15c26-dirty
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- runs: 3 at a time
- wall time: 0 s (report only)
