# R10: several chains on held-out instances of several families

Gaps are % above the lower bound of the instance, the larger of the subgradient bound and the
column-generation bound. A method's gap on an instance is the
mean over its 3 runs; tables give the mean (max) over instances. *Seed sd* is the standard deviation
between runs of the same method on the same instance, in the same units. The instances were
generated after the search code was final, and no parameter was changed after they were run.

## Findings

- **How close the best solutions are.** Over all 7 families the best solution found is at most 3.60% above the bound (family F); per family the mean is A 0.02%, C 0.03%, D 0.01%, E 0.87%, F 3.54%, G 0.22%, H 0.78%.
- **Annealing + pairs is ahead in every family.** Chain LNS has the lower mean gap on more instances in no family; annealing + pairs in A, C, D, E, F, G, H. The difference passes a paired test at 5% in A, C, E, G, H.
- **Run-to-run spread.** The seed sd is A 0.02 / 0.04, C 0.26 / 0.48, D 0.28 / 0.63, E 0.16 / 0.45, F 0.05 / 0.08, G 0.10 / 0.46, H 0.28 / 0.70 points (annealing + pairs / chain LNS): differences smaller than this between two single runs mean nothing.
- **Greedy alone** ends A 9.5%, C 8.4%, D 10.5%, E 7.4%, F 13.5%, G 10.0%, H 10.0% above the bound.
- **The two bounds.** Column generation against the subgradient bound: A +0.02% (max +0.02%), C +0.03% (max +0.06%), D +0.00% (max +0.02%), E +0.01% (max +0.01%), F +3.33% (max +3.60%), G +0.01% (max +0.02%), H +0.03% (max +0.09%). The subgradient bound prices most chains by a dynamic program that lets a chain repeat a switch; column generation prices every chain exactly.

## Results

|  | family | instances | best known | greedy | annealing + pairs | seed sd | chain LNS | seed sd | instances won: LNS / annealing | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|---|
| A | data-center chains, 5 VNFs, 1 per switch, 16 chains | 8 | 0.02 (0.03) | 9.51 (12.52) | 0.03 (0.04) | 0.02 | 0.07 (0.11) | 0.04 | 0 / 8 | 0.008 |
| C | data-center chains, 5 VNFs, 2 per switch, 32 chains | 8 | 0.03 (0.08) | 8.39 (10.55) | 0.21 (0.35) | 0.26 | 0.72 (1.10) | 0.48 | 0 / 8 | 0.008 |
| D | pod chains, 5 VNFs, 1 per switch, 16 chains | 8 | 0.01 (0.05) | 10.53 (13.67) | 0.29 (0.52) | 0.28 | 0.59 (1.30) | 0.63 | 2 / 6 | 0.078 |
| E | pod chains, 5 VNFs, 2 per switch, 32 chains | 8 | 0.87 (1.13) | 7.42 (8.72) | 1.05 (1.20) | 0.16 | 1.56 (1.90) | 0.45 | 0 / 8 | 0.008 |
| F | data-center chains, 7 VNFs, 1 per switch, 11 chains | 8 | 3.54 (3.60) | 13.55 (15.76) | 3.60 (3.66) | 0.05 | 3.64 (3.72) | 0.08 | 2 / 6 | 0.055 |
| G | data-center chains of 3, 5 and 7 VNFs, 1 per switch, 16 chains | 8 | 0.22 (0.33) | 9.99 (11.68) | 0.32 (0.36) | 0.10 | 1.02 (1.60) | 0.46 | 0 / 8 | 0.008 |
| H | weighted links (a tree per instance), data-center chains, 5 VNFs, 1 per switch, 16 chains | 8 | 0.78 (1.07) | 10.00 (11.39) | 0.99 (1.37) | 0.28 | 1.76 (2.34) | 0.70 | 0 / 8 | 0.008 |

*Best known* is the best run of any method. *Instances won* compares the two methods' mean gaps per
instance; the Wilcoxon signed-rank test is on those paired differences.

## Time

|  | budget T (s) | greedy (s) | subgradient bound (s) | column generation (s) | column generation converged |
|---|---|---|---|---|---|
| A | 20 | 0.04 | 23 | 7 | 8/8 |
| C | 20 | 0.10 | 49 | 10 | 8/8 |
| D | 20 | 0.04 | 22 | 5 | 8/8 |
| E | 20 | 0.11 | 56 | 6 | 8/8 |
| F | 20 | 0.05 | 49 | 11 | 8/8 |
| G | 20 | 0.05 | 33 | 9 | 8/8 |
| H | 60 | 0.06 | 48 | 24 | 8/8 |

## Run

- command: `python -m experiments.r10_families --report-only`
- date (UTC): 2026-11-16 03:43
- code version: 6f15c26-dirty
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- runs: 3 at a time; wall-clock budgets are shared with the other workers
- wall time: 0 s (report only)
