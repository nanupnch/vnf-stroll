# R8: lower bound and heuristics for several chains at equal time

Gaps are % above the Lagrangian lower bound, mean (max) over instances; '–' means the method had
no solution yet at that time on some instance (count in brackets). Times include the greedy start.
A result counts at time t if it was recorded by t + 0.02 T: methods check the clock between steps,
and tabu search reports only when it stops.

## Findings

- **The bound is tight.** On every instance some method ends within 2.33% of the Lagrangian bound, so the optimum is known to that accuracy: within 0.32% unweighted on k = 8, 2.33% weighted, 1.53% on k = 16.
- **Every switch used (16 chains on k = 8, 64 on k = 16): annealing followed by pair descent is best.** At T it is 0.05% above the bound unweighted, 1.85% weighted and 1.25% on k = 16; annealing alone 0.59%, 3.60% and 3.33%. With every switch taken, a chain cannot move without displacing another, and re-solving two chains jointly is the move that does that well.
- **Free switches left (8 chains on k = 8, 32 on k = 16): re-placing whole chains is best.** Multi-start reaches 0.00% and 0.00%; on k = 16 annealing, pair descent and tabu all stay at greedy's 1.10%. Greedy is then a local optimum for single moves and swaps, and the pair re-solve looks at only two free switches beyond the pair's own.
- **The learned policy needs the pair pass at full use.** Alone it is 0.00%, 0.29% and 5.19% above the bound at 8, 12 and 16 chains unweighted, and 12.88% at 16 chains weighted (links it was not trained on). Followed by pair descent it is 0.07% and 2.43%, and it gets there within half the budget.
- **Tabu search lags.** At 16 chains it ends 6.06% unweighted and 4.97% weighted: on unweighted links many moves cost nothing, and it walks those plateaus.
- **Greedy's time matters.** It takes 15–21 s of the 60 s on weighted links and about 60 s of the 300 s at 64 chains on k = 16, and every method but the learned one starts after it.
- **R7b's reference was weak at full use.** On the same instances R7b's best known solution is 4.46% (max 5.24%) above R8's at 16 chains unweighted and 4.03% weighted, so R7b's gaps for the learned policy and multi-start at 16 chains were measured against a target that much too high; the gaps here, to the bound, replace them.

## D. Unweighted k = 8 (T = 20 s)

| method | 8 chains, 0.25T | 8 chains, 0.5T | 8 chains, 1T | 12 chains, 0.25T | 12 chains, 0.5T | 12 chains, 1T | 16 chains, 0.25T | 16 chains, 0.5T | 16 chains, 1T |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 1.20 (2.89) | 1.20 (2.89) | 1.20 (2.89) | 2.54 (6.74) | 2.54 (6.74) | 2.54 (6.74) | 8.47 (10.79) | 8.47 (10.79) | 8.47 (10.79) |
| multi-start | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 2.19 (6.74) | 1.58 (6.74) | 0.95 (4.19) | 6.15 (8.18) | 5.62 (7.48) | 5.20 (6.27) |
| annealing | 1.05 (1.77) | 0.87 (1.77) | 0.56 (1.74) | 1.51 (2.97) | 0.94 (2.58) | 0.82 (1.81) | 0.76 (1.26) | 0.66 (0.95) | 0.59 (0.79) |
| annealing + pairs | 1.08 (2.89) | 0.93 (1.71) | 0.86 (1.71) | 1.83 (4.25) | 1.46 (4.25) | 0.90 (2.34) | 0.89 (2.28) | 0.12 (0.84) | 0.05 (0.14) |
| tabu | 1.20 (2.89) | 1.20 (2.89) | 1.20 (2.89) | 2.54 (6.74) | 2.54 (6.74) | 2.53 (6.70) | 8.47 (10.79) | 8.47 (10.79) | 6.06 (8.10) |
| learned | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.29 (0.43) | 0.29 (0.43) | 0.29 (0.43) | 5.19 (5.39) | 5.19 (5.39) | 5.19 (5.39) |
| learned + pairs | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.29 (0.43) | 0.18 (0.32) | 0.18 (0.32) | 5.19 (5.39) | 0.07 (0.18) | 0.07 (0.18) |

- 8 chains: best known 0.00% (max 0.00%) above the bound, bound in 2.2 s (20 instances)
- 12 chains: best known 0.16% (max 0.32%) above the bound, bound in 8.4 s (20 instances)
- 16 chains: best known 0.04% (max 0.09%) above the bound, bound in 10.3 s (20 instances)
- greedy takes 0.0 s (8 chains), 1.1 s (12 chains), 2.3 s (16 chains); its row and the learned row are single results whatever the column.
- learned (1024 samples) takes 1.2 s (8 chains), 1.8 s (12 chains), 2.2 s (16 chains).

## E. Weighted links, k = 8 (T = 60 s)

| method | 8 chains, 0.25T | 8 chains, 0.5T | 8 chains, 1T | 12 chains, 0.25T | 12 chains, 0.5T | 12 chains, 1T | 16 chains, 0.25T | 16 chains, 0.5T | 16 chains, 1T |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 3.34 (4.27) | 3.34 (4.27) | 3.34 (4.27) | 4.15 (4.61) | 4.15 (4.61) | 4.15 (4.61) | 9.75 (10.30) | 9.75 (10.30) | 9.75 (10.30) |
| multi-start | – [2] | 2.60 (3.00) | 2.50 (2.74) | – [4] | 3.69 (3.91) | 3.58 (3.91) | – [4] | 6.53 (7.01) | 6.53 (7.01) |
| annealing | – [2] | 3.20 (3.83) | 2.99 (3.72) | – [4] | 3.23 (3.68) | 3.19 (3.68) | – [4] | 4.04 (4.88) | 3.60 (4.07) |
| annealing + pairs | – [2] | 0.99 (1.61) | 0.85 (1.04) | – [4] | 3.70 (4.61) | 1.76 (2.02) | – [4] | 5.00 (6.26) | 1.85 (2.33) |
| tabu | – [2] | 3.34 (4.27) | 1.30 (1.74) | – [4] | 4.15 (4.61) | 2.41 (2.72) | – [4] | 9.75 (10.30) | 4.97 (5.60) |
| learned | 9.69 (10.57) | 9.69 (10.57) | 9.69 (10.57) | 10.31 (11.42) | 10.31 (11.42) | 10.31 (11.42) | 12.88 (13.54) | 12.88 (13.54) | 12.88 (13.54) |
| learned + pairs | 2.38 (3.17) | 2.38 (3.17) | 2.38 (3.17) | 5.81 (10.09) | 1.53 (1.82) | 1.53 (1.82) | 2.43 (3.28) | 2.43 (3.28) | 2.43 (3.28) |

- 8 chains: best known 0.85% (max 1.04%) above the bound, bound in 7.0 s (4 instances)
- 12 chains: best known 1.53% (max 1.82%) above the bound, bound in 11.6 s (4 instances)
- 16 chains: best known 1.85% (max 2.33%) above the bound, bound in 16.0 s (4 instances)
- greedy takes 15.6 s (8 chains), 19.1 s (12 chains), 21.2 s (16 chains); its row and the learned row are single results whatever the column.
- learned (1024 samples) takes 1.2 s (8 chains), 1.9 s (12 chains), 2.5 s (16 chains).

## F. Unweighted k = 16 (T = 300 s)

| method | 32 chains, 0.25T | 32 chains, 0.5T | 32 chains, 1T | 64 chains, 0.25T | 64 chains, 0.5T | 64 chains, 1T |
|---|---|---|---|---|---|---|
| greedy | 1.10 (1.42) | 1.10 (1.42) | 1.10 (1.42) | 4.05 (4.31) | 4.05 (4.31) | 4.05 (4.31) |
| multi-start | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 3.07 (3.14) | 3.07 (3.14) | 2.96 (3.07) |
| annealing | 1.10 (1.42) | 1.10 (1.42) | 1.10 (1.42) | 3.76 (4.21) | 3.64 (3.86) | 3.33 (3.54) |
| annealing + pairs | 1.10 (1.41) | 1.10 (1.41) | 1.10 (1.41) | 4.05 (4.31) | 2.61 (4.21) | 1.25 (1.53) |
| tabu | 1.10 (1.42) | 1.10 (1.42) | 1.10 (1.41) | 4.05 (4.31) | 4.05 (4.31) | 2.84 (3.32) |

- 32 chains: best known 0.00% (max 0.00%) above the bound, bound in 115.8 s (3 instances)
- 64 chains: best known 1.25% (max 1.53%) above the bound, bound in 1361.4 s (3 instances)
- greedy takes 0.2 s (32 chains), 60.9 s (64 chains); its row and the learned row are single results whatever the column.

## Run

- command: `python -m experiments.r8_bounds --report-only`
- date (UTC): 2026-10-31 09:41
- code version: b9240cb-dirty
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- wall time: 0 s (report only)
