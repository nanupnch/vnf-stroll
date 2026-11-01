# R8: lower bound and heuristics for several chains at equal time

Gaps are % above the Lagrangian lower bound, mean (max) over instances; '–' means the method had
no solution yet at that time on some instance (count in brackets). Times include the greedy start.
A result counts at time t if it was recorded by t + 0.02 T: methods check the clock between steps,
and tabu search reports only when it stops.

## Findings

- **The bound is tight.** On every instance some method ends within 1.53% of the Lagrangian bound, so the optimum is known to that accuracy: within 0.22% unweighted on k = 8, 1.46% weighted, 1.53% on k = 16. Pricing exactly the chains whose dynamic-program placement repeats a switch raises the bound by about 0.3 points (0.29-0.37) on weighted links, where such placements are common.
- **Chain LNS is the one method that is never far behind.** At T it is 0.00%, 0.13% and 0.09% above the bound unweighted (8, 12, 16 chains), 0.28%, 1.05% and 1.74% weighted, 0.00% and 1.68% on k = 16; more than 0.05 points behind the best other method only in E, 16 chains (+0.20), F, 64 chains (+0.43). Its parts each matter: placing a chain by branch and bound takes 2-5 ms where the exact solvers took 30-830 ms on k = 8 (so greedy on weighted links takes under a second instead of 15-21 s); breaking ties at random lets equally cheap placements leave different switches to the other chains, which is what got 8 chains on k = 8 from 1.4-1.6% to the optimum; restarts and pair descent cover the rest.
- **Every switch used (16 chains on k = 8, 64 on k = 16): annealing followed by pair descent is best.** At T it is 0.04% above the bound unweighted, 1.54% weighted and 1.25% on k = 16; annealing alone 0.58%, 3.28% and 3.33%. With every switch taken, a chain cannot move without displacing another, and re-solving two chains jointly is the move that does that well.
- **Free switches left (8 chains on k = 8, 32 on k = 16): re-placing whole chains is best.** Multi-start reaches 0.00% and 0.00%, chain LNS 0.00% and 0.00%; on k = 16 annealing, pair descent and tabu all stay at greedy's 1.10%. Greedy is then a local optimum for single moves and swaps, and the pair re-solve looks at only two free switches beyond the pair's own.
- **The learned policy needs the pair pass at full use.** Alone it is 0.00%, 0.28% and 5.18% above the bound at 8, 12 and 16 chains unweighted, and 12.53% at 16 chains weighted (links it was not trained on). Followed by pair descent it is 0.06% and 2.12%, and it gets there within half the budget.
- **Tabu search lags.** At 16 chains it ends 6.05% unweighted and 4.65% weighted: on unweighted links many moves cost nothing, and it walks those plateaus.
- **Greedy's time matters.** With the exact solvers it takes 15-21 s of the 60 s on weighted links and about 60 s of the 300 s at 64 chains on k = 16, and every method but the learned one and chain LNS starts after it.
- **R7b's reference was weak at full use.** On the same instances R7b's best known solution is 4.47% (max 5.26%) above R8's at 16 chains unweighted and 4.32% weighted, so R7b's gaps for the learned policy and multi-start at 16 chains were measured against a target that much too high; the gaps here, to the bound, replace them.

## D. Unweighted k = 8 (T = 20 s)

| method | 8 chains, 0.25T | 8 chains, 0.5T | 8 chains, 1T | 12 chains, 0.25T | 12 chains, 0.5T | 12 chains, 1T | 16 chains, 0.25T | 16 chains, 0.5T | 16 chains, 1T |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 1.20 (2.89) | 1.20 (2.89) | 1.20 (2.89) | 2.54 (6.74) | 2.54 (6.74) | 2.54 (6.74) | 8.46 (10.78) | 8.46 (10.78) | 8.46 (10.78) |
| multi-start | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 2.18 (6.74) | 1.58 (6.74) | 0.94 (4.19) | 6.15 (8.17) | 5.62 (7.47) | 5.19 (6.25) |
| annealing | 1.05 (1.77) | 0.87 (1.77) | 0.56 (1.74) | 1.51 (2.97) | 0.94 (2.57) | 0.81 (1.81) | 0.75 (1.25) | 0.65 (0.95) | 0.58 (0.78) |
| annealing + pairs | 1.08 (2.89) | 0.93 (1.71) | 0.86 (1.71) | 1.82 (4.25) | 1.46 (4.25) | 0.90 (2.34) | 0.88 (2.27) | 0.11 (0.84) | 0.04 (0.13) |
| tabu | 1.20 (2.89) | 1.20 (2.89) | 1.20 (2.89) | 2.54 (6.74) | 2.54 (6.74) | 2.53 (6.69) | 8.46 (10.78) | 8.46 (10.78) | 6.05 (8.10) |
| learned | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.28 (0.43) | 0.28 (0.43) | 0.28 (0.43) | 5.18 (5.39) | 5.18 (5.39) | 5.18 (5.39) |
| learned + pairs | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.28 (0.43) | 0.18 (0.32) | 0.18 (0.32) | 5.18 (5.39) | 0.06 (0.17) | 0.06 (0.17) |
| chain LNS | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.54 (1.82) | 0.24 (1.20) | 0.13 (0.34) | 0.95 (5.99) | 0.09 (0.23) | 0.09 (0.23) |

- 8 chains: best known 0.00% (max 0.00%) above the bound, bound in 11.8 s (20 instances)
- 12 chains: best known 0.09% (max 0.22%) above the bound, bound in 19.8 s (20 instances)
- 16 chains: best known 0.03% (max 0.08%) above the bound, bound in 27.1 s (20 instances)
- greedy takes 0.0 s (8 chains), 1.1 s (12 chains), 2.3 s (16 chains); its row and the learned row are single results whatever the column.
- learned (1024 samples) takes 1.2 s (8 chains), 1.8 s (12 chains), 2.2 s (16 chains).

## E. Weighted links, k = 8 (T = 60 s)

| method | 8 chains, 0.25T | 8 chains, 0.5T | 8 chains, 1T | 12 chains, 0.25T | 12 chains, 0.5T | 12 chains, 1T | 16 chains, 0.25T | 16 chains, 0.5T | 16 chains, 1T |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 2.99 (3.89) | 2.99 (3.89) | 2.99 (3.89) | 3.79 (4.28) | 3.79 (4.28) | 3.79 (4.28) | 9.41 (9.95) | 9.41 (9.95) | 9.41 (9.95) |
| multi-start | – [2] | 2.24 (2.63) | 2.14 (2.36) | – [4] | 3.34 (3.53) | 3.23 (3.53) | – [4] | 6.20 (6.67) | 6.20 (6.67) |
| annealing | – [2] | 2.84 (3.51) | 2.63 (3.34) | – [4] | 2.87 (3.30) | 2.84 (3.30) | – [4] | 3.71 (4.55) | 3.28 (3.74) |
| annealing + pairs | – [2] | 0.64 (1.24) | 0.50 (0.67) | – [4] | 3.35 (4.28) | 1.42 (1.65) | – [4] | 4.67 (5.96) | 1.54 (2.04) |
| tabu | – [2] | 2.99 (3.89) | 0.95 (1.42) | – [4] | 3.79 (4.28) | 2.06 (2.35) | – [4] | 9.41 (9.95) | 4.65 (5.26) |
| learned | 9.31 (10.16) | 9.31 (10.16) | 9.31 (10.16) | 9.93 (11.07) | 9.93 (11.07) | 9.93 (11.07) | 12.53 (13.20) | 12.53 (13.20) | 12.53 (13.20) |
| learned + pairs | 2.03 (2.79) | 2.03 (2.79) | 2.03 (2.79) | 5.44 (9.68) | 1.19 (1.44) | 1.19 (1.44) | 2.12 (2.98) | 2.12 (2.98) | 2.12 (2.98) |
| chain LNS | 0.60 (1.40) | 0.57 (1.29) | 0.28 (0.60) | 1.67 (2.24) | 1.05 (1.92) | 1.05 (1.92) | 1.74 (2.18) | 1.74 (2.18) | 1.74 (2.18) |

- 8 chains: best known 0.24% (max 0.55%) above the bound, bound in 22.3 s (4 instances)
- 12 chains: best known 0.87% (max 1.21%) above the bound, bound in 35.2 s (4 instances)
- 16 chains: best known 1.25% (max 1.46%) above the bound, bound in 47.6 s (4 instances)
- greedy takes 15.6 s (8 chains), 19.1 s (12 chains), 21.2 s (16 chains); its row and the learned row are single results whatever the column.
- learned (1024 samples) takes 1.2 s (8 chains), 1.9 s (12 chains), 2.5 s (16 chains).

## F. Unweighted k = 16 (T = 300 s)

| method | 32 chains, 0.25T | 32 chains, 0.5T | 32 chains, 1T | 64 chains, 0.25T | 64 chains, 0.5T | 64 chains, 1T |
|---|---|---|---|---|---|---|
| greedy | 1.10 (1.42) | 1.10 (1.42) | 1.10 (1.42) | 4.04 (4.30) | 4.04 (4.30) | 4.04 (4.30) |
| multi-start | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 3.07 (3.14) | 3.07 (3.14) | 2.95 (3.07) |
| annealing | 1.10 (1.42) | 1.10 (1.42) | 1.10 (1.42) | 3.75 (4.21) | 3.64 (3.86) | 3.33 (3.53) |
| annealing + pairs | 1.10 (1.41) | 1.10 (1.41) | 1.10 (1.41) | 4.04 (4.30) | 2.61 (4.21) | 1.25 (1.53) |
| tabu | 1.10 (1.42) | 1.10 (1.42) | 1.10 (1.41) | 4.04 (4.30) | 4.04 (4.30) | 2.84 (3.32) |
| chain LNS | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 4.03 (4.34) | 1.68 (2.08) | 1.68 (2.08) |

- 32 chains: best known 0.00% (max 0.00%) above the bound, bound in 129.1 s (3 instances)
- 64 chains: best known 1.25% (max 1.53%) above the bound, bound in 1842.6 s (3 instances)
- greedy takes 0.2 s (32 chains), 60.9 s (64 chains); its row and the learned row are single results whatever the column.

## Run

- command: `python -m experiments.r8_bounds --report-only`
- date (UTC): 2026-10-31 18:42
- code version: 97d2635-dirty
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- wall time: 0 s (report only)
