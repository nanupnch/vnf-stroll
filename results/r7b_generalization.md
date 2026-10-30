# R7b: the learned policy on more instances, against time, and on weighted links

The model is R7's, unchanged: trained on unweighted k = 8 instances with 1, 8, 12 and 16 chains of
5 VNFs, one VNF per switch. Gaps are % above the best solution any method found for the instance,
mean (max).

## Finding

- **Unweighted (training setting), 8 chains:** learned (best of 1024, 1.0 s) 0.00% above best known; multi-start (20 orders, 0 s) 0.00%; multi-start matches its cost on 20 of 20 instances, taking 0.025× as long (median).
- **Unweighted (training setting), 12 chains:** learned (best of 1024, 1.4 s) 0.04% above best known; multi-start (20 orders, 57 s) 0.06%; within the learned policy's time multi-start finishes no order on 11 of 20 instances; multi-start matches its cost on 6 of 20 instances, taking 3.5× as long (median), and never within 20 orders on 14.
- **Unweighted (training setting), 16 chains:** learned (best of 1024, 2.0 s) 0.65% above best known; multi-start (20 orders, 46 s) 0.06%; within the learned policy's time multi-start finishes no order on 15 of 20 instances; multi-start matches its cost on 17 of 20 instances, taking 7.4× as long (median), and never within 20 orders on 3.
- **Weighted links (not seen in training), single chains:** greedy decoding optimal on 0% (mean gap 18.81%, max 20.32%); best of 1024 samples optimal on 0% (mean 3.76%).
- **Weighted links (not seen in training), 8 chains:** learned (best of 1024, 1.0 s) 7.24% above best known; multi-start (5 orders, 111 s) 0.00%; within the learned policy's time multi-start finishes no order on 4 of 4 instances; multi-start matches its cost on 4 of 4 instances, taking 21× as long (median).
- **Weighted links (not seen in training), 12 chains:** learned (best of 1024, 1.4 s) 6.69% above best known; multi-start (5 orders, 99 s) 0.00%; within the learned policy's time multi-start finishes no order on 4 of 4 instances; multi-start matches its cost on 4 of 4 instances, taking 13× as long (median).
- **Weighted links (not seen in training), 16 chains:** learned (best of 1024, 1.9 s) 6.53% above best known; multi-start (5 orders, 90 s) 0.00%; within the learned policy's time multi-start finishes no order on 4 of 4 instances; multi-start matches its cost on 4 of 4 instances, taking 8.8× as long (median).

## D. Unweighted k = 8, fresh instances

| method | 8 chains (20 instances) | 12 chains (20 instances) | 16 chains (20 instances) |
|---|---|---|---|
| greedy | 1.20 (2.89) in 0.00 (0.01) s | 2.29 (6.41) in 0.86 (1.92) s | 3.79 (5.85) in 2.13 (2.98) s |
| multi-start, 1 order | 1.20 (2.89) in 0.01 (0.02) s | 2.27 (6.00) in 2.91 (8.36) s | 2.00 (3.79) in 2.45 (3.38) s |
| multi-start, 2 orders | 0.57 (1.77) in 0.03 (0.04) s | 1.48 (4.16) in 5.41 (11.17) s | 1.42 (3.04) in 4.94 (6.20) s |
| multi-start, 3 orders | 0.40 (1.68) in 0.04 (0.06) s | 1.01 (3.85) in 8.38 (14.64) s | 1.11 (3.04) in 7.40 (8.77) s |
| multi-start, 4 orders | 0.40 (1.68) in 0.06 (0.08) s | 0.83 (3.85) in 11.51 (19.00) s | 1.01 (3.04) in 9.61 (11.68) s |
| multi-start, 5 orders | 0.16 (1.68) in 0.07 (0.10) s | 0.67 (2.91) in 14.52 (23.87) s | 0.93 (2.77) in 11.72 (14.18) s |
| multi-start, 6 orders | 0.16 (1.68) in 0.08 (0.11) s | 0.52 (2.91) in 17.30 (28.15) s | 0.75 (2.24) in 13.86 (16.24) s |
| multi-start, 7 orders | 0.16 (1.68) in 0.09 (0.12) s | 0.51 (2.91) in 19.73 (30.79) s | 0.67 (2.24) in 15.88 (18.25) s |
| multi-start, 8 orders | 0.16 (1.68) in 0.11 (0.13) s | 0.38 (2.82) in 22.59 (33.87) s | 0.58 (1.83) in 18.11 (21.03) s |
| multi-start, 9 orders | 0.08 (1.68) in 0.12 (0.15) s | 0.23 (2.37) in 24.54 (37.63) s | 0.52 (1.83) in 20.46 (23.73) s |
| multi-start, 10 orders | 0.08 (1.68) in 0.13 (0.16) s | 0.22 (2.37) in 27.78 (42.71) s | 0.46 (1.83) in 22.58 (25.48) s |
| multi-start, 11 orders | 0.08 (1.68) in 0.14 (0.17) s | 0.11 (0.32) in 30.34 (43.97) s | 0.33 (1.83) in 24.84 (28.16) s |
| multi-start, 12 orders | 0.08 (1.68) in 0.16 (0.19) s | 0.11 (0.32) in 33.26 (46.70) s | 0.28 (1.44) in 27.09 (31.05) s |
| multi-start, 13 orders | 0.00 (0.00) in 0.17 (0.21) s | 0.10 (0.32) in 36.66 (50.91) s | 0.28 (1.44) in 29.44 (33.34) s |
| multi-start, 14 orders | 0.00 (0.00) in 0.18 (0.22) s | 0.09 (0.32) in 39.24 (57.42) s | 0.26 (1.44) in 31.85 (36.24) s |
| multi-start, 15 orders | 0.00 (0.00) in 0.20 (0.23) s | 0.08 (0.32) in 42.27 (58.58) s | 0.22 (1.44) in 34.09 (37.99) s |
| multi-start, 16 orders | 0.00 (0.00) in 0.21 (0.25) s | 0.08 (0.32) in 45.29 (59.63) s | 0.22 (1.44) in 36.51 (40.15) s |
| multi-start, 17 orders | 0.00 (0.00) in 0.22 (0.26) s | 0.08 (0.28) in 47.95 (63.88) s | 0.16 (1.44) in 38.93 (42.52) s |
| multi-start, 18 orders | 0.00 (0.00) in 0.24 (0.30) s | 0.07 (0.28) in 50.46 (66.82) s | 0.16 (1.44) in 41.29 (45.09) s |
| multi-start, 19 orders | 0.00 (0.00) in 0.25 (0.31) s | 0.07 (0.28) in 53.63 (71.06) s | 0.14 (1.04) in 43.61 (48.47) s |
| multi-start, 20 orders | 0.00 (0.00) in 0.26 (0.33) s | 0.06 (0.28) in 56.76 (74.71) s | 0.06 (0.67) in 45.99 (50.92) s |
| cheapest next step | 4.46 (8.37) in 0.00 (0.00) s | 8.00 (11.19) in 0.00 (0.00) s | 7.06 (8.62) in 0.00 (0.00) s |
| learned, greedy decoding | 0.00 (0.00) in 0.01 (0.01) s | 0.19 (0.44) in 0.02 (0.02) s | 0.84 (2.67) in 0.02 (0.03) s |
| learned, best of 16 samples | 0.00 (0.00) in 0.03 (0.03) s | 0.10 (0.32) in 0.04 (0.05) s | 0.75 (2.68) in 0.06 (0.07) s |
| learned, best of 128 samples | 0.00 (0.00) in 0.15 (0.16) s | 0.05 (0.32) in 0.22 (0.23) s | 0.69 (2.54) in 0.30 (0.41) s |
| learned, best of 1024 samples | 0.00 (0.00) in 0.98 (1.05) s | 0.04 (0.21) in 1.45 (1.54) s | 0.65 (2.49) in 1.98 (2.85) s |

Cells: % above the best known solution, mean (max), in seconds, mean (max).

Best known solution above the lower bound: 8 chains 0.00% (max 0.00%), 12 chains 4.50% (max 4.66%), 16 chains 20.42% (max 21.44%).

## E. Weighted links (zero-shot)

| method | 1 chain (20 instances) | 8 chains (4 instances) | 12 chains (4 instances) | 16 chains (4 instances) |
|---|---|---|---|---|
| exact (MILP) | 0.00 (0.00) in 1.92 (2.82) s | – | – | – |
| cheapest next step | 2.38 (3.13) in 0.00 (0.00) s | 7.40 (8.39) in 0.00 (0.00) s | 3.91 (4.65) in 0.00 (0.00) s | 4.66 (5.52) in 0.00 (0.00) s |
| learned, greedy decoding | 18.81 (20.32) in 0.00 (0.00) s | 10.69 (11.29) in 0.01 (0.01) s | 8.97 (10.98) in 0.02 (0.02) s | 9.67 (11.72) in 0.02 (0.02) s |
| learned, best of 16 samples | 8.76 (13.95) in 0.00 (0.01) s | 11.41 (13.73) in 0.03 (0.03) s | 10.66 (11.86) in 0.04 (0.05) s | 10.50 (11.14) in 0.06 (0.06) s |
| learned, best of 128 samples | 6.09 (9.63) in 0.02 (0.02) s | 9.66 (11.37) in 0.15 (0.15) s | 9.24 (10.05) in 0.22 (0.23) s | 8.30 (8.75) in 0.30 (0.31) s |
| learned, best of 1024 samples | 3.76 (6.51) in 0.12 (0.13) s | 7.24 (8.08) in 0.96 (0.97) s | 6.69 (7.38) in 1.43 (1.44) s | 6.53 (7.35) in 1.93 (1.94) s |
| greedy | – | 1.04 (2.34) in 13.00 (15.05) s | 0.73 (0.90) in 15.27 (17.93) s | 3.58 (3.94) in 16.87 (19.59) s |
| multi-start, 1 order | – | 0.31 (1.09) in 19.90 (21.78) s | 0.28 (0.71) in 18.25 (21.13) s | 0.54 (1.10) in 17.23 (19.96) s |
| multi-start, 2 orders | – | 0.21 (0.83) in 45.07 (51.67) s | 0.18 (0.71) in 37.99 (41.13) s | 0.54 (1.10) in 35.95 (37.52) s |
| multi-start, 3 orders | – | 0.00 (0.00) in 66.23 (75.81) s | 0.18 (0.71) in 56.76 (60.71) s | 0.19 (0.78) in 53.58 (54.79) s |
| multi-start, 4 orders | – | 0.00 (0.00) in 87.44 (92.53) s | 0.00 (0.00) in 79.65 (88.86) s | 0.19 (0.78) in 71.82 (75.31) s |
| multi-start, 5 orders | – | 0.00 (0.00) in 111.43 (120.84) s | 0.00 (0.00) in 98.81 (107.36) s | 0.00 (0.00) in 90.12 (92.99) s |

Cells: % above the best known solution, mean (max), in seconds, mean (max). For single chains the best known is the exact optimum.

Best known solution above the lower bound: 8 chains 14.00% (max 14.98%), 12 chains 22.84% (max 23.51%), 16 chains 40.02% (max 40.18%).

![quality against time](r7b_generalization.png)

## Run

- command: `python -m experiments.r7b_generalization`
- date (UTC): 2026-10-16 21:12
- code version: 1063afe-dirty
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- model: models/r7_policy.pt (the R7 model, trained on unweighted k = 8 only; 2026-10-13 15:14)
- wall time: 3704 s
