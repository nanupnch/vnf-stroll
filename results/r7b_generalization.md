# R7b: the learned policy on more instances, against time, and on weighted links

The model is R7's, unchanged: trained on unweighted k = 8 instances with 1, 8, 12 and 16 chains of
5 VNFs, one VNF per switch. Gaps are % above the best solution any method found for the instance,
mean (max).

## Finding

- **Unweighted (training setting), 8 chains:** learned (best of 1024, 1.0 s) 0.00% above best known; multi-start (20 orders, 0 s) 0.00%; multi-start matches its cost on 20 of 20 instances, taking 0.024× as long (median).
- **Unweighted (training setting), 12 chains:** learned (best of 1024, 1.5 s) 0.04% above best known; multi-start (20 orders, 57 s) 0.06%; within the learned policy's time multi-start finishes no order on 11 of 20 instances; multi-start matches its cost on 6 of 20 instances, taking 3.3× as long (median), and never within 20 orders on 14.
- **Unweighted (training setting), 16 chains:** learned (best of 1024, 1.9 s) 0.65% above best known; multi-start (20 orders, 45 s) 0.06%; within the learned policy's time multi-start finishes no order on 17 of 20 instances; multi-start matches its cost on 17 of 20 instances, taking 9.3× as long (median), and never within 20 orders on 3.
- **Weighted links (not seen in training), single chains:** greedy decoding optimal on 0% (mean gap 18.81%, max 20.32%); best of 1024 samples optimal on 0% (mean 3.76%).
- **Weighted links (not seen in training), 8 chains:** learned (best of 1024, 1.0 s) 7.24% above best known; multi-start (5 orders, 111 s) 0.00%; within the learned policy's time multi-start finishes no order on 4 of 4 instances; multi-start matches its cost on 4 of 4 instances, taking 20× as long (median).
- **Weighted links (not seen in training), 12 chains:** learned (best of 1024, 1.5 s) 6.69% above best known; multi-start (5 orders, 99 s) 0.00%; within the learned policy's time multi-start finishes no order on 4 of 4 instances; multi-start matches its cost on 4 of 4 instances, taking 13× as long (median).
- **Weighted links (not seen in training), 16 chains:** learned (best of 1024, 1.9 s) 6.53% above best known; multi-start (5 orders, 90 s) 0.00%; within the learned policy's time multi-start finishes no order on 4 of 4 instances; multi-start matches its cost on 4 of 4 instances, taking 8.8× as long (median).

## D. Unweighted k = 8, fresh instances

| method | 8 chains (20 instances) | 12 chains (20 instances) | 16 chains (20 instances) |
|---|---|---|---|
| greedy | 1.20 (2.89) in 0.00 (0.01) s | 2.29 (6.41) in 0.87 (1.91) s | 3.79 (5.85) in 2.11 (2.98) s |
| multi-start, 1 order | 1.20 (2.89) in 0.01 (0.02) s | 2.27 (6.00) in 2.94 (8.51) s | 2.00 (3.79) in 2.43 (3.38) s |
| multi-start, 2 orders | 0.57 (1.77) in 0.03 (0.04) s | 1.48 (4.16) in 5.46 (11.36) s | 1.42 (3.04) in 4.89 (6.19) s |
| multi-start, 3 orders | 0.40 (1.68) in 0.04 (0.06) s | 1.01 (3.85) in 8.46 (14.57) s | 1.11 (3.04) in 7.33 (8.55) s |
| multi-start, 4 orders | 0.40 (1.68) in 0.05 (0.08) s | 0.83 (3.85) in 11.60 (19.32) s | 1.01 (3.04) in 9.51 (11.53) s |
| multi-start, 5 orders | 0.16 (1.68) in 0.07 (0.10) s | 0.67 (2.91) in 14.63 (24.28) s | 0.93 (2.77) in 11.59 (14.13) s |
| multi-start, 6 orders | 0.16 (1.68) in 0.08 (0.11) s | 0.52 (2.91) in 17.44 (28.61) s | 0.75 (2.24) in 13.71 (16.19) s |
| multi-start, 7 orders | 0.16 (1.68) in 0.09 (0.12) s | 0.51 (2.91) in 19.87 (30.97) s | 0.67 (2.24) in 15.71 (18.22) s |
| multi-start, 8 orders | 0.16 (1.68) in 0.10 (0.13) s | 0.38 (2.82) in 22.76 (34.44) s | 0.58 (1.83) in 17.93 (20.99) s |
| multi-start, 9 orders | 0.08 (1.68) in 0.12 (0.15) s | 0.23 (2.37) in 24.71 (38.27) s | 0.52 (1.83) in 20.23 (23.02) s |
| multi-start, 10 orders | 0.08 (1.68) in 0.13 (0.16) s | 0.22 (2.37) in 27.97 (43.44) s | 0.46 (1.83) in 22.34 (25.36) s |
| multi-start, 11 orders | 0.08 (1.68) in 0.14 (0.17) s | 0.11 (0.32) in 30.54 (44.72) s | 0.33 (1.83) in 24.59 (28.14) s |
| multi-start, 12 orders | 0.08 (1.68) in 0.15 (0.19) s | 0.11 (0.32) in 33.48 (47.51) s | 0.28 (1.44) in 26.82 (30.31) s |
| multi-start, 13 orders | 0.00 (0.00) in 0.17 (0.21) s | 0.10 (0.32) in 36.91 (51.77) s | 0.28 (1.44) in 29.14 (32.93) s |
| multi-start, 14 orders | 0.00 (0.00) in 0.18 (0.22) s | 0.09 (0.32) in 39.51 (57.21) s | 0.26 (1.44) in 31.54 (36.21) s |
| multi-start, 15 orders | 0.00 (0.00) in 0.20 (0.23) s | 0.08 (0.32) in 42.55 (58.38) s | 0.22 (1.44) in 33.76 (37.90) s |
| multi-start, 16 orders | 0.00 (0.00) in 0.21 (0.25) s | 0.08 (0.32) in 45.61 (60.66) s | 0.22 (1.44) in 36.13 (40.07) s |
| multi-start, 17 orders | 0.00 (0.00) in 0.22 (0.26) s | 0.08 (0.28) in 48.31 (64.86) s | 0.16 (1.44) in 38.43 (42.11) s |
| multi-start, 18 orders | 0.00 (0.00) in 0.24 (0.29) s | 0.07 (0.28) in 50.83 (67.96) s | 0.16 (1.44) in 40.77 (45.01) s |
| multi-start, 19 orders | 0.00 (0.00) in 0.25 (0.31) s | 0.07 (0.28) in 54.03 (72.27) s | 0.14 (1.04) in 43.06 (48.39) s |
| multi-start, 20 orders | 0.00 (0.00) in 0.26 (0.32) s | 0.06 (0.28) in 57.19 (76.00) s | 0.06 (0.67) in 45.40 (50.85) s |
| cheapest next step | 4.46 (8.37) in 0.00 (0.01) s | 8.00 (11.19) in 0.00 (0.00) s | 7.06 (8.62) in 0.00 (0.00) s |
| learned, greedy decoding | 0.00 (0.00) in 0.01 (0.03) s | 0.19 (0.44) in 0.02 (0.02) s | 0.84 (2.67) in 0.02 (0.02) s |
| learned, best of 16 samples | 0.00 (0.00) in 0.03 (0.03) s | 0.10 (0.32) in 0.04 (0.05) s | 0.75 (2.68) in 0.06 (0.06) s |
| learned, best of 128 samples | 0.00 (0.00) in 0.15 (0.18) s | 0.05 (0.32) in 0.23 (0.23) s | 0.69 (2.54) in 0.29 (0.29) s |
| learned, best of 1024 samples | 0.00 (0.00) in 1.00 (1.01) s | 0.04 (0.21) in 1.49 (1.59) s | 0.65 (2.49) in 1.93 (1.94) s |

Cells: % above the best known solution, mean (max), in seconds, mean (max).

Best known solution above the lower bound: 8 chains 0.00% (max 0.00%), 12 chains 4.50% (max 4.66%), 16 chains 20.42% (max 21.44%).

## E. Weighted links (zero-shot)

| method | 1 chain (20 instances) | 8 chains (4 instances) | 12 chains (4 instances) | 16 chains (4 instances) |
|---|---|---|---|---|
| exact (MILP) | 0.00 (0.00) in 1.91 (2.81) s | – | – | – |
| cheapest next step | 2.38 (3.13) in 0.00 (0.00) s | 7.40 (8.39) in 0.00 (0.00) s | 3.91 (4.65) in 0.00 (0.00) s | 4.66 (5.52) in 0.00 (0.00) s |
| learned, greedy decoding | 18.81 (20.32) in 0.00 (0.00) s | 10.69 (11.29) in 0.01 (0.01) s | 8.97 (10.98) in 0.02 (0.02) s | 9.67 (11.72) in 0.02 (0.02) s |
| learned, best of 16 samples | 8.76 (13.95) in 0.00 (0.01) s | 11.41 (13.73) in 0.03 (0.03) s | 10.66 (11.86) in 0.04 (0.04) s | 10.50 (11.14) in 0.06 (0.06) s |
| learned, best of 128 samples | 6.09 (9.63) in 0.02 (0.02) s | 9.66 (11.37) in 0.15 (0.15) s | 9.24 (10.05) in 0.22 (0.22) s | 8.30 (8.75) in 0.29 (0.29) s |
| learned, best of 1024 samples | 3.76 (6.51) in 0.13 (0.13) s | 7.24 (8.08) in 0.98 (0.99) s | 6.69 (7.38) in 1.45 (1.46) s | 6.53 (7.35) in 1.92 (1.93) s |
| greedy | – | 1.04 (2.34) in 12.97 (15.04) s | 0.73 (0.90) in 15.26 (17.93) s | 3.58 (3.94) in 16.82 (19.52) s |
| multi-start, 1 order | – | 0.31 (1.09) in 19.87 (21.75) s | 0.28 (0.71) in 18.23 (21.12) s | 0.54 (1.10) in 17.18 (19.89) s |
| multi-start, 2 orders | – | 0.21 (0.83) in 44.97 (51.53) s | 0.18 (0.71) in 37.95 (41.09) s | 0.54 (1.10) in 35.81 (37.43) s |
| multi-start, 3 orders | – | 0.00 (0.00) in 66.09 (75.63) s | 0.18 (0.71) in 56.63 (60.63) s | 0.19 (0.78) in 53.37 (54.61) s |
| multi-start, 4 orders | – | 0.00 (0.00) in 87.25 (92.29) s | 0.00 (0.00) in 79.50 (88.77) s | 0.19 (0.78) in 71.47 (75.11) s |
| multi-start, 5 orders | – | 0.00 (0.00) in 111.19 (120.56) s | 0.00 (0.00) in 98.63 (107.14) s | 0.00 (0.00) in 89.66 (92.69) s |

Cells: % above the best known solution, mean (max), in seconds, mean (max). For single chains the best known is the exact optimum.

Best known solution above the lower bound: 8 chains 14.00% (max 14.98%), 12 chains 22.84% (max 23.51%), 16 chains 40.02% (max 40.18%).

![quality against time](r7b_generalization.png)

## Run

- command: `python -m experiments.r7b_generalization`
- date (UTC): 2026-10-30 21:31
- code version: dcae8dd
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- model: models/r7_policy.pt (the R7 model, trained on unweighted k = 8 only; 2026-10-13 15:14)
- wall time: 3696 s
