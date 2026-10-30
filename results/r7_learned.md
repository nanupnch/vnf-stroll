# R7: a learned placement policy

The policy is the attention model of Kool et al. (ICLR 2019): a 3-layer attention encoder over the
switches and a decoder that places one VNF per step with masking (full switches, switches the chain
already uses), plus a small network over each switch's cost for the current step. It is trained with
REINFORCE (3000 steps of 32 instances × 8 sampled rollouts, the mean
rollout as baseline, learning rate 0.0003, entropy bonus 0.02 decaying to 0) on random
instances of R6's shared-capacity setting: k = 8, one VNF per switch,
chains of 5 VNFs, 200 VM pairs per chain, 1, 8, 12, 16 chains. Chains are placed in
decreasing order of total rate. Gaps are % above the best solution any method found for the same
instance, mean (max); gaps to the lower bound are in the CSV.

## Finding

- **Single chains:** greedy decoding is optimal on 100% of the instances (mean gap 0.00%), sampling 16 placements on 100% (mean gap 0.00%).
- **8 chains:** the learned policy (best of 128 samples, 0.2 s) is 0.00% above the best known solution on average; multi-start (0 s) 0.00%.
- **12 chains:** the learned policy (best of 128 samples, 0.2 s) is 0.04% above the best known solution on average; multi-start (64 s) 0.05%.
- **16 chains:** the learned policy (best of 128 samples, 0.3 s) is 0.91% above the best known solution on average; multi-start (46 s) 0.61%.

## A. Single chains (the paper's TOP) against the exact optimum

| method | instances | % above optimum | optimal | ms |
|---|---|---|---|---|
| cheapest next step | 100 | 0.00 (0.00) | 100% | 0.3 (9.0) |
| learned, greedy decoding | 100 | 0.00 (0.00) | 100% | 2.5 (14.8) |
| learned, best of 16 samples | 100 | 0.00 (0.00) | 100% | 4.8 (6.3) |

## B. The R6 instances (the joint MILP results are from R6)

| method | 8 chains (50%) | 12 chains (75%) | 16 chains (100%) |
|---|---|---|---|
| greedy | 1.05 (3.15) in 0.0 (0.0) s | 1.82 (4.18) in 0.9 (1.3) s | 7.01 (9.67) in 2.2 (2.6) s |
| greedy + improvement | 1.05 (3.15) in 0.0 (0.0) s | 1.82 (4.18) in 3.2 (5.2) s | 3.80 (6.33) in 2.5 (2.9) s |
| multi-start (20 orders) | 0.00 (0.00) in 0.3 (0.3) s | 0.03 (0.08) in 67.8 (74.6) s | 1.57 (4.45) in 46.1 (46.5) s |
| cheapest next step | 3.38 (3.61) in 0.0 (0.0) s | 8.88 (10.11) in 0.0 (0.0) s | 7.77 (11.79) in 0.0 (0.0) s |
| learned, greedy decoding | 0.00 (0.00) in 0.0 (0.0) s | 0.19 (0.32) in 0.0 (0.0) s | 1.92 (5.42) in 0.0 (0.0) s |
| learned, best of 128 samples | 0.00 (0.00) in 0.2 (0.2) s | 0.10 (0.18) in 0.2 (0.2) s | 1.74 (5.23) in 0.3 (0.3) s |
| joint MILP, 300 s (R6) | 0.00 (0.00) in 12.5 (14.4) s | 1.29 (1.44) in 300.7 (300.7) s | 40.84 (61.69) in 300.9 (300.9) s |

3 instances per column; cells are % above the best known solution, mean (max), and seconds.

## C. Fresh instances

| method | 8 chains (50%) | 12 chains (75%) | 16 chains (100%) |
|---|---|---|---|
| greedy | 0.97 (1.70) in 0.0 (0.0) s | 2.52 (4.07) in 1.0 (1.7) s | 4.10 (5.67) in 1.6 (2.0) s |
| greedy + improvement | 0.97 (1.70) in 0.0 (0.0) s | 2.51 (4.03) in 2.8 (5.0) s | 1.81 (4.24) in 2.0 (2.5) s |
| multi-start (20 orders) | 0.00 (0.00) in 0.3 (0.3) s | 0.06 (0.21) in 61.2 (80.7) s | 0.03 (0.14) in 46.3 (51.9) s |
| cheapest next step | 4.25 (8.20) in 0.0 (0.0) s | 8.05 (11.58) in 0.0 (0.0) s | 6.56 (7.22) in 0.0 (0.0) s |
| learned, greedy decoding | 0.00 (0.00) in 0.0 (0.0) s | 0.16 (0.23) in 0.0 (0.0) s | 0.58 (0.98) in 0.0 (0.0) s |
| learned, best of 128 samples | 0.00 (0.00) in 0.2 (0.2) s | 0.01 (0.07) in 0.2 (0.2) s | 0.41 (0.72) in 0.3 (0.3) s |

5 instances per column; cells are % above the best known solution, mean (max), and seconds.

![training curve and gaps](r7_learned.png)

## Run

- command: `python -m experiments.r7_learned`
- date (UTC): 2026-10-30 19:17
- code version: 6304f22
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- model: models/r7_policy.pt, 696,834 parameters, trained 3000 steps in 3126 s on 2026-10-13 15:14
- evaluation wall time: 929 s
