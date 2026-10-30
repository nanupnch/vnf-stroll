# R3: value of migration (TOM), k = 8

TOM moves an already placed chain when traffic changes; moving f_j from switch p_j to m_j costs
μ·c(p_j, m_j) (Eq. 8). Here the chain starts at the exact TOP optimum for the traffic before the
change, and the exact TOM optimum for the traffic after the change (MILP, proven optimal, re-costed
by the independent checker) is compared with leaving the chain in place. Savings are
1 − (TOM optimum)/(cost without migration).

## Finding

Under the paper's diurnal model the traffic stays spread over the pods. For odd n the chain stays
at its core-anchored optimum and migration saves 0.00%; for even n it saves at most 0.94%,
by moving the chain's aggregation-switch end to the pod that has become the busiest.
Followed hour by hour over a whole day, the saving is at most 0.16%.
When a pod-level hot spot moves, migration saves 5.5–26.9%, moving the chain 4–14 hops.

## Snapshot: one traffic change

| scenario | n | saving % (μ = 1e+04) | hops moved (μ = 1e+04) | saving % (μ = 1e+05) | hops moved (μ = 1e+05) | saving % if migration were free | MILP s |
|---|---|---|---|---|---|---|---|
| diurnal, coasts mixed (10:00 → 16:00) | 3 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.25 |
| diurnal, coasts mixed (10:00 → 16:00) | 4 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.0 | 0.01 (0.00–0.04) | 0.39 |
| diurnal, coasts mixed (10:00 → 16:00) | 5 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.49 |
| diurnal, coasts mixed (10:00 → 16:00) | 7 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.66 |
| diurnal, coasts mixed (10:00 → 16:00) | 8 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.0 | 0.01 (0.00–0.03) | 0.78 |
| diurnal, coasts by pod (10:00 → 16:00) | 3 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.25 |
| diurnal, coasts by pod (10:00 → 16:00) | 4 | 0.79 (0.66–0.94) | 2.8 | 0.45 (0.37–0.65) | 2.0 | 0.84 (0.69–0.97) | 0.39 |
| diurnal, coasts by pod (10:00 → 16:00) | 5 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.49 |
| diurnal, coasts by pod (10:00 → 16:00) | 7 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.0 | 0.00 (0.00–0.00) | 0.67 |
| diurnal, coasts by pod (10:00 → 16:00) | 8 | 0.54 (0.47–0.67) | 4.4 | 0.32 (0.26–0.46) | 2.0 | 0.59 (0.49–0.69) | 0.87 |
| hot spot moves pod 0 → pod 1 (q = 0.6) | 3 | 16.00 (15.59–16.29) | 8.0 | 14.94 (14.53–15.24) | 8.0 | 16.12 (15.71–16.41) | 0.36 |
| hot spot moves pod 0 → pod 1 (q = 0.6) | 4 | 8.63 (8.36–8.77) | 4.0 | 8.12 (7.85–8.26) | 4.0 | 8.69 (8.41–8.83) | 0.38 |
| hot spot moves pod 0 → pod 1 (q = 0.6) | 5 | 13.09 (12.75–13.34) | 14.0 | 11.57 (11.23–11.82) | 14.0 | 13.26 (12.92–13.51) | 1.99 |
| hot spot moves pod 0 → pod 1 (q = 0.6) | 7 | 11.14 (10.85–11.36) | 12.0 | 10.03 (9.74–10.25) | 12.0 | 11.26 (10.97–11.48) | 1.10 |
| hot spot moves pod 0 → pod 1 (q = 0.6) | 8 | 6.10 (5.90–6.20) | 4.0 | 5.74 (5.54–5.84) | 4.0 | 6.14 (5.94–6.24) | 0.76 |
| hot spot moves pod 0 → pod 1 (q = 0.8) | 3 | 26.52 (26.14–26.87) | 8.0 | 26.01 (25.63–26.37) | 8.0 | 26.58 (26.20–26.93) | 0.35 |
| hot spot moves pod 0 → pod 1 (q = 0.8) | 4 | 14.42 (14.29–14.49) | 4.0 | 14.17 (14.05–14.24) | 4.0 | 14.45 (14.32–14.51) | 0.38 |
| hot spot moves pod 0 → pod 1 (q = 0.8) | 5 | 21.92 (21.60–22.20) | 14.0 | 21.18 (20.86–21.47) | 14.0 | 22.00 (21.68–22.28) | 1.80 |
| hot spot moves pod 0 → pod 1 (q = 0.8) | 7 | 18.71 (18.44–18.94) | 12.0 | 18.17 (17.90–18.41) | 12.0 | 18.77 (18.50–19.00) | 1.12 |
| hot spot moves pod 0 → pod 1 (q = 0.8) | 8 | 10.25 (10.15–10.30) | 4.0 | 10.07 (9.98–10.12) | 4.0 | 10.27 (10.17–10.32) | 0.75 |

Savings: mean (min–max) over 5 workloads of 1000 VM pairs; hops: mean.

## A full day, hour by hour (6 AM to 9 PM)

The chain starts at the 6 AM optimum and is re-optimized by exact TOM every hour.

| coasts | n | μ | day saving % vs no migration | hops moved in the day |
|---|---|---|---|---|
| mixed | 7 | 1e+04 | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| mixed | 7 | 1e+05 | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| mixed | 8 | 1e+04 | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| mixed | 8 | 1e+05 | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| by pod | 7 | 1e+04 | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| by pod | 7 | 1e+05 | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| by pod | 8 | 1e+04 | 0.13 (0.11–0.16) | 4.67 (2.00–8.00) |
| by pod | 8 | 1e+05 | 0.08 (0.00–0.13) | 1.33 (0.00–2.00) |

Mean over 3 workloads.

## Run

- command: `python -m experiments.r3_tom --day`
- date (UTC): 2026-10-30 19:25
- code version: 6304f22
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- fat-tree: k = 8, unweighted
- workloads: 1000 VM pairs, 5 seeds per scenario
- wall time: 396 s
