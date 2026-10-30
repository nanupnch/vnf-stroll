# R2b: TOP when traffic is concentrated (k = 8, unweighted)

VNFs may be placed on any switch: core, aggregation or edge. A share q of the 1000 VM pairs has its
source in one pod, or under one edge switch; the other pairs follow the paper's workload (80% of
pairs under the same edge switch). Every optimum is exact and re-costed by the independent checker.

## Finding

Per unit of traffic, entering or leaving the chain at a core switch costs 3 hops from any host, at an
aggregation switch of pod P 4 − 2·f(P), and at an edge switch 5 − 2·f(P) − 2·r, where f(P) and r are
the shares of the traffic in that pod and rack. While no pod holds more than half of the traffic no
switch beats a core switch, and the optimum stays Λ·(n + 5) for odd n, edge switches allowed.

- **One pod:** for odd n the optimum first drops below Λ·(n + 5) at q = 0.5 (n = 3), 0.5 (n = 5), 0.5 (n = 7).
- **One rack:** for odd n the optimum first drops below Λ·(n + 5) at q = 0.45 (n = 3), 0.45 (n = 5), 0.45 (n = 7).
- An optimal chain uses an edge switch from q = 0.5 (one pod) and q = 0.45 (one rack).
- No odd-n optimum drops below Λ·(n + 5) while every pod's share is at most 1/2, as the closed form proves; the smallest largest-pod share with a cheaper optimum is 0.529, and some instances with shares up to 0.545 still cost Λ·(n + 5)
  (the share is source or destination; the remaining pairs put about 1/8 of their traffic in the hot pod too).

## Sources concentrated in one pod (pod 0)

Optimum per unit of traffic, mean (min–max) over the workloads, and the most common placement
(c = core, a = aggregation, e = edge, in VNF order).

| q | largest pod share | n = 3 (n + 5 = 8) | n = 4 (n + 5 = 9) | n = 5 (n + 5 = 10) | n = 7 (n + 5 = 12) |
|---|---|---|---|---|---|
| 0.0 | 0.14 | 8.000 (8.000–8.000) c-a-c | 9.713 (9.697–9.726) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.1 | 0.21 | 8.000 (8.000–8.000) c-a-c | 9.573 (9.535–9.598) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.2 | 0.30 | 8.000 (8.000–8.000) c-a-c | 9.402 (9.367–9.459) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.3 | 0.38 | 8.000 (8.000–8.000) c-a-c | 9.237 (9.209–9.262) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.35 | 0.43 | 8.000 (8.000–8.000) c-a-c | 9.135 (9.098–9.165) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.4 | 0.48 | 8.000 (8.000–8.000) c-a-c | 9.040 (9.000–9.072) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.45 | 0.52 | 8.000 (8.000–8.000) c-a-c | 8.957 (8.910–8.995) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.5 | 0.56 | 7.947 (7.907–7.992) a-e-a | 8.885 (8.855–8.914) a-c-a-c | 9.947 (9.907–9.992) a-e-a-e-a | 11.947 (11.907–11.992) a-c-a-e-a-c-a |
| 0.6 | 0.65 | 7.594 (7.555–7.639) a-e-a | 8.690 (8.666–8.725) a-c-a-c | 9.594 (9.555–9.639) a-e-a-e-a | 11.594 (11.555–11.639) a-c-a-e-a-c-a |
| 0.7 | 0.73 | 7.315 (7.252–7.359) a-e-a | 8.530 (8.503–8.548) a-c-a-c | 9.315 (9.252–9.359) a-e-a-e-a | 11.315 (11.252–11.359) a-c-a-e-a-c-a |
| 0.8 | 0.82 | 6.971 (6.899–7.072) a-e-a | 8.352 (8.323–8.385) a-c-a-c | 8.971 (8.899–9.072) a-e-a-e-a | 10.971 (10.899–11.072) a-c-a-e-a-c-a |
| 0.9 | 0.91 | 6.666 (6.602–6.747) a-e-a | 8.161 (8.121–8.199) e-a-e-a | 8.666 (8.602–8.747) a-e-a-e-a | 10.666 (10.602–10.747) a-c-a-e-a-c-a |
| 1.0 | 1.00 | 6.358 (6.320–6.391) a-e-a | 7.823 (7.778–7.864) e-a-e-a | 8.358 (8.320–8.391) a-e-a-e-a | 10.358 (10.320–10.391) a-c-a-e-a-c-a |

## Sources concentrated in one rack (edge switch e0.0)

Optimum per unit of traffic, mean (min–max) over the workloads, and the most common placement
(c = core, a = aggregation, e = edge, in VNF order).

| q | largest pod share | n = 3 (n + 5 = 8) | n = 4 (n + 5 = 9) | n = 5 (n + 5 = 10) | n = 7 (n + 5 = 12) |
|---|---|---|---|---|---|
| 0.0 | 0.14 | 8.000 (8.000–8.000) c-a-c | 9.712 (9.698–9.721) c-a-c-a | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.1 | 0.21 | 8.000 (8.000–8.000) c-a-c | 9.580 (9.558–9.626) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.2 | 0.30 | 8.000 (8.000–8.000) c-a-c | 9.409 (9.375–9.430) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.3 | 0.39 | 8.000 (8.000–8.000) c-a-c | 9.218 (9.159–9.270) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.35 | 0.44 | 8.000 (8.000–8.000) c-a-c | 9.127 (9.086–9.160) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.4 | 0.47 | 8.000 (8.000–8.000) c-a-c | 9.059 (9.024–9.095) a-c-a-c | 10.000 (10.000–10.000) c-a-c-a-c | 12.000 (12.000–12.000) c-a-c-a-c-a-c |
| 0.45 | 0.52 | 7.995 (7.972–8.000) c-a-c | 8.959 (8.926–9.014) a-c-a-c | 9.995 (9.972–10.000) c-a-c-a-c | 11.995 (11.972–12.000) c-a-c-a-c-a-c |
| 0.5 | 0.56 | 7.855 (7.802–7.930) e-a-c | 8.881 (8.827–8.923) a-c-a-c | 9.855 (9.802–9.930) e-a-c-a-c | 11.855 (11.802–11.930) e-a-c-a-c-a-c |
| 0.6 | 0.65 | 7.465 (7.427–7.540) e-a-c | 8.371 (8.308–8.484) e-a-e-a | 9.465 (9.427–9.540) e-a-c-a-c | 11.465 (11.427–11.540) e-a-c-a-c-a-c |
| 0.7 | 0.74 | 7.100 (7.061–7.142) e-a-c | 7.861 (7.801–7.924) e-a-e-a | 9.100 (9.061–9.142) e-a-c-a-c | 11.100 (11.061–11.142) e-a-c-a-c-a-c |
| 0.8 | 0.82 | 6.749 (6.713–6.789) e-a-c | 7.387 (7.325–7.462) e-a-e-a | 8.749 (8.713–8.789) e-a-c-a-c | 10.749 (10.713–10.789) e-a-c-a-c-a-c |
| 0.9 | 0.91 | 6.359 (6.328–6.375) e-a-c | 6.849 (6.772–6.905) e-a-e-a | 8.359 (8.328–8.375) e-a-c-a-c | 10.359 (10.328–10.375) e-a-c-a-c-a-c |
| 1.0 | 1.00 | 6.000 (6.000–6.000) e-a-c | 6.365 (6.333–6.404) e-a-e-a | 8.000 (8.000–8.000) e-a-c-a-c | 10.000 (10.000–10.000) e-a-c-a-c-a-c |

## Run

- command: `python -m experiments.r2b_concentration`
- date (UTC): 2026-10-16 20:05
- code version: 1063afe-dirty
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- fat-tree: k = 8, unweighted
- workloads: 1000 VM pairs, 10 seeds per (level, q), shared across n; MILP re-solve on the first 2
- wall time: 185 s
