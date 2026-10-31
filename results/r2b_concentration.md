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

## Measured locality and the scope of the chain

Here the destination of each VM pair follows a locality preset: the paper's workload, or the shares
of traffic within a rack, within a cluster (taken as a pod), across clusters and leaving the data
center reported by Roy et al. (SIGCOMM 2015, Table 3) for all of Facebook and per cluster type.
Traffic leaving the data center has no endpoint in the fat-tree; it is left out, or, in one preset,
counted as cross-pod. Separately, the scope says which sources the chain serves: every host (data
center), a share of the flows with their source in pod 0 and the rest anywhere (pod, share), all
sources in pod 0 (one pod) or under edge switch e0.0 (one rack). The cache column of Table 3 sums
to 70% as printed and is not used.

### Finding

- **Data-center scope:** with every preset the largest pod share is at most 0.16, and the optimum is Λ·(n + 5) for every odd-n instance.
  Locality alone does not move the optimum; it changes where traffic goes, not which pod it comes from.
- **Pod scope:** the share of a chain's flows that start in one pod decides. For odd n the optimum first
  drops below Λ·(n + 5) at a pod-0 share of paper (80% rack) 0.5; Facebook, all 0.45; Facebook, all, external as cross-pod 0.5; Facebook, Hadoop 0.45; Facebook, front end 0.45; Facebook, service 0.45; Facebook, database 0.6 (n = 3).
- **One pod or one rack:** saving of the optimum over a core-to-core chain, in hops per unit of traffic
  (mean over n = 3, 5, 7) and as a share of the core-to-core cost at n = 3 and n = 7.
  The hops saved are the same at every odd n: they come from the two ends of the chain, so the
  percentage falls as the chain gets longer.

| preset | rack share | one pod | one rack |
|---|---|---|---|
| paper (80% rack) | 0.80 | 1.63 (20.4% – 13.6%) | 2.00 (25.0% – 16.7%) |
| Facebook, all | 0.16 | 1.71 (21.4% – 14.3%) | 2.19 (27.4% – 18.3%) |
| Facebook, all, external as cross-pod | 0.13 | 1.42 (17.7% – 11.8%) | 2.00 (25.0% – 16.7%) |
| Facebook, Hadoop | 0.13 | 1.93 (24.2% – 16.1%) | 2.52 (31.5% – 21.0%) |
| Facebook, front end | 0.03 | 1.84 (23.0% – 15.3%) | 2.46 (30.8% – 20.5%) |
| Facebook, service | 0.14 | 1.62 (20.2% – 13.5%) | 2.11 (26.4% – 17.6%) |
| Facebook, database | 0.00 | 0.93 (11.7% – 7.8%) | 2.00 (25.0% – 16.7%) |

### Optimum per unit of traffic

Mean over the workloads, with the largest pod share (source / destination) and the most common
placement (c = core, a = aggregation, e = edge, in VNF order).

#### paper (80% rack)

| scope | largest pod share | n = 3 (n + 5 = 8) | n = 4 (n + 5 = 9) | n = 5 (n + 5 = 10) | n = 7 (n + 5 = 12) |
|---|---|---|---|---|---|
| data center | 0.14 / 0.15 | 8.000 c-a-c | 9.701 c-a-c-a | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.25 | 0.34 / 0.29 | 8.000 c-a-c | 9.318 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.4 | 0.47 / 0.40 | 8.000 c-a-c | 9.059 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.45 | 0.51 / 0.44 | 8.000 c-a-c | 8.983 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.5 | 0.56 / 0.47 | 7.934 a-e-a | 8.879 a-c-a-c | 9.934 a-e-a-e-a | 11.934 a-c-a-e-a-c-a |
| pod, 0.6 | 0.65 / 0.54 | 7.626 a-e-a | 8.708 a-c-a-c | 9.626 a-e-a-e-a | 11.626 a-c-a-e-a-c-a |
| pod, 0.8 | 0.82 / 0.69 | 6.981 a-e-a | 8.352 a-c-a-c | 8.981 a-e-a-e-a | 10.981 a-c-a-e-a-c-a |
| one pod | 1.00 / 0.82 | 6.369 a-e-a | 7.836 e-a-e-a | 8.369 a-e-a-e-a | 10.369 a-c-a-e-a-c-a |
| one rack | 1.00 / 0.83 | 6.000 e-a-c | 6.349 e-a-e-a | 8.000 e-a-c-a-c | 10.000 e-a-c-a-c-a-c |

#### Facebook, all

| scope | largest pod share | n = 3 (n + 5 = 8) | n = 4 (n + 5 = 9) | n = 5 (n + 5 = 10) | n = 7 (n + 5 = 12) |
|---|---|---|---|---|---|
| data center | 0.15 / 0.14 | 8.000 c-a-c | 9.706 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.25 | 0.34 / 0.31 | 8.000 c-a-c | 9.317 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.4 | 0.48 / 0.42 | 8.000 c-a-c | 9.037 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.45 | 0.51 / 0.45 | 7.997 c-a-c | 8.973 a-c-a-c | 9.997 c-a-c-a-c | 11.997 c-a-c-a-c-a-c |
| pod, 0.5 | 0.57 / 0.50 | 7.872 a-e-a | 8.865 a-c-a-c | 9.872 a-e-a-e-a | 11.872 a-c-a-e-a-c-a |
| pod, 0.6 | 0.65 / 0.57 | 7.560 a-e-a | 8.692 a-c-a-c | 9.560 a-e-a-e-a | 11.560 a-c-a-e-a-c-a |
| pod, 0.8 | 0.82 / 0.71 | 6.935 a-e-a | 8.355 a-c-a-c | 8.935 a-e-a-e-a | 10.935 a-c-a-e-a-c-a |
| one pod | 1.00 / 0.86 | 6.285 a-e-a | 7.750 e-a-e-a | 8.285 a-e-a-e-a | 10.285 a-c-a-e-a-c-a |
| one rack | 1.00 / 0.85 | 5.806 e-a-e | 6.293 e-a-e-a | 7.806 e-a-e-a-e | 9.806 e-a-e-a-e-a-e |

#### Facebook, all, external as cross-pod

| scope | largest pod share | n = 3 (n + 5 = 8) | n = 4 (n + 5 = 9) | n = 5 (n + 5 = 10) | n = 7 (n + 5 = 12) |
|---|---|---|---|---|---|
| data center | 0.14 / 0.14 | 8.000 c-a-c | 9.709 c-a-c-a | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.25 | 0.34 / 0.27 | 8.000 c-a-c | 9.314 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.4 | 0.47 / 0.35 | 8.000 c-a-c | 9.059 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.45 | 0.53 / 0.38 | 8.000 c-a-c | 8.949 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.5 | 0.57 / 0.42 | 7.981 c-a-c | 8.866 a-c-a-c | 9.981 c-a-c-a-c | 11.981 c-a-c-a-c-a-c |
| pod, 0.6 | 0.64 / 0.47 | 7.762 a-e-a | 8.712 a-c-a-c | 9.762 a-e-a-e-a | 11.762 a-c-a-e-a-c-a |
| pod, 0.8 | 0.82 / 0.59 | 7.183 a-e-a | 8.360 a-c-a-c | 9.183 a-e-a-e-a | 11.183 a-c-a-e-a-c-a |
| one pod | 1.00 / 0.71 | 6.582 a-e-a | 7.996 a-c-a-c | 8.582 a-e-a-e-a | 10.582 a-c-a-e-a-c-a |
| one rack | 1.00 / 0.70 | 6.000 e-a-c | 6.607 e-a-e-a | 8.000 e-a-c-a-c | 10.000 e-a-c-a-c-a-c |

#### Facebook, Hadoop

| scope | largest pod share | n = 3 (n + 5 = 8) | n = 4 (n + 5 = 9) | n = 5 (n + 5 = 10) | n = 7 (n + 5 = 12) |
|---|---|---|---|---|---|
| data center | 0.14 / 0.14 | 8.000 c-a-c | 9.710 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.25 | 0.34 / 0.33 | 8.000 c-a-c | 9.323 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.4 | 0.47 / 0.46 | 8.000 c-a-c | 9.053 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.45 | 0.53 / 0.51 | 7.927 a-e-a | 8.947 a-c-a-c | 9.927 a-e-a-e-a | 11.927 a-c-a-e-a-c-a |
| pod, 0.5 | 0.56 / 0.54 | 7.816 a-e-a | 8.890 a-c-a-c | 9.816 a-e-a-e-a | 11.816 a-c-a-e-a-c-a |
| pod, 0.6 | 0.65 / 0.62 | 7.459 a-e-a | 8.704 a-c-a-c | 9.459 a-e-a-e-a | 11.459 a-c-a-e-a-c-a |
| pod, 0.8 | 0.82 / 0.79 | 6.794 a-e-a | 8.340 e-a-e-a | 8.794 a-e-a-e-a | 10.794 a-c-a-e-a-c-a |
| one pod | 1.00 / 0.97 | 6.066 a-e-a | 7.532 e-a-e-a | 8.066 a-e-a-e-a | 10.066 a-c-a-e-a-c-a |
| one rack | 1.00 / 0.97 | 5.477 e-a-e | 6.067 e-a-e-a | 7.477 e-a-e-a-e | 9.477 e-a-e-a-e-a-e |

#### Facebook, front end

| scope | largest pod share | n = 3 (n + 5 = 8) | n = 4 (n + 5 = 9) | n = 5 (n + 5 = 10) | n = 7 (n + 5 = 12) |
|---|---|---|---|---|---|
| data center | 0.14 / 0.14 | 8.000 c-a-c | 9.714 c-a-c-a | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.25 | 0.34 / 0.32 | 8.000 c-a-c | 9.316 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.4 | 0.47 / 0.44 | 8.000 c-a-c | 9.062 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.45 | 0.52 / 0.48 | 7.975 c-a-c | 8.965 a-c-a-c | 9.975 c-a-c-a-c | 11.975 c-a-c-a-c-a-c |
| pod, 0.5 | 0.56 / 0.52 | 7.839 a-e-a | 8.881 a-c-a-c | 9.839 a-e-a-e-a | 11.839 a-c-a-e-a-c-a |
| pod, 0.6 | 0.65 / 0.60 | 7.501 a-e-a | 8.700 a-c-a-c | 9.501 a-e-a-e-a | 11.501 a-c-a-e-a-c-a |
| pod, 0.8 | 0.82 / 0.76 | 6.825 a-e-a | 8.344 a-c-a-c | 8.825 a-e-a-e-a | 10.825 a-c-a-e-a-c-a |
| one pod | 1.00 / 0.92 | 6.159 a-e-a | 7.631 e-a-e-a | 8.159 a-e-a-e-a | 10.159 a-c-a-e-a-c-a |
| one rack | 1.00 / 0.92 | 5.539 e-a-e | 6.167 e-a-e-a | 7.539 e-a-e-a-e | 9.539 e-a-e-a-e-a-e |

#### Facebook, service

| scope | largest pod share | n = 3 (n + 5 = 8) | n = 4 (n + 5 = 9) | n = 5 (n + 5 = 10) | n = 7 (n + 5 = 12) |
|---|---|---|---|---|---|
| data center | 0.15 / 0.14 | 8.000 c-a-c | 9.704 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.25 | 0.35 / 0.30 | 8.000 c-a-c | 9.302 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.4 | 0.47 / 0.40 | 8.000 c-a-c | 9.054 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.45 | 0.52 / 0.44 | 7.994 c-a-c | 8.957 a-c-a-c | 9.994 c-a-c-a-c | 11.994 c-a-c-a-c-a-c |
| pod, 0.5 | 0.57 / 0.47 | 7.930 a-e-a | 8.867 a-c-a-c | 9.930 a-e-a-e-a | 11.930 a-c-a-e-a-c-a |
| pod, 0.6 | 0.66 / 0.54 | 7.609 a-e-a | 8.686 a-c-a-c | 9.609 a-e-a-e-a | 11.609 a-c-a-e-a-c-a |
| pod, 0.8 | 0.82 / 0.68 | 7.005 a-e-a | 8.359 a-c-a-c | 9.005 a-e-a-e-a | 11.005 a-c-a-e-a-c-a |
| one pod | 1.00 / 0.81 | 6.383 a-e-a | 7.845 e-a-e-a | 8.383 a-e-a-e-a | 10.383 a-c-a-e-a-c-a |
| one rack | 1.00 / 0.82 | 5.886 e-a-e | 6.368 e-a-e-a | 7.886 e-a-e-a-e | 9.886 e-a-e-a-e-a-e |

#### Facebook, database

| scope | largest pod share | n = 3 (n + 5 = 8) | n = 4 (n + 5 = 9) | n = 5 (n + 5 = 10) | n = 7 (n + 5 = 12) |
|---|---|---|---|---|---|
| data center | 0.14 / 0.14 | 8.000 c-a-c | 9.707 c-a-c-a | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.25 | 0.34 / 0.21 | 8.000 c-a-c | 9.320 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.4 | 0.49 / 0.27 | 8.000 c-a-c | 9.029 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.45 | 0.52 / 0.28 | 8.000 c-a-c | 8.968 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.5 | 0.57 / 0.29 | 8.000 c-a-c | 8.870 a-c-a-c | 10.000 c-a-c-a-c | 12.000 c-a-c-a-c-a-c |
| pod, 0.6 | 0.65 / 0.34 | 7.984 c-a-c | 8.703 a-c-a-c | 9.984 c-a-c-a-c | 11.984 c-a-c-a-c-a-c |
| pod, 0.8 | 0.82 / 0.40 | 7.554 a-e-a | 8.357 a-c-a-c | 9.554 a-e-a-e-a | 11.554 a-c-a-e-a-c-a |
| one pod | 1.00 / 0.47 | 7.067 a-e-a | 8.000 a-c-a-c | 9.067 a-e-a-e-a | 11.067 a-c-a-e-a-c-a |
| one rack | 1.00 / 0.48 | 6.000 e-a-c | 7.037 e-a-e-a | 8.000 e-a-c-a-c | 10.000 e-a-c-a-c-a-c |

## Run

- command: `python -m experiments.r2b_concentration`
- date (UTC): 2026-10-31 01:01
- code version: d02451c
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- fat-tree: k = 8, unweighted
- workloads: 1000 VM pairs, 10 seeds per (level, q), shared across n; MILP re-solve on the first 2
- locality part: 1000 VM pairs, 10 seeds per (preset, scope), shared across n; MILP re-solve on the first 2
- wall time: 489 s
