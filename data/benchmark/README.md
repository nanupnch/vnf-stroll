# VNF chain placement benchmark, version 1.0

454 instances of single-chain placement on a k = 8 fat-tree (80 switches, 128 hosts), each with a
proven optimum and one optimal placement. Frozen on 2026-10-30: the data files do not change. A later
release goes in a new directory with a new version number.

## Contents

| Set | Instances | Topology | Traffic | Chain length n | Optimum proven by |
|---|---|---|---|---|---|
| TOP-1 | 390 | `k8` (unweighted) | one VM pair at rate 1: 10 same-rack, 10 same-pod and 10 cross-pod pairs | 1–13 | exact search; checked by the MILP and the closed form |
| TOP, unweighted | 55 | `k8` | 5 workloads of 1000 VM pairs (`paper-l1000-0` … `-4`) | 3–13 | ingress/egress decomposition; checked by the MILP |
| TOP, weighted links | 9 | `k8-weighted-0` … `-2` | 1 workload of 1000 VM pairs per topology (`paper-l1000-w0` … `-w2`) | 3, 5, 7 | MILP (HiGHS, relative gap 1e-9); checked by branch and bound |

The 64 TOP optima (unweighted and weighted) are also re-derived by branch and bound
(`vnfstroll/exact/chain_bnb.py`), an exact method that shares no code with the MILP or the searches; it
was added on 2026-11-15 and reproduces all of them (the data files are unchanged). Every stored
placement is re-costed by an independent checker that shares no code with the solvers.

Workloads: with probability 0.8 the two VMs of a pair are under the same edge switch, otherwise the
destination is a uniformly random other host. Rates: 25% in [0, 3000), 70% in [3000, 7000] and 5% in
(7000, 10000], uniform within each band. Weighted links: i.i.d. uniform delays on [0.275, 2.725] (mean
1.5, variance 0.5).

## Files

- `topologies/<name>.csv`: links `u,v,weight`.
- `workloads/<name>.csv`: VM pairs `src,dst,rate`.
- `instances.csv`: `id, problem, topology, workload` (TOP) or `s, t` (TOP-1), `n`, `optimum`,
  `optimal_placement` (switch names in VNF order, separated by spaces).
- `MANIFEST.sha256`: SHA-256 of each data file above.

Node names: core switch i of group g is `c<g>.<i>`; aggregation switch j of pod p is `a<p>.<j>`; edge
switch e of pod p is `e<p>.<e>`; hosts are `h1, h2, …`, numbered pod by pod and edge by edge.
Aggregation switch j of every pod connects to all cores of group j. Numbers are written with Python's
`repr`, so they read back exactly.

Cost of a placement p₁ … pₙ (one VNF per switch, all distinct), for VM pairs (sᵢ, tᵢ, λᵢ):
Σᵢ λᵢ·c(sᵢ, p₁) + Σᵢ λᵢ·c(pₙ, tᵢ) + (Σᵢ λᵢ)·Σⱼ c(pⱼ, pⱼ₊₁), with c the shortest-path cost (hops on
unweighted links).

## Checking

```
python -m experiments.benchmark verify             # checksums, re-costed placements, branch and bound (seconds)
python -m experiments.benchmark verify --reprove   # also re-solves every instance by MILP (about 15 minutes)
python -m experiments.benchmark export --out DIR   # regenerates the release into DIR
python -m experiments.benchmark compare FILE       # scores placements computed by other code
```

On 2026-10-30 `export --out` reproduced every data file byte for byte, and `verify --reprove` found
the stored optimum on all 454 instances (largest relative difference 0).
