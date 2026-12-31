# vnf-stroll

When should a service move closer to its users, if moving costs something and nobody knows where the users will be next?

This repository studies that question for **one chain of functions**: a row of processing steps, each on its own machine,
that all traffic passes in order (a firewall, then a cache, then a load balancer). It holds exact solvers, online rules
with proven guarantees, and experiments that measure every rule against the true optimum.

The problems, TOP (where to place a chain) and TOM (when to migrate it), come from V. Tran, J. Sun, B. Tang and D. Pan,
"Traffic-Optimal Virtual Network Function Placement and Migration in Dynamic Cloud Data Centers", IEEE IPDPS 2022
([doi:10.1109/IPDPS53621.2022.00094](https://doi.org/10.1109/IPDPS53621.2022.00094)). The results here are our own.

## The problem in one example

A chain serves users in Tokyo. In the evening most of the traffic starts to come from Paris. Staying makes every packet
travel far; moving costs a one-off transfer of the chain's state. If Paris stays busy the move pays for itself, and if
Tokyo is back in ten minutes it was wasted. An *online rule* decides without knowing which. Its *competitive ratio* is
how many times the cost of perfect hindsight it can be made to pay in the worst case, up to a constant.

## Main findings

- **The classical equivalent.** Migrating a chain over time is, up to constant factors, page migration: moving one file
  around a network towards the requests for it.
- **A rule with a guarantee.** *Phase TOM* adds up traffic until it is worth a move, then goes to the best place for that
  traffic. On every network and for every chain length it costs at most 8.12 times the optimum when each decision covers
  little traffic, and 9.9 times when moving the chain one hop costs twice what carrying one interval's traffic one hop
  does. No deterministic rule can guarantee less than 3 on every network.
- **Simple rules do well in practice, but need a guard.** The *lazy rule* moves once the losses from staying reach the
  price of moving. It is often the cheapest in the runs and has no constant guarantee; guarded by phase TOM it gets one
  at almost no extra cost.
- **Where moving pays.** Little for all the traffic of a city or a backbone taken together. More for the overflow above
  what is provisioned, mostly when moves are cheap, and there the guarantee is weak.
- **Attention (KV) caches of language and world models.** Moving them does not pay for chat, shared prefixes or models
  split over machines. It can pay for one live session that a few people on different continents share: 13 to 49 ms less
  delay per round trip in most simulated groups if a move takes seconds, little if it takes minutes. The users in these
  experiments are simulated or inferred from commit times, not logged from such sessions.

[PLAN.md](PLAN.md) has every result with its limits, the decisions, the literature and the open questions.

## Try it

Python 3.12 or later, from the repository root:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The tests take about 85 s; the few that need the measured data are skipped without it.

A chain of two functions on a line of eight nodes. The traffic sits at one end for 20 intervals, then at the other:

```python
import numpy as np
from vnfstroll.exact.offline import offline_optimum
from vnfstroll.instance import ChainInstance
from vnfstroll.online import Lazy, NeverMove, PhaseTom, run

nodes = np.arange(8)
D = np.abs(nodes[:, None] - nodes[None, :]).astype(float)            # distances
here = lambda v: ChainInstance(D, D[v], D[v], 1.0, 2, nodes)         # one unit of traffic from v, through the chain, to v
intervals = [here(0)] * 20 + [here(7)] * 20
start, mu = (0, 1), 3.0                                              # moving one function one hop costs 3

best, _ = offline_optimum(intervals, start, mu)
print(f"optimum: {best:.0f}")
for rule in (NeverMove(start, mu, D, 2), Lazy(start, mu, D, 2), PhaseTom(start, mu, D, 2)):
    path, serving, moving = run(rule, intervals)
    print(f"{rule.name}: {serving + moving:.0f}")
```

It prints:

```
optimum: 116
never move: 320
lazy: 152
phase TOM: 164
```

## Run the experiments

Each result has a number (R1 to R39) and, unless it is a closed form or a proof, a script:

```bash
.venv/bin/python -m experiments.r18_online --workers 5
```

It writes its tables to `results/`, which is not in git. A script takes from seconds to 40 minutes. R27 to R29 and R36 to
R39 use measured traffic that is not included; [PLAN.md, Section 6](PLAN.md#6-layout-data-and-commands) names the
sources, their licences and the commands that fetch and condense them, and gives the running times.

| To see | Run |
|---|---|
| online rules on synthetic networks | `r18_online`, `r20_baselines`, `r23_wan` |
| rules with forecasts, guarded | `r19_predictions`, `r21_hotspot_forecast` |
| worst cases on small graphs, computed exactly | `r26_game`, `r30_phase_game`, `r33_chain_game` |
| functions that change the traffic's volume | `r25_weighted`, `r31_heavy`, `r35_split` |
| measured city and backbone traffic | `r27_milan`, `r28_backbone`, `r29_surge` |
| live sessions shared by several people | `r36_live`, `r37_teams`, `r38_prototype`, `r39_load` |

## Where things are

| Path | Content |
|---|---|
| `vnfstroll/online.py` | the online rules and the guard |
| `vnfstroll/bounds.py` | Theorems 1 to 5: statements, proofs and constants |
| `vnfstroll/live.py` | shared live sessions: rules, the exact optimum, proofs |
| `vnfstroll/exact/` | exact solvers for one epoch and for many |
| `vnfstroll/reduction.py`, `game.py` | the link to page migration; exact worst-case ratios on small graphs |
| `experiments/` | one script per result |
| `tests/` | checks of the solvers, of the theorems against exact optima, and of every experiment on small cases |
| `PLAN.md` | the full record |

Earlier work on several chains, copies of a chain and a learned placement policy is under the git tag `archive-2026-11`.
