# R11: migration over many epochs, against the cost of moving

ρ = μ / Λ is the cost of moving one VNF one hop, relative to carrying all of the traffic over one
hop for one epoch. Costs are totals over the epochs, communication plus migration, shown as % above
the hindsight policy (which knows the whole future but uses only nine placements: the optimum for the
mean traffic and the optimum for each busy pod). The free bound is below every policy.
With the rates of this workload (Λ = 1.25e+07 per epoch), the paper's μ = 10⁴ and 10⁵ are
ρ = 0.0008 and 0.008.

## Findings

- **When moving is nearly free (ρ = 0.002, the range of the paper's μ).** Above hindsight at n = 3: cyclic: exact TOM -0.1%, mPareto +0.0%, never moving +7.4%; sticky: exact TOM -0.0%, mPareto +0.0%, never moving +7.7%; random: exact TOM -0.1%, mPareto +0.0%, never moving +7.5%.
- **The length of an epoch matters.** Eq. 8 weighs the cost of a move against the saving of one epoch. Even with the epoch's traffic known, TOM ends up to +5.8% above hindsight (sticky pod, ρ = 0.1): it moves 0.2 hops per epoch where hindsight moves 0.8.
- **Not knowing the coming epoch changes the picture.** Solving TOM for the previous epoch's traffic is worse than never moving for cyclic at ρ = 0.002 (+31.2% against +7.4%); cyclic at ρ = 0.02 (+29.7% against +4.7%); cyclic at ρ = 0.1 (+29.3% against +0.0%); random at ρ = 0.002 (+26.9% against +7.5%); random at ρ = 0.02 (+25.6% against +5.1%); random at ρ = 0.1 (+23.0% against +0.0%).
- **What a forecast is worth (ρ = 0.002).** Solving TOM for the expected traffic of the coming epoch instead of the last epoch's: cyclic: +0.1% with the forecast, +31.2% with the last epoch; sticky: +2.3% with the forecast, +2.3% with the last epoch; random: +7.5% with the forecast, +26.9% with the last epoch.
- **Where moving stops paying.** Without knowledge of the coming epoch, never moving is the best of the policies from ρ = 0.1 (cyclic); ρ = 1 (sticky); ρ = 0.002 (random). At ρ = 3 hindsight moves 0.00 hops per epoch on the sticky pod.
- **Waiting before moving.** The lazy rule at ρ = 0.1: cyclic: +34.5% (TOM on the last epoch +29.3%); sticky: +2.2% (TOM on the last epoch +6.3%); random: +28.8% (TOM on the last epoch +23.0%).

## Busy pod: cyclic; n = 3

Cost, % above hindsight (hops moved per epoch):

| policy | ρ = 0.002 | ρ = 0.02 | ρ = 0.1 | ρ = 0.3 | ρ = 1 | ρ = 3 |
|---|---|---|---|---|---|---|
| never move | +7.4 (0.0) | +4.7 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, traffic known | -0.1 (8.0) | -0.7 (8.0) | +2.5 (7.3) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| mPareto, traffic known | +0.0 (10.8) | +0.0 (10.8) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, last epoch | +31.2 (7.8) | +29.7 (7.8) | +29.3 (7.2) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, forecast | +0.1 (7.8) | -0.6 (7.8) | +2.5 (7.3) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| lazy | +31.3 (10.6) | +30.5 (10.6) | +34.5 (10.3) | +39.0 (5.0) | +33.7 (1.4) | +9.5 (0.1) |
| hindsight | +0.0 (10.8) | +0.0 (10.8) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| free bound | -0.3 | -2.8 | -7.2 | -7.2 | -7.2 | -7.2 |

Hindsight's own cost per unit of traffic: 7.448, 7.643, 8.000, 8.000, 8.000, 8.000.

## Busy pod: cyclic; n = 5

Cost, % above hindsight (hops moved per epoch):

| policy | ρ = 0.002 | ρ = 0.02 | ρ = 0.1 | ρ = 0.3 | ρ = 1 | ρ = 3 |
|---|---|---|---|---|---|---|
| never move | +5.7 (0.0) | +2.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, traffic known | -0.1 (14.0) | -1.0 (14.0) | +0.3 (0.8) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| mPareto, traffic known | +0.0 (18.8) | +0.0 (18.8) | +2.3 (3.4) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, last epoch | +24.5 (13.7) | +22.8 (13.7) | +2.1 (0.7) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, forecast | +0.0 (13.7) | -0.9 (13.7) | +0.3 (0.8) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| lazy | +24.6 (18.4) | +23.7 (18.4) | +34.6 (17.6) | +31.0 (5.2) | +22.7 (1.2) | +4.7 (0.1) |
| hindsight | +0.0 (18.8) | +0.0 (18.8) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| free bound | -0.4 | -3.8 | -5.7 | -5.7 | -5.7 | -5.7 |

Hindsight's own cost per unit of traffic: 9.464, 9.802, 10.000, 10.000, 10.000, 10.000.

## Busy pod: sticky; n = 3

Cost, % above hindsight (hops moved per epoch):

| policy | ρ = 0.002 | ρ = 0.02 | ρ = 0.1 | ρ = 0.3 | ρ = 1 | ρ = 3 |
|---|---|---|---|---|---|---|
| never move | +7.7 (0.0) | +7.5 (0.0) | +6.5 (0.0) | +4.5 (0.0) | +1.0 (0.0) | +0.0 (0.0) |
| TOM, traffic known | -0.0 (0.7) | -0.1 (0.7) | +5.8 (0.2) | +4.5 (0.0) | +1.0 (0.0) | +0.0 (0.0) |
| mPareto, traffic known | +0.0 (0.9) | +0.0 (0.9) | +6.5 (0.0) | +4.5 (0.0) | +1.0 (0.0) | +0.0 (0.0) |
| TOM, last epoch | +2.3 (0.6) | +2.2 (0.6) | +6.3 (0.1) | +4.5 (0.0) | +1.0 (0.0) | +0.0 (0.0) |
| TOM, forecast | +2.3 (0.6) | +2.2 (0.6) | +6.5 (0.0) | +4.5 (0.0) | +1.0 (0.0) | +0.0 (0.0) |
| lazy | +2.3 (0.9) | +2.3 (0.9) | +2.2 (0.8) | +3.8 (0.7) | +7.3 (0.4) | +6.1 (0.1) |
| hindsight | +0.0 (0.9) | +0.0 (0.9) | +0.0 (0.8) | +0.0 (0.7) | +0.0 (0.2) | +0.0 (0.0) |
| free bound | -0.0 | -0.2 | -1.2 | -3.1 | -6.3 | -7.2 |

Hindsight's own cost per unit of traffic: 7.425, 7.442, 7.513, 7.658, 7.924, 8.000.

## Busy pod: sticky; n = 5

Cost, % above hindsight (hops moved per epoch):

| policy | ρ = 0.002 | ρ = 0.02 | ρ = 0.1 | ρ = 0.3 | ρ = 1 | ρ = 3 |
|---|---|---|---|---|---|---|
| never move | +6.1 (0.0) | +5.8 (0.0) | +4.6 (0.0) | +2.5 (0.0) | +0.2 (0.0) | +0.0 (0.0) |
| TOM, traffic known | -0.0 (1.2) | -0.1 (1.2) | +4.2 (0.1) | +2.5 (0.0) | +0.2 (0.0) | +0.0 (0.0) |
| mPareto, traffic known | +0.0 (1.6) | +0.0 (1.6) | +4.2 (0.1) | +2.5 (0.0) | +0.2 (0.0) | +0.0 (0.0) |
| TOM, last epoch | +1.8 (1.1) | +1.7 (1.1) | +4.3 (0.1) | +2.5 (0.0) | +0.2 (0.0) | +0.0 (0.0) |
| TOM, forecast | +1.8 (1.1) | +1.7 (1.1) | +4.6 (0.0) | +2.5 (0.0) | +0.2 (0.0) | +0.0 (0.0) |
| lazy | +1.8 (1.5) | +1.8 (1.5) | +1.7 (1.3) | +3.9 (1.1) | +8.4 (0.7) | +1.8 (0.1) |
| hindsight | +0.0 (1.6) | +0.0 (1.6) | +0.0 (1.2) | +0.0 (0.7) | +0.0 (0.1) | +0.0 (0.0) |
| free bound | -0.0 | -0.3 | -1.5 | -3.4 | -5.5 | -5.8 |

Hindsight's own cost per unit of traffic: 9.427, 9.454, 9.564, 9.759, 9.977, 10.000.

## Busy pod: random; n = 3

Cost, % above hindsight (hops moved per epoch):

| policy | ρ = 0.002 | ρ = 0.02 | ρ = 0.1 | ρ = 0.3 | ρ = 1 | ρ = 3 |
|---|---|---|---|---|---|---|
| never move | +7.5 (0.0) | +5.1 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, traffic known | -0.1 (6.9) | -0.7 (6.9) | +1.2 (6.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| mPareto, traffic known | +0.0 (9.5) | +0.0 (9.5) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, last epoch | +26.9 (6.7) | +25.6 (6.7) | +23.0 (5.8) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, forecast | +7.5 (0.0) | +5.1 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| lazy | +27.0 (9.3) | +26.3 (9.3) | +28.8 (9.0) | +34.2 (4.4) | +29.3 (1.3) | +7.2 (0.1) |
| hindsight | +0.0 (9.5) | +0.0 (9.5) | +0.0 (0.1) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| free bound | -0.3 | -2.5 | -7.2 | -7.2 | -7.2 | -7.2 |

Hindsight's own cost per unit of traffic: 7.444, 7.615, 7.998, 8.000, 8.000, 8.000.

## Busy pod: random; n = 5

Cost, % above hindsight (hops moved per epoch):

| policy | ρ = 0.002 | ρ = 0.02 | ρ = 0.1 | ρ = 0.3 | ρ = 1 | ρ = 3 |
|---|---|---|---|---|---|---|
| never move | +5.7 (0.0) | +2.7 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, traffic known | -0.1 (12.0) | -0.7 (12.0) | +0.2 (0.6) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| mPareto, traffic known | -0.0 (15.5) | -0.0 (15.5) | +1.6 (2.7) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, last epoch | +21.2 (11.7) | +19.8 (11.7) | +1.6 (0.6) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| TOM, forecast | +5.7 (0.0) | +2.7 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| lazy | +21.2 (15.2) | +20.5 (15.2) | +28.1 (14.5) | +26.7 (4.6) | +20.4 (1.2) | +2.4 (0.1) |
| hindsight | +0.0 (15.6) | +0.0 (15.6) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) |
| free bound | -0.3 | -3.2 | -5.7 | -5.7 | -5.7 | -5.7 |

Hindsight's own cost per unit of traffic: 9.457, 9.736, 10.000, 10.000, 10.000, 10.000.

## Run

- command: `python -m experiments.r11_migration`
- date (UTC): 2026-11-16 03:44
- code version: 6f15c26-dirty
- python / numpy / scipy: 3.14.6 / 2.5.4 / 1.18.1
- machine: Darwin arm64, Apple M1
- fat-tree: k = 8, unweighted, 1000 VM pairs, busy-pod share q = 0.7
- epochs: 48 per run, 5 workloads
- wall time: 18 s
