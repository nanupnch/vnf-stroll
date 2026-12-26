"""Forecasts of the coming traffic, and policies that plan on them, shared by the experiments.

Per epoch (the forecaster is told where epochs begin):
- ``noisy_path``: the offline optimum of a forecast in which each epoch is wrong with probability q;
- ``persistence_forecast``: the last epoch's traffic continues;
- ``ewma_dwell_forecast``: the current regime's average traffic, fading into the overall average as fast as
  the regimes seen so far have ended;
- ``rolling_plan``: before each epoch, the offline optimum of such a forecast from the current placement,
  of which the first step is played.

Per decision interval (the first two use only the traffic seen so far):
- ``OnlineEwmaDwell``: the same forecast as ``ewma_dwell_forecast`` on the stream of intervals;
- ``DayAhead``: yesterday's traffic comes back today;
- ``Planned``: follows, day by day, the offline optimum of a forecast given in advance.

``learned_plans`` gives the two learned forecasts of R19 and R23, with and without knowledge of the epochs, and
``forecast_rows`` measures any forecasts, each followed and guarded.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from experiments.scenarios import Run, fixed_rows, measure
from vnfstroll.bounds import action_error
from vnfstroll.exact import offline_optimum
from vnfstroll.online import FollowPredictions, Guarded, NeverMove, PhaseTom, Policy, TomLast, run as play

DAY_MINUTES = 24 * 60


def noisy_path(run: Run, q: float, mu, rng):
    """Offline optimum of a forecast in which each epoch of ``run`` is wrong (``Run.wrong_epoch``) with
    probability q."""
    forecast = [run.wrong_epoch(e, rng) if rng.random() < q else inst for e, inst in enumerate(run.epochs)]
    return offline_optimum(forecast, run.start, mu)[1]


def rolling_plan(forecast, epochs: int, start, mu):
    """Before each epoch e, the offline optimum of forecast(e) (a list of instances) from the current
    placement; its first step is played for the whole epoch. forecast(e) may use epochs before e only."""
    cur, path = tuple(start), []
    for e in range(epochs):
        future = forecast(e)
        if future:
            cur = offline_optimum(future, cur, mu)[1][0]
        path.append(cur)
    return path


def persistence_forecast(epochs, w: int):
    return lambda e: [epochs[e - 1]] * w if e > 0 else []


class Regime:
    """Running statistics of a stream of instances: how often the traffic stays the same from one to the
    next, its exponentially weighted average since the last change, and its average over everything seen.
    It stays the same when the entry and exit costs per unit of traffic, (A, B) / Lambda, move by at most
    ``change_tol`` of their size (L1). ``prior`` counts are added to both outcomes."""

    def __init__(self, alpha: float = 0.5, change_tol: float = 0.15, prior: float = 0.5):
        self.alpha, self.change_tol, self.prior = float(alpha), float(change_tol), float(prior)
        self.seen = self.stays = 0
        self._last = self._recent = self._total = None

    def add(self, inst) -> bool:
        """Adds an instance; returns whether the traffic changed (the first instance counts as a change)."""
        rate = float(inst.total_rate)
        now = (inst.A, inst.B, rate)
        shape = np.concatenate([inst.A, inst.B]) / max(rate, 1e-12)
        if self.seen == 0:
            changed, self._recent, self._total = True, now, now
        else:
            gap = float(np.abs(shape - self._last).sum()) / max(float(np.abs(shape).sum()), 1e-12)
            changed = gap > self.change_tol
            if changed:
                self._recent = now
            else:
                self.stays += 1
                self._recent = tuple(self.alpha * x + (1.0 - self.alpha) * y for x, y in zip(now, self._recent))
            self._total = tuple(y + x for x, y in zip(now, self._total))
        self._last = shape
        self.seen += 1
        return changed

    @property
    def stay(self) -> float:
        """Estimated probability that the traffic stays the same from one instance to the next."""
        return (self.stays + self.prior) / (self.seen - 1 + 2.0 * self.prior)

    def dwell(self, longest: int) -> int:
        """Expected number of instances until the next change, at most ``longest``."""
        return min(longest, max(1, int(round(1.0 / max(1.0 - self.stay, 1e-6)))))

    def expected(self, template, horizon: int, count: int, length: int = 1) -> list:
        """Expected traffic of the next ``horizon`` instances, summed into blocks of ``length`` instances:
        ``count`` of them at most, the last of which takes all the rest. The k-th instance ahead still
        belongs to the current regime with probability stay^k and is average traffic otherwise."""
        mean = tuple(x / self.seen for x in self._total)
        blocks: list = [None] * min(count, horizon)
        stay, weight = self.stay, 1.0
        for k in range(horizon):
            weight *= stay
            A, B, rate = (weight * x + (1.0 - weight) * y for x, y in zip(self._recent, mean))
            b = min(k // length, len(blocks) - 1)
            blocks[b] = (replace(template, A=A, B=B, total_rate=rate) if blocks[b] is None else
                         replace(blocks[b], A=blocks[b].A + A, B=blocks[b].B + B,
                                 total_rate=blocks[b].total_rate + rate))
        return [b for b in blocks if b is not None]


def ewma_dwell_forecast(epochs, w: int = 4, max_dwell: int = 16):
    """forecast(e): the expected traffic (``Regime``) from epoch e to the end of the current regime, estimated
    from the epochs before e, as at most ``w`` instances."""
    regime = Regime()

    def forecast(e):
        nonlocal regime
        if regime.seen > e:
            regime = Regime()       # asked about an earlier epoch again: forget the later ones
        while regime.seen < e:
            regime.add(epochs[regime.seen])
        return regime.expected(epochs[0], regime.dwell(max_dwell), w) if e else []
    return forecast


class OnlineEwmaDwell(Policy):
    """``ewma_dwell_forecast`` on the stream of decision intervals, without knowing where epochs begin: plans
    when the traffic changes, and otherwise once per block of (expected dwell / w) intervals."""

    name = "online learned forecast"

    def __init__(self, start, mu, D, n, w: int = 4, max_dwell: int = 256):
        super().__init__(start, mu, D, n)
        self.w, self.max_dwell = int(w), int(max_dwell)
        self._regime = Regime()
        self._since_plan = 0

    def observe(self, inst):
        if inst.total_rate <= 1e-12:
            return
        changed = self._regime.add(inst)
        self._since_plan += 1
        dwell = self._regime.dwell(self.max_dwell)
        block = max(1, dwell // self.w)
        if changed or self._since_plan >= block:
            future = self._regime.expected(inst, dwell, self.w, block)
            self.cur = tuple(int(v) for v in offline_optimum(future, self.cur, self.mu)[1][0])
            self._since_plan = 0


class DayAhead(Policy):
    """Plans each day, when it starts, as the offline optimum of the last observed day's traffic from the
    current placement; until a day has been observed, TOM on the last interval. ``minutes`` gives the
    wall-clock start of every interval and ``step`` their spacing: traffic is matched by time of day, a
    missing interval taking the nearest one observed that day."""
    name = "day-ahead forecast"

    def __init__(self, start, mu, D, n, minutes, step: int):
        super().__init__(start, mu, D, n)
        self.minutes, self.step = np.asarray(minutes, dtype=np.int64), int(step)
        self.plan, self._day, self._t = None, None, 0
        self._seen: dict[int, dict[int, object]] = {}      # day -> slot of the day -> instance
        self._tom = TomLast(start, mu, D, n)

    def _clock(self) -> tuple[int, int]:
        day, minute = divmod(int(self.minutes[self._t]), DAY_MINUTES)
        return day, minute // self.step

    def place(self):
        day, slot = self._clock()
        if day != self._day:
            self._day = day
            before = [d for d in self._seen if d < day]
            if before:
                seen = self._seen[max(before)]
                nearest = [min(seen, key=lambda k: (abs(k - s), k)) for s in range(DAY_MINUTES // self.step)]
                self.plan = offline_optimum([seen[k] for k in nearest], self.cur, self.mu)[1]
        if self.plan is not None:
            self.cur = tuple(int(v) for v in self.plan[slot])
        return self.cur

    def observe(self, inst):
        day, slot = self._clock()
        self._seen.setdefault(day, {})[slot] = inst
        self._t += 1
        if self.plan is None:
            self._tom.cur = self.cur
            self._tom.observe(inst)
            self.cur = self._tom.cur


class Planned(Policy):
    """At the start of each day (``minutes`` gives the wall-clock start of every interval), plans the offline
    optimum of that day's ``forecast`` instances from the current placement, and follows it."""

    def __init__(self, start, mu, D, n, forecast, minutes, name: str = "planned"):
        super().__init__(start, mu, D, n)
        self.name = name
        self._forecast, self._days = forecast, [int(m) // DAY_MINUTES for m in minutes]
        self._t, self._plan = 0, []

    def place(self):
        t = self._t
        if t == 0 or self._days[t] != self._days[t - 1]:
            end = t + 1
            while end < len(self._days) and self._days[end] == self._days[t]:
                end += 1
            self._plan = offline_optimum(self._forecast[t:end], self.cur, self.mu)[1]
        self.cur = tuple(int(v) for v in self._plan.pop(0))
        return self.cur

    def observe(self, inst):
        self._t += 1


def learned_plans(run: Run, mu, w: int = 4) -> dict:
    """The learned forecast's placements for ``forecast_rows``: told when epochs begin, one per epoch, and not told
    (``OnlineEwmaDwell``), one per decision interval."""
    return {"learned forecast": rolling_plan(ewma_dwell_forecast(run.epochs, w), len(run.epochs), run.start, mu),
            "online learned forecast": lambda s: play(OnlineEwmaDwell(run.start, mu, run.D, run.n, w),
                                                      run.intervals(s))[0]}


def forecast_rows(run: Run, mu, opt: float, opt_path, plans: dict, splits, **columns) -> list[dict]:
    """The best fixed placement, never move, phase TOM, and every forecast of ``plans`` both followed and guarded by
    phase TOM (Theorem 3 (ii), eps = 1, floor "min", gamma set on the first interval), for every split.
    ``plans`` maps a forecast's name to its placements, one per epoch, or to a function of s that gives one per
    decision interval. ``eta`` is the action error (Theorem 3 (i)) of the forecasts made per epoch, over the optimum."""
    start, D, n = run.start, run.D, run.n

    def make(s):
        cache, floors = {}, {}          # phases and floors are the same for every forecast

        def phase():
            policy = PhaseTom(start, mu, D, n, 1.0)
            policy._cache = cache
            return policy

        policies = [NeverMove(start, mu, D, n), phase()]
        for name, plan in plans.items():
            placements = plan(s) if callable(plan) else [p for p in plan for _ in range(s)]
            follow, first = (FollowPredictions(start, mu, D, n, placements) for _ in range(2))
            follow.name = f"follow {name}"
            policies += [follow, Guarded(first, phase(), 1.0, floor="min", floor_cache=floors, name=f"guarded {name}")]
        return policies

    eta = {name: round(action_error(plan, opt_path, run.epochs, mu, D, start=start) / opt, 4)
           for name, plan in plans.items() if not callable(plan)}
    rows = fixed_rows(run, mu, opt, splits, **columns) + measure(run, opt, make, splits, **columns)
    return [dict(r, eta=eta.get(r["policy"].partition(" ")[2], "")) for r in rows]
