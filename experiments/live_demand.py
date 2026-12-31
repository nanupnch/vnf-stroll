"""Who is present in one live session, where and when, and what a forecast can know of it. Two sources, both in
``data/live`` (PLAN.md Section 6 says how they were obtained): the hourly shares of places in a public chat log, and the
working hours of software teams. Users are (start, end, place) in minutes; a place is the cloud region nearest to it."""

from __future__ import annotations

import collections
import csv
import datetime
import json
from dataclasses import dataclass

import numpy as np

from experiments.common import DATA
from vnfstroll.live import Session, presence

LIVE = DATA / "live"
SITES = ["us-east-1", "us-west-2", "ca-central-1", "eu-central-1", "eu-west-1", "eu-west-2", "eu-west-3", "eu-north-1",
         "ap-northeast-1", "ap-northeast-2", "ap-east-1", "ap-southeast-1", "ap-south-1", "ap-southeast-2", "sa-east-1"]
THREE = ["us-east-1", "eu-central-1", "ap-northeast-1"]

# the chat log's countries by group, each with the region that stands for it (the United States are split by state)
GROUPS = {
    "na": {"Canada": "ca-central-1", "Mexico": "mx-central-1"},
    "la": {"Brazil": "sa-east-1", "Argentina": "sa-east-1"},
    "eu": {"United Kingdom": "eu-west-2", "Germany": "eu-central-1", "France": "eu-west-3", "Italy": "eu-south-1",
           "Spain": "eu-south-2", "The Netherlands": "eu-central-1", "Poland": "eu-central-1", "Sweden": "eu-north-1",
           "Romania": "eu-central-1", "Ukraine": "eu-central-1", "Morocco": "eu-south-2", "Egypt": "il-central-1",
           "Israel": "il-central-1"},
    "ru": {"Russia": "eu-north-1"},
    "cn": {"China": "ap-east-1", "Hong Kong": "ap-east-1", "Taiwan": "ap-east-2"},
    "jk": {"Japan": "ap-northeast-1", "South Korea": "ap-northeast-2"},
    "se": {"Singapore": "ap-southeast-1", "Vietnam": "ap-southeast-1", "Philippines": "ap-southeast-1",
           "Malaysia": "ap-southeast-5", "Indonesia": "ap-southeast-3", "Thailand": "ap-southeast-7",
           "India": "ap-south-1", "Pakistan": "ap-south-1", "Australia": "ap-southeast-2"}}
WEST = {"California", "Washington", "Oregon", "Nevada", "Arizona", "Colorado"}


def round_trips(sites=SITES) -> tuple[list[str], np.ndarray]:
    """The regions users are assigned to and the measured round trips (ms) from each to every site, as measured (some
    pairs have a shorter detour)."""
    with (LIVE / "rtt.csv").open() as fh:
        rows = list(csv.reader(fh))
    names = rows[0][1:]
    table = np.array([[float(x) for x in row[1:]] for row in rows[1:]])
    np.fill_diagonal(table, 0.0)
    return names, table[:, [names.index(s) for s in sites]]


def hourly_mix(period: str, places: list[str]) -> np.ndarray:
    """Conversations per hour and place in one fortnight: the group's count in that hour times the place's share."""
    with (LIVE / "chat_hours.json").open() as fh:
        log = json.load(fh)[period]
    states = log["states"]
    west = sum(v for s, v in states.items() if s in WEST) / sum(states.values())
    out = np.zeros((len(log["hours"]["na"]), len(places)))
    for group, countries in GROUPS.items():
        weight = collections.Counter()
        for country, region in countries.items():
            weight[region] += log["countries"].get(country, 0)
        if group == "na":
            weight["us-west-2"] += log["countries"]["United States"] * west
            weight["us-east-1"] += log["countries"]["United States"] * (1 - west)
        for region, w in weight.items():
            out[:, places.index(region)] += np.array(log["hours"][group]) * w / sum(weight.values())
    return out


def stay(mean: float, law: str, rng) -> float:
    """Minutes one user stays: exponential, or lognormal with a median of a twelfth of the mean, cut at 12 hours."""
    if law == "exponential":
        return rng.exponential(mean)
    return min(720.0, rng.lognormal(np.log(mean / 12), np.sqrt(2 * np.log(12))))


def strangers(mix: np.ndarray, present: float, mean: float, limit: int, rng, law: str = "exponential") -> list[tuple]:
    """An open world: arrivals follow the hourly counts, each from a fresh place; nobody gets in above ``limit``."""
    level = mix.sum(axis=1)
    rate = present / mean * level / level.mean()
    users, leave = [], []
    for h in range(len(mix)):
        share = np.cumsum(mix[h] / level[h])
        for start in np.sort(rng.uniform(60 * h, 60 * (h + 1), rng.poisson(60 * rate[h]))).tolist():
            leave = [e for e in leave if e > start]
            if len(leave) < limit:
                leave.append(start + stay(mean, law, rng))
                users.append((start, leave[-1], min(int(np.searchsorted(share, rng.random())), len(share) - 1)))
    return users


def friends(mix: np.ndarray, present: float, mean: float, members: int, share: float, homes: int, rng,
            law: str = "exponential") -> tuple[list, list]:
    """A fixed group: a share ``share`` of the members lives in ``homes`` regions, evenly, the others anywhere; each
    member comes and goes by the daily rhythm of the place where they live. Returns the users and the members'
    places."""
    total = mix.sum(axis=0) / mix.sum()
    bases = rng.choice(len(total), size=homes, replace=False, p=total)
    places = [int(bases[i % homes]) if i < round(share * members) else int(rng.choice(len(total), p=total))
              for i in range(members)]
    busy = present / members
    users = []
    for place in places:
        rhythm = mix[:, place] / mix[:, place].mean()
        peak, t = rhythm.max(), 0.0
        while True:                                                    # thinning: arrivals only while away
            t += rng.exponential(mean * (1 - busy) / busy / peak)
            if t >= 60 * len(mix):
                break
            if rng.random() * peak < rhythm[int(t // 60)]:
                end = t + stay(mean, law, rng)
                users.append((t, end, place))
                t = end
    return sorted(users), places


@dataclass
class Live:
    """A session over a span of time, step by step; costs are in ms x user-minutes."""
    cost: np.ndarray       # (steps, sites): round trips of everyone present
    present: np.ndarray    # (steps,): users present when the step begins
    first: np.ndarray      # (steps,): the site next to the first user of a step that began empty, else -1
    arrivals: np.ndarray   # (steps,): users who come during the step
    people: np.ndarray     # (steps,): user-minutes
    farthest: np.ndarray   # (steps, sites): the largest round trip among those present

    def at(self, pause: float, fixed: float) -> Session:
        """A move costs ``pause`` per user present and ``fixed`` while anybody is."""
        return Session(self.cost, pause * self.present + fixed * (self.present > 0), self.first)


def live_session(users, start: float, minutes: int, rtt: np.ndarray, site_cost=None, slowest: bool = False,
                 step: float = 1.0) -> Live:
    """The session from minute ``start`` on. ``site_cost``: what a site costs per busy minute; ``slowest``: all wait for
    the farthest user. A session already going on at ``start`` is not a new one: it has no first user."""
    here = [(max(a - start, 0.0), b - start, p) for a, b, p in users if b > start]
    at, present, first = presence(here, int(minutes // step), step, len(rtt))
    people = at.sum(axis=1)
    farthest = np.array([rtt[row > 0].max(axis=0) if n else np.zeros(rtt.shape[1]) for row, n in zip(at, people)])
    cost = farthest * people[:, None] if slowest else at @ rtt
    if site_cost is not None:
        cost = cost + np.minimum(people, step)[:, None] * np.asarray(site_cost)
    first = np.where(first >= 0, rtt.argmin(axis=1)[np.maximum(first, 0)], -1)
    if any(a < start < b for a, b, _ in users):
        first[0] = -1
    arrivals = np.bincount([int(a // step) for a, _, _ in here if a // step < len(cost)], minlength=len(cost))
    return Live(cost, present, first, arrivals, people, farthest)


# --- a forecast from an earlier log --------------------------------------------------------------------------------
AGES = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1e9])       # classes of minutes already spent
BLOCKS = {1.0: [1, 1, 1, 2, 2, 3, 5, 5, 10, 10, 20, 30, 30] + [60] * 22,     # a day ahead, in minutes, by step length
          5.0: [5, 5, 5, 5, 10, 10, 20, 30, 30] + [60] * 22}


def still_there(lengths, ended, ahead: np.ndarray) -> np.ndarray:
    """[age class, block] The chance that a stay of that age goes on for ``ahead`` more minutes: from the rate at which
    earlier stays ended in every age class (those not ``ended`` were still going on), with one more end per class spread
    over the mean stay so that no rate is zero or infinite."""
    lengths, ended = np.asarray(lengths, dtype=float), np.asarray(ended, dtype=bool)
    low, high = AGES[:-1], AGES[1:]
    spent = np.clip(lengths[:, None] - low, 0, high - low).sum(axis=0)
    ends = ((lengths[:, None] > low) & (lengths[:, None] <= high) & ended[:, None]).sum(axis=0)
    rate = (ends + 1) / (spent + lengths.sum() / max(ended.sum(), 1))
    hazard = lambda x: (rate * np.clip(np.asarray(x)[..., None] - low, 0, high - low)).sum(axis=-1)
    age = np.append((low + high)[:-1] / 2, 1.5 * low[-1])
    return np.exp(hazard(age)[:, None] - hazard(age[:, None] + ahead))


def _class(age):
    return np.clip(np.searchsorted(AGES, age, side="right") - 1, 0, len(AGES) - 2)


def _present(users, start: float, steps: int, step: float, places: int) -> np.ndarray:
    """[step, place, age class] Users present when the step begins; if nobody is, the first to arrive in it."""
    a, b, place = (np.array(x) for x in zip(*((a - start, b - start, p) for a, b, p in users if b > start)))
    begin = np.maximum(np.floor(a / step).astype(int) + 1, 0)
    n = np.maximum(np.minimum(np.ceil(b / step).astype(int), steps) - begin, 0)
    who, out = np.repeat(np.arange(len(a)), n), np.zeros((steps, places, len(AGES) - 1))
    t = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + begin[who]
    np.add.at(out, (t, place[who], _class(t * step - a[who])), 1)
    empty, i = out.sum(axis=(1, 2)) == 0, np.floor(a / step).astype(int)
    for j in np.argsort(-a, kind="stable"):                                  # the earliest arrival is written last
        if 0 <= i[j] < steps and empty[i[j]]:
            out[i[j]] = 0
            out[i[j], place[j], 0] = 1
    return out


def busy_periods(people: np.ndarray, step: float) -> tuple[list, list]:
    """Lengths in minutes of the spells with somebody present, and whether each one ended."""
    lengths, n = [], 0
    for busy in (np.asarray(people) > 0).tolist():
        if not busy and n:
            lengths.append(n * step)
        n = n + 1 if busy else 0
    ended = [True] * len(lengths)
    return (lengths + [n * step], ended + [False]) if n else (lengths or [step], ended or [True])


def forecast(log, users, start: float, minutes: int, rtt: np.ndarray, step: float = 1.0, cycle: int = 24,
             since: float = 0.0, site_cost=None, slowest: bool = False, persists: bool = False):
    """What to expect in every block ahead, as known before each step from minute ``start`` on: the cost per minute at
    every site, the users present and the chance that the session has not emptied in between. Those present leave as
    fast as people who had stayed as long did in the ``log`` (its users from minute ``since`` to ``start``), and
    newcomers come as they did there in the same hour of the ``cycle`` (24: of the day, 168: of the week). With
    ``slowest`` those present go on waiting for the farthest of them, however many leave. A session that ``persists``
    goes on when it empties."""
    steps, blocks = int(minutes // step), np.array(BLOCKS[step])
    ahead = np.cumsum(blocks) - blocks / 2
    past = [(min(b, start) - a, b <= start) for a, b, _ in log if since <= a < start]
    length = np.array([x for x, _ in past])
    before = live_session([u for u in log if u[0] < start], since, start - since, rtt, slowest=slowest, step=step)
    hour = ((np.arange(len(before.cost)) * step) // 60 % cycle).astype(int)
    seen = np.maximum(np.bincount(hour, minlength=cycle), 1) * step                      # minutes of the log per hour
    usual = np.array([np.bincount(hour, before.cost[:, x], cycle) for x in range(rtt.shape[1])]).T / seen[:, None]
    usual_people = np.bincount(hour, before.people, cycle) / seen

    here = _present(users, start, steps, step, len(rtt))
    chance = still_there(*zip(*past), ahead)
    old_people = here.sum(axis=1) @ chance
    if slowest:
        farthest = np.where(here.any(axis=2)[:, :, None], rtt, 0).max(axis=1)
        old_cost = old_people[:, :, None] * farthest[:, None]
    else:
        old_cost = np.einsum("tax,ak->tkx", np.einsum("tpa,px->tax", here, rtt), chance)
    fresh = 1 - np.maximum(length[:, None] - ahead, 0).sum(axis=0) / length.sum()        # share not here yet
    lengths, ended = busy_periods(before.people, step)
    age, n = np.zeros(steps), lengths[-1] if not ended[-1] else 0.0
    for t, busy in enumerate((here.sum(axis=(1, 2)) > 0).tolist()):
        n = n + step if busy else 0.0
        age[t] = max(n - step, 0.0)
    going_on = still_there(lengths, ended, ahead)[_class(age)] if not persists else np.ones((steps, len(ahead)))
    then = (((start - since) + np.arange(steps)[:, None] * step + ahead) // 60 % cycle).astype(int)
    new = going_on * fresh
    cost, people = old_cost + new[:, :, None] * usual[then], old_people + new * usual_people[then]
    return blocks, cost if site_cost is None else cost + going_on[:, :, None] * site_cost, people, going_on


# --- distributed software teams ------------------------------------------------------------------------------------
BEGIN = int(datetime.datetime(2026, 6, 1, tzinfo=datetime.UTC).timestamp() // 60)
END = int(datetime.datetime(2026, 12, 1, tzinfo=datetime.UTC).timestamp() // 60)
WINTER_EU = int(datetime.datetime(2026, 10, 25, 1, tzinfo=datetime.UTC).timestamp() // 60)
WINTER_US = int(datetime.datetime(2026, 11, 1, 6, tzinfo=datetime.UTC).timestamp() // 60)
OFFSETS = {                                                            # summer UTC offset in minutes -> region
    60: "eu-west-2", 120: "eu-central-1", 180: "eu-north-1", 210: "me-central-1", 240: "me-central-1",
    300: "ap-south-1", 330: "ap-south-1", 345: "ap-south-1", 360: "ap-south-1", 420: "ap-southeast-1", 480: "ap-east-1",
    540: "ap-northeast-1", 570: "ap-southeast-2", 600: "ap-southeast-2", 630: "ap-southeast-2", 660: "ap-southeast-2",
    720: "ap-southeast-2", 780: "ap-southeast-2", -120: "sa-east-1", -180: "sa-east-1", -240: "us-east-1",
    -300: "us-east-2", -360: "us-west-2", -420: "us-west-2", -480: "us-west-2", -600: "us-west-2"}


def homes(commits) -> dict[int, str]:
    """Author -> region from the UTC offsets of (minute, offset, author): the most frequent one in summer time, else the
    winter one shifted by an hour where clocks change. Authors at offset 0 in summer are left out: machines set to
    UTC."""
    summer, winter = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for t, offset, author in commits:
        if t < WINTER_EU:
            summer[author][offset] += 1
        elif offset:
            shift = 60 if 0 < offset <= 120 or (-480 <= offset <= -240 and t >= WINTER_US) else 0
            winter[author][offset + shift] += 1
    out = {}
    for author in set(summer) | set(winter):
        offset = (summer.get(author) or winter[author]).most_common(1)[0][0]
        if offset in OFFSETS:
            out[author] = OFFSETS[offset]
    return out


def working_hours(commits, places: list[str], gap: int = 240, before: int = 60) -> list[tuple]:
    """Each author's working periods: commits at most ``gap`` minutes apart, from ``before`` minutes before the
    first."""
    home, when = homes(commits), collections.defaultdict(list)
    for t, _, author in commits:
        if author in home and BEGIN <= t < END:
            when[author].append(t - BEGIN)
    users = []
    for author, times in when.items():
        times.sort()
        begin = last = times[0]
        for t in [*times[1:], None]:
            if t is None or t - last > gap:
                users.append((max(0, begin - before), last + 1, places.index(home[author])))
                begin = t
            last = t
    return sorted(users)


def teams() -> list[tuple[str, list]]:
    """The projects whose log was not cut at its limit, with at least 200 commits and 5 authors with a known region."""
    with (LIVE / "teams.jsonl").open() as fh:
        rows = [json.loads(line) for line in fh]
    return [(r["project"], r["commits"]) for r in rows
            if not r["cut"] and len(r["commits"]) >= 200 and len(homes(r["commits"])) >= 5]
