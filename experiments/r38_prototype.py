"""R38. A prototype: one attention cache that several people share, moved between sites while they use it.

Every site is a process of its own and holds the weights of a small transformer (12 layers, width 512, random weights:
what counts here is the cache, not the text). The cache is real: every request reads all of it and extends it. The
network is emulated: a message arrives after half the measured round trip between the regions, and a part of the cache
also takes its bytes divided by the bandwidth.

1. **What a move costs**, for caches of different lengths: stopping and copying; copying ahead while people go on, then
   stopping for the rest; recomputing the cache from the text. After every move the answers are compared with those of a
   session that never moved.
2. **A working day of a measured team**: of the spread projects of R37 the one with the most people present on average,
   in the busiest twelve hours of its judged weeks, one request per person present and minute. Today's rule, next to the
   first user, against the limited plan of R36 at the price of a move that part 1 measures. Is the time per request the
   round trip plus the computing, as the model says?

    python -m experiments.r38_prototype
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from experiments.common import md_table, save, select
from experiments.live_demand import forecast, live_session, round_trips, teams, working_hours
from experiments.r36_live import UNIT, all_rules
from experiments.r37_teams import SPREAD, STEP, TEST, TRAIN, chosen

LAYERS, WIDTH, HEADS, WORDS, ROOM = 12, 512, 8, 1000, 4096
PIECE = 256                                                               # words read at once
BANDWIDTH = 525e6                                                         # bytes per second: 4.2 Gbit/s
LOSS = 0.11                                                               # of the experience per 100 ms
SITES = ["us-east-1", "us-west-2", "eu-central-1", "ap-south-1", "ap-northeast-1"]


def wait_until(t: float) -> None:
    """Sleeps in halves (a sleep may last a tenth longer than asked), then spins for the last 2 ms."""
    while (left := t - time.monotonic()) > 0:
        if left > 0.002:
            time.sleep(left / 2)


def weights(seed: int = 0) -> tuple[list, np.ndarray]:
    rng = np.random.default_rng(seed)
    draw = lambda a, b, scale=1.0: (scale * rng.standard_normal((a, b)) / b ** 0.5).astype(np.float32)
    layers = [(draw(WIDTH, 3 * WIDTH, 3 ** 0.5), draw(WIDTH, WIDTH), draw(WIDTH, 4 * WIDTH, 2.0),
               draw(4 * WIDTH, WIDTH)) for _ in range(LAYERS)]
    return layers, rng.standard_normal((WORDS, WIDTH)).astype(np.float32)


def _norm(x):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)


def extend(layers, cache: np.ndarray, length: int, x: np.ndarray) -> np.ndarray:
    """Runs the inputs x [T, width] through all layers; every layer writes T keys and values into the ``cache``
    [layer, key or value, head, position, width / heads] and attends to all positions so far."""
    T, end = len(x), length + len(x)
    for i, (qkv, out, up, down) in enumerate(layers):
        q, k, v = (_norm(x) @ qkv).reshape(T, 3, HEADS, -1).transpose(1, 2, 0, 3)
        cache[i, 0, :, length:end], cache[i, 1, :, length:end] = k, v
        score = q @ cache[i, 0, :, :end].transpose(0, 2, 1) / np.float32((WIDTH / HEADS) ** 0.5)
        if T > 1:
            score[:, np.triu(np.ones((T, end), dtype=bool), k=length + 1)] = -np.inf
        score = np.exp(score - score.max(axis=-1, keepdims=True))
        seen = (score / score.sum(axis=-1, keepdims=True)) @ cache[i, 1, :, :end]
        x = x + seen.transpose(1, 0, 2).reshape(T, WIDTH) @ out
        x = x + np.maximum(_norm(x) @ up, 0) @ down
    return x


def site(pipes: dict, delay: dict) -> None:
    """One site. ``pipes[k]`` leads to process k (-1: the people), ``delay[k]`` is the one-way delay to it in seconds. A
    request also names the one-way delay of the person who sent it."""
    layers, embed = weights()
    cache, length = None, 0

    def send(to, body, seconds, size=0):
        pipes[to].send((time.monotonic() + seconds + size / BANDWIDTH, body))

    while True:
        for pipe in mp.connection.wait(list(pipes.values())):
            due, (kind, *body) = pipe.recv()
            wait_until(due)
            if kind == "stop":
                return
            if kind == "open":
                cache, length = np.zeros((LAYERS, 2, HEADS, ROOM, WIDTH // HEADS), dtype=np.float32), 0
            elif kind == "words":
                words, away = body
                began = time.perf_counter()
                for i in range(0, len(words), PIECE):
                    x = extend(layers, cache, length, embed[words[i:i + PIECE]])
                    length += len(x)
                send(-1, ("answer", _norm(x[-1]) @ embed.T, time.perf_counter() - began), away)
            elif kind == "ship":                                          # positions from ``low`` on to another site
                to, low, last = body
                part = cache[:, :, :, low:length].copy()
                send(to, ("part", low, part), delay[to], part.nbytes)
                cache = None if last else cache
            elif kind == "part":
                low, part = body
                if cache is None:
                    cache = np.zeros((LAYERS, 2, HEADS, ROOM, WIDTH // HEADS), dtype=np.float32)
                length = low + part.shape[3]
                cache[:, :, :, low:length] = part
                send(-1, ("ready", part.nbytes), 0.0)


class Sessions:
    """The people's side and the service's orders. The orders to the sites come from next to the site that is in use."""

    def __init__(self, apart: np.ndarray):
        """``apart``: round trips between the sites in ms."""
        os.environ |= {"VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}      # one thread per site
        n = len(apart)
        ends = {k: {} for k in range(-1, n)}
        for a in range(-1, n):
            for b in range(a + 1, n):
                ends[a][b], ends[b][a] = mp.Pipe()
        self.pipes, self.apart = ends[-1], apart / 2000
        self.sites = [mp.Process(target=site, args=(ends[k], dict(enumerate(self.apart[k].tolist()))), daemon=True)
                      for k in range(n)]
        for p in self.sites:
            p.start()
        self.at, self.words = 0, []

    def _send(self, to, *body, seconds=0.0):
        self.pipes[to].send((time.monotonic() + seconds, body))

    def _wait(self, kind):
        due, body = self.pipes[self.at if kind == "answer" else self.to].recv()
        wait_until(due)
        assert body[0] == kind
        return body[1:]

    def open(self, at: int) -> None:
        self.at, self.words = at, []
        self._send(at, "open")

    def ask(self, words: list[int], rtt: float = 0.0) -> tuple[np.ndarray, float, float]:
        """One request from a person ``rtt`` ms away: the next word's scores, the time it took, the computing in it."""
        began = time.monotonic()
        self._send(self.at, "words", list(words), rtt / 2000, seconds=rtt / 2000)
        logits, busy = self._wait("answer")
        self.words += list(words)
        return logits, time.monotonic() - began, busy

    def move(self, to: int, how: str, meanwhile=None) -> tuple[float, float]:
        """Changes the site; returns how long nobody can be answered and the bytes sent. ``meanwhile``: one request."""
        if to == self.at:
            return 0.0, 0.0
        self.to, size, began = to, 0.0, time.monotonic()
        if how == "recompute":                                            # the text is at hand everywhere
            words, _ = self.words, self.open(to)
            self.ask(words)
            return time.monotonic() - began, 0.0
        sent = 0
        if how == "copy ahead":
            sent = len(self.words)
            self._send(self.at, "ship", to, 0, False)
            while not self.pipes[to].poll():
                meanwhile()
            size += self._wait("ready")[0]
            began = time.monotonic()
        self._send(self.at, "ship", to, sent, True)
        size += self._wait("ready")[0]
        self.at = to
        return time.monotonic() - began, size

    def close(self) -> None:
        for k in self.pipes:
            self._send(k, "stop")
        for p in self.sites:
            p.join(5)


def dialogue(s: Sessions, prompt: list[int], count: int, way=None) -> tuple[list, np.ndarray, float, float]:
    """``count`` words after the prompt, each the likeliest one; after the fifth the session moves from site 0 to 1."""
    s.open(0)
    state, words, scores = [s.ask(prompt)[0]], [], []

    def step():
        words.append(int(state[0].argmax()))
        state[0] = s.ask(words[-1:])[0]
        scores.append(state[0])

    for _ in range(5):
        step()
    pause, size = s.move(1, way, step) if way else (0.0, 0.0)
    while len(words) < count:
        step()
    return words[:count], np.array(scores[:count]), pause, size


def cost_of_moves(lengths, repeats: int) -> list[dict]:
    _, rtt = round_trips(["us-east-1", "eu-central-1"])
    names = round_trips()[0]
    s, rows = Sessions(rtt[[names.index("us-east-1"), names.index("eu-central-1")]]), []
    rng = np.random.default_rng(1)
    for length in lengths:
        prompt = rng.integers(WORDS, size=length).tolist()
        same, scores, *_ = dialogue(s, prompt, 20)
        for way in ("stop and copy", "copy ahead", "recompute"):
            runs = [dialogue(s, prompt, 20, way) for _ in range(repeats)]
            rows.append(dict(part="moves", length=length, way=way, pause=1000 * float(np.median([r[2] for r in runs])),
                             megabytes=runs[0][3] / 1e6, same_words=all(r[0] == same for r in runs),
                             same_bits=all(np.array_equal(r[1], scores) for r in runs),
                             difference=float(max(np.abs(r[1] - scores).max() for r in runs))))
    s.close()
    return rows


def busiest(project: str, minutes: int) -> tuple[list, float]:
    """The project's users and the minute at which its busiest spell of the judged weeks begins, on the hour."""
    names, rtt = round_trips(SITES)
    users = working_hours(dict(teams())[project], names)
    total = np.concatenate([[0], np.cumsum(live_session(users, TRAIN, TEST, rtt).people)])
    return users, TRAIN + 60.0 * int((total[minutes:] - total[:-minutes])[::60].argmax())


def working_day(project: str, minutes: int, pause: float) -> list[dict]:
    """The project's busiest ``minutes``, one request per person present and minute, with a ``pause`` in ms per move."""
    names, rtt = round_trips(SITES)
    users, start = busiest(project, minutes)
    before, now = live_session(users, 0, start, rtt), live_session(users, start, minutes, rtt)
    ahead = forecast(users, users, start, minutes, rtt, cycle=168)
    price = UNIT * pause / 1000 / (60 * LOSS)
    rules = all_rules(now, before, ahead, ahead, price, 0.0, rtt.max(), 7 * 1440)
    here = [[p for a, b, p in users if a < start + t + 0.5 < b] for t in range(minutes)]
    s, rows = Sessions(rtt[[names.index(x) for x in SITES]]), []
    for rule in ("first joiner", "plan, limited"):
        path = rules[rule][1].tolist()
        s.open(path[0])
        s.ask(list(range(500)))
        rng, times, busy, network, pauses = np.random.default_rng(2), [], [], [], []

        def request(p):
            _, took, computing = s.ask([int(rng.integers(WORDS))], rtt[p, s.at])
            times.append(took), busy.append(computing), network.append(rtt[p, s.at])

        for t in range(minutes):
            if path[t] != s.at:
                way = ("copy ahead", lambda: request(here[t][0])) if here[t] else ("stop and copy",)
                pauses.append(s.move(path[t], *way)[0])
            for p in here[t]:
                request(p)
        rows.append(dict(part="day", project=project, start=start, rule=rule, requests=len(times), moves=len(pauses),
                         measured=1000 * np.mean(times), round_trip=float(np.mean(network)),
                         computing=1000 * np.mean(busy), pause=1000 * float(np.mean(pauses)) if pauses else 0.0,
                         words=len(s.words), places=len({p for h in here for p in h})))
    s.close()
    return rows


def report(rows) -> str:
    moves, days = select(rows, part="moves"), select(rows, part="day")
    ways, lengths = list(dict.fromkeys(r["way"] for r in moves)), dict.fromkeys(r["length"] for r in moves)
    table = [[n, f"{n * LAYERS * 2 * WIDTH * 4 / 1e6:.0f}"]
             + [f"{select(moves, length=n, way=w)[0]['pause']:.0f}" for w in ways] for n in lengths]
    checks = [[w, "yes" if all(r["same_words"] for r in select(moves, way=w)) else "no",
               "yes" if all(r["same_bits"] for r in select(moves, way=w)) else "no",
               f"{max(r['difference'] for r in select(moves, way=w)):.1g}"] for w in ways]
    team = [[r["rule"], r["requests"], r["moves"], *(f"{x:.1f}" for x in (
                r["measured"], r["round_trip"], r["computing"], r["measured"] - r["round_trip"] - r["computing"])),
             f"{r['pause']:.0f}"] for r in days]
    head = ["rule", "requests", "moves", "measured", "round trip", "computing", "not explained", "pause per move"]
    speed = f"{BANDWIDTH / 1e6:.0f} MB/s"
    return f"""**What a move costs.** Virginia to Frankfurt (round trip 92 ms, {speed}): how long nobody can be
answered, in ms (medians), by the length of the cache.

{md_table(["words in the cache", "MB", *ways], table)}

**Is it still the same session?** The 20 words after the prompt against a session that never moved.

{md_table(["way", "same words", "same bits", "largest difference of a score"], checks)}

**The busiest twelve hours of {days[0]["project"]}** in the judged weeks (people in {days[0]["places"]} regions), one
request per person present and minute, in ms: the measured time per request against the round trip plus the computing.

{md_table(head, team)}
"""


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=int, default=720)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    rows = cost_of_moves((250, 1000, 3900), 5)
    pause = select(rows, way="copy ahead")[-1]["pause"]
    places, rtt = round_trips()
    logs = dict(teams())
    present = {name: live_session(working_hours(logs[name], places), TRAIN, TEST, rtt, step=STEP).people.sum()
               for name, group, _ in chosen(places) if group == SPREAD}
    rows += working_day(max(present, key=present.get), args.minutes, pause)
    save("r38_prototype", "R38. A shared attention cache that moves", report(rows), rows, started)


if __name__ == "__main__":
    main()
