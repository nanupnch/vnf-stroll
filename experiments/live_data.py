"""The measured inputs of R36 to R39, from three public sources, condensed into ``data/live``. No text, name or address
is kept: only counts, times and distances.

- ``chat_hours.json``: how many conversations of WildChat-1M (W. Zhao et al., "WildChat: 1M ChatGPT Interaction Logs in
  the Wild", ICLR 2024; https://huggingface.co/datasets/allenai/WildChat-1M, Open Data Commons Attribution License
  1.0) end in each hour of two fortnights, by group of countries; and by country and US state over the whole fortnight.
  The numbers come from the count that the public dataset viewer returns for a filter.
- ``rtt.csv``: median round trips of TCP connections between the regions of one cloud, from https://www.cloudping.co
  (its code is under the MIT licence; no terms are stated for the numbers), averaged over the two directions.
- ``teams.jsonl``: when the authors of public software projects commit. On each of four public GitLab servers the 25
  projects with the most stars that are not archived, empty or forks and were active in December 2026; the commits of
  the default branch written from 1 June to 30 November 2026, without merges and without authors whose name marks a
  machine or a translation service, at most 4,000 per project. Per commit: the minute, the UTC offset of the
  author's clock and a number that stands for the author within the project.

    python -m experiments.live_data chat|rtt|teams

Each part asks its source slowly, one request at a time, through ``curl``. Round trips and stars change, so a later run
gives other numbers; Section 6 of PLAN.md has the checksums of the files used.
"""

from __future__ import annotations

import csv
import datetime
import json
import re
import subprocess
import sys
import time

from experiments.live_demand import GROUPS, LIVE

FORTNIGHTS = {"A": "2023-05-15", "C": "2024-02-12"}
HOURS = 24 * 14
STATES = ("California", "Texas", "New York", "Virginia", "Florida", "Washington", "Illinois", "Oregon", "Massachusetts",
          "New Jersey", "Georgia", "Pennsylvania", "Ohio", "Michigan", "Arizona", "Colorado", "Nevada")
SERVERS = ("gitlab.com", "gitlab.gnome.org", "gitlab.freedesktop.org", "invent.kde.org")
SINCE, UNTIL = "2026-06-01T00:00:00Z", "2026-12-01T00:00:00Z"
MACHINE = re.compile(r"\bbot\b|bot$|robot|renovate|weblate|\bci\b|l10n|translat|scripty|dependabot|gitlab-release",
                     re.I)


def ask(url: str, gap: float = 0.8, tries: int = 8, **query):
    """The JSON answer to one request, or None if the page does not exist or is not public."""
    fields = [x for key, value in query.items() for x in ("--data-urlencode", f"{key}={value}")]
    for k in range(tries):
        time.sleep(gap if k == 0 else 20 if code == "429" else 3 * k)
        reply = subprocess.run(["curl", "-s", "-m", "100", "-w", "\n%{http_code}", "-G", url, *fields],
                               capture_output=True, text=True)
        body, _, code = reply.stdout.rpartition("\n")
        if code == "200":
            return json.loads(body)
        if code in ("401", "403", "404"):
            return None
    raise RuntimeError(f"{url} gave no answer to {query}: status {code}, {body[:200]}")


def conversations(begin: datetime.datetime, end: datetime.datetime, countries=(), state: str = "") -> int:
    where = f"\"timestamp\">='{begin.isoformat()}' AND \"timestamp\"<'{end.isoformat()}'"
    if countries:
        where += " AND (" + " OR ".join(f"\"country\"='{c}'" for c in countries) + ")"
    if state:
        where += f" AND \"state\"='{state}'"
    return ask("https://datasets-server.huggingface.co/filter", dataset="allenai/WildChat-1M", config="default",
               split="train", offset=0, length=0, where=where)["num_rows_total"]


def chat() -> dict:
    members = {g: list(c) + ["United States"] * (g == "na") for g, c in GROUPS.items()}
    out = {}
    for name, day in FORTNIGHTS.items():
        start = datetime.datetime.fromisoformat(day)
        at = lambda h: start + datetime.timedelta(hours=h)
        out[name] = dict(
            start=day, conversations=conversations(start, at(HOURS)),
            hours={g: [conversations(at(h), at(h + 1), c) for h in range(HOURS)] for g, c in members.items()},
            countries={c: conversations(start, at(HOURS), [c]) for group in members.values() for c in group},
            states={s: conversations(start, at(HOURS), ["United States"], s) for s in STATES})
    return out


def rtt() -> list[list]:
    table = ask("https://www.cloudping.co/api/latencies", percentile="p_50", timeframe="1D")["data"]
    names = sorted(table)
    return [["rtt_ms", *names]] + [[a, *(0 if a == b else round((table[a][b] + table[b][a]) / 2, 3) for b in names)]
                                   for a in names]


def commits(host: str, project: dict, limit: int = 40) -> dict:
    rows, authors, machines, page = [], {}, 0, 0
    while page < limit:
        page += 1
        got = ask(f"https://{host}/api/v4/projects/{project['id']}/repository/commits", per_page=100, page=page,
                  since=SINCE, until=UNTIL) or []
        for c in got:
            name, mail = c["author_name"] or "", (c["author_email"] or "").lower()
            if MACHINE.search(name) or MACHINE.search(mail.split("@")[0]):
                machines += 1
            elif len(c.get("parent_ids") or []) < 2:
                when = datetime.datetime.fromisoformat(c["authored_date"])
                rows.append([int(when.timestamp() // 60), int(when.utcoffset().total_seconds() // 60),
                             authors.setdefault(mail or name.lower(), len(authors))])
        if len(got) < 100:
            break
    return dict(project=f"{host}/{project['path_with_namespace']}", commits=rows, bots=machines,
                cut=page == limit and len(got) == 100)


def teams(count: int = 25):
    for host in SERVERS:
        listed, page = [], 1
        while len(listed) < count and page < 8:
            got = ask(f"https://{host}/api/v4/projects", order_by="star_count", sort="desc", per_page=50, page=page,
                      archived="false", last_activity_after="2026-12-01T00:00:00Z")
            if not got:
                break
            listed += [p for p in got if "forked_from_project" not in p and not p.get("empty_repo")]
            page += 1
        for project in listed[:count]:
            yield commits(host, project)


if __name__ == "__main__":
    LIVE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["chat"]:
        (LIVE / "chat_hours.json").write_text(json.dumps(chat(), indent=0))
    elif sys.argv[1:] == ["rtt"]:
        with (LIVE / "rtt.csv").open("w", newline="") as fh:
            csv.writer(fh).writerows(rtt())
    elif sys.argv[1:] == ["teams"]:
        with (LIVE / "teams.jsonl").open("w") as fh:
            fh.writelines(json.dumps(row) + "\n" for row in teams())
    else:
        sys.exit(__doc__)
