"""Shared helpers for the experiment scripts: paths, run metadata, running tasks and table formatting."""

from __future__ import annotations

import csv
import datetime
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"          # the public traffic data (not in git: PLAN.md Section 6 says how to obtain it)


def _run(cmd) -> str:
    try:
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def code_version() -> str:
    """Commit of the code that produced a result, with "-dirty" if files other than results/ differ from it."""
    head = _run(["git", "rev-parse", "--short", "HEAD"])
    if not head:
        return "unknown (no git commit found)"
    changed = _run(["git", "status", "--porcelain", "--", ".", ":(exclude)results"])
    return head + ("-dirty" if changed else "")


def metadata(**extra) -> dict:
    cpu = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    return {
        "command": " ".join(["python", *sys.orig_argv[1:]]),
        "date (UTC)": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M"),
        "code version": code_version(),
        "python / numpy / scipy": f"{platform.python_version()} / {np.__version__} / {scipy.__version__}",
        "machine": f"{platform.system()} {platform.machine()}, {cpu}",
        **extra,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        fields = list(dict.fromkeys(k for row in rows for k in row))   # every column, in first-seen order
        writer = csv.DictWriter(fh, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def md_table(header: list, rows: list[list]) -> str:
    lines = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def md_metadata(meta: dict) -> str:
    return "\n".join(f"- {k}: `{v}`" if k == "command" else f"- {k}: {v}" for k, v in meta.items())


def write_report(path: Path, title: str, meta: dict, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}\n\n{body.strip()}\n\n## Run\n\n{md_metadata(meta)}\n")


def save(name: str, title: str, body: str, rows: list[dict], started: float, **meta) -> None:
    """Writes results/``name``.csv (the rows) and results/``name``.md (the report with the run's metadata);
    ``started`` is the ``time.perf_counter()`` at which the experiment began."""
    write_csv(RESULTS / f"{name}.csv", rows)
    meta["wall time"] = f"{time.perf_counter() - started:.0f} s"
    write_report(RESULTS / f"{name}.md", title, metadata(**meta), body)
    print(f"wrote results/{name}.csv and .md")


def run_tasks(task, jobs: list[tuple], workers: int) -> list[dict]:
    """The rows of task(*job) for every job, in the order of the jobs, from a pool of worker processes."""
    started, rows = time.perf_counter(), []
    with ProcessPoolExecutor(workers) as pool:
        for i, future in enumerate([pool.submit(task, *job) for job in jobs], 1):
            rows += future.result()
            print(f"{task.__name__}: {i}/{len(jobs)} done ({time.perf_counter() - started:.0f} s)", flush=True)
    return rows


def select(rows: list[dict], **where) -> list[dict]:
    return [r for r in rows if all(r[k] == v for k, v in where.items())]


def values(rows: list[dict], column: str) -> list[float]:
    """The entries of a column, without the empty ones."""
    return [float(r[column]) for r in rows if r[column] != ""]


def mean_worst(rows: list[dict], column: str = "above") -> str:
    """Mean (and worst) of a column in %; "z" prints a rounded zero as +0.0, never as -0.0."""
    v = values(rows, column)
    return f"{np.mean(v):+z.1f} ({max(v):+z.1f})" if v else ""


def share(rows: list[dict], column: str) -> str:
    """The share (%) of the rows in which a 0/1 column is 1."""
    v = values(rows, column)
    return f"{100 * np.mean(v):.0f}%" if v else ""


def mean_only(rows: list[dict], column: str) -> str:
    v = values(rows, column)
    return f"{np.mean(v):.1f}" if v else ""


def mean_of(column: str, form: str = "{:.1f}"):
    """For ``policy_table``'s ``extra``: the mean of a column over the line's rows."""
    return lambda rows: form.format(np.mean(values(rows, column)))


def policy_table(rows: list[dict], by, policies, column: str = "above", extra=(), cell=mean_worst) -> str:
    """One line per combination of the columns ``by`` that occurs, in the order of the rows, and one column
    per policy with ``cell`` (rows, column) of its rows. ``extra`` adds columns: pairs of a header and a
    function of the line's rows."""
    lines = list(dict.fromkeys(tuple(r[k] for k in by) for r in rows))
    body = []
    for line in lines:
        part = select(rows, **dict(zip(by, line)))
        body.append([f"{x:g}" if isinstance(x, float) else x for x in line] + [f(part) for _, f in extra]
                    + [cell(select(part, policy=p), column) for p in policies])
    return md_table([*by, *(name for name, _ in extra), *policies], body)


def guard_summary(rows: list[dict]) -> str:
    """For every guard: in how many runs it switched, how often at most, and how long it kept to its first policy."""
    body = []
    for policy in dict.fromkeys(r["policy"] for r in rows if r["switches"] != ""):
        switches = values(select(rows, policy=policy), "switches")
        body.append([policy, f"{sum(x > 0 for x in switches)} of {len(switches)}", f"{max(switches):g}",
                     f"{100 * np.mean(values(select(rows, policy=policy), 'on_first')):.1f}%"])
    return md_table(["guard", "runs in which it switched", "most switches", "intervals on its first policy"], body)
