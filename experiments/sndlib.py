"""Measured wide-area traffic matrices from SNDlib, condensed for R28 and R29.

Source: SNDlib (S. Orlowski, R. Wessaely, M. Pioro and A. Tomaszewski, "SNDlib 1.0 - Survivable Network
Design Library", Networks 55(3):276-286, 2010, doi:10.1002/net.20371), https://sndlib.put.poznan.pl. The
files, under https://sndlib.put.poznan.pl/download/ :

- sndlib-networks-native/abilene.txt and directed-abilene-zhang-5min-over-6months-ALL-native.tgz (49 MB): the
  US research backbone Abilene, 12 routers, 15 links; directed traffic every 5 minutes from 1 March to 10
  September 2004 in Mbit/s, from Y. Zhang's measurements;
- sndlib-networks-native/geant.txt and directed-geant-uhlig-15min-over-4months-ALL-native.tgz (40 MB): the
  European research backbone GEANT, 22 routers, 36 links (two to New York); directed traffic every 15 minutes
  from 4 May to 31 August 2005 (S. Uhlig, B. Quoitin, J. Lepropre and S. Balon, ACM SIGCOMM CCR 36(1):83-86,
  2006), scaled by SNDlib by one unpublished factor so that the peaks of the router pairs, without one faulty
  matrix (27 May 2005, 17:45), sum to 3 Tbit/s.

SNDlib states no licence and asks for the citation above. Both series have breaks. ``condense`` reads the
network file (router coordinates and links) and the archive of matrices, without extracting it, and writes
one compressed array file: ``names``, ``lon``, ``lat``, ``links`` (pairs of router indices), ``km`` (the
great-circle length of each link), ``minutes`` (start of each matrix, minutes since 2000-01-01 00:00 in the
data's own clock) and ``traffic`` (matrices, sources, destinations) in Mbit/s:

    python -m experiments.sndlib NETWORK.txt MATRICES.tgz data/sndlib/NETWORK.npz

The experiments read the condensed files from ``data/sndlib/`` through ``backbone`` and run on calendar
weeks (``weeks``), each a sequence of matrices (``matrix_run``).
"""

from __future__ import annotations

import re
import sys
import tarfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from experiments.common import DATA
from experiments.scenarios import Run, busy_start
from vnfstroll import Flows, Graph, weighted_instance

STEP = {"abilene": 5, "geant": 15}           # minutes per matrix
WEEK = 7 * 24 * 60
ORIGIN = datetime(2000, 1, 1)
MONDAY = 2 * 24 * 60                         # 2000-01-03, the first Monday after the origin

EARTH_KM = 6371.0
_STAMP = re.compile(r"(\d{8})-(\d{4})\.txt$")
_DEMAND = re.compile(r"^\s*\S+\s*\(\s*(\S+)\s+(\S+)\s*\)\s+\S+\s+([0-9.eE+-]+)")


def _section(text: str, name: str) -> list[str]:
    start = text.index(f"{name} (")
    body = text[start + len(name) + 2:]
    lines = []
    for line in body.splitlines():
        if line.strip() == ")":
            break
        if line.strip():
            lines.append(line)
    return lines


def network(path: Path):
    """Router names, longitudes, latitudes, links (index pairs) and link lengths in km."""
    text = path.read_text()
    names, lon, lat = [], [], []
    for line in _section(text, "NODES"):
        name, rest = line.split("(", 1)
        x, y = rest.split(")")[0].split()
        names.append(name.strip())
        lon.append(float(x))
        lat.append(float(y))
    index = {n: i for i, n in enumerate(names)}
    links = []
    for line in _section(text, "LINKS"):
        a, b = line.split("(", 1)[1].split(")")[0].split()
        links.append((index[a], index[b]))
    lon, lat = np.radians(lon), np.radians(lat)
    links = np.array(links, dtype=np.int64)
    u, v = links[:, 0], links[:, 1]
    h = (np.sin((lat[v] - lat[u]) / 2) ** 2
         + np.cos(lat[u]) * np.cos(lat[v]) * np.sin((lon[v] - lon[u]) / 2) ** 2)
    km = 2 * EARTH_KM * np.arcsin(np.sqrt(h))
    return names, np.degrees(lon), np.degrees(lat), links, km


def _minutes(stamp: str) -> int:
    t = datetime.strptime(stamp, "%Y%m%d-%H%M")
    return int((t - ORIGIN).total_seconds() // 60)


def condense(net: Path, archive: Path, out: Path) -> None:
    names, lon, lat, links, km = network(net)
    index = {n: i for i, n in enumerate(names)}
    m = len(names)
    stamps, mats = [], []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            found = _STAMP.search(member.name)
            if not found:
                continue
            text = tar.extractfile(member).read().decode("ascii", errors="replace")
            mat = np.zeros((m, m), dtype=np.float64)
            for line in _section(text, "DEMANDS"):
                hit = _DEMAND.match(line)
                if hit:
                    s, t, value = hit.groups()
                    mat[index[s], index[t]] += float(value)
            stamps.append(_minutes(f"{found.group(1)}-{found.group(2)}"))
            mats.append(mat.astype(np.float32))
    order = np.argsort(stamps)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, names=np.array(names), lon=lon, lat=lat, links=links, km=km,
                        minutes=np.array(stamps, dtype=np.int64)[order], traffic=np.stack(mats)[order])


def backbone(name: str):
    """(graph, distances, valid matrices, their minutes). Distances are shortest paths over the links'
    great-circle lengths, in units of the mean link length. Matrices whose total is zero, below 0.2 or above
    5 times the median are measurement breaks or errors and are left out (GEANT: 705 of 11,460; Abilene:
    none)."""
    with np.load(DATA / "sndlib" / f"{name}.npz") as z:
        names, links, km, minutes, traffic = (z[k] for k in ("names", "links", "km", "minutes", "traffic"))
    g = Graph(len(names), links, weights=km / km.mean())
    total = traffic.sum(axis=(1, 2)).astype(float)
    median = float(np.median(total[total > 0]))
    ok = (total >= 0.2 * median) & (total <= 5.0 * median)
    return g, g.distances(), traffic[ok].astype(float), minutes[ok]


def weeks(name: str, minutes: np.ndarray, before: float = 0.0) -> dict[int, np.ndarray]:
    """Week number (Monday to Sunday) -> indices of its matrices, for the weeks that have at least 95% of
    their matrices and whose previous seven days have at least the share ``before`` of theirs."""
    week, full = (minutes - MONDAY) // WEEK, WEEK / STEP[name]
    return {int(k): np.flatnonzero(week == k) for k in np.unique(week)
            if (week == k).sum() >= 0.95 * full and (week == k - 1).sum() >= before * full}


def surge_week(name: str, traffic: np.ndarray, minutes: np.ndarray, k: int, q: float):
    """Week k's traffic above each router pair's q-th percentile over the seven days before it; its forecast, the
    traffic one week earlier above the same percentiles (the matrix nearest to t - 1 week, at most two steps away;
    none: no overflow); and all of week k's traffic."""
    begin = MONDAY + k * WEEK
    now, before = weeks(name, minutes)[k], np.flatnonzero((minutes >= begin - WEEK) & (minutes < begin))
    level = np.percentile(traffic[before], q, axis=0)
    gap = np.abs(minutes[before][::-1] - (minutes[now, None] - WEEK))        # of two equally near, the later one
    nearest, found = before[::-1][gap.argmin(axis=1)], gap.min(axis=1) <= 2 * STEP[name]
    forecast = np.where(found[:, None, None], np.maximum(traffic[nearest] - level, 0.0), 0.0)
    return np.maximum(traffic[now] - level, 0.0), forecast, traffic[now]


def week_label(k: int) -> str:
    return (ORIGIN + timedelta(minutes=int(MONDAY + k * WEEK))).strftime("%Y-%m-%d")


def matrix_run(graph: Graph, D: np.ndarray, matrices: np.ndarray, w, base: dict) -> tuple[Run, float]:
    """The run of one chain with volume profile ``w`` on a sequence of traffic matrices, from the best placement
    for the first matrix with traffic; and what the flows would cost on their shortest paths at the chain's
    smallest volume, which no placement avoids."""
    flows, unavoidable = [], 0.0
    for matrix in matrices:
        src, dst = np.nonzero(matrix)
        rate = matrix[src, dst]
        if len(src) == 0:                    # no traffic: a negligible flow keeps the instance valid
            src, dst, rate = np.array([0]), np.array([1]), np.array([1e-12])
        flows.append(Flows(src, dst, rate))
        unavoidable += float(np.min(w)) * float(rate @ D[src, dst])
    epochs = [weighted_instance(graph, f, len(w) - 1, w, D) for f in flows]
    return Run(graph, flows, epochs, busy_start(epochs), base), unavoidable


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    condense(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
