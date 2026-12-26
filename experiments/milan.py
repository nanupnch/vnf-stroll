"""The Telecom Italia Milan traffic (Big Data Challenge 2014), condensed for R27.

Source: Telecom Italia, "Telecommunications - SMS, Call, Internet - MI", doi:10.7910/DVN/EGZHFV, and "Milano
Grid", doi:10.7910/DVN/QJWLFU, Harvard Dataverse, version 1.3, 2015, described by G. Barlacchi et al.,
Scientific Data 2:150055, 2015. Open Database License 1.0 (http://opendatacommons.org/licenses/odbl/1-0/); a
published database made from it, such as the condensed week, must be under the same licence. Attribution: from
BigDataChallenge contest (http://www.telecomitalia.com/tit/en/bigdatachallenge.html), ODI node Trento
(http://theodi.fbk.eu/).

The city is a grid of 100 x 100 squares of about 235 m; each daily file lists, per square, 10-minute interval
and country code, the activity of SMS in and out, calls in and out and internet connections: numbers of
records times a hidden constant, not bytes.

To obtain it: the site asks for a short form, then download the seven daily files of Monday 4 to Sunday
10 November 2013, sms-call-internet-mi-2013-11-04.txt to -10.txt (2.5 GB), and milano-grid.geojson into
one folder RAW_DIR, check them against the MD5 sums that the site lists, and run

    python -m experiments.milan RAW_DIR data/milan-week.npz

``condense`` sums over country codes and writes one compressed array file: ``internet`` and ``sms_call``
as (10000 squares, intervals) float32, ``start_ms`` (the first interval, ms since 1970 UTC) and ``row``,
``col`` of every square (row 0 in the south, column 0 in the west). The daily files are not needed
afterwards.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SQUARES = 10_000
PER_DAY = 144          # 10-minute intervals
STEP_MS = 600_000


def _day(path: str):
    internet = np.zeros((SQUARES, PER_DAY), dtype=np.float64)
    other = np.zeros((SQUARES, PER_DAY), dtype=np.float64)
    first = None
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            t = int(p[1])
            if first is None or t < first:
                first = t
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            k = (int(p[1]) - first) // STEP_MS
            if not 0 <= k < PER_DAY:
                raise ValueError(f"{path}: interval {k} outside the day")
            sq = int(p[0]) - 1
            if p[7]:
                internet[sq, k] += float(p[7])
            other[sq, k] += sum(float(x) for x in p[3:7] if x)
    return first, internet, other


def _grid(path: Path):
    """Row and column of every square: square id - 1 = 100 row + col; checked against the centroids
    (longitude grows along a row, latitude along a column)."""
    features = json.loads(path.read_text())["features"]
    centre = np.zeros((SQUARES, 2))
    for feat in features:
        centre[int(feat["properties"]["cellId"]) - 1] = np.asarray(feat["geometry"]["coordinates"][0][:-1]).mean(axis=0)
    lon, lat = centre[:, 0].reshape(100, 100), centre[:, 1].reshape(100, 100)
    if not ((np.diff(lon, axis=1) > 0).all() and (np.diff(lat, axis=0) > 0).all()):
        raise SystemExit("square ids do not run west to east and south to north")
    ids = np.arange(SQUARES)
    return ids // 100, ids % 100


def condense(raw: Path, out: Path, workers: int = 4) -> None:
    files = sorted(raw.glob("sms-call-internet-mi-*.txt"))
    if not files:
        raise SystemExit(f"no daily files in {raw}")
    with ProcessPoolExecutor(workers) as pool:
        days = list(pool.map(_day, [str(f) for f in files]))
    starts = [d[0] for d in days]
    if any(b - a != PER_DAY * STEP_MS for a, b in zip(starts, starts[1:])):
        raise SystemExit("daily files are not consecutive days")
    row, col = _grid(raw / "milano-grid.geojson")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, internet=np.concatenate([d[1] for d in days], axis=1).astype(np.float32),
                        sms_call=np.concatenate([d[2] for d in days], axis=1).astype(np.float32),
                        start_ms=np.int64(starts[0]), row=row, col=col)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    condense(Path(sys.argv[1]), Path(sys.argv[2]))
