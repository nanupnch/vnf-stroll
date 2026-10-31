"""The exported benchmark files: every stored optimal placement re-costs to the stored optimum."""

import csv
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark import BENCH, read_workload, topology
from vnfstroll import Checker, Flows

INSTANCES = BENCH / "instances.csv"


@pytest.mark.skipif(not INSTANCES.exists(), reason="run `python -m experiments.benchmark export` first")
def test_stored_optima_recheck():
    with INSTANCES.open() as fh:
        rows = list(csv.DictReader(fh))
    graphs = {}
    for r in rows:
        if r["topology"] not in graphs:
            ft = topology(r["topology"])
            on_disk = {(row["u"], row["v"]): float(row["weight"]) for row in csv.DictReader((BENCH / "topologies" / f"{r['topology']}.csv").open())}
            assert on_disk == {(ft.names[u], ft.names[v]): w for (u, v), w in zip(ft.links.tolist(), ft.weights.tolist())}
            graphs[r["topology"]] = (ft, Checker(ft), {v: i for i, v in enumerate(ft.names)})
        ft, chk, index = graphs[r["topology"]]
        if r["problem"] == "TOP-1":
            flows = Flows.single(index[r["s"]], index[r["t"]])
        else:
            flows = read_workload(ft, r["workload"])
        placement = [index[v] for v in r["optimal_placement"].split()]
        assert len(placement) == int(r["n"])
        assert np.isclose(chk.cost(flows, placement), float(r["optimum"]), rtol=1e-12)


from experiments.benchmark import MANIFEST, data_files, export, read_manifest, sha256


@pytest.mark.skipif(not (BENCH / MANIFEST).exists(), reason="benchmark not frozen yet")
def test_release_matches_manifest():
    manifest = read_manifest()
    assert {f.as_posix() for f in data_files(BENCH)} == set(manifest)
    for name, digest in manifest.items():
        assert sha256(BENCH / name) == digest, f"{name} changed after the release was frozen"


@pytest.mark.skipif(not (BENCH / MANIFEST).exists(), reason="benchmark not frozen yet")
def test_export_refuses_frozen_release():
    import argparse

    with pytest.raises(SystemExit):
        export(argparse.Namespace(out=str(BENCH), pairs_per_type=1, workloads=1, weighted=0))
