import numpy as np
import pytest

from vnfstroll import FatTree, Flows, paper_workload
from vnfstroll.workload import diurnal_multiplier, eq9_tau, hot_pod_rates, paper_rates, pod_shares


def test_paper_workload_mix():
    ft = FatTree(8)
    flows = paper_workload(ft, 20000, np.random.default_rng(0))
    assert (flows.src != flows.dst).all()
    assert (ft.layer[flows.src] == 3).all() and (ft.layer[flows.dst] == 3).all()
    assert np.bincount(flows.src - flows.src.min(), minlength=128) / 20000 == pytest.approx(1 / 128, abs=0.003)
    same_rack = np.mean(ft.rack[flows.src] == ft.rack[flows.dst])
    assert same_rack == pytest.approx(0.8 + 0.2 * 3 / 127, abs=0.01)
    r = flows.rate
    assert np.mean(r < 3000) == pytest.approx(0.25, abs=0.01)
    assert np.mean((r >= 3000) & (r <= 7000)) == pytest.approx(0.70, abs=0.01)
    assert np.mean(r > 7000) == pytest.approx(0.05, abs=0.01)
    assert r.mean() == pytest.approx(4300, rel=0.02)


def test_rates_are_uniform_within_their_bands():
    r = paper_rates(np.random.default_rng(0), 40000)
    for low, high in ((0, 3000), (3000, 7000), (7000, 10000)):
        band = r[(r >= low) & (r < high)]
        assert np.quantile(band, [0.25, 0.75]) == pytest.approx([low + (high - low) / 4, high - (high - low) / 4],
                                                                rel=0.05)


def test_source_pods_and_shares():
    ft = FatTree(8)
    flows = paper_workload(ft, 1000, np.random.default_rng(1), source_pods=[2])
    assert (ft.pod[flows.src] == 2).all()
    ft = FatTree(4)
    f_src, f_dst = pod_shares(ft, Flows([ft.host(1), ft.host(5)], [ft.host(9), ft.host(9)], [1.0, 3.0]))
    assert f_src.tolist() == [0.25, 0.75, 0, 0] and f_dst.tolist() == [0, 0, 1, 0]


def test_eq9_shape():
    assert eq9_tau(0) == 0 and eq9_tau(12) == 0
    assert [eq9_tau(h) for h in (3, 6, 9, 11)] == pytest.approx([0.4, 0.8, 0.4, 0.8 / 6])
    assert diurnal_multiplier(12, start_hour=6) == pytest.approx(1.8)  # east coast at noon
    assert diurnal_multiplier(12, start_hour=9) == pytest.approx(1.4)  # west coast at noon
    assert diurnal_multiplier(21, start_hour=9) == pytest.approx(1.0)


def test_hot_pod_rates_set_the_pods_share():
    ft = FatTree(8)
    flows = paper_workload(ft, 800, np.random.default_rng(3))
    for pod, share in ((0, 0.6), (5, 0.8)):
        hot = flows.with_rates(hot_pod_rates(ft, flows, pod, share))
        f_src, _ = pod_shares(ft, hot)
        assert f_src[pod] == pytest.approx(share) and int(np.argmax(f_src)) == pod
        assert (hot.rate[ft.pod[flows.src] != pod] == flows.rate[ft.pod[flows.src] != pod]).all()
