import numpy as np
import pytest

from vnfstroll import FatTree, paper_workload
from vnfstroll.workload import diurnal_multiplier, eq9_tau, pod_shares


def test_paper_workload_mix():
    ft = FatTree(8)
    flows = paper_workload(ft, 20000, np.random.default_rng(0))
    assert (flows.src != flows.dst).all()
    assert (ft.layer[flows.src] == 3).all() and (ft.layer[flows.dst] == 3).all()
    same_rack = np.mean(ft.rack[flows.src] == ft.rack[flows.dst])
    assert same_rack == pytest.approx(0.8 + 0.2 * 3 / 127, abs=0.01)
    r = flows.rate
    assert np.mean(r < 3000) == pytest.approx(0.25, abs=0.01)
    assert np.mean((r >= 3000) & (r <= 7000)) == pytest.approx(0.70, abs=0.01)
    assert np.mean(r > 7000) == pytest.approx(0.05, abs=0.01)
    assert r.mean() == pytest.approx(4300, rel=0.02)


def test_source_pods_and_shares():
    ft = FatTree(8)
    flows = paper_workload(ft, 1000, np.random.default_rng(1), source_pods=[2])
    assert (ft.pod[flows.src] == 2).all()
    f_src, f_dst = pod_shares(ft, flows)
    assert f_src[2] == pytest.approx(1.0)
    assert f_dst.sum() == pytest.approx(1.0)


def test_eq9_shape():
    assert eq9_tau(0) == 0 and eq9_tau(12) == 0
    assert eq9_tau(6) == pytest.approx(0.8)
    assert eq9_tau(3) == pytest.approx(0.4)
    assert diurnal_multiplier(12, start_hour=6) == pytest.approx(1.8)  # east coast at noon
    assert diurnal_multiplier(12, start_hour=9) == pytest.approx(1.4)  # west coast at noon
    assert diurnal_multiplier(21, start_hour=9) == pytest.approx(1.0)


from vnfstroll.workload import FACEBOOK_LOCALITY, PAPER_LOCALITY, Locality, locality_workload


def _shares(ft, flows):
    same_rack = ft.rack[flows.src] == ft.rack[flows.dst]
    same_pod = ft.pod[flows.src] == ft.pod[flows.dst]
    return np.mean(same_rack), np.mean(same_pod & ~same_rack), np.mean(~same_pod)


def test_locality_categories_are_exact():
    ft = FatTree(8)
    for loc in (Locality(rack=1.0), Locality(pod=1.0), Locality(cross_pod=1.0)):
        flows = locality_workload(ft, 2000, np.random.default_rng(2), loc)
        assert (flows.src != flows.dst).all()
        assert (ft.layer[flows.src] == 3).all() and (ft.layer[flows.dst] == 3).all()
        assert _shares(ft, flows) == (loc.rack, loc.pod, loc.cross_pod)


def test_facebook_shares_and_external_modes():
    ft = FatTree(8)
    fb = FACEBOOK_LOCALITY["all"]
    drop = locality_workload(ft, 40000, np.random.default_rng(3), fb, external="drop")
    kept = 1 - fb.external
    for got, want in zip(_shares(ft, drop), (fb.rack / kept, fb.pod / kept, fb.cross_pod / kept)):
        assert got == pytest.approx(want, abs=0.01)
    as_cross = locality_workload(ft, 40000, np.random.default_rng(4), fb, external="cross-pod")
    for got, want in zip(_shares(ft, as_cross), (fb.rack, fb.pod, fb.cross_pod + fb.external)):
        assert got == pytest.approx(want, abs=0.01)


def test_destinations_uniform_within_category():
    ft = FatTree(8)
    flows = locality_workload(ft, 60000, np.random.default_rng(5), Locality(cross_pod=1.0))
    counts = np.bincount(ft.pod[flows.dst], minlength=ft.k)
    assert counts.min() > 0.9 * counts.mean()


def test_scope_controls_pod_share():
    ft = FatTree(8)
    loc = FACEBOOK_LOCALITY["all"]
    dc = locality_workload(ft, 20000, np.random.default_rng(6), loc, scope="datacenter")
    assert max(m.max() for m in pod_shares(ft, dc)) < 0.2
    pod = locality_workload(ft, 5000, np.random.default_rng(7), loc, scope="pod")
    assert (ft.pod[pod.src] == 0).all()
    rack = locality_workload(ft, 5000, np.random.default_rng(8), loc, scope="rack")
    assert (ft.rack[rack.src] == ft.edge_id(0, 0)).all()
    half = locality_workload(ft, 40000, np.random.default_rng(9), loc, scope="pod", scope_share=0.5)
    f_src, _ = pod_shares(ft, half)
    assert f_src[0] == pytest.approx(0.5 + 0.5 / 8, abs=0.015)


def test_paper_preset_matches_paper_workload_mix():
    ft = FatTree(8)
    flows = locality_workload(ft, 20000, np.random.default_rng(10), PAPER_LOCALITY)
    assert np.mean(ft.rack[flows.src] == ft.rack[flows.dst]) == pytest.approx(0.8 + 0.2 * 3 / 127, abs=0.01)


def test_invalid_arguments():
    ft = FatTree(8)
    with pytest.raises(ValueError):
        Locality(rack=0.5)
    with pytest.raises(ValueError):
        locality_workload(ft, 10, np.random.default_rng(0), scope="cluster")
    with pytest.raises(ValueError):
        locality_workload(ft, 10, np.random.default_rng(0), Locality(external=1.0))
    with pytest.raises(ValueError):
        locality_workload(FatTree(2), 10, np.random.default_rng(0), PAPER_LOCALITY)


def test_hot_pod_rates_set_the_pods_share():
    from vnfstroll.workload import hot_pod_rates

    ft = FatTree(8)
    flows = paper_workload(ft, 800, np.random.default_rng(3))
    for pod, share in ((0, 0.6), (5, 0.8)):
        hot = flows.with_rates(hot_pod_rates(ft, flows, pod, share))
        f_src, _ = pod_shares(ft, hot)
        assert f_src[pod] == pytest.approx(share) and int(np.argmax(f_src)) == pod
        assert (hot.rate[ft.pod[flows.src] != pod] == flows.rate[ft.pod[flows.src] != pod]).all()
