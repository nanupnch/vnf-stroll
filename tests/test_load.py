"""Link loads: what a placement puts on every link."""

import numpy as np
import pytest

from vnfstroll import Checker, FatTree, chain_instance, paper_workload
from vnfstroll.exact import solve_bnb
from vnfstroll.load import LinkLoads


@pytest.mark.parametrize("weighted", [False, True])
def test_volume_equals_the_cost(weighted):
    """Summed over the links, load x weight is the rate x distance that Eq. 1 counts."""
    rng = np.random.default_rng(3)
    ft = FatTree.with_uniform_weights(4, rng) if weighted else FatTree(4)
    flows = paper_workload(ft, 60, rng)
    links = LinkLoads(ft)
    direct = links.direct(flows)
    assert links.volume(direct) == pytest.approx(float(flows.rate @ links.dist[flows.src, flows.dst]), rel=1e-12)
    checker = Checker(ft)
    for n in (1, 3, 5):
        placement = solve_bnb(chain_instance(ft, flows, n)).placement
        load = links.chain(flows, placement)
        assert links.volume(load) == pytest.approx(checker.cost(flows, placement), rel=1e-12)
        assert (load >= 0).all()


def test_the_optimal_chain_concentrates_the_traffic():
    """k = 8, the paper's workload: every link of the chain carries the whole data center's traffic."""
    ft = FatTree(8)
    flows = paper_workload(ft, 500, np.random.default_rng(0))
    links = LinkLoads(ft)
    placement = solve_bnb(chain_instance(ft, flows, 3)).placement
    chain, direct = links.chain(flows, placement), links.direct(flows)
    assert chain.max() >= flows.total_rate * (1 - 1e-12)
    assert chain.max() > 20 * direct.max()
    assert links.volume(chain) == pytest.approx(8 * flows.total_rate, rel=1e-12)


def test_several_chains_split_the_load():
    ft = FatTree(8)
    flows = paper_workload(ft, 400, np.random.default_rng(1))
    links = LinkLoads(ft)
    assign = (ft.pod[flows.src] >= 4).astype(int)
    a = solve_bnb(chain_instance(ft, flows.__class__(flows.src[assign == 0], flows.dst[assign == 0], flows.rate[assign == 0]), 3)).placement
    b = (ft.core_id(3, 0), ft.agg_id(7, 3), ft.core_id(3, 1))
    load = links.chains(flows, [a, b], assign)
    checker = Checker(ft)
    sub = lambda r: flows.__class__(flows.src[assign == r], flows.dst[assign == r], flows.rate[assign == r])
    assert links.volume(load) == pytest.approx(checker.cost(sub(0), a) + checker.cost(sub(1), b), rel=1e-12)
