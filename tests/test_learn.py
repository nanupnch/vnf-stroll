"""The batched environment and the attention policy (untrained; no model file needed)."""

import numpy as np
import pytest
import torch

from vnfstroll import FatTree, chain_instance, paper_workload
from vnfstroll.learn.env import NODE_FEATURES, Topology, batch_from_instances, instances_from_batch, make_pool, sample_batch
from vnfstroll.learn.model import AttentionPolicy, load, rollout, save
from vnfstroll.multi_sfc import loads


@pytest.fixture(scope="module")
def setup():
    ft = FatTree(8)
    topo = Topology(ft)
    torch.manual_seed(0)
    return ft, topo, AttentionPolicy(NODE_FEATURES(topo)).eval()


def test_rollout_costs_match_the_chain_costs(setup):
    ft, topo, policy = setup
    rng = np.random.default_rng(0)
    instances = [[chain_instance(ft, paper_workload(ft, 50, rng), 5) for _ in range(6)] for _ in range(3)]
    with torch.no_grad():
        state, _ = rollout(policy, batch_from_instances(topo, instances, 1), repeat=2, sample=True,
                           generator=torch.Generator().manual_seed(1))
    for r in range(state.R):
        chains = instances[int(state.inst[r])]
        placements = state.placements(r)
        assert sum(ch.cost(ch.index_of(p)) for ch, p in zip(chains, placements)) == pytest.approx(float(state.cost[r]), rel=1e-5)
        assert loads(chains, placements).max() <= 1


def test_full_utilization_stays_feasible(setup):
    ft, topo, policy = setup
    pool = make_pool(topo, 100, 50, np.random.default_rng(1))
    batch = sample_batch(topo, pool, 2, 16, 5, 1, np.random.default_rng(2))  # 16 x 5 VNFs on 80 switches
    with torch.no_grad():
        state, logp = rollout(policy, batch, repeat=3, sample=True, generator=torch.Generator().manual_seed(3))
    assert torch.isfinite(logp).all()
    for r in range(state.R):
        used = [s for p in state.placements(r) for s in p]
        assert sorted(used) == list(range(80))


def test_batch_round_trip(setup):
    ft, topo, _ = setup
    pool = make_pool(topo, 50, 50, np.random.default_rng(4))
    batch = sample_batch(topo, pool, 3, 4, 5, 1, np.random.default_rng(5))
    again = batch_from_instances(topo, instances_from_batch(batch), 1)
    assert torch.allclose(again.a, batch.a, atol=1e-5) and torch.allclose(again.b, batch.b, atol=1e-5)
    assert torch.allclose(again.lam, batch.lam)


def test_save_and_load(setup, tmp_path):
    ft, topo, policy = setup
    pool = make_pool(topo, 50, 50, np.random.default_rng(6))
    batch = sample_batch(topo, pool, 2, 3, 5, 1, np.random.default_rng(7))
    save(policy, tmp_path / "policy.pt", {"note": "test"})
    copy, meta = load(tmp_path / "policy.pt")
    with torch.no_grad():
        a, _ = rollout(policy, batch)
        b, _ = rollout(copy, batch)
    assert meta == {"note": "test"}
    assert torch.equal(a.actions, b.actions)


def test_size_independent_model_runs_on_two_sizes():
    torch.manual_seed(0)
    policy = AttentionPolicy(NODE_FEATURES(Topology(FatTree(4), static="layer")), distance_bias=True).eval()
    for k in (4, 8):
        ft = FatTree(k)
        topo = Topology(ft, static="layer")
        pool = make_pool(topo, 20, 30, np.random.default_rng(k))
        batch = sample_batch(topo, pool, 2, 2, 3, 1, np.random.default_rng(k + 1))
        with torch.no_grad():
            state, logp = rollout(policy, batch, repeat=2, sample=True, generator=torch.Generator().manual_seed(k))
        assert torch.isfinite(logp).all()
        for r in range(state.R):
            assert all(len(set(p)) == 3 for p in state.placements(r))
