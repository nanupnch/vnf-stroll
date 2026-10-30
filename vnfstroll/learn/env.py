"""Batched environment for placing several SFCs VNF by VNF on a fat-tree, for the learned policy.

An instance has L chains of n VNFs, placed one after the other in decreasing order of total rate.
Chain i is described by its rate Lambda_i and its per-unit entry and exit costs a_i(v) = A_i(v) / Lambda_i
and b_i(v) = B_i(v) / Lambda_i. Step t places VNF j = t mod n of chain i = t div n on a switch that has
capacity left and that the chain does not use yet. The step costs Lambda_i times a_i(v) for the first VNF,
c(prev, v) for the others, plus b_i(v) for the last one, so the total is the sum of the chains' Eq. 1 costs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..fattree import AGG, CORE, EDGE, FatTree
from ..instance import ChainInstance
from ..workload import paper_workload


class Topology:
    """Switch-level data of a fat-tree shared by all instances."""

    def __init__(self, ft: FatTree, static: str = "full"):
        """``static="full"``: layer, pod (one-hot over the k pods) and index within the pod, which ties the
        input size to k. ``static="layer"``: the layer only, so one model runs on any k."""
        if static not in ("full", "layer"):
            raise ValueError("static must be 'full' or 'layer'")
        self.ft = ft
        S = ft.num_switches
        self.num_switches = S
        self.dist = ft.distances(ft.candidates)  # (S, all nodes), to build chains
        self.D = torch.tensor(self.dist[:, :S], dtype=torch.float32)
        self.layer = torch.tensor(ft.layer[:S], dtype=torch.long)
        layer_onehot = np.eye(3)[ft.layer[:S]]
        pod_onehot = np.zeros((S, ft.k))
        in_pod = ft.pod[:S] >= 0
        pod_onehot[np.flatnonzero(in_pod), ft.pod[:S][in_pod]] = 1.0
        index = (ft.index[:S] / max(ft.half - 1, 1))[:, None]
        parts = [layer_onehot, pod_onehot, index] if static == "full" else [layer_onehot]
        self.static = torch.tensor(np.hstack(parts), dtype=torch.float32)
        self.scale = float(self.D.max())  # largest switch-to-switch distance


@dataclass
class ChainPool:
    """Per-unit costs of many independently drawn chains; instances are formed by sampling from it."""

    a: np.ndarray  # (P, S)
    b: np.ndarray  # (P, S)
    lam: np.ndarray  # (P,)

    def __len__(self) -> int:
        return len(self.lam)


def make_pool(topo: Topology, size: int, flows_per_chain: int, rng) -> ChainPool:
    S = topo.num_switches
    a, b, lam = np.empty((size, S)), np.empty((size, S)), np.empty(size)
    for c in range(size):
        flows = paper_workload(topo.ft, flows_per_chain, rng)
        lam[c] = flows.total_rate
        a[c] = topo.dist[:, flows.src] @ flows.rate / lam[c]
        b[c] = topo.dist[:, flows.dst] @ flows.rate / lam[c]
    return ChainPool(a, b, lam)


@dataclass
class Batch:
    a: torch.Tensor  # (B, L, S) chains in decreasing order of rate
    b: torch.Tensor  # (B, L, S)
    lam: torch.Tensor  # (B, L)
    topo: Topology
    n: int
    capacity: int
    order: np.ndarray  # (B, L) original index of the chain at each position

    @property
    def size(self) -> int:
        return self.a.shape[0]

    @property
    def chains(self) -> int:
        return self.a.shape[1]


def _batch(topo, a, b, lam, n, capacity) -> Batch:
    order = np.argsort(-lam, axis=1, kind="stable")
    take = lambda x: np.take_along_axis(x, order[..., None] if x.ndim == 3 else order, axis=1)
    return Batch(
        a=torch.tensor(take(a), dtype=torch.float32),
        b=torch.tensor(take(b), dtype=torch.float32),
        lam=torch.tensor(take(lam), dtype=torch.float32),
        topo=topo,
        n=n,
        capacity=capacity,
        order=order,
    )


def sample_batch(topo: Topology, pool: ChainPool, size: int, chains: int, n: int, capacity: int, rng) -> Batch:
    idx = rng.integers(0, len(pool), size=(size, chains))
    return _batch(topo, pool.a[idx], pool.b[idx], pool.lam[idx], n, capacity)


def instances_from_batch(batch: Batch) -> list[list[ChainInstance]]:
    """The batch's instances as ``ChainInstance`` lists (chains in decreasing order of rate)."""
    topo = batch.topo
    S = topo.num_switches
    D = topo.dist[:, :S]
    out = []
    for b in range(batch.size):
        chains = []
        for i in range(batch.chains):
            lam = float(batch.lam[b, i])
            chains.append(ChainInstance(D=D, A=batch.a[b, i].double().numpy() * lam, B=batch.b[b, i].double().numpy() * lam,
                                        total_rate=lam, n=batch.n, candidates=np.arange(S)))
        out.append(chains)
    return out


def batch_from_instances(topo: Topology, instances: list[list[ChainInstance]], capacity: int) -> Batch:
    """A batch of instances given as lists of ``ChainInstance`` (same number of chains and VNFs)."""
    a = np.array([[ch.A / ch.total_rate for ch in inst] for inst in instances])
    b = np.array([[ch.B / ch.total_rate for ch in inst] for inst in instances])
    lam = np.array([[ch.total_rate for ch in inst] for inst in instances])
    return _batch(topo, a, b, lam, instances[0][0].n, capacity)


class State:
    """``repeat`` rollouts of every instance of a batch."""

    def __init__(self, batch: Batch, repeat: int = 1):
        B, L, S = batch.a.shape
        self.batch = batch
        self.R = B * repeat
        self.inst = torch.arange(B).repeat_interleave(repeat)
        self.rows = torch.arange(self.R)
        self.left = torch.full((self.R, S), batch.capacity, dtype=torch.long)
        self.used = torch.zeros((self.R, S), dtype=torch.bool)
        self.prev = torch.full((self.R,), -1, dtype=torch.long)
        self.cost = torch.zeros(self.R)
        self.steps = L * batch.n
        self.actions = torch.empty((self.R, self.steps), dtype=torch.long)
        self.t = 0

    @property
    def chain(self) -> int:
        return self.t // self.batch.n

    @property
    def position(self) -> int:
        return self.t % self.batch.n

    def mask(self) -> torch.Tensor:
        return (self.left > 0) & ~self.used

    def chain_costs(self):
        return self.batch.a[self.inst, self.chain], self.batch.b[self.inst, self.chain]

    def increment(self) -> torch.Tensor:
        """Per-unit cost of putting the current VNF on each switch: (R, S)."""
        a, b = self.chain_costs()
        inc = a.clone() if self.position == 0 else self.batch.topo.D[self.prev]
        if self.position == self.batch.n - 1:
            inc = inc + b
        return inc

    def step(self, action: torch.Tensor) -> None:
        inc = self.increment()[self.rows, action]
        self.cost += self.batch.lam[self.inst, self.chain] * inc
        self.left[self.rows, action] -= 1
        self.used[self.rows, action] = True
        self.prev = action
        self.actions[:, self.t] = action
        self.t += 1
        if self.t % self.batch.n == 0:
            self.used.zero_()
            self.prev = torch.full_like(self.prev, -1)

    def placements(self, r: int) -> list[tuple[int, ...]]:
        """Placements of rollout ``r`` in the original chain order, as switch ids."""
        n, L = self.batch.n, self.batch.chains
        acts = self.actions[r].tolist()
        out = [None] * L
        for pos, original in enumerate(self.batch.order[int(self.inst[r])]):
            out[original] = tuple(acts[pos * n:(pos + 1) * n])
        return out


def cheapest_step(batch: Batch) -> State:
    """Constructive baseline without learning: every VNF goes on the allowed switch with the smallest
    cost for that step (ties: lowest switch id)."""
    state = State(batch)
    for _ in range(state.steps):
        state.step(state.increment().masked_fill(~state.mask(), float("inf")).argmin(1))
    return state


def node_features(batch: Batch) -> torch.Tensor:
    """Encoder input (B, S, F): static switch features and the instance's traffic seen from each switch."""
    B = batch.size
    scale = 2 * batch.topo.scale
    weight = batch.lam / batch.lam.sum(1, keepdim=True)
    mean_a = (weight[..., None] * batch.a).sum(1) / scale
    mean_b = (weight[..., None] * batch.b).sum(1) / scale
    best = (batch.a + batch.b).min(1).values / (2 * scale)
    static = batch.topo.static.expand(B, -1, -1)
    return torch.cat([static, mean_a[..., None], mean_b[..., None], best[..., None]], dim=-1)


def step_features(state: State) -> torch.Tensor:
    """Per-switch features of the current step (R, S, 4): the chain's entry and exit costs, the distance
    from the previous VNF's switch, and the cost of the step."""
    scale = 2 * state.batch.topo.scale
    a, b = state.chain_costs()
    if state.position == 0:
        from_prev = torch.zeros_like(a)
    else:
        from_prev = state.batch.topo.D[state.prev]
    return torch.stack([a / scale, b / scale, from_prev / scale, state.increment() / scale], dim=-1)


def context(state: State) -> torch.Tensor:
    """Step context (R, 9): the chain's rate relative to the others, where it is in the chain, and how
    much capacity is left in each layer."""
    batch, n = state.batch, state.batch.n
    lam = batch.lam[state.inst]
    rel_rate = lam[:, state.chain] / lam.mean(1)
    j = state.position
    R = state.R
    pos = torch.tensor([j / max(n - 1, 1), float(j == 0), float(j == n - 1)]).expand(R, 3)
    chains_left = torch.full((R, 1), (batch.chains - 1 - state.chain) / batch.chains)
    free = (state.left > 0).float()
    layers = batch.topo.layer
    per_layer = torch.stack([free[:, layers == L].mean(1) for L in (CORE, AGG, EDGE)], dim=1)
    demand = (state.steps - state.t) / (state.left.sum(1).float() + 1e-9)
    return torch.cat([rel_rate[:, None], pos, chains_left, per_layer, demand[:, None]], dim=1)


NODE_FEATURES = lambda topo: topo.static.shape[1] + 3
STEP_FEATURES = 4
CONTEXT_FEATURES = 9
