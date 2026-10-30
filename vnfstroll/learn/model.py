"""Attention model of Kool, van Hoof and Welling ("Attention, Learn to Solve Routing Problems!",
ICLR 2019), adapted to place VNFs on switches.

The encoder embeds every switch with a stack of multi-head attention layers (skip connections and
batch normalization, as in the paper). The decoder picks one switch per step: a query built from the
graph embedding, the embedding of the switch holding the previous VNF and the step context attends over
the switches (the "glimpse"), and its compatibility with each switch gives the logits, clipped with
tanh and masked. Two additions let the decoder see the chain it is placing: a small network over each
switch's cost features for the current step (entry, exit and transition cost), and a learnable multiple
of the step's cost above the cheapest allowed switch. The latter makes the untrained policy behave like
the cheapest-next-step rule, so training learns when to deviate from it. Optionally (``distance_bias``)
the encoder's attention is biased by the switch-to-switch distances, so a model whose switch features do
not depend on k (``Topology(static="layer")``) still sees the topology and runs on any fat-tree.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .env import CONTEXT_FEATURES, STEP_FEATURES, Batch, State, context, node_features, step_features


class EncoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.BatchNorm1d(dim)
        self.feed_forward = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        self.norm2 = nn.BatchNorm1d(dim)

    def forward(self, h: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        h = h + self.attention(h, h, h, attn_mask=bias, need_weights=False)[0]
        h = self.norm1(h.transpose(1, 2)).transpose(1, 2)
        h = h + self.feed_forward(h)
        return self.norm2(h.transpose(1, 2)).transpose(1, 2)


class AttentionPolicy(nn.Module):
    def __init__(self, node_dim: int, dim: int = 128, heads: int = 8, layers: int = 3, hidden: int = 512, clip: float = 10.0,
                 distance_bias: bool = False):
        super().__init__()
        self.config = dict(node_dim=node_dim, dim=dim, heads=heads, layers=layers, hidden=hidden, clip=clip,
                           distance_bias=distance_bias)
        self.dim, self.heads, self.clip = dim, heads, clip
        self.embed = nn.Linear(node_dim, dim)
        self.encoder = nn.ModuleList([EncoderLayer(dim, heads, hidden) for _ in range(layers)])
        self.project_node = nn.Linear(dim, 3 * dim, bias=False)  # glimpse keys, glimpse values, logit keys
        self.project_graph = nn.Linear(dim, dim, bias=False)
        self.project_step = nn.Linear(dim + CONTEXT_FEATURES, dim, bias=False)
        self.project_out = nn.Linear(dim, dim, bias=False)
        self.start = nn.Parameter(torch.empty(dim).uniform_(-1 / math.sqrt(dim), 1 / math.sqrt(dim)))
        self.cost_head = nn.Sequential(nn.Linear(STEP_FEATURES, 64), nn.ReLU(), nn.Linear(64, 1))
        self.cost_weight = nn.Parameter(torch.tensor(4.0))
        # Encoder attention bias -w * D(u, v) / max D per layer and head (Topology.static="layer" models):
        # tells the encoder which switches are close, at any k. Heads start at different ranges, 0 to 8.
        self.distance_weight = (nn.Parameter(torch.linspace(0.0, 8.0, heads).repeat(layers, 1))
                                if distance_bias else None)

    def encode(self, batch: Batch, repeat: int = 1) -> dict:
        h = self.embed(node_features(batch))
        B, S, _ = h.shape
        D = batch.topo.D / batch.topo.scale
        for i, layer in enumerate(self.encoder):
            bias = None
            if self.distance_weight is not None:
                bias = (-self.distance_weight[i][:, None, None] * D).expand(B, -1, -1, -1).reshape(B * self.heads, S, S)
            h = layer(h, bias)
        glimpse_k, glimpse_v, logit_k = self.project_node(h).chunk(3, dim=-1)
        cache = dict(nodes=h, glimpse_k=glimpse_k, glimpse_v=glimpse_v, logit_k=logit_k,
                     graph=self.project_graph(h.mean(1)))
        return {k: v.repeat_interleave(repeat, 0) for k, v in cache.items()}

    def log_probs(self, cache: dict, state: State) -> torch.Tensor:
        """Log-probabilities over switches for the current step: (R, S)."""
        R, S, d = cache["nodes"].shape
        mask = state.mask()
        prev = cache["nodes"][state.rows, state.prev.clamp(min=0)]
        prev = torch.where((state.prev >= 0)[:, None], prev, self.start.expand(R, d))
        query = cache["graph"] + self.project_step(torch.cat([prev, context(state)], dim=1))
        h, dh = self.heads, d // self.heads
        compat = torch.einsum("rhd,rshd->rhs", query.view(R, h, dh), cache["glimpse_k"].view(R, S, h, dh)) / math.sqrt(dh)
        attention = torch.softmax(compat.masked_fill(~mask[:, None, :], float("-inf")), dim=-1)
        glimpse = torch.einsum("rhs,rshd->rhd", attention, cache["glimpse_v"].view(R, S, h, dh)).reshape(R, d)
        glimpse = self.project_out(glimpse)
        logits = torch.einsum("rd,rsd->rs", glimpse, cache["logit_k"]) / math.sqrt(d)
        features = step_features(state)
        step_cost = features[..., 3]
        relative = step_cost - step_cost.masked_fill(~mask, float("inf")).min(1, keepdim=True).values
        logits = logits + self.cost_head(features).squeeze(-1) - self.cost_weight * relative
        logits = self.clip * torch.tanh(logits)
        return torch.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)


def rollout(policy: AttentionPolicy, batch: Batch, repeat: int = 1, sample: bool = False, generator=None,
            entropy: bool = False):
    """Place every VNF of every instance ``repeat`` times; returns the final state and the summed
    log-probability of each rollout's choices. With ``entropy``, ``state.entropy`` holds the summed
    entropy of the step distributions."""
    cache = policy.encode(batch, repeat)
    state = State(batch, repeat)
    total = torch.zeros(state.R)
    state.entropy = torch.zeros(state.R)
    for _ in range(state.steps):
        logp = policy.log_probs(cache, state)
        if entropy:
            p = logp.exp()
            state.entropy = state.entropy - (p * logp.masked_fill(p == 0, 0.0)).sum(1)
        if sample:
            action = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(1)
        else:
            action = logp.argmax(1)
        total = total + logp[state.rows, action]
        state.step(action)
    return state, total


def save(policy: AttentionPolicy, path, meta: dict) -> None:
    torch.save({"config": policy.config, "state_dict": policy.state_dict(), "meta": meta}, path)


def load(path) -> tuple[AttentionPolicy, dict]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    policy = AttentionPolicy(**data["config"])
    policy.load_state_dict(data["state_dict"])
    policy.eval()
    return policy, data["meta"]
