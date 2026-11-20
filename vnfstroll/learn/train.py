"""REINFORCE training of the attention policy.

Each instance is rolled out several times by sampling, and the mean cost of its rollouts is the baseline
(the shared baseline of Kwon et al., POMO, NeurIPS 2020; Kool et al. use a greedy rollout of the best
model so far instead). Costs are divided by the instance's total rate so instances of different sizes
weigh alike. Adam and gradient clipping at norm 1 follow Kool et al., who use a learning rate of 1e-4
(the default here); R7 was trained with 3e-4 and an entropy bonus of 0.02 (experiments/r7_learned.py).

Two additions keep training from stalling. Without them the policy turned deterministic within a few
hundred steps (identical rollouts give zero advantage, hence no gradient) on a pattern that is good when
the switches are full and 17% worse on a single chain:
- an entropy bonus, decaying linearly over training, keeps exploring;
- advantages are normalized over the batch and log-probabilities averaged per decision, so instances
  with 5 and 80 decisions contribute alike.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .env import sample_batch
from .model import AttentionPolicy, rollout


@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 32
    samples: int = 8
    chains: tuple = (8, 12, 16)
    n: int = 5
    capacity: int = 1
    lr: float = 1e-4
    entropy: float = 0.05  # entropy bonus at the start
    entropy_final: float = 0.0  # ... and at the end of training
    seed: int = 0
    log_every: int = 50


def evaluate(policy: AttentionPolicy, batches) -> list[float]:
    """Greedy-decoding cost per unit rate of each validation batch."""
    policy.eval()
    out = []
    with torch.no_grad():
        for batch in batches:
            state, _ = rollout(policy, batch)
            out.append(float((state.cost / batch.lam.sum(1)).mean()))
    policy.train()
    return out


def train(policy: AttentionPolicy, topo, pool, config: TrainConfig, validation=(), log=print):
    """``topo`` and ``pool`` may be lists of equal length (several topologies, e.g. differently weighted
    fat-trees); each step then draws its batch from one of them at random."""
    topos = list(topo) if isinstance(topo, (list, tuple)) else [topo]
    pools = list(pool) if isinstance(pool, (list, tuple)) else [pool]
    if len(topos) != len(pools):
        raise ValueError("one chain pool per topology")
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr)
    history = []
    started = time.perf_counter()
    policy.train()
    B, K = config.batch_size, config.samples
    for step in range(1, config.steps + 1):
        chains = int(rng.choice(config.chains))
        g = int(rng.integers(len(topos))) if len(topos) > 1 else 0  # single topology: R7's random stream
        batch = sample_batch(topos[g], pools[g], B, chains, config.n, config.capacity, rng)
        state, logp = rollout(policy, batch, repeat=K, sample=True, generator=generator, entropy=True)
        unit = (state.cost / batch.lam.sum(1).repeat_interleave(K)).view(B, K)
        advantage = unit - unit.mean(1, keepdim=True)
        advantage = advantage / (advantage.std() + 1e-8)
        progress = (step - 1) / max(config.steps - 1, 1)
        beta = config.entropy + (config.entropy_final - config.entropy) * progress
        entropy = state.entropy / state.steps
        loss = (advantage.detach() * logp.view(B, K) / state.steps).mean() - beta * entropy.mean()
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        if step % config.log_every == 0 or step == config.steps:
            record = {"step": step, "seconds": round(time.perf_counter() - started, 1), "chains": chains,
                      "train_cost": round(float(unit.mean()), 4), "entropy": round(float(entropy.detach().mean()), 3),
                      "grad_norm": round(float(norm), 3)}
            for (name, _), value in zip(validation, evaluate(policy, [b for _, b in validation])):
                record[f"val_{name}"] = round(value, 4)
            history.append(record)
            log(record)
    policy.eval()
    return history
