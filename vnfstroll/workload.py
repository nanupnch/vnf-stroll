"""VM flows and the traffic model of the IPDPS 2022 experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fattree import FatTree


@dataclass(frozen=True)
class Flows:
    """Communicating VM pairs: flow i goes from host ``src[i]`` to host ``dst[i]`` at rate ``rate[i]``."""

    src: np.ndarray
    dst: np.ndarray
    rate: np.ndarray

    def __post_init__(self):
        src = np.atleast_1d(np.asarray(self.src, dtype=np.int64))
        dst = np.atleast_1d(np.asarray(self.dst, dtype=np.int64))
        rate = np.atleast_1d(np.asarray(self.rate, dtype=float))
        if not (src.shape == dst.shape == rate.shape) or src.ndim != 1:
            raise ValueError("src, dst and rate must be 1-D arrays of equal length")
        if (rate < 0).any():
            raise ValueError("rates must be non-negative")
        object.__setattr__(self, "src", src)
        object.__setattr__(self, "dst", dst)
        object.__setattr__(self, "rate", rate)

    def __len__(self) -> int:
        return len(self.src)

    @property
    def total_rate(self) -> float:
        return float(self.rate.sum())

    @classmethod
    def single(cls, s: int, t: int, rate: float = 1.0) -> Flows:
        return cls([s], [t], [rate])

    def with_rates(self, rate) -> Flows:
        return Flows(self.src, self.dst, rate)


RATE_BANDS = ((0.25, 0.0, 3000.0), (0.70, 3000.0, 7000.0), (0.05, 7000.0, 10000.0))


def paper_rates(rng, size: int) -> np.ndarray:
    """Traffic rates of the paper's experiments: 25% light in [0, 3000), 70% medium in [3000, 7000]
    and 5% heavy in (7000, 10000]. The paper does not say how rates are distributed within a band;
    we draw them uniformly."""
    probs = [b[0] for b in RATE_BANDS]
    band = rng.choice(len(RATE_BANDS), size=size, p=probs)
    lo = np.array([b[1] for b in RATE_BANDS])[band]
    hi = np.array([b[2] for b in RATE_BANDS])[band]
    return rng.uniform(lo, hi)


def paper_workload(ft: FatTree, num_flows: int, rng, same_rack: float = 0.8, source_pods=None) -> Flows:
    """VM pairs as in the paper: with probability ``same_rack`` the two VMs are on different hosts under
    the same edge switch; otherwise the destination is a uniformly random other host.
    Sources are uniform over all hosts, or over the hosts of ``source_pods``."""
    half = ft.half
    if half < 2 and same_rack > 0:
        raise ValueError("same-rack pairs need at least two hosts per rack (k >= 4)")
    pods = np.arange(ft.k) if source_pods is None else np.asarray(source_pods, dtype=np.int64)
    hosts_per_pod = half * half

    pod = rng.choice(pods, size=num_flows)
    local = rng.integers(0, hosts_per_pod, size=num_flows)
    src = ft.num_switches + pod * hosts_per_pod + local

    dst = np.empty(num_flows, dtype=np.int64)
    in_rack = rng.random(num_flows) < same_rack
    if in_rack.any():
        slot = (src[in_rack] - ft.num_switches) % half
        shift = rng.integers(1, half, size=int(in_rack.sum()))
        dst[in_rack] = src[in_rack] - slot + (slot + shift) % half
    other = ~in_rack
    if other.any():
        pick = rng.integers(0, ft.num_host - 1, size=int(other.sum()))
        src_offset = src[other] - ft.num_switches
        pick = pick + (pick >= src_offset)
        dst[other] = ft.num_switches + pick
    return Flows(src, dst, paper_rates(rng, num_flows))


def pod_to_pod_workload(ft: FatTree, num_flows: int, rng, src_pod: int, dst_pod: int) -> Flows:
    """Directional traffic: every source host is in ``src_pod`` and every destination host in ``dst_pod``."""
    per_pod = ft.half * ft.half
    src = ft.num_switches + src_pod * per_pod + rng.integers(0, per_pod, size=num_flows)
    dst = ft.num_switches + dst_pod * per_pod + rng.integers(0, per_pod, size=num_flows)
    return Flows(src, dst, paper_rates(rng, num_flows))


def eq9_tau(h: float, period: int = 12, tau_min: float = 0.2) -> float:
    """Diurnal traffic factor of the paper's Eq. 9: 0 at the start and end of the period,
    rising linearly to (1 - tau_min) at its midpoint."""
    if h <= 0 or h >= period:
        return 0.0
    if h <= period / 2:
        return 2.0 * h / period * (1.0 - tau_min)
    return 2.0 * (period - h) / period * (1.0 - tau_min)


def diurnal_multiplier(hour: float, start_hour: float, period: int = 12, tau_min: float = 0.2) -> float:
    """Rate multiplier 1 + tau (the curve plotted in the paper's Fig. 8) for a coast whose day starts
    at ``start_hour``: 6 for the east coast and 9 for the west coast."""
    return 1.0 + eq9_tau(hour - start_hour, period, tau_min)


def hot_pod_rates(ft: FatTree, flows: Flows, pod: int, share: float) -> np.ndarray:
    """Rates with the VM pairs whose source is in ``pod`` scaled so that the pod is the source of
    ``share`` of the traffic: a pod-level hot spot on a fixed set of VM pairs."""
    if not 0.0 < share < 1.0:
        raise ValueError("share must be between 0 and 1")
    hot = ft.pod[flows.src] == pod
    inside, outside = flows.rate[hot].sum(), flows.rate[~hot].sum()
    if inside <= 0 or outside <= 0:
        raise ValueError("the pod must hold some of the VM pairs, and not all")
    rate = flows.rate.copy()
    rate[hot] *= share * outside / ((1.0 - share) * inside)
    return rate


def pod_shares(ft: FatTree, flows: Flows) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of the total rate whose source (resp. destination) host is in each pod."""
    total = flows.total_rate
    f_src = np.bincount(ft.pod[flows.src], weights=flows.rate, minlength=ft.k) / total
    f_dst = np.bincount(ft.pod[flows.dst], weights=flows.rate, minlength=ft.k) / total
    return f_src, f_dst


# Workload generator with locality and chain-scope knobs.
#
# Locality says where a flow's destination is, relative to its source. Scope says which sources the
# chain serves. Both decide how much of a chain's traffic sits in one pod, which is what moves the
# optimum away from the core-anchored closed form (R2b).


@dataclass(frozen=True)
class Locality:
    """Probability that a flow's destination is under the same edge switch (``rack``), in the same pod
    but another rack (``pod``), in another pod (``cross_pod``), outside the data center (``external``),
    or a uniformly random other host (``any``, the paper's model for non-rack pairs).

    Rates are drawn independently of the category, so each probability is also the expected share of
    the traffic.
    """

    rack: float = 0.0
    pod: float = 0.0
    cross_pod: float = 0.0
    external: float = 0.0
    any: float = 0.0

    CATEGORIES = ("rack", "pod", "cross_pod", "external", "any")

    def __post_init__(self):
        p = self.probabilities()
        if (p < 0).any():
            raise ValueError("locality shares must be non-negative")
        if not np.isclose(p.sum(), 1.0, atol=1e-3):
            raise ValueError(f"locality shares must sum to 1, got {p.sum():.4f}")

    def probabilities(self) -> np.ndarray:
        return np.array([getattr(self, c) for c in self.CATEGORIES], dtype=float)


# The paper's workload: 80% of pairs in the same rack, the rest between uniformly random hosts.
PAPER_LOCALITY = Locality(rack=0.8, any=0.2)

# Roy et al., "Inside the Social Network's (Datacenter) Network", SIGCOMM 2015, Table 3: share of
# traffic by locality over 24 hours, for all of Facebook and per cluster type. A Facebook cluster
# (racks under four aggregation switches) is mapped to a fat-tree pod. The cache column is left out:
# as printed it sums to 70%.
FACEBOOK_LOCALITY = {
    "all": Locality(rack=0.129, pod=0.575, cross_pod=0.119, external=0.177),
    "hadoop": Locality(rack=0.133, pod=0.809, cross_pod=0.033, external=0.025),
    "frontend": Locality(rack=0.027, pod=0.813, cross_pod=0.073, external=0.086),
    "service": Locality(rack=0.121, pod=0.563, cross_pod=0.157, external=0.159),
    "database": Locality(rack=0.0, pod=0.307, cross_pod=0.345, external=0.348),
}

SCOPES = ("datacenter", "pod", "rack")
EXTERNAL_MODES = ("drop", "cross-pod")


def locality_workload(
    ft: FatTree,
    num_flows: int,
    rng,
    locality: Locality = PAPER_LOCALITY,
    scope: str = "datacenter",
    scope_share: float = 1.0,
    external: str = "drop",
) -> Flows:
    """VM pairs with the given locality, served by a chain of the given scope.

    Scope: with ``scope="datacenter"`` sources are uniform over all hosts. With ``"pod"`` (or
    ``"rack"``) a share ``scope_share`` of the flows has its source in pod 0 (or under edge switch
    e0.0) and the rest are uniform over all hosts; ``scope_share=1`` is a chain serving one pod's
    (or one rack's) service.

    Traffic leaving the data center has no endpoint in the fat-tree. ``external="drop"`` leaves it
    out (the other shares are renormalized); ``"cross-pod"`` counts it as traffic to another pod.

    Rates follow the paper's three bands (``paper_rates``).
    """
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    if external not in EXTERNAL_MODES:
        raise ValueError(f"external must be one of {EXTERNAL_MODES}")
    if not 0.0 <= scope_share <= 1.0:
        raise ValueError("scope_share must be in [0, 1]")
    half = ft.half
    p = locality.probabilities()
    rack_i, pod_i, cross_i, ext_i, any_i = range(5)
    if external == "cross-pod":
        p[cross_i] += p[ext_i]
    p[ext_i] = 0.0
    if p.sum() <= 0:
        raise ValueError("no traffic left after removing external traffic")
    p = p / p.sum()
    if half < 2 and (p[rack_i] > 0 or p[pod_i] > 0):
        raise ValueError("rack and pod pairs need at least two hosts per rack and two racks per pod (k >= 4)")
    if ft.k < 2 and p[cross_i] > 0:
        raise ValueError("cross-pod pairs need at least two pods")

    # Sources: host offsets 0 .. num_host - 1, numbered pod by pod and rack by rack.
    per_rack, per_pod = half, half * half
    src = rng.integers(0, ft.num_host, size=num_flows)
    if scope != "datacenter":
        hot = rng.random(num_flows) < scope_share
        unit = per_pod if scope == "pod" else per_rack
        src[hot] = rng.integers(0, unit, size=int(hot.sum()))  # pod 0, or rack e0.0

    category = rng.choice(5, size=num_flows, p=p)
    dst = np.empty(num_flows, dtype=np.int64)
    pod_start = src - src % per_pod
    rack_start = src - src % per_rack

    sel = category == rack_i  # another host in the same rack
    if sel.any():
        shift = rng.integers(1, per_rack, size=int(sel.sum()))
        dst[sel] = rack_start[sel] + (src[sel] % per_rack + shift) % per_rack
    sel = category == pod_i  # a host in another rack of the same pod
    if sel.any():
        rack_in_pod = (src[sel] % per_pod) // per_rack
        other = (rack_in_pod + rng.integers(1, half, size=int(sel.sum()))) % half
        dst[sel] = pod_start[sel] + other * per_rack + rng.integers(0, per_rack, size=int(sel.sum()))
    sel = category == cross_i  # a host in another pod
    if sel.any():
        other = (src[sel] // per_pod + rng.integers(1, ft.k, size=int(sel.sum()))) % ft.k
        dst[sel] = other * per_pod + rng.integers(0, per_pod, size=int(sel.sum()))
    sel = category == any_i  # a uniformly random other host
    if sel.any():
        pick = rng.integers(0, ft.num_host - 1, size=int(sel.sum()))
        dst[sel] = pick + (pick >= src[sel])

    return Flows(ft.num_switches + src, ft.num_switches + dst, paper_rates(rng, num_flows))
