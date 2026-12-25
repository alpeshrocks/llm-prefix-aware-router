"""Five pluggable LLM inference routing policies including PD disaggregation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from llm_router.router_native import PrefixRouter, RouterConfig, create_prefix_router

PolicyName = Literal[
    "round_robin",
    "least_inflight",
    "kv_pressure",
    "prefix_radix",
    "pd_disaggregated",
]
WorkerRole = Literal["unified", "prefill", "decode"]
InterconnectName = Literal["nvlink", "infiniband", "ethernet"]


@dataclass(frozen=True, slots=True)
class InterconnectSpec:
    """Analytical KV-transfer link specification."""

    name: InterconnectName
    effective_bw_gbps: float  # decimal GB/s effective payload throughput
    base_rtt_ms: float


# Effective bandwidths reflect protocol framing overhead below raw line rates.
INTERCONNECT_PRESETS: dict[InterconnectName, InterconnectSpec] = {
    "nvlink": InterconnectSpec(name="nvlink", effective_bw_gbps=360.0, base_rtt_ms=0.05),
    "infiniband": InterconnectSpec(name="infiniband", effective_bw_gbps=42.0, base_rtt_ms=0.15),
    "ethernet": InterconnectSpec(name="ethernet", effective_bw_gbps=10.0, base_rtt_ms=0.40),
}

# Llama-3-8B FP16 GQA: 2 (K+V) * 32 layers * 8 kv_heads * 128 head_dim * 2 bytes = 131,072 B/tok.
DEFAULT_KV_BYTES_PER_TOKEN = 131_072


@dataclass(slots=True)
class WorkerSnapshot:
    """Point-in-time load and health telemetry for a backend worker."""

    worker_id: int
    url: str
    role: WorkerRole = "unified"
    inflight: int = 0
    queue_depth: int = 0
    kv_pressure: float = 0.0
    kv_used_tokens: int = 0
    kv_capacity_tokens: int = 16_384
    healthy: bool = True
    last_error: str | None = None


@dataclass(frozen=True, slots=True)
class RoutingRequest:
    """Request features consumed by routing policies."""

    request_id: str
    chunk_ids: tuple[int, ...]
    prompt_tokens: int
    output_tokens: int
    now_ns: int
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Routing decision returned by any policy."""

    worker_id: int
    policy: PolicyName
    hit_ratio: float = 0.0
    matched_chunks: int = 0
    shedded: bool = False
    prefill_worker_id: int | None = None
    decode_worker_id: int | None = None
    kv_transfer_bytes: int = 0
    kv_transfer_ms: float = 0.0
    is_transfer_simulated: bool = False


def compute_kv_transfer(
    prompt_tokens: int,
    kv_bytes_per_token: int = DEFAULT_KV_BYTES_PER_TOKEN,
    interconnect: InterconnectName = "nvlink",
) -> tuple[int, float]:
    """Return ``(kv_bytes, transfer_latency_ms)`` using an analytical link model."""
    spec = INTERCONNECT_PRESETS[interconnect]
    kv_bytes = max(0, prompt_tokens) * max(0, kv_bytes_per_token)
    transfer_ms = spec.base_rtt_ms + (kv_bytes / (spec.effective_bw_gbps * 1e9)) * 1e3
    return kv_bytes, transfer_ms


def gini_coefficient(values: Sequence[float]) -> float:
    """Compute Gini coefficient in ``[0, 1]`` for non-negative request counts."""
    if not values:
        return 0.0
    sorted_vals = sorted(max(0.0, float(v)) for v in values)
    total = sum(sorted_vals)
    if total == 0.0:
        return 0.0
    n = len(sorted_vals)
    weighted_sum = sum((2 * (i + 1) - n - 1) * val for i, val in enumerate(sorted_vals))
    return weighted_sum / (n * total)


def max_to_mean_skew(values: Sequence[float]) -> float:
    """Compute ``max / mean`` load skew (>= 1.0 when non-empty and non-zero)."""
    if not values:
        return 0.0
    non_neg = [max(0.0, float(v)) for v in values]
    mean = sum(non_neg) / len(non_neg)
    if mean == 0.0:
        return 0.0
    return max(non_neg) / mean


class RoutingPolicy(ABC):
    """Abstract base class for pluggable gateway routing policies."""

    @property
    @abstractmethod
    def name(self) -> PolicyName: ...

    @abstractmethod
    def select(
        self,
        request: RoutingRequest,
        workers: Sequence[WorkerSnapshot],
    ) -> PolicyDecision: ...

    def record_assignment(  # noqa: B027
        self,
        request: RoutingRequest,
        decision: PolicyDecision,
    ) -> None:
        """Update internal routing state after a request is assigned."""

    def reset(self) -> None:  # noqa: B027
        """Reset policy state between benchmark runs."""

    @property
    def router_backend(self) -> str:
        return "none"


def _healthy_indices(
    workers: Sequence[WorkerSnapshot],
    role: WorkerRole | None = None,
) -> list[int]:
    indices = [i for i, w in enumerate(workers) if w.healthy and (role is None or w.role == role)]
    if not indices:
        raise RuntimeError(f"No healthy workers available (role={role})")
    return indices


class RoundRobinPolicy(RoutingPolicy):
    """Cycles evenly across healthy workers without considering prefix or load."""

    def __init__(self) -> None:
        self._cursor = 0

    @property
    def name(self) -> PolicyName:
        return "round_robin"

    def select(
        self,
        request: RoutingRequest,
        workers: Sequence[WorkerSnapshot],
    ) -> PolicyDecision:
        del request
        healthy = _healthy_indices(workers)
        idx = healthy[self._cursor % len(healthy)]
        self._cursor += 1
        return PolicyDecision(worker_id=workers[idx].worker_id, policy=self.name)

    def reset(self) -> None:
        self._cursor = 0


class LeastInflightPolicy(RoutingPolicy):
    """Routes to the healthy worker with fewest active requests."""

    @property
    def name(self) -> PolicyName:
        return "least_inflight"

    def select(
        self,
        request: RoutingRequest,
        workers: Sequence[WorkerSnapshot],
    ) -> PolicyDecision:
        del request
        healthy = _healthy_indices(workers)
        idx = min(
            healthy,
            key=lambda i: (workers[i].inflight, workers[i].queue_depth, workers[i].worker_id),
        )
        return PolicyDecision(worker_id=workers[idx].worker_id, policy=self.name)


class KvPressurePolicy(RoutingPolicy):
    """Routes to the healthy worker with lowest KV cache utilization."""

    @property
    def name(self) -> PolicyName:
        return "kv_pressure"

    def select(
        self,
        request: RoutingRequest,
        workers: Sequence[WorkerSnapshot],
    ) -> PolicyDecision:
        del request
        healthy = _healthy_indices(workers)
        idx = min(
            healthy,
            key=lambda i: (workers[i].kv_pressure, workers[i].inflight, workers[i].worker_id),
        )
        return PolicyDecision(worker_id=workers[idx].worker_id, policy=self.name)


class PrefixRadixPolicy(RoutingPolicy):
    """Radix-tree prefix affinity with composite load scoring and hot-spot shedding."""

    def __init__(
        self,
        num_workers: int,
        router_config: RouterConfig | None = None,
        backend: Literal["auto", "cpp20", "python"] = "auto",
    ) -> None:
        self._num_workers = num_workers
        self._router: PrefixRouter = create_prefix_router(
            num_workers,
            config=router_config,
            backend=backend,
        )
        self._id_to_slot: dict[int, int] = {}

    @property
    def name(self) -> PolicyName:
        return "prefix_radix"

    @property
    def router_backend(self) -> str:
        return self._router.backend

    @property
    def router(self) -> PrefixRouter:
        return self._router

    def select(
        self,
        request: RoutingRequest,
        workers: Sequence[WorkerSnapshot],
    ) -> PolicyDecision:
        if len(workers) != self._num_workers:
            raise ValueError(f"Expected {self._num_workers} workers, got {len(workers)}")
        self._id_to_slot = {w.worker_id: slot for slot, w in enumerate(workers)}
        kv = [w.kv_pressure for w in workers]
        q = [float(w.queue_depth + w.inflight) for w in workers]
        healthy = [w.healthy for w in workers]
        decision = self._router.route(request.chunk_ids, kv, q, healthy, request.now_ns)
        return PolicyDecision(
            worker_id=workers[decision.replica_id].worker_id,
            policy=self.name,
            hit_ratio=decision.hit_ratio,
            matched_chunks=decision.matched_tokens,
            shedded=decision.shedded,
        )

    def record_assignment(
        self,
        request: RoutingRequest,
        decision: PolicyDecision,
    ) -> None:
        if not request.chunk_ids:
            return
        slot = self._id_to_slot.get(decision.worker_id, decision.worker_id)
        if 0 <= slot < self._num_workers:
            self._router.insert(slot, request.chunk_ids, request.now_ns)

    def reset(self) -> None:
        self._router.reset()
        self._id_to_slot.clear()


class PDDisaggregatedPolicy(RoutingPolicy):
    """Prefill-decode disaggregation with explicit analytical KV-transfer modeling."""

    def __init__(
        self,
        num_prefill_workers: int,
        num_decode_workers: int,
        interconnect: InterconnectName = "nvlink",
        kv_bytes_per_token: int = DEFAULT_KV_BYTES_PER_TOKEN,
        router_config: RouterConfig | None = None,
        backend: Literal["auto", "cpp20", "python"] = "auto",
    ) -> None:
        if num_prefill_workers <= 0 or num_decode_workers <= 0:
            raise ValueError("PD disaggregation requires >=1 prefill and >=1 decode worker")
        self._num_prefill = num_prefill_workers
        self._num_decode = num_decode_workers
        self._interconnect = interconnect
        self._kv_bytes_per_token = kv_bytes_per_token
        self._prefill_router: PrefixRouter = create_prefix_router(
            num_prefill_workers,
            config=router_config,
            backend=backend,
        )
        self._prefill_id_to_slot: dict[int, int] = {}

    @property
    def name(self) -> PolicyName:
        return "pd_disaggregated"

    @property
    def router_backend(self) -> str:
        return self._prefill_router.backend

    @property
    def interconnect(self) -> InterconnectName:
        return self._interconnect

    @property
    def kv_bytes_per_token(self) -> int:
        return self._kv_bytes_per_token

    def select(
        self,
        request: RoutingRequest,
        workers: Sequence[WorkerSnapshot],
    ) -> PolicyDecision:
        prefill_workers = [w for w in workers if w.role == "prefill"]
        decode_workers = [w for w in workers if w.role == "decode"]
        if len(prefill_workers) != self._num_prefill:
            raise ValueError(
                f"Expected {self._num_prefill} prefill workers, got {len(prefill_workers)}"
            )
        if len(decode_workers) != self._num_decode:
            raise ValueError(
                f"Expected {self._num_decode} decode workers, got {len(decode_workers)}"
            )

        self._prefill_id_to_slot = {w.worker_id: s for s, w in enumerate(prefill_workers)}
        p_decision = self._prefill_router.route(
            request.chunk_ids,
            [w.kv_pressure for w in prefill_workers],
            [float(w.queue_depth + w.inflight) for w in prefill_workers],
            [w.healthy for w in prefill_workers],
            request.now_ns,
        )
        chosen_prefill = prefill_workers[p_decision.replica_id]

        healthy_decode = [w for w in decode_workers if w.healthy]
        if not healthy_decode:
            raise RuntimeError("No healthy decode workers available")
        chosen_decode = min(
            healthy_decode,
            key=lambda w: (w.kv_pressure, w.inflight, w.queue_depth, w.worker_id),
        )

        # Uncached suffix must be transferred from prefill to decode (or full KV on fresh decode).
        kv_bytes, transfer_ms = compute_kv_transfer(
            request.prompt_tokens,
            kv_bytes_per_token=self._kv_bytes_per_token,
            interconnect=self._interconnect,
        )
        return PolicyDecision(
            worker_id=chosen_decode.worker_id,
            policy=self.name,
            hit_ratio=p_decision.hit_ratio,
            matched_chunks=p_decision.matched_tokens,
            shedded=p_decision.shedded,
            prefill_worker_id=chosen_prefill.worker_id,
            decode_worker_id=chosen_decode.worker_id,
            kv_transfer_bytes=kv_bytes,
            kv_transfer_ms=transfer_ms,
            is_transfer_simulated=True,
        )

    def record_assignment(
        self,
        request: RoutingRequest,
        decision: PolicyDecision,
    ) -> None:
        if not request.chunk_ids or decision.prefill_worker_id is None:
            return
        slot = self._prefill_id_to_slot.get(decision.prefill_worker_id)
        if slot is not None and 0 <= slot < self._num_prefill:
            self._prefill_router.insert(slot, request.chunk_ids, request.now_ns)

    def reset(self) -> None:
        self._prefill_router.reset()
        self._prefill_id_to_slot.clear()


def create_policy(
    name: PolicyName,
    num_workers: int,
    *,
    num_prefill_workers: int | None = None,
    num_decode_workers: int | None = None,
    interconnect: InterconnectName = "nvlink",
    kv_bytes_per_token: int = DEFAULT_KV_BYTES_PER_TOKEN,
    router_config: RouterConfig | None = None,
    backend: Literal["auto", "cpp20", "python"] = "auto",
) -> RoutingPolicy:
    """Factory creating one of the five pluggable routing policies."""
    if name == "round_robin":
        return RoundRobinPolicy()
    if name == "least_inflight":
        return LeastInflightPolicy()
    if name == "kv_pressure":
        return KvPressurePolicy()
    if name == "prefix_radix":
        return PrefixRadixPolicy(
            num_workers=num_workers,
            router_config=router_config,
            backend=backend,
        )
    if name == "pd_disaggregated":
        p_n = num_prefill_workers if num_prefill_workers is not None else max(1, num_workers // 2)
        d_n = num_decode_workers if num_decode_workers is not None else max(1, num_workers - p_n)
        return PDDisaggregatedPolicy(
            num_prefill_workers=p_n,
            num_decode_workers=d_n,
            interconnect=interconnect,
            kv_bytes_per_token=kv_bytes_per_token,
            router_config=router_config,
            backend=backend,
        )
    raise ValueError(f"Unknown routing policy: {name}")
