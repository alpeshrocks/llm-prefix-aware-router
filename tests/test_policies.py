"""Unit tests for all 5 routing policies, Gini/skew math, and KV-transfer model."""

from __future__ import annotations

import pytest

from llm_router.policies import (
    DEFAULT_KV_BYTES_PER_TOKEN,
    RoutingRequest,
    WorkerSnapshot,
    compute_kv_transfer,
    create_policy,
    gini_coefficient,
    max_to_mean_skew,
)


def test_gini_and_skew_math() -> None:
    assert gini_coefficient([]) == 0.0
    assert gini_coefficient([0, 0, 0]) == 0.0
    assert gini_coefficient([10, 10, 10, 10]) == pytest.approx(0.0)
    assert gini_coefficient([0, 0, 0, 100]) == pytest.approx(0.75)
    assert max_to_mean_skew([10, 10, 10, 10]) == pytest.approx(1.0)
    assert max_to_mean_skew([0, 0, 0, 100]) == pytest.approx(4.0)


def test_kv_transfer_ordering_across_interconnects() -> None:
    b_nv, t_nv = compute_kv_transfer(2048, DEFAULT_KV_BYTES_PER_TOKEN, "nvlink")
    b_ib, t_ib = compute_kv_transfer(2048, DEFAULT_KV_BYTES_PER_TOKEN, "infiniband")
    b_eth, t_eth = compute_kv_transfer(2048, DEFAULT_KV_BYTES_PER_TOKEN, "ethernet")
    assert b_nv == b_ib == b_eth == 2048 * DEFAULT_KV_BYTES_PER_TOKEN
    assert t_nv < t_ib < t_eth


def test_round_robin_least_inflight_kv_pressure() -> None:
    workers = [
        WorkerSnapshot(worker_id=0, url="http://w0", inflight=3, kv_pressure=0.8),
        WorkerSnapshot(worker_id=1, url="http://w1", inflight=1, kv_pressure=0.6),
        WorkerSnapshot(worker_id=2, url="http://w2", inflight=2, kv_pressure=0.2),
    ]
    req = RoutingRequest("r1", (1, 2), 32, 8, 100)

    rr = create_policy("round_robin", 3)
    assert [rr.select(req, workers).worker_id for _ in range(4)] == [0, 1, 2, 0]

    li = create_policy("least_inflight", 3)
    assert li.select(req, workers).worker_id == 1

    kvp = create_policy("kv_pressure", 3)
    assert kvp.select(req, workers).worker_id == 2


def test_prefix_radix_policy_affinity_and_shedding() -> None:
    workers = [
        WorkerSnapshot(worker_id=0, url="http://w0", inflight=0, kv_pressure=0.1),
        WorkerSnapshot(worker_id=1, url="http://w1", inflight=0, kv_pressure=0.1),
    ]
    policy = create_policy("prefix_radix", 2, backend="python")
    req1 = RoutingRequest("r1", (10, 20, 30, 40), 64, 8, 10)
    d1 = policy.select(req1, workers)
    policy.record_assignment(req1, d1)

    req2 = RoutingRequest("r2", (10, 20, 30, 40, 50), 80, 8, 20)
    d2 = policy.select(req2, workers)
    assert d2.worker_id == d1.worker_id
    assert d2.hit_ratio == pytest.approx(0.8)
    assert not d2.shedded

    # Overload preferred worker to trigger hot-spot shedding.
    workers[d1.worker_id].kv_pressure = 0.95
    d3 = policy.select(req2, workers)
    assert d3.worker_id != d1.worker_id
    assert d3.shedded


def test_pd_disaggregated_policy() -> None:
    workers = [
        WorkerSnapshot(worker_id=0, url="http://p0", role="prefill", kv_pressure=0.1),
        WorkerSnapshot(worker_id=1, url="http://p1", role="prefill", kv_pressure=0.2),
        WorkerSnapshot(worker_id=2, url="http://d0", role="decode", kv_pressure=0.7, inflight=3),
        WorkerSnapshot(worker_id=3, url="http://d1", role="decode", kv_pressure=0.2, inflight=0),
    ]
    policy = create_policy(
        "pd_disaggregated",
        4,
        num_prefill_workers=2,
        num_decode_workers=2,
        interconnect="infiniband",
        backend="python",
    )
    req = RoutingRequest("r1", (1, 2, 3, 4), 1024, 16, 100)
    dec = policy.select(req, workers)
    policy.record_assignment(req, dec)

    assert dec.prefill_worker_id == 0
    assert dec.decode_worker_id == 3
    assert dec.worker_id == 3
    assert dec.kv_transfer_bytes == 1024 * DEFAULT_KV_BYTES_PER_TOKEN
    assert dec.kv_transfer_ms > 0.0
    assert dec.is_transfer_simulated is True

    # Next request with matching prefix should stick to prefill worker 0.
    req2 = RoutingRequest("r2", (1, 2, 3, 4, 5), 1040, 16, 120)
    dec2 = policy.select(req2, workers)
    assert dec2.prefill_worker_id == 0
    assert dec2.hit_ratio == pytest.approx(0.8)
