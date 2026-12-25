"""Equivalence and invariant tests comparing C++20 and pure-Python radix routers."""

from __future__ import annotations

import random

import pytest

from llm_router.router_native import (
    NativeRadixPrefixRouter,
    PyRadixPrefixRouter,
    RouterConfig,
    create_prefix_router,
    default_library_path,
    tokenize_to_chunks,
)


def _both_routers(
    num_replicas: int,
    config: RouterConfig,
) -> tuple[PyRadixPrefixRouter, NativeRadixPrefixRouter]:
    if not default_library_path().exists():
        pytest.skip("libprefixrouter shared library not built; run make build-cpp")
    py_r = PyRadixPrefixRouter(num_replicas, config)
    cpp_r = NativeRadixPrefixRouter(num_replicas, config)
    return py_r, cpp_r


def test_prefix_split_and_partial_match_equivalence() -> None:
    cfg = RouterConfig(max_tokens_per_replica=1000)
    py_r, cpp_r = _both_routers(4, cfg)
    try:
        seqs = [
            (0, [10, 20, 30, 40, 50], 100),
            (1, [10, 20, 30, 99, 100], 200),
            (2, [10, 20], 300),
            (3, [7, 8, 9, 10, 11, 12, 13, 14, 15], 400),
        ]
        for rep, tok, ts in seqs:
            py_r.insert(rep, tok, ts)
            cpp_r.insert(rep, tok, ts)

        queries = [
            [],
            [10],
            [10, 20, 77],
            [10, 20, 30, 99, 100, 101],
            [7, 8, 9, 10, 11, 12, 99, 14],
            [42, 43],
        ]
        for q in queries:
            assert py_r.match_counts(q, 500) == cpp_r.match_counts(q, 500)
        for rep in range(4):
            assert py_r.get_replica_tokens(rep) == cpp_r.get_replica_tokens(rep)
    finally:
        cpp_r.close()


def test_lru_eviction_equivalence() -> None:
    cfg = RouterConfig(max_tokens_per_replica=8)
    py_r, cpp_r = _both_routers(2, cfg)
    try:
        ops = [
            (0, [1, 2, 3, 4], 10),
            (0, [5, 6, 7, 8], 20),
            (0, [1, 2, 3, 4], 30),
            (0, [9, 10, 11, 12], 40),
        ]
        for rep, tok, ts in ops:
            py_r.insert(rep, tok, ts)
            cpp_r.insert(rep, tok, ts)
            assert py_r.get_replica_tokens(0) == cpp_r.get_replica_tokens(0)
            assert py_r.get_replica_tokens(0) <= 8

        assert py_r.match_counts([1, 2, 3, 4], 50) == [4, 0]
        assert cpp_r.match_counts([1, 2, 3, 4], 50) == [4, 0]
        assert py_r.match_counts([5, 6, 7, 8], 50) == [0, 0]
        assert cpp_r.match_counts([5, 6, 7, 8], 50) == [0, 0]
        assert py_r.match_counts([9, 10, 11, 12], 50) == [4, 0]
        assert cpp_r.match_counts([9, 10, 11, 12], 50) == [4, 0]
    finally:
        cpp_r.close()


def test_ttl_expiration_and_evict_equivalence() -> None:
    cfg = RouterConfig(max_tokens_per_replica=200, ttl_ns=500)
    py_r, cpp_r = _both_routers(3, cfg)
    try:
        py_r.insert(0, [1, 2, 3, 4], 100)
        cpp_r.insert(0, [1, 2, 3, 4], 100)
        py_r.insert(1, [1, 2, 3, 4, 5, 6], 400)
        cpp_r.insert(1, [1, 2, 3, 4, 5, 6], 400)

        assert py_r.match_counts([1, 2, 3, 4, 5, 6], 700) == [0, 6, 0]
        assert cpp_r.match_counts([1, 2, 3, 4, 5, 6], 700) == [0, 6, 0]

        py_r.evict_expired(700)
        cpp_r.evict_expired(700)
        assert py_r.get_replica_tokens(0) == cpp_r.get_replica_tokens(0) == 0
        assert py_r.get_replica_tokens(1) == cpp_r.get_replica_tokens(1) == 6
    finally:
        cpp_r.close()


def test_hotspot_shedding_and_randomized_equivalence() -> None:
    cfg = RouterConfig(
        alpha=2.5,
        beta=1.0,
        gamma=0.25,
        max_tokens_per_replica=32,
        ttl_ns=200,
        max_kv_pressure=0.85,
        max_queue_depth=5.0,
    )
    py_r, cpp_r = _both_routers(4, cfg)
    rng = random.Random(1234)
    try:
        now = 10
        shared_prefixes = [[1, 2], [1, 2, 3], [50, 51, 52], []]
        for _ in range(250):
            now += rng.randint(1, 25)
            op = rng.random()
            if op < 0.55:
                base = list(rng.choice(shared_prefixes))
                tail = [rng.randint(100, 120) for _ in range(rng.randint(0, 6))]
                seq = base + tail
                rep = rng.randrange(4)
                py_r.insert(rep, seq, now)
                cpp_r.insert(rep, seq, now)
            elif op < 0.90:
                base = list(rng.choice(shared_prefixes))
                tail = [rng.randint(100, 120) for _ in range(rng.randint(0, 6))]
                seq = base + tail
                kv = [round(rng.uniform(0.0, 1.0), 3) for _ in range(4)]
                q = [float(rng.randint(0, 8)) for _ in range(4)]
                healthy = [rng.random() > 0.1 for _ in range(4)]
                if not any(healthy):
                    healthy[rng.randrange(4)] = True
                py_dec = py_r.route(seq, kv, q, healthy, now)
                cpp_dec = cpp_r.route(seq, kv, q, healthy, now)
                assert py_dec.replica_id == cpp_dec.replica_id
                assert py_dec.matched_tokens == cpp_dec.matched_tokens
                assert py_dec.shedded == cpp_dec.shedded
                assert py_dec.hit_ratio == pytest.approx(cpp_dec.hit_ratio, abs=1e-12)
                assert py_dec.score == pytest.approx(cpp_dec.score, abs=1e-12)
            else:
                py_r.evict_expired(now)
                cpp_r.evict_expired(now)

            for r in range(4):
                assert py_r.get_replica_tokens(r) == cpp_r.get_replica_tokens(r)
    finally:
        cpp_r.close()


def test_python_fallback_and_tokenize_chunks() -> None:
    router = create_prefix_router(2, backend="python")
    assert router.backend == "python"
    chunks_a = tokenize_to_chunks("system prompt one two three four", chunk_size=2)
    chunks_b = tokenize_to_chunks("system prompt one two five six", chunk_size=2)
    assert len(chunks_a) == 3
    assert chunks_a[:2] == chunks_b[:2]
    assert chunks_a[2] != chunks_b[2]
