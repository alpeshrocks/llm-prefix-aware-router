"""Tests for the latency-faithful mock worker and its prefix KV cache."""

from __future__ import annotations

import httpx
import pytest

from llm_router.mock_worker import ChunkPrefixKVCache, MockWorkerConfig, create_mock_worker_app


def test_chunk_prefix_kv_cache_hit_miss_and_eviction() -> None:
    cache = ChunkPrefixKVCache(capacity_tokens=64, tokens_per_chunk=16)
    assert cache.match_and_insert([1, 2, 3]) == 0
    assert cache.used_tokens == 48
    assert cache.match_and_insert([1, 2, 3, 4]) == 3
    assert cache.used_tokens == 64

    # Inserting a new prefix triggers LRU eviction so capacity stays bounded.
    assert cache.match_and_insert([99, 100]) == 0
    assert cache.used_tokens <= 64
    assert cache.evictions > 0


@pytest.mark.asyncio
async def test_mock_worker_http_prefix_cache_and_sse() -> None:
    app = create_mock_worker_app(
        MockWorkerConfig(
            worker_id=0,
            prefill_tok_s=100_000.0,
            cache_read_tok_s=500_000.0,
            base_ttft_ms=1.0,
            tpot_ms=0.5,
        )
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock") as client:
        h = {"X-Chunk-Ids": "11,22,33,44", "X-Prompt-Tokens": "64"}
        body = {"model": "mock", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}

        r1 = await client.post("/v1/chat/completions", json=body, headers=h)
        assert r1.status_code == 200
        assert r1.headers["x-cached-tokens"] == "0"
        assert r1.headers["x-uncached-tokens"] == "64"

        r2 = await client.post("/v1/chat/completions", json=body, headers=h)
        assert r2.status_code == 200
        assert r2.headers["x-cached-tokens"] == "64"
        assert r2.headers["x-uncached-tokens"] == "0"

        # Streaming SSE request
        sse_lines: list[str] = []
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={**body, "stream": True},
            headers=h,
        ) as sresp:
            assert sresp.status_code == 200
            async for line in sresp.aiter_lines():
                if line.startswith("data: "):
                    sse_lines.append(line)
        assert sse_lines[-1] == "data: [DONE]"
        assert len(sse_lines) >= 4

        metrics = (await client.get("/metrics")).json()
        assert metrics["requests_total"] == 3
        assert metrics["prefill_tokens_cached"] == 128
        assert metrics["prefill_tokens_computed"] == 64
        assert metrics["prefix_cache_hit_rate"] == pytest.approx(128 / 192)
