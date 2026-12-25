"""Latency-faithful OpenAI-compatible SSE mock worker with real prefix KV cache."""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llm_router.policies import WorkerRole
from llm_router.router_native import tokenize_to_chunks


@dataclass(frozen=True, slots=True)
class MockWorkerConfig:
    """Latency, KV cache, and concurrency parameters for a simulated worker."""

    worker_id: int = 0
    role: WorkerRole = "unified"
    model_name: str = "mock-llama-3-8b"
    kv_capacity_tokens: int = 65_536
    tokens_per_chunk: int = 16
    prefill_tok_s: float = 35_000.0
    cache_read_tok_s: float = 350_000.0
    base_ttft_ms: float = 4.0
    tpot_ms: float = 2.0
    max_concurrent: int = 2
    contention_alpha: float = 0.25


class ChunkPrefixKVCache:
    """Exact prefix KV cache tracking cached chunk sequences with LRU eviction."""

    def __init__(self, capacity_tokens: int, tokens_per_chunk: int = 16) -> None:
        self._capacity = max(0, capacity_tokens)
        self._tokens_per_chunk = max(1, tokens_per_chunk)
        # Key: tuple of chunk IDs? Too heavy; track per-chunk prefix hash chained sequentially!
        self._blocks: OrderedDict[int, None] = OrderedDict()
        self._used_tokens = 0
        self.evictions = 0

    @property
    def used_tokens(self) -> int:
        return self._used_tokens

    @property
    def capacity_tokens(self) -> int:
        return self._capacity

    @property
    def pressure(self) -> float:
        if self._capacity == 0:
            return 1.0
        return min(1.0, self._used_tokens / self._capacity)

    @staticmethod
    def _chain_keys(chunk_ids: Sequence[int]) -> list[int]:
        keys: list[int] = []
        acc = 0xCBF29CE484222325
        for cid in chunk_ids:
            acc = ((acc ^ (cid & 0xFFFFFFFFFFFFFFFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
            keys.append(acc)
        return keys

    def match_and_insert(self, chunk_ids: Sequence[int]) -> int:
        """Return count of matched prefix chunks and insert all prefix blocks with LRU."""
        if not chunk_ids or self._capacity == 0:
            return 0
        keys = self._chain_keys(chunk_ids)
        matched = 0
        prefix_intact = True
        for k in keys:
            if prefix_intact and k in self._blocks:
                matched += 1
                self._blocks.move_to_end(k, last=True)
            else:
                prefix_intact = False
                if k in self._blocks:
                    self._blocks.move_to_end(k, last=True)
                else:
                    self._blocks[k] = None
                    self._used_tokens += self._tokens_per_chunk

        while self._used_tokens > self._capacity and self._blocks:
            self._blocks.popitem(last=False)
            self._used_tokens = max(0, self._used_tokens - self._tokens_per_chunk)
            self.evictions += 1
        return matched


class MockWorkerState:
    """Mutable runtime counters for one mock worker instance."""

    def __init__(self, config: MockWorkerConfig) -> None:
        self.config = config
        self.cache = ChunkPrefixKVCache(
            capacity_tokens=config.kv_capacity_tokens,
            tokens_per_chunk=config.tokens_per_chunk,
        )
        self.sem = asyncio.Semaphore(max(1, config.max_concurrent))
        self.active = 0
        self.queued = 0
        self.requests_total = 0
        self.prefill_tokens_computed = 0
        self.prefill_tokens_cached = 0
        self.decode_tokens_total = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def reset(self) -> None:
        self.cache = ChunkPrefixKVCache(
            capacity_tokens=self.config.kv_capacity_tokens,
            tokens_per_chunk=self.config.tokens_per_chunk,
        )
        self.active = 0
        self.queued = 0
        self.requests_total = 0
        self.prefill_tokens_computed = 0
        self.prefill_tokens_cached = 0
        self.decode_tokens_total = 0
        self.cache_hits = 0
        self.cache_misses = 0


def _extract_chunk_ids(body: dict[str, Any], headers: dict[str, str]) -> list[int]:
    raw_header = headers.get("x-chunk-ids")
    if raw_header:
        return [int(x) for x in raw_header.split(",") if x.strip()]
    messages = body.get("messages", [])
    text = " ".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    return tokenize_to_chunks(text, chunk_size=16)


def create_mock_worker_app(config: MockWorkerConfig | None = None) -> FastAPI:
    """Create a FastAPI OpenAI-compatible mock worker with prefix KV simulation."""
    cfg = config if config is not None else MockWorkerConfig()
    state = MockWorkerState(cfg)
    app = FastAPI(title=f"llm-router-mock-worker-{cfg.worker_id}")
    app.state.worker_state = state

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "worker_id": cfg.worker_id,
                "role": cfg.role,
                "is_simulated": True,
            }
        )

    @app.get("/v1/models")
    async def models() -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [{"id": cfg.model_name, "object": "model", "owned_by": "mock"}],
            }
        )

    @app.get("/metrics")
    async def metrics() -> JSONResponse:
        total_prompt = state.prefill_tokens_computed + state.prefill_tokens_cached
        hit_rate = state.prefill_tokens_cached / total_prompt if total_prompt > 0 else 0.0
        return JSONResponse(
            {
                "worker_id": cfg.worker_id,
                "role": cfg.role,
                "inflight": state.active,
                "queue_depth": state.queued,
                "kv_used_tokens": state.cache.used_tokens,
                "kv_capacity_tokens": state.cache.capacity_tokens,
                "kv_pressure": state.cache.pressure,
                "requests_total": state.requests_total,
                "prefill_tokens_computed": state.prefill_tokens_computed,
                "prefill_tokens_cached": state.prefill_tokens_cached,
                "decode_tokens_total": state.decode_tokens_total,
                "prefix_cache_hit_rate": hit_rate,
                "cache_evictions": state.cache.evictions,
                "is_simulated": True,
            }
        )

    @app.post("/admin/reset")
    async def reset() -> JSONResponse:
        state.reset()
        return JSONResponse({"status": "reset"})

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body: dict[str, Any] = await request.json()
        headers_lower = {k.lower(): v for k, v in request.headers.items()}
        chunk_ids = _extract_chunk_ids(body, headers_lower)
        prompt_tokens_hdr = headers_lower.get("x-prompt-tokens")
        if prompt_tokens_hdr is not None:
            prompt_tokens = max(0, int(prompt_tokens_hdr))
        else:
            prompt_tokens = max(len(chunk_ids) * cfg.tokens_per_chunk, 16)

        max_tokens = int(body.get("max_tokens", 16))
        output_tokens = max(1, min(max_tokens, 256))
        stream = bool(body.get("stream", False))
        kv_transfer_ms = float(headers_lower.get("x-kv-transfer-ms", "0.0"))
        request_id = f"chatcmpl-{cfg.worker_id}-{state.requests_total + 1}"
        model_name = str(body.get("model", cfg.model_name))

        state.requests_total += 1
        state.queued += 1

        async def _compute_prefill() -> tuple[int, int, float]:
            matched_chunks = state.cache.match_and_insert(chunk_ids)
            cached_tokens = min(prompt_tokens, matched_chunks * cfg.tokens_per_chunk)
            uncached_tokens = max(0, prompt_tokens - cached_tokens)
            state.prefill_tokens_cached += cached_tokens
            state.prefill_tokens_computed += uncached_tokens
            if cached_tokens > 0:
                state.cache_hits += 1
            else:
                state.cache_misses += 1

            contention = 1.0 + cfg.contention_alpha * max(0, state.active - 1)
            prefill_ms = cfg.base_ttft_ms + contention * (
                (uncached_tokens / max(cfg.prefill_tok_s, 1.0)) * 1000.0
                + (cached_tokens / max(cfg.cache_read_tok_s, 1.0)) * 1000.0
            )
            return cached_tokens, uncached_tokens, prefill_ms

        if cfg.role == "prefill":
            await state.sem.acquire()
            state.queued = max(0, state.queued - 1)
            state.active += 1
            try:
                cached_tokens, uncached_tokens, prefill_ms = await _compute_prefill()
                await asyncio.sleep(prefill_ms / 1000.0)
            finally:
                state.active = max(0, state.active - 1)
                state.sem.release()
            return JSONResponse(
                {
                    "id": request_id,
                    "object": "chat.completion",
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": ""},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 0,
                        "total_tokens": prompt_tokens,
                    },
                    "worker_metrics": {
                        "cached_tokens": cached_tokens,
                        "uncached_tokens": uncached_tokens,
                        "prefill_ms": prefill_ms,
                    },
                },
                headers={
                    "X-Worker-Id": str(cfg.worker_id),
                    "X-Cached-Tokens": str(cached_tokens),
                    "X-Uncached-Tokens": str(uncached_tokens),
                    "X-Prefill-Ms": f"{prefill_ms:.3f}",
                },
            )

        if not stream:
            await state.sem.acquire()
            state.queued = max(0, state.queued - 1)
            state.active += 1
            try:
                if cfg.role == "decode":
                    cached_tokens, uncached_tokens, prefill_ms = 0, 0, max(0.0, kv_transfer_ms)
                    if kv_transfer_ms > 0.0:
                        await asyncio.sleep(kv_transfer_ms / 1000.0)
                else:
                    cached_tokens, uncached_tokens, prefill_ms = await _compute_prefill()
                    await asyncio.sleep(prefill_ms / 1000.0)
                contention = 1.0 + cfg.contention_alpha * max(0, state.active - 1)
                decode_ms = output_tokens * cfg.tpot_ms * contention
                await asyncio.sleep(decode_ms / 1000.0)
                state.decode_tokens_total += output_tokens
            finally:
                state.active = max(0, state.active - 1)
                state.sem.release()
            return JSONResponse(
                {
                    "id": request_id,
                    "object": "chat.completion",
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok " * output_tokens},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": output_tokens,
                        "total_tokens": prompt_tokens + output_tokens,
                    },
                    "worker_metrics": {
                        "cached_tokens": cached_tokens,
                        "uncached_tokens": uncached_tokens,
                        "prefill_ms": prefill_ms,
                    },
                },
                headers={
                    "X-Worker-Id": str(cfg.worker_id),
                    "X-Cached-Tokens": str(cached_tokens),
                    "X-Uncached-Tokens": str(uncached_tokens),
                },
            )

        async def _sse_stream() -> AsyncIterator[bytes]:
            await state.sem.acquire()
            state.queued = max(0, state.queued - 1)
            state.active += 1
            try:
                if cfg.role == "decode":
                    if kv_transfer_ms > 0.0:
                        await asyncio.sleep(kv_transfer_ms / 1000.0)
                else:
                    _cached, _uncached, prefill_ms = await _compute_prefill()
                    await asyncio.sleep(prefill_ms / 1000.0)

                created = int(time.time())
                for tok_idx in range(output_tokens):
                    if tok_idx > 0:
                        contention = 1.0 + cfg.contention_alpha * max(0, state.active - 1)
                        await asyncio.sleep((cfg.tpot_ms * contention) / 1000.0)
                    state.decode_tokens_total += 1
                    chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "t " if tok_idx > 0 else "ok "},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n".encode()

                done_chunk = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk)}\n\n".encode()
                yield b"data: [DONE]\n\n"
            finally:
                state.active = max(0, state.active - 1)
                state.sem.release()

        cached_hdr = "0"
        uncached_hdr = str(prompt_tokens)
        return StreamingResponse(
            _sse_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Worker-Id": str(cfg.worker_id),
                "X-Cached-Tokens": cached_hdr,
                "X-Uncached-Tokens": uncached_hdr,
            },
        )

    return app
