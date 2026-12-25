"""Asyncio OpenAI-compatible SSE reverse proxy with pluggable routing policies."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llm_router.policies import (
    DEFAULT_KV_BYTES_PER_TOKEN,
    InterconnectName,
    PolicyDecision,
    PolicyName,
    RoutingPolicy,
    RoutingRequest,
    WorkerRole,
    WorkerSnapshot,
    create_policy,
    gini_coefficient,
    max_to_mean_skew,
)
from llm_router.router_native import RouterConfig, tokenize_to_chunks


@dataclass(frozen=True, slots=True)
class BackendTarget:
    """Static worker endpoint configuration passed to the gateway."""

    url: str
    role: WorkerRole = "unified"
    kv_capacity_tokens: int = 65_536


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    """Configuration for ``create_gateway_app``."""

    workers: tuple[BackendTarget, ...]
    policy: PolicyName = "prefix_radix"
    interconnect: InterconnectName = "nvlink"
    kv_bytes_per_token: int = DEFAULT_KV_BYTES_PER_TOKEN
    router_config: RouterConfig = field(default_factory=RouterConfig)
    router_backend: Literal["auto", "cpp20", "python"] = "auto"
    request_timeout_s: float = 60.0
    poll_worker_metrics: bool = True
    tokens_per_chunk: int = 16


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.floor(pct * (len(s) - 1))))
    return float(s[idx])


class GatewayState:
    """Mutable gateway telemetry and active policy state."""

    def __init__(self, config: GatewayConfig) -> None:
        self.config = config
        self.workers: list[WorkerSnapshot] = [
            WorkerSnapshot(
                worker_id=i,
                url=target.url.rstrip("/"),
                role=target.role,
                kv_capacity_tokens=target.kv_capacity_tokens,
            )
            for i, target in enumerate(config.workers)
        ]
        prefill_count = sum(1 for w in self.workers if w.role == "prefill")
        decode_count = sum(1 for w in self.workers if w.role == "decode")
        self.policy: RoutingPolicy = create_policy(
            config.policy,
            num_workers=len(self.workers),
            num_prefill_workers=prefill_count if prefill_count > 0 else None,
            num_decode_workers=decode_count if decode_count > 0 else None,
            interconnect=config.interconnect,
            kv_bytes_per_token=config.kv_bytes_per_token,
            router_config=config.router_config,
            backend=config.router_backend,
        )
        self.client: httpx.AsyncClient | None = None
        self.total_requests = 0
        self.total_errors = 0
        self.total_shedded = 0
        self.worker_requests = [0] * len(self.workers)
        self.prefill_worker_requests = [0] * len(self.workers)
        self.decode_worker_requests = [0] * len(self.workers)
        self.router_latencies_us: list[float] = []
        self.hit_ratios: list[float] = []
        self.total_kv_transfer_bytes = 0
        self.total_kv_transfer_ms = 0.0
        self.last_metrics_poll_ns = 0
        self.lock = asyncio.Lock()

    def stats_dict(self) -> dict[str, Any]:
        counts = [float(c) for c in self.worker_requests]
        avg_hit = sum(self.hit_ratios) / len(self.hit_ratios) if self.hit_ratios else 0.0
        return {
            "policy": self.policy.name,
            "router_backend": self.policy.router_backend,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "total_shedded": self.total_shedded,
            "healthy_workers": sum(1 for w in self.workers if w.healthy),
            "total_workers": len(self.workers),
            "worker_requests": list(self.worker_requests),
            "prefill_worker_requests": list(self.prefill_worker_requests),
            "decode_worker_requests": list(self.decode_worker_requests),
            "load_gini": gini_coefficient(counts),
            "load_max_mean_skew": max_to_mean_skew(counts),
            "estimated_prefix_hit_ratio": avg_hit,
            "router_latency_us": {
                "p50": _percentile(self.router_latencies_us, 0.50),
                "p95": _percentile(self.router_latencies_us, 0.95),
                "p99": _percentile(self.router_latencies_us, 0.99),
            },
            "pd_kv_transfer": {
                "interconnect": self.config.interconnect,
                "total_bytes": self.total_kv_transfer_bytes,
                "total_latency_ms": self.total_kv_transfer_ms,
                "is_simulated": True,
            },
            "workers": [
                {
                    "worker_id": w.worker_id,
                    "url": w.url,
                    "role": w.role,
                    "inflight": w.inflight,
                    "queue_depth": w.queue_depth,
                    "kv_pressure": w.kv_pressure,
                    "healthy": w.healthy,
                }
                for w in self.workers
            ],
        }


def _extract_chunks_from_request(
    body: dict[str, Any],
    headers_lower: dict[str, str],
    chunk_size: int,
) -> tuple[int, ...]:
    raw_hdr = headers_lower.get("x-chunk-ids")
    if raw_hdr:
        return tuple(int(x) for x in raw_hdr.split(",") if x.strip())
    messages = body.get("messages", [])
    text = " ".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    return tuple(tokenize_to_chunks(text, chunk_size=chunk_size))


async def _refresh_worker_metrics(state: GatewayState, client: httpx.AsyncClient) -> None:
    if not state.config.poll_worker_metrics:
        return
    now_ns = time.monotonic_ns()
    if (now_ns - state.last_metrics_poll_ns) < 20_000_000:  # 20 ms throttle
        return
    state.last_metrics_poll_ns = now_ns

    async def _poll_one(w: WorkerSnapshot) -> None:
        try:
            resp = await client.get(f"{w.url}/metrics", timeout=1.0)
            if resp.status_code == 200:
                data = resp.json()
                w.kv_pressure = float(data.get("kv_pressure", w.kv_pressure))
                w.queue_depth = int(data.get("queue_depth", w.queue_depth))
                w.kv_used_tokens = int(data.get("kv_used_tokens", w.kv_used_tokens))
                w.kv_capacity_tokens = int(data.get("kv_capacity_tokens", w.kv_capacity_tokens))
                w.healthy = True
                w.last_error = None
        except httpx.HTTPError:
            # Non-mock backends (vLLM/Ollama/llama-server) may not expose JSON /metrics.
            pass

    await asyncio.gather(*(_poll_one(w) for w in state.workers))


def create_gateway_app(config: GatewayConfig) -> FastAPI:
    """Create the FastAPI OpenAI-compatible SSE reverse proxy application."""
    state = GatewayState(config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        limits = httpx.Limits(max_connections=256, max_keepalive_connections=128)
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(config.request_timeout_s),
            limits=limits,
        ) as client:
            state.client = client
            yield
        state.client = None

    app = FastAPI(title="llm-prefix-aware-router", lifespan=lifespan)
    app.state.gateway_state = state

    @app.get("/health")
    async def health() -> JSONResponse:
        healthy_n = sum(1 for w in state.workers if w.healthy)
        status = "ok" if healthy_n > 0 else "degraded"
        return JSONResponse(
            {
                "status": status,
                "policy": state.policy.name,
                "router_backend": state.policy.router_backend,
                "healthy_workers": healthy_n,
                "total_workers": len(state.workers),
            }
        )

    @app.get("/stats")
    async def stats() -> JSONResponse:
        return JSONResponse(state.stats_dict())

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        client = state.client
        if client is None:
            raise HTTPException(status_code=503, detail="Gateway client not initialized")

        body: dict[str, Any] = await request.json()
        headers_lower = {k.lower(): v for k, v in request.headers.items()}
        chunk_ids = _extract_chunks_from_request(body, headers_lower, config.tokens_per_chunk)
        prompt_tokens_hdr = headers_lower.get("x-prompt-tokens")
        if prompt_tokens_hdr is not None:
            prompt_tokens = max(0, int(prompt_tokens_hdr))
        else:
            prompt_tokens = max(len(chunk_ids) * config.tokens_per_chunk, 16)
        output_tokens = int(body.get("max_tokens", 16))
        stream = bool(body.get("stream", False))

        await _refresh_worker_metrics(state, client)

        req_id = headers_lower.get("x-request-id", f"req-{state.total_requests + 1}")
        session_id = headers_lower.get("x-session-id")
        routing_req = RoutingRequest(
            request_id=req_id,
            chunk_ids=chunk_ids,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            now_ns=time.monotonic_ns(),
            session_id=session_id,
        )

        async with state.lock:
            t0 = time.perf_counter_ns()
            try:
                decision: PolicyDecision = state.policy.select(routing_req, state.workers)
            except RuntimeError as exc:
                state.total_errors += 1
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            t1 = time.perf_counter_ns()
            state.policy.record_assignment(routing_req, decision)

            state.router_latencies_us.append((t1 - t0) / 1000.0)
            state.hit_ratios.append(decision.hit_ratio)
            state.total_requests += 1
            if decision.shedded:
                state.total_shedded += 1

            chosen = state.workers[decision.worker_id]
            chosen.inflight += 1
            state.worker_requests[decision.worker_id] += 1

            prefill_worker: WorkerSnapshot | None = None
            if decision.prefill_worker_id is not None:
                prefill_worker = state.workers[decision.prefill_worker_id]
                state.prefill_worker_requests[decision.prefill_worker_id] += 1
                state.decode_worker_requests[decision.worker_id] += 1
                state.total_kv_transfer_bytes += decision.kv_transfer_bytes
                state.total_kv_transfer_ms += decision.kv_transfer_ms

        forward_headers: dict[str, str] = {
            "Content-Type": "application/json",
            "X-Prompt-Tokens": str(prompt_tokens),
        }
        if "x-chunk-ids" in headers_lower:
            forward_headers["X-Chunk-Ids"] = headers_lower["x-chunk-ids"]
        if session_id:
            forward_headers["X-Session-Id"] = session_id

        response_headers: dict[str, str] = {
            "X-Gateway-Policy": decision.policy,
            "X-Gateway-Worker-Id": str(decision.worker_id),
            "X-Gateway-Hit-Ratio": f"{decision.hit_ratio:.4f}",
            "X-Gateway-Shedded": "1" if decision.shedded else "0",
        }
        if decision.prefill_worker_id is not None:
            response_headers["X-Gateway-Prefill-Worker-Id"] = str(decision.prefill_worker_id)
            response_headers["X-Gateway-KV-Transfer-Bytes"] = str(decision.kv_transfer_bytes)
            response_headers["X-Gateway-KV-Transfer-Ms"] = f"{decision.kv_transfer_ms:.4f}"

        # Optional disaggregated prefill hop before decode hop.
        if prefill_worker is not None:
            prefill_worker.inflight += 1
            prefill_body = {**body, "stream": False, "max_tokens": 1}
            try:
                p_resp = await client.post(
                    f"{prefill_worker.url}/v1/chat/completions",
                    json=prefill_body,
                    headers=forward_headers,
                )
                if p_resp.status_code >= 400:
                    prefill_worker.inflight = max(0, prefill_worker.inflight - 1)
                    chosen.inflight = max(0, chosen.inflight - 1)
                    state.total_errors += 1
                    detail = (
                        f"Prefill worker {prefill_worker.worker_id} error: {p_resp.status_code}"
                    )
                    raise HTTPException(status_code=502, detail=detail)
                if "x-cached-tokens" in p_resp.headers:
                    response_headers["X-Cached-Tokens"] = p_resp.headers["x-cached-tokens"]
                if "x-uncached-tokens" in p_resp.headers:
                    response_headers["X-Uncached-Tokens"] = p_resp.headers["x-uncached-tokens"]
            except httpx.HTTPError as exc:
                prefill_worker.last_error = str(exc)
                chosen.inflight = max(0, chosen.inflight - 1)
                state.total_errors += 1
                raise HTTPException(
                    status_code=502,
                    detail=f"Prefill worker {prefill_worker.worker_id} unreachable: {exc}",
                ) from exc
            finally:
                prefill_worker.inflight = max(0, prefill_worker.inflight - 1)
            forward_headers["X-KV-Transfer-Ms"] = f"{decision.kv_transfer_ms:.4f}"

        target_url = f"{chosen.url}/v1/chat/completions"

        if not stream:
            try:
                upstream = await client.post(target_url, json=body, headers=forward_headers)
                if (
                    "x-cached-tokens" in upstream.headers
                    and "X-Cached-Tokens" not in response_headers
                ):
                    response_headers["X-Cached-Tokens"] = upstream.headers["x-cached-tokens"]
                return JSONResponse(
                    content=upstream.json(),
                    status_code=upstream.status_code,
                    headers=response_headers,
                )
            except httpx.HTTPError as exc:
                chosen.last_error = str(exc)
                state.total_errors += 1
                raise HTTPException(
                    status_code=502,
                    detail=f"Backend worker {chosen.worker_id} error: {exc}",
                ) from exc
            finally:
                chosen.inflight = max(0, chosen.inflight - 1)

        async def _stream_forward() -> AsyncIterator[bytes]:
            try:
                async with client.stream(
                    "POST",
                    target_url,
                    json=body,
                    headers=forward_headers,
                ) as upstream:
                    if upstream.status_code >= 400:
                        state.total_errors += 1
                        err_body = await upstream.aread()
                        yield err_body
                        return
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
            except httpx.HTTPError as exc:
                chosen.last_error = str(exc)
                state.total_errors += 1
                yield f'data: {{"error": "{exc}"}}\n\n'.encode()
            finally:
                chosen.inflight = max(0, chosen.inflight - 1)

        return StreamingResponse(
            _stream_forward(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", **response_headers},
        )

    return app
