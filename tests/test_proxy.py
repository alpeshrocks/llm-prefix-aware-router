"""Integration tests for the OpenAI-compatible SSE proxy across real localhost sockets."""

from __future__ import annotations

import httpx
import pytest

from llm_router.benchmark import running_asgi_server
from llm_router.mock_worker import MockWorkerConfig, create_mock_worker_app
from llm_router.proxy import BackendTarget, GatewayConfig, create_gateway_app


@pytest.mark.asyncio
async def test_proxy_prefix_radix_sse_and_stats() -> None:
    w0 = create_mock_worker_app(
        MockWorkerConfig(worker_id=0, base_ttft_ms=1.0, tpot_ms=0.5, prefill_tok_s=100_000.0)
    )
    w1 = create_mock_worker_app(
        MockWorkerConfig(worker_id=1, base_ttft_ms=1.0, tpot_ms=0.5, prefill_tok_s=100_000.0)
    )
    async with running_asgi_server(w0) as u0, running_asgi_server(w1) as u1:
        gw = create_gateway_app(
            GatewayConfig(
                workers=(BackendTarget(url=u0), BackendTarget(url=u1)),
                policy="prefix_radix",
                router_backend="auto",
            )
        )
        async with (
            running_asgi_server(gw) as gw_url,
            httpx.AsyncClient(timeout=10.0) as client,
        ):
            health = (await client.get(f"{gw_url}/health")).json()
            assert health["status"] == "ok"
            assert health["healthy_workers"] == 2

            headers = {"X-Chunk-Ids": "1,2,3,4", "X-Prompt-Tokens": "64"}
            body = {
                "model": "mock",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 3,
                "stream": False,
            }
            r1 = await client.post(f"{gw_url}/v1/chat/completions", json=body, headers=headers)
            r2 = await client.post(f"{gw_url}/v1/chat/completions", json=body, headers=headers)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r1.headers["x-gateway-worker-id"] == r2.headers["x-gateway-worker-id"]
            assert float(r2.headers["x-gateway-hit-ratio"]) == pytest.approx(1.0)
            assert r2.headers["x-cached-tokens"] == "64"

            # Verify SSE streaming forwarding
            sse_lines: list[str] = []
            async with client.stream(
                "POST",
                f"{gw_url}/v1/chat/completions",
                json={**body, "stream": True},
                headers=headers,
            ) as sresp:
                assert sresp.status_code == 200
                async for line in sresp.aiter_lines():
                    if line.startswith("data: "):
                        sse_lines.append(line)
            assert sse_lines[-1] == "data: [DONE]"

            stats = (await client.get(f"{gw_url}/stats")).json()
            assert stats["total_requests"] == 3
            assert stats["total_errors"] == 0
            assert stats["policy"] == "prefix_radix"


@pytest.mark.asyncio
async def test_proxy_pd_disaggregated_two_hop() -> None:
    p0 = create_mock_worker_app(
        MockWorkerConfig(worker_id=0, role="prefill", base_ttft_ms=1.0, prefill_tok_s=100_000.0)
    )
    d0 = create_mock_worker_app(
        MockWorkerConfig(worker_id=1, role="decode", base_ttft_ms=1.0, tpot_ms=0.5)
    )
    async with running_asgi_server(p0) as up, running_asgi_server(d0) as ud:
        gw = create_gateway_app(
            GatewayConfig(
                workers=(
                    BackendTarget(url=up, role="prefill"),
                    BackendTarget(url=ud, role="decode"),
                ),
                policy="pd_disaggregated",
                interconnect="nvlink",
                router_backend="python",
            )
        )
        async with (
            running_asgi_server(gw) as gw_url,
            httpx.AsyncClient(timeout=10.0) as client,
        ):
            body = {
                "model": "mock",
                "messages": [{"role": "user", "content": "pd test"}],
                "max_tokens": 3,
                "stream": False,
            }
            resp = await client.post(
                f"{gw_url}/v1/chat/completions",
                json=body,
                headers={"X-Chunk-Ids": "9,8,7,6", "X-Prompt-Tokens": "64"},
            )
            assert resp.status_code == 200
            assert resp.headers["x-gateway-prefill-worker-id"] == "0"
            assert resp.headers["x-gateway-worker-id"] == "1"
            assert int(resp.headers["x-gateway-kv-transfer-bytes"]) > 0
            assert float(resp.headers["x-gateway-kv-transfer-ms"]) > 0.0

            stats = (await client.get(f"{gw_url}/stats")).json()
            assert stats["pd_kv_transfer"]["total_bytes"] > 0
            assert stats["pd_kv_transfer"]["is_simulated"] is True
